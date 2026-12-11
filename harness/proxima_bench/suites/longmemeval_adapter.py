"""Multi-adapter LongMemEval suite runner.

Drives ANY `MemoryAdapter` over the exact frozen LongMemEval dataset, oracle
guard, official answer/judge prompts, immutable run manifest, strict binary
verdict parsing, and writes `answers.jsonl`, `handles/`, `judged.jsonl`,
`judged_secondary.jsonl`, and `config.json` in the exact persisted layout
consumed by the frozen `scoring/` + `verify/` + `metrics.py` pipeline, plus
`owners/` (the namespace a case was ingested into, for a resumed process)
and `consolidate_usage.json` (an adapter that consolidates).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import asdict
from typing import Any

import httpx

from ..adapters.base import MemoryAdapter, TurnRecord
from ..dataset import Case, load_cases, stratified_sample
from ..metrics import _summarize_judgments, _two_judge_agreement, run_report
from ..oracle_guard import check_derive_args, check_ingest_args, check_search_args
from ..prompts import ANSWER_TEMPLATE, SESSION_BLOCK, judge_prompt
from ..scoring.runrecord import RunRecordError
from ..stages import MAX_BODY_CHARS, MAX_QUERY_CHARS, _chat_client, _round_records
from .common import (
    _sha256_path,
    ConsolidationSpend,
    SuiteRunOptions,
    UsageLedger,
    append_jsonl,
    binary_judge,
    ensure_run_manifest,
    latency_summary,
    memory_source,
    write_json_atomic,
    load_jsonl,
    suite_owner_id,
    write_suite_artifacts,
)


def _format_context(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "(no relevant history found)"
    ordered = sorted(
        hits,
        key=lambda h: (h.get("date") or "", h.get("session_id") or "", h.get("round_index") or 0),
    )
    blocks: list[str] = []
    for i, hit in enumerate(ordered):
        body = hit.get("body") or ""
        if body.startswith("Session date:"):
            body = body.split("\n\n", 1)[-1]
        blocks.append(SESSION_BLOCK.format(i + 1, hit.get("date") or "unknown", body))
    return "\n".join(blocks)


async def run_longmemeval_adapter(
    adapter: MemoryAdapter,
    options: SuiteRunOptions,
    *,
    cases: list[Case] | None = None,
    answer_llm: Any = None,
    judge_llm: Any = None,
    second_judge_llm: Any = None,
    granularity: str = "round",
    split: str = "unspecified",
) -> dict[str, Any]:
    if cases is None:
        if options.data_file is None or not options.data_file.exists():
            raise FileNotFoundError(
                f"LongMemEval dataset not found at {options.data_file}; "
                "run `scripts/fetch-datasets.sh longmemeval` or pass `--data-file`"
            )
        all_cases = load_cases(options.data_file)
        cases = (
            stratified_sample(all_cases, options.limit, options.seed)
            if options.limit
            else all_cases
        )
    elif options.limit:
        cases = cases[: options.limit]

    run_dir = options.run_dir
    extra_spec: dict[str, Any] = {"granularity": granularity, "split": split}
    memory_from = options.memory_from
    if memory_from is not None:
        extra_spec["memory_from"] = memory_source(
            memory_from,
            {
                "suite": options.suite,
                "adapter": options.adapter_name,
                "adapter_fingerprint": dict(options.adapter_fingerprint),
                "data_sha256": _sha256_path(options.data_file),
                "limit": options.limit,
                "seed": options.seed,
                "granularity": granularity,
            },
        )
    # Validate immutable manifest BEFORE reading or writing any checkpoint files,
    # refusing incompatible resumes that could mix or relabel prior observations.
    run_nonce = ensure_run_manifest(run_dir, options, extra_spec=extra_spec)

    # Owners are named by the run that wrote the memory.
    memory_dir = memory_from or run_dir
    owner_nonce = extra_spec["memory_from"]["run_nonce"] if memory_from is not None else run_nonce
    handles_dir = memory_dir / "handles"
    if memory_from is None:
        handles_dir.mkdir(parents=True, exist_ok=True)
    # The namespace each case was ingested into, for adapters whose
    # `reset_owner` rotates it: a resumed process must search the same one.
    owners_dir = memory_dir / "owners"
    # A run that reads another run's memory consolidates nothing itself.
    consolidation_spend = ConsolidationSpend(run_dir, adapter) if memory_from is None else None

    config_path = run_dir / "config.json"
    if not config_path.exists():
        config_payload = {
            "name": run_dir.name,
            "adapter": adapter.name,
            "run_nonce": run_nonce,
            "data_file": str(options.data_file or ""),
            "granularity": granularity,
            "search_mode": "hybrid",
            "k": options.k,
            "answer_model": options.answer_model,
            "judge_model": options.judge_model,
            "second_judge_model": options.second_judge_model,
            "split": split,
            "duplicate_policy": "fail",
        }
        config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    answers_path = run_dir / "answers.jsonl"
    judged_path = run_dir / "judged.jsonl"
    judged2_path = run_dir / "judged_secondary.jsonl"

    existing_answers = {r["question_id"]: r for r in load_jsonl(answers_path)}
    existing_j1 = {r["question_id"]: r for r in load_jsonl(judged_path)}
    existing_j2 = {r["question_id"]: r for r in load_jsonl(judged2_path)}
    malformed_primary = 0
    malformed_secondary = 0

    owns_http = answer_llm is None or judge_llm is None or (
        options.second_judge_model and second_judge_llm is None
    )
    http = httpx.AsyncClient(timeout=240.0) if owns_http else None
    try:
        if options.through != "ingest":
            if answer_llm is None and any(c.question_id not in existing_answers for c in cases):
                assert http is not None
                answer_llm = _chat_client(options.answer_model, http)
            if options.through == "judge":
                if judge_llm is None and any(c.question_id not in existing_j1 for c in cases):
                    assert http is not None
                    judge_llm = _chat_client(options.judge_model, http)
                if (
                    options.second_judge_model
                    and second_judge_llm is None
                    and any(c.question_id not in existing_j2 for c in cases)
                ):
                    assert http is not None
                    second_judge_llm = _chat_client(options.second_judge_model, http)

        llm_sem = asyncio.Semaphore(options.llm_concurrency)
        degraded_search_stops = adapter.stops_on_degraded_search
        case_sem = asyncio.Semaphore(max(1, options.case_concurrency))
        write_lock = asyncio.Lock()

        async def _run_case(case: Case) -> None:
            async with case_sem:
                qid = case.question_id
                owner = suite_owner_id(
                    "longmemeval", adapter.name, qid, granularity, run_nonce=owner_nonce
                )
                handle_file = handles_dir / f"{qid}.json"
                owner_file = owners_dir / f"{qid}.json"

                # Stage 1: Ingest (and consolidate) if handles not yet persisted.
                if handle_file.exists():
                    handle_map: dict[str, dict[str, Any]] = json.loads(handle_file.read_text())
                    # Only a completed ingest is reopened; an interrupted one starts over.
                    token = json.loads(owner_file.read_text())["token"] if owner_file.exists() else None
                    adapter.reopen_owner(owner, token)
                elif consolidation_spend is None:
                    raise RuntimeError(
                        f"{memory_dir} holds no ingested memory for {qid}; finish that run first"
                    )
                else:
                    await adapter.reset_owner(owner)
                    handle_map = {}
                    for rec in _round_records(case):
                        check_ingest_args(
                            {"title": rec["title"][:240], "body": rec["body"][:MAX_BODY_CHARS]},
                            qid,
                            case.haystack_session_ids,
                        )
                        mem_id = await adapter.ingest(
                            owner,
                            TurnRecord(
                                record_id=rec["key"],
                                title=rec["title"][:240],
                                text=rec["body"][:MAX_BODY_CHARS],
                                date=rec["date"],
                                metadata={
                                    "session_id": rec["session_id"],
                                    "date": rec["date"],
                                    "round_index": rec["round_index"],
                                },
                            ),
                        )
                        handle_map[mem_id] = {
                            "session_id": rec["session_id"],
                            "date": rec["date"],
                            "round_index": rec["round_index"],
                            "has_answer": rec["has_answer"],
                            "is_evidence": rec["is_evidence"],
                        }
                    await adapter.wait_indexed(owner)
                    consolidated = await adapter.consolidate(
                        owner,
                        on_call=consolidation_spend.record,
                        # A model summary of the session text is still ingest input.
                        derive_check=lambda args: check_derive_args(args, qid, case.haystack_session_ids),
                    )
                    if consolidated:
                        await adapter.wait_indexed(owner)
                        async with write_lock:
                            append_jsonl(
                                run_dir / "consolidate_stats.jsonl",
                                {"case_id": qid, **consolidated},
                            )
                    token = adapter.owner_token(owner)
                    if token is not None:
                        write_json_atomic(owner_file, {"token": token})
                    write_json_atomic(handle_file, handle_map, ensure_ascii=False)
                if options.through == "ingest":
                    return

                # Stage 2: Search + Answer.
                if qid not in existing_answers:
                    query = case.question[:MAX_QUERY_CHARS]
                    check_search_args({"query": query}, case.question, MAX_QUERY_CHARS)
                    t0 = time.monotonic()
                    raw_hits = await adapter.search(owner, query, limit=options.k)
                    search_ms = (time.monotonic() - t0) * 1000.0

                    hits_enriched: list[dict[str, Any]] = []
                    for rank, h in enumerate(raw_hits):
                        meta = handle_map.get(h.memory_id, {})
                        sid = meta.get("session_id") or h.metadata.get("session_id")
                        r_idx = meta.get("round_index")
                        if r_idx is None:
                            r_idx = h.metadata.get("round_index")
                        derived_kind: str | None = None
                        derived_sessions: list[str] = []
                        if sid is None:
                            # Map derived/synthesized hits (e.g. Graphiti edges carrying
                            # `source_episode_ids`, Proxiima derivations through their
                            # lineage) back to source sessions when possible.
                            src_ids = (
                                h.metadata.get("source_episode_ids")
                                or h.metadata.get("source_ids")
                                or await adapter.audit_lineage(owner, h.memory_id)
                            )
                            covered = sorted(
                                {
                                    handle_map[src]["session_id"]
                                    for src in src_ids
                                    if src in handle_map and handle_map[src].get("session_id")
                                }
                            )
                            if covered:
                                derived_sessions = covered
                                derived_kind = (
                                    "session-abstraction"
                                    if len(covered) == 1
                                    else "corpus-derived"
                                )
                        entry_hit: dict[str, Any] = {
                            "rank": rank,
                            "handle": h.memory_id,
                            "score": h.score,
                            "body": h.text,
                            "session_id": sid,
                            "date": meta.get("date") or h.date or h.metadata.get("date"),
                            "round_index": r_idx,
                            "has_answer": bool(meta.get("has_answer", False)),
                            "is_evidence": bool(
                                meta.get("is_evidence")
                                or (sid in case.answer_session_ids if sid else False)
                                or any(s in case.answer_session_ids for s in derived_sessions)
                            ),
                        }
                        if derived_kind is not None:
                            entry_hit["derived_kind"] = derived_kind
                            entry_hit["session_ids"] = derived_sessions
                        # Which lane brought the hit, and for an origin Fact the
                        # Abstraction it was reached through: the per-lane
                        # disclosure of the LongMemEval protocol.
                        for key in ("lane", "via"):
                            if h.metadata.get(key) is not None:
                                entry_hit[key] = h.metadata[key]
                        hits_enriched.append(entry_hit)

                    context = _format_context(hits_enriched)
                    prompt = ANSWER_TEMPLATE.format(context, case.question_date, case.question)
                    async with llm_sem:
                        # From the moment the request is sent: time spent queueing
                        # for a slot is this harness's, not the reader's.
                        t1 = time.monotonic()
                        hypothesis = (
                            await answer_llm.chat(options.answer_model, prompt, max_tokens=1024)
                        ).strip()
                        answer_ms = (time.monotonic() - t1) * 1000.0

                    ans_row = {
                        "question_id": qid,
                        "question_type": case.question_type,
                        "hypothesis": hypothesis,
                        "search_ms": round(search_ms, 1),
                        "answer_ms": round(answer_ms, 1),
                        "search_error": None,
                        # False only where the adapter stops on a degraded search;
                        # otherwise nobody looked, and the row says so.
                        "degraded_to_lexical": False if degraded_search_stops else None,
                        "retrieved": [
                            {
                                k: h[k]
                                for k in (
                                    "rank",
                                    "handle",
                                    "score",
                                    "session_id",
                                    "date",
                                    "round_index",
                                    "derived_kind",
                                    "session_ids",
                                    "has_answer",
                                    "is_evidence",
                                    "lane",
                                    "via",
                                )
                                if k in h
                            }
                            for h in hits_enriched
                        ],
                        "prompt_chars": len(prompt),
                        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    }
                    async with write_lock:
                        append_jsonl(answers_path, ans_row)
                        existing_answers[qid] = ans_row

                if options.through == "answer":
                    return

                # Stage 3: Primary + optional Secondary judge (strict verdict parse).
                ans_entry = existing_answers[qid]
                j_prompt = judge_prompt(
                    case.question_type,
                    case.question,
                    case.answer,
                    ans_entry["hypothesis"],
                    case.is_abstention,
                )
                if qid not in existing_j1:
                    async with llm_sem:
                        ok, raw = await binary_judge(judge_llm, options.judge_model, j_prompt)
                    j1_row = {
                        "question_id": qid,
                        "question_type": case.question_type,
                        "abstention": case.is_abstention,
                        "judge_model": options.judge_model,
                        "label": ok,
                        "malformed": ok is None,
                        "judge_raw": raw,
                    }
                    async with write_lock:
                        append_jsonl(judged_path, j1_row)
                        existing_j1[qid] = j1_row

                if second_judge_llm is not None and options.second_judge_model and qid not in existing_j2:
                    async with llm_sem:
                        ok2, raw2 = await binary_judge(
                            second_judge_llm, options.second_judge_model, j_prompt
                        )
                    j2_row = {
                        "question_id": qid,
                        "question_type": case.question_type,
                        "abstention": case.is_abstention,
                        "judge_model": options.second_judge_model,
                        "label": ok2,
                        "malformed": ok2 is None,
                        "judge_raw": raw2,
                    }
                    async with write_lock:
                        append_jsonl(judged2_path, j2_row)
                        existing_j2[qid] = j2_row

        ledgers = (
            (UsageLedger(run_dir / "answer_usage.json"), answer_llm),
            (UsageLedger(run_dir / "judge_usage.json"), judge_llm),
            (UsageLedger(run_dir / "judge_secondary_usage.json"), second_judge_llm),
        )
        try:
            if cases:
                await asyncio.gather(*(_run_case(c) for c in cases))
        finally:
            # A stopped process still leaves what it was billed on disk.
            for ledger, client in ledgers:
                ledger.record(client)
        # Written as `consolidate_usage.json`, which `run_report` reads too.
        consolidation = consolidation_spend.record() if consolidation_spend is not None else None
    finally:
        if http is not None:
            await http.aclose()

    if options.through != "judge":
        return {
            "suite": "longmemeval",
            "adapter": adapter.name,
            "through": options.through,
            "cases": len(cases),
            "ingested": sum(1 for c in cases if (handles_dir / f"{c.question_id}.json").exists()),
            "answers": len(existing_answers),
        }

    malformed_primary = sum(1 for j in existing_j1.values() if j.get("label") is None)
    malformed_secondary = sum(1 for j in existing_j2.values() if j.get("label") is None)

    retrieval_skipped_reason: str | None = None
    if options.data_file is not None and options.data_file.exists():
        try:
            full_report = run_report(run_dir)
            full_report.setdefault("counts", {}).update(
                {
                    "malformed_primary": malformed_primary,
                    "malformed_secondary": malformed_secondary,
                }
            )
            (run_dir / "report.json").write_text(
                json.dumps(full_report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return full_report
        except RunRecordError as err:
            # Adapters returning synthesized/derived hits without base-unit or
            # session-abstraction provenance (e.g. Mem0 facts, Graphiti edges
            # without episode IDs) cannot be scored by the frozen unit qrels;
            # publish an explicit QA-only report instead of crashing.
            retrieval_skipped_reason = str(err)

    qa_primary = _summarize_judgments(existing_j1)
    qa_secondary = _summarize_judgments(existing_j2) if existing_j2 else None
    agreement = _two_judge_agreement(existing_j1, existing_j2) if existing_j2 else None
    report: dict[str, Any] = {
        "suite": "longmemeval",
        "adapter": adapter.name,
        "run_nonce": run_nonce,
        "capabilities": asdict(adapter.capabilities),
        "options": options.to_dict(),
        "counts": {
            "answers": len(existing_answers),
            "judged": len(existing_j1),
            "valid_judged": len(existing_j1) - malformed_primary,
            "malformed_primary": malformed_primary,
            "malformed_secondary": malformed_secondary,
        },
        "qa": {
            **qa_primary,
            **({"secondary": qa_secondary, "agreement": agreement} if qa_secondary else {}),
        },
        "retrieval": None,
        "retrieval_skipped_reason": retrieval_skipped_reason,
        **({"llm_usage": {"consolidate_usage": consolidation}} if consolidation is not None else {}),
        "latency_ms": {
            "search": latency_summary([a["search_ms"] for a in existing_answers.values()]),
            "answer": latency_summary([a["answer_ms"] for a in existing_answers.values()]),
        },
    }
    md_lines = [
        f"# LongMemEval Adapter Report — `{adapter.name}`",
        "",
        f"**Overall QA Accuracy: {qa_primary['overall_accuracy']}** "
        f"(`{len(existing_answers)}` cases; judged coverage `{qa_primary['judged_coverage']}`)",
    ]
    if malformed_primary or malformed_secondary:
        md_lines.append(
            f"- Malformed judgments (counted as 0 in overall accuracy): "
            f"primary=`{malformed_primary}`, secondary=`{malformed_secondary}`"
        )
    if retrieval_skipped_reason:
        md_lines.append(f"- Retrieval scoring omitted (QA-only): `{retrieval_skipped_reason}`")
    write_suite_artifacts(run_dir, report, "\n".join(md_lines) + "\n")
    return report
