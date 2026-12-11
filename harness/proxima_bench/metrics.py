"""Aggregate metrics and the run report.

QA accuracy, latency and context statistics live here. Retrieval numbers
do not: they come from `proxima_bench.scoring`, whose definitions are
frozen in `docs/scoring-preregistration.md` and independently reproduced
by `proxima_bench.verify`.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .scoring import K_VALUES, load_qrels
from .scoring.scorer import load_answers, score_run

RECALL_KS = K_VALUES

# Headline retrieval metrics, in report order. Names are the frozen ones;
# `_uniq` is the unique-session ranking, everything else is raw tool rank.
HEADLINE_METRICS = (
    "session_any",
    "session_complete",
    "session_any_uniq",
    "turn_any",
    "turn_complete",
    "ndcg_turn",
    "mrr_turn",
)

# Published reference points for context in the report. These are *not*
# apples-to-apples (different answer/judge models and retrieval designs);
# they anchor the order of magnitude. Sources cited in README.md.


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def legacy_retrieval_metrics(answers: list[dict]) -> dict:
    """The retrieval block this report used before the scorer was frozen.

    Kept **only** so `tests/test_legacy_defects.py` can pin the four
    defects it had — a collapsed unique-session prefix reported as `@k`,
    an ideal-nDCG denominator taken from the retrieved list, session-level
    labels standing in for the `has_answer` qrels, and an uncapped MRR.
    Nothing in the report pipeline calls it; numbers it produces are not
    publishable.
    """
    def _session_ranks(retrieved: list[dict]) -> list[tuple[str, bool]]:
        seen: dict[str, bool] = {}
        for hit in sorted(retrieved, key=lambda h: h["rank"]):
            if hit.get("session_ids"):
                if hit.get("derived_kind") == "session-abstraction":
                    for sid in hit["session_ids"]:
                        seen[sid] = seen.get(sid, False) or bool(hit.get("is_evidence"))
                continue
            sid = hit.get("session_id")
            if sid is None:
                continue
            seen[sid] = seen.get(sid, False) or bool(hit.get("is_evidence"))
        return list(seen.items())

    recall_any = {k: [] for k in RECALL_KS}
    round_recall = {k: [] for k in RECALL_KS}
    ndcg = {k: [] for k in RECALL_KS}
    reciprocal_ranks: list[float] = []
    for entry in answers:
        if "_abs" in entry["question_id"]:
            continue
        retrieved = entry.get("retrieved") or []
        sessions = _session_ranks(retrieved)
        first_evidence_rank = None
        for hit in sorted(retrieved, key=lambda h: h["rank"]):
            if hit.get("is_evidence"):
                first_evidence_rank = hit["rank"] + 1
                break
        reciprocal_ranks.append(1.0 / first_evidence_rank if first_evidence_rank else 0.0)
        for k in RECALL_KS:
            recall_any[k].append(1 if any(ev for _, ev in sessions[:k]) else 0)
            top_records = [h for h in retrieved if h["rank"] < k]
            round_recall[k].append(1 if any(h.get("has_answer") for h in top_records) else 0)
            dcg = sum(
                1.0 / math.log2(h["rank"] + 2) for h in top_records if h.get("is_evidence")
            )
            ideal_hits = min(k, sum(1 for h in retrieved if h.get("is_evidence"))) or 1
            idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
            ndcg[k].append(dcg / idcg if idcg else 0.0)

    def _mean(xs):
        return round(statistics.mean(xs), 4) if xs else None

    return {
        "session_recall_any@k": {k: _mean(v) for k, v in recall_any.items()},
        "round_recall_any@k": {k: _mean(v) for k, v in round_recall.items()},
        "ndcg@k": {k: _mean(v) for k, v in ndcg.items()},
        "mrr_evidence_record": _mean(reciprocal_ranks),
    }


def retrieval_report(run_dir: Path, config: dict) -> dict:
    """Score the persisted run against the frozen qrels."""
    data_file = Path(config["data_file"])
    if not data_file.exists():
        raise FileNotFoundError(
            f"retrieval scoring needs the dataset at {data_file}; refusing to "
            "publish a report without it"
        )
    answers = load_answers(run_dir)
    granularity = config.get("granularity", "round")
    qrels = load_qrels(data_file, granularity, {a["question_id"] for a in answers})
    return score_run(
        answers,
        qrels,
        granularity=granularity,
        duplicates=config.get("duplicate_policy", "fail"),
        split=config.get("split", "unspecified"),
    )


def _summarize_judgments(judged: dict[str, dict]) -> dict:
    per_type: dict[str, list[int]] = {}
    abstention: list[int] = []
    overall: list[int] = []
    valid_overall: list[int] = []
    malformed = 0
    for judgment in judged.values():
        raw_label = judgment.get("label")
        if raw_label is None:
            malformed += 1
            label = 0
        else:
            label = 1 if raw_label else 0
            valid_overall.append(label)
        overall.append(label)
        if judgment.get("abstention"):
            abstention.append(label)
        per_type.setdefault(judgment["question_type"], []).append(label)

    def _m(xs: list[int]) -> float | None:
        return round(statistics.mean(xs), 4) if xs else None

    total = len(overall)
    return {
        "overall_accuracy": _m(overall),
        "valid_only_accuracy": _m(valid_overall),
        "judged_coverage": round((total - malformed) / total, 4) if total else 1.0,
        "malformed": malformed,
        "abstention_accuracy": _m(abstention),
        "per_type": {
            t: {"accuracy": _m(v), "n": len(v)}
            for t, v in sorted(per_type.items())
        },
    }


def _two_judge_agreement(primary: dict[str, dict], secondary: dict[str, dict]) -> dict | None:
    shared = sorted(
        qid
        for qid in (set(primary) & set(secondary))
        if primary[qid].get("label") is not None and secondary[qid].get("label") is not None
    )
    if not shared:
        return None
    n = len(shared)
    a = b = c = d = 0
    for qid in shared:
        p = bool(primary[qid]["label"])
        s = bool(secondary[qid]["label"])
        if p and s:
            a += 1
        elif p and not s:
            b += 1
        elif not p and s:
            c += 1
        else:
            d += 1
    p_o = (a + d) / n
    p_yes = ((a + b) / n) * ((a + c) / n)
    p_no = ((c + d) / n) * ((b + d) / n)
    p_e = p_yes + p_no
    # Cohen's kappa is mathematically undefined when expected chance agreement
    # p_e == 1.0 (both raters assign a single constant label to every item).
    kappa = None if p_e >= 1.0 - 1e-12 else round((p_o - p_e) / (1.0 - p_e), 4)
    return {
        "shared_n": n,
        "exact_agreement": round(p_o, 4),
        "cohen_kappa": kappa,
        "both_yes": a,
        "primary_only_yes": b,
        "secondary_only_yes": c,
        "both_no": d,
    }


def compute(run_dir: Path, config: dict | None = None) -> dict:
    config = config or json.loads((run_dir / "config.json").read_text())
    answers = _load_jsonl(run_dir / "answers.jsonl")
    judged = {j["question_id"]: j for j in _load_jsonl(run_dir / "judged.jsonl")}
    judged_secondary = {
        j["question_id"]: j for j in _load_jsonl(run_dir / "judged_secondary.jsonl")
    }

    # ---- QA accuracy ----
    qa_primary = _summarize_judgments(judged)
    qa_secondary = _summarize_judgments(judged_secondary) if judged_secondary else None
    judge_agreement = (
        _two_judge_agreement(judged, judged_secondary) if judged_secondary else None
    )

    search_latencies: list[float] = []
    answer_latencies: list[float] = []
    prompt_chars: list[int] = []
    search_errors = 0
    empty_retrievals = 0
    degraded_searches = 0
    for entry in answers:
        if entry.get("search_error"):
            search_errors += 1
        if entry.get("degraded_to_lexical"):
            degraded_searches += 1
        if not (entry.get("retrieved") or []):
            empty_retrievals += 1
        search_latencies.append(entry.get("search_ms") or 0.0)
        answer_latencies.append(entry.get("answer_ms") or 0.0)
        prompt_chars.append(entry.get("prompt_chars") or 0)

    retrieval = retrieval_report(run_dir, config)
    per_query = retrieval.pop("per_query")

    def _mean(xs) -> float | None:
        return round(statistics.mean(xs), 4) if xs else None

    qa_block = dict(qa_primary)
    if qa_secondary is not None:
        qa_block["secondary"] = qa_secondary
        qa_block["agreement"] = judge_agreement

    return {
        "counts": {
            "answers": len(answers),
            "judged": len(judged),
            "judged_secondary": len(judged_secondary),
            "search_errors": search_errors,
            "empty_retrievals": empty_retrievals,
            "degraded_to_lexical": degraded_searches,
            "derived_hits": retrieval["integrity"]["corpus_unit_hits"]
            + retrieval["integrity"]["session_abstraction_hits"],
            "broad_derived_hits": retrieval["integrity"]["corpus_unit_hits"],
        },
        "qa": qa_block,
        "retrieval": retrieval,
        "retrieval_per_query": per_query,
        "latency_ms": {
            "search_p50": round(_pct(search_latencies, 0.50), 1),
            "search_p95": round(_pct(search_latencies, 0.95), 1),
            "answer_p50": round(_pct(answer_latencies, 0.50), 1),
            "answer_p95": round(_pct(answer_latencies, 0.95), 1),
        },
        "context": {
            "prompt_chars_mean": _mean(prompt_chars),
            "prompt_chars_p95": _pct(prompt_chars, 0.95) if prompt_chars else None,
        },
    }


def render_markdown(run_dir: Path, metrics: dict, config: dict) -> str:
    qa = metrics["qa"]
    ret = metrics["retrieval"]
    overall = ret["overall"]
    lat = metrics["latency_ms"]
    lines = [
        f"# Proxima LongMemEval report — `{run_dir.name}`",
        "",
        f"- granularity: **{config.get('granularity')}**, search mode: "
        f"**{config.get('search_mode')}**, k={config.get('k')}",
        f"- answer model: {config.get('answer_model')}, primary judge: {config.get('judge_model')}"
        + (
            f", secondary judge: {config.get('second_judge_model')}"
            if config.get("second_judge_model")
            else ""
        )
        + " (official LongMemEval prompts)",
        f"- cases answered: {metrics['counts']['answers']}, judged: {metrics['counts']['judged']}, "
        f"search errors: {metrics['counts']['search_errors']}",
        f"- scoring spec `{ret['spec_version']}`, split `{ret['config']['split']}`, "
        f"duplicate policy `{ret['config']['duplicates']}`",
        "",
        "## QA accuracy (LLM judge)",
        "",
        f"**Overall: {qa['overall_accuracy']}**",
        "",
        "| question type | accuracy | n |",
        "|---|---|---|",
    ]
    for qtype, row in qa["per_type"].items():
        lines.append(f"| {qtype} | {row['accuracy']} | {row['n']} |")
    lines += [
        f"| abstention (subset) | {qa['abstention_accuracy']} | — |",
        "",
    ]
    if qa.get("secondary") and qa.get("agreement"):
        sec = qa["secondary"]
        agr = qa["agreement"]
        kappa_str = (
            "undefined (constant label)"
            if agr["cohen_kappa"] is None
            else str(agr["cohen_kappa"])
        )
        lines += [
            "### Two-family judge agreement",
            "",
            f"- Primary (`{config.get('judge_model')}`): **{qa['overall_accuracy']}**",
            f"- Secondary (`{config.get('second_judge_model')}`): **{sec['overall_accuracy']}**",
            f"- Exact agreement: **{agr['exact_agreement']}** (Cohen's κ = **{kappa_str}**, n = {agr['shared_n']})",
            "",
        ]
    lines += [
        "## Retrieval",
        "",
        f"Scored against `has_answer` turn qrels (primary) and evidence-session "
        f"qrels (secondary) for {ret['counts']['eligible']['session']} answerable "
        f"questions; {ret['counts']['abstention_queries']} abstention questions are "
        f"scored separately. `turn_complete` covers the "
        f"{ret['counts']['eligible']['turn_complete']} questions whose evidence "
        f"sessions all carry a turn label.",
        "",
        "| k | " + " | ".join(HEADLINE_METRICS) + " |",
        "|---|" + "---|" * len(HEADLINE_METRICS),
    ]
    for k in RECALL_KS:
        cells = [str(overall.get(f"{name}@{k}")) for name in HEADLINE_METRICS]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "`session_any@k` is the raw tool rank; `session_any_uniq@k` collapses "
        "repeated units to distinct sessions first. A gap between them is "
        "rank-slot waste, not retrieval quality.",
        "",
        "### Abstention (no correct evidence exists)",
        "",
        "| k | distractor session retrieved |",
        "|---|---|",
    ]
    for k in RECALL_KS:
        lines.append(f"| {k} | {overall.get(f'abstention_distractor_any@{k}')} |")
    lines += [
        "",
        "### Complete evidence recovery by evidence-set size",
        "",
        "| evidence sessions | turn_complete@10 | session_complete@10 | n |",
        "|---|---|---|---|",
    ]
    for label, key in (("single", "single_session"), ("multi", "multi_session")):
        group = ret["by_evidence_sessions"][key]
        n = ret["counts"]["by_evidence_sessions"][key]
        lines.append(
            f"| {label} | {group.get('turn_complete@10')} | "
            f"{group.get('session_complete@10')} | {n} |"
        )
    lines += [
        "",
        "### Recall@10 by question type",
        "",
        "| question type | session_any@10 | turn_any@10 | ndcg_turn@10 | n |",
        "|---|---|---|---|---|",
    ]
    for qtype, row in ret["by_question_type"].items():
        lines.append(
            f"| {qtype} | {row.get('session_any@10')} | {row.get('turn_any@10')} "
            f"| {row.get('ndcg_turn@10')} | {ret['counts']['by_question_type'][qtype]} |"
        )
    lines += [
        "",
        "### Integrity",
        "",
        f"`{ret['integrity']}`",
        "",
        "## Latency",
        "",
        f"- `core_search_memories`: p50 {lat['search_p50']} ms, p95 {lat['search_p95']} ms",
        f"- answer generation: p50 {lat['answer_p50']} ms, p95 {lat['answer_p95']} ms",
        "",
        "## Other systems",
        "",
        "Published numbers of other systems, each quoted from its primary source with "
        "reader, judge, split and n: `docs/whitepaper-substrate-before-synthesis.md`.",
        "",
    ]
    return "\n".join(lines)


def _git_head(repo: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
    except OSError:
        return None


def _embedding_model(run_dir: Path) -> str:
    """The embedder a suite run's manifest names; runs older than the manifest used mistral-embed."""
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        spec = json.loads(manifest.read_text()).get("spec") or {}
        model = (spec.get("adapter_fingerprint") or {}).get("embed_model")
        if model:
            return str(model)
    return "mistral-embed"


def _provenance(run_dir: Path, config: dict) -> dict:
    bench_root = Path(__file__).resolve().parents[2]
    usage = {}
    for name in (
        "answer_usage.json",
        "judge_usage.json",
        "judge_secondary_usage.json",
        "consolidate_usage.json",
    ):
        path = run_dir / name
        if path.exists():
            usage[name.removesuffix(".json")] = json.loads(path.read_text())
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bench_commit": _git_head(bench_root),
        "proxima_commit": _git_head(bench_root / "engine"),
        "embedding_model": _embedding_model(run_dir),
        "config": config,
        "llm_usage": usage or None,
    }


def run_report(run_dir: Path) -> dict:
    config = json.loads((run_dir / "config.json").read_text())
    metrics = compute(run_dir, config)
    per_query = metrics.pop("retrieval_per_query")
    metrics["provenance"] = _provenance(run_dir, config)
    (run_dir / "report.json").write_text(json.dumps(metrics, indent=2))
    # Per-query scores are the audit trail the second implementation and
    # the error audit both work from.
    with (run_dir / "retrieval_per_query.jsonl").open("w") as handle:
        for row in per_query:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    markdown = render_markdown(run_dir, metrics, config)
    (run_dir / "report.md").write_text(markdown)
    print(markdown)
    return metrics
