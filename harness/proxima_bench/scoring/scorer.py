"""Primary LongMemEval retrieval scorer.

Every definition is pinned in `docs/scoring-preregistration.md`; section
references in the comments point at it. Nothing in this module looks at
QA judgements, model output, or held-out results — it turns
(qrels, run record) into numbers and nothing else.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .qrels import K_VALUES, QueryQrels
from .runrecord import UNIT, RunRecord, normalize_record

SPEC_VERSION = "1.0.0"


class ScoringError(ValueError):
    """A run cannot be scored against these qrels."""


# Metric families and the eligibility gate each one carries (§6).
SESSION_METRICS = ("session_any", "session_coverage", "session_complete")
UNIQ_METRICS = tuple(f"{m}_uniq" for m in SESSION_METRICS)
TURN_METRICS = ("turn_any", "turn_coverage", "turn_complete")
NDCG_METRICS = ("ndcg_turn", "ndcg_session")
MRR_METRICS = ("mrr_turn", "mrr_session")
SUBSTRATE_METRICS = ("substrate_session_any", "substrate_session_coverage")
ABSTENTION_METRICS = ("abstention_distractor_any",)


def _dcg_term(gain: float, rank: int) -> float:
    """Discounted gain for a 0-based rank slot (§4.4)."""
    return gain / math.log2(rank + 2)


def _idcg(sorted_gains: list[float], k: int) -> float:
    """Ideal DCG@k over the *corpus* gain vector, never the retrieved one."""
    return sum(_dcg_term(g, i) for i, g in enumerate(sorted_gains[:k]) if g)


def metric_names(ks: tuple[int, ...] = K_VALUES) -> list[str]:
    """Every metric key a report may contain, in a stable order."""
    families = (
        SESSION_METRICS
        + UNIQ_METRICS
        + TURN_METRICS
        + NDCG_METRICS
        + MRR_METRICS
        + SUBSTRATE_METRICS
        + ABSTENTION_METRICS
    )
    return [f"{family}@{k}" for family in families for k in ks]


def score_query(
    qrels: QueryQrels,
    record: RunRecord,
    ks: tuple[int, ...] = K_VALUES,
) -> dict:
    """Per-query metric values. `None` means "not eligible", never 0.0."""
    if qrels.question_id != record.question_id:
        raise ValueError(
            f"qrels/run mismatch: {qrels.question_id!r} vs {record.question_id!r}"
        )

    hits = record.hits
    # --- provenance gate (§5): a hit claiming to be an ingested unit
    # must resolve to a unit this question's corpus actually contains. ---
    corpus = set(qrels.corpus_units)
    stray = sorted(
        {h.unit_key for h in hits if h.kind == UNIT and h.unit_key not in corpus}
    )
    if stray:
        raise ScoringError(
            f"{qrels.question_id}: hit(s) claim units absent from the corpus: {stray}"
        )

    # --- eligibility gates (§6.1) ---
    session_eligible = not qrels.is_abstention and bool(qrels.answer_sessions)
    turn_eligible = (
        not qrels.is_abstention
        and qrels.unit_level == "turn"
        and bool(qrels.answer_units)
    )
    complete_eligible = turn_eligible and qrels.turn_complete
    abstention_eligible = qrels.is_abstention and bool(qrels.distractor_sessions)

    # --- unique-session ranking (§4.2): distinct sessions in first
    # appearance order, over base units only. ---
    unique_sessions: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        if not hit.scores:
            continue
        for sid in sorted(hit.session_ids):
            if sid not in seen:
                seen.add(sid)
                unique_sessions.append(sid)

    # --- corpus gain vectors: the ideal-nDCG denominators (§4.5) ---
    graded_ideal = sorted(
        (2 ** qrels.gain(u) - 1 for u in qrels.corpus_units), reverse=True
    )
    session_ideal = sorted(
        (1.0 if u[0] in qrels.answer_sessions else 0.0 for u in qrels.corpus_units),
        reverse=True,
    )

    values: dict[str, float | None] = {}
    n_sessions = len(qrels.answer_sessions)
    n_units = len(qrels.answer_units)

    for k in ks:
        prefix = [h for h in hits if h.rank < k]
        base = [h for h in prefix if h.scores]

        # --- session-level credit, raw rank prefix ---
        covered = {s for h in base for s in h.session_ids} & qrels.answer_sessions
        values[f"session_any@{k}"] = float(bool(covered)) if session_eligible else None
        values[f"session_coverage@{k}"] = (
            len(covered) / n_sessions if session_eligible else None
        )
        values[f"session_complete@{k}"] = (
            float(len(covered) == n_sessions) if session_eligible else None
        )

        # --- session-level credit, unique-session prefix (§4.2) ---
        covered_uniq = set(unique_sessions[:k]) & qrels.answer_sessions
        values[f"session_any_uniq@{k}"] = (
            float(bool(covered_uniq)) if session_eligible else None
        )
        values[f"session_coverage_uniq@{k}"] = (
            len(covered_uniq) / n_sessions if session_eligible else None
        )
        values[f"session_complete_uniq@{k}"] = (
            float(len(covered_uniq) == n_sessions) if session_eligible else None
        )

        # --- turn-level credit (the primary qrels, §2.1) ---
        found = {h.unit_key for h in base if h.unit_key in qrels.answer_units}
        values[f"turn_any@{k}"] = float(bool(found)) if turn_eligible else None
        values[f"turn_coverage@{k}"] = len(found) / n_units if turn_eligible else None
        values[f"turn_complete@{k}"] = (
            float(len(found) == n_units) if complete_eligible else None
        )

        # --- nDCG with corpus-derived ideal denominators ---
        if turn_eligible:
            dcg = sum(
                _dcg_term(2 ** qrels.gain(h.unit_key) - 1, h.rank) for h in base
            )
            ideal = _idcg(graded_ideal, k)
            values[f"ndcg_turn@{k}"] = dcg / ideal if ideal else None
        else:
            values[f"ndcg_turn@{k}"] = None
        if session_eligible:
            dcg = sum(
                _dcg_term(1.0, h.rank)
                for h in base
                if h.session_ids & qrels.answer_sessions
            )
            ideal = _idcg(session_ideal, k)
            values[f"ndcg_session@{k}"] = dcg / ideal if ideal else None
        else:
            values[f"ndcg_session@{k}"] = None

        # --- reciprocal rank, capped at k (§6.4) ---
        turn_rr = 0.0
        session_rr = 0.0
        for hit in base:
            if not turn_rr and hit.unit_key in qrels.answer_units:
                turn_rr = 1.0 / (hit.rank + 1)
            if not session_rr and hit.session_ids & qrels.answer_sessions:
                session_rr = 1.0 / (hit.rank + 1)
        values[f"mrr_turn@{k}"] = turn_rr if turn_eligible else None
        values[f"mrr_session@{k}"] = session_rr if session_eligible else None

        # --- substrate diagnostic: derived single-session memories count ---
        sub_covered = {
            s
            for h in prefix
            if h.covers_sessions_for_credit
            for s in h.session_ids
        } & qrels.answer_sessions
        values[f"substrate_session_any@{k}"] = (
            float(bool(sub_covered)) if session_eligible else None
        )
        values[f"substrate_session_coverage@{k}"] = (
            len(sub_covered) / n_sessions if session_eligible else None
        )

        # --- abstention: did the topic-matched distractor surface? (§6.5) ---
        distractor = {
            s for h in prefix if h.covers_sessions_for_credit for s in h.session_ids
        } & qrels.distractor_sessions
        values[f"abstention_distractor_any@{k}"] = (
            float(bool(distractor)) if abstention_eligible else None
        )

    return {
        "question_id": qrels.question_id,
        "question_type": qrels.question_type,
        "is_abstention": qrels.is_abstention,
        "evidence_sessions": n_sessions,
        "evidence_units": n_units,
        "turn_complete": qrels.turn_complete,
        "eligible": {
            "session": session_eligible,
            "turn": turn_eligible,
            "turn_complete": complete_eligible,
            "abstention": abstention_eligible,
        },
        "metrics": values,
        "counters": dict(record.counters),
    }


def _mean(values: list[float]) -> float | None:
    """Mean of the eligible values, rounded to the published precision.

    Summation order is the question-id order the caller established, so
    an independent implementation that sorts the same way reproduces the
    value bit-for-bit.
    """
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def aggregate(per_query: list[dict], ks: tuple[int, ...] = K_VALUES) -> dict:
    """Macro-average every metric over the queries eligible for it."""
    rows = sorted(per_query, key=lambda r: r["question_id"])
    names = metric_names(ks)

    def _group(subset: list[dict]) -> dict:
        out: dict[str, float | None] = {}
        for name in names:
            vals = [
                r["metrics"][name]
                for r in subset
                if r["metrics"].get(name) is not None
            ]
            out[name] = _mean(vals)
        return out

    by_type: dict[str, dict] = {}
    for qtype in sorted({r["question_type"] for r in rows}):
        by_type[qtype] = _group([r for r in rows if r["question_type"] == qtype])

    single = [r for r in rows if not r["is_abstention"] and r["evidence_sessions"] == 1]
    multi = [r for r in rows if not r["is_abstention"] and r["evidence_sessions"] > 1]

    counters: dict[str, int] = {}
    for row in rows:
        for key, value in row["counters"].items():
            counters[key] = counters.get(key, 0) + int(value)

    eligible = {
        family: sum(1 for r in rows if r["eligible"][family])
        for family in ("session", "turn", "turn_complete", "abstention")
    }
    return {
        "spec_version": SPEC_VERSION,
        "ks": list(ks),
        "counts": {
            "queries": len(rows),
            "abstention_queries": sum(1 for r in rows if r["is_abstention"]),
            "eligible": eligible,
            "turn_incomplete_queries": sum(
                1
                for r in rows
                if not r["is_abstention"] and r["eligible"]["turn"] and not r["turn_complete"]
            ),
            "by_question_type": {
                qtype: sum(1 for r in rows if r["question_type"] == qtype)
                for qtype in by_type
            },
            "by_evidence_sessions": {
                "single_session": len(single),
                "multi_session": len(multi),
            },
        },
        "integrity": counters,
        "overall": _group(rows),
        "by_question_type": by_type,
        "by_evidence_sessions": {
            "single_session": _group(single),
            "multi_session": _group(multi),
        },
    }


def score_run(
    answers: list[dict],
    qrels_by_id: dict[str, QueryQrels],
    granularity: str = "round",
    duplicates: str = "fail",
    ks: tuple[int, ...] = K_VALUES,
    split: str = "unspecified",
) -> dict:
    """Score a whole persisted run.

    `split` is recorded, never inferred: the caller decides whether these
    question ids are the development or the held-out set (§7).
    """
    per_query: list[dict] = []
    for entry in sorted(answers, key=lambda e: e["question_id"]):
        qid = entry["question_id"]
        qrels = qrels_by_id.get(qid)
        if qrels is None:
            raise KeyError(f"no qrels for question {qid!r}")
        record = normalize_record(entry, granularity, duplicates)
        per_query.append(score_query(qrels, record, ks))
    report = aggregate(per_query, ks)
    report["config"] = {
        "granularity": granularity,
        "duplicates": duplicates,
        "split": split,
    }
    report["per_query"] = per_query
    return report


def load_answers(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "answers.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no persisted run at {path}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
