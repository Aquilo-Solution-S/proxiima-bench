"""Second implementation of the frozen scoring spec.

Deliberately structured differently from `proxima_bench.scoring`: labels
are materialised as a flat gain table per query, the ranked list is walked
once with running accumulators and snapshotted at each k, and the ideal
denominators are built from a histogram of corpus gains. If both
implementations agree on a real run, the aggregate is reproducible; if
they disagree, the published number is wrong until the disagreement is
explained.

Reads only the persisted artefacts: `answers.jsonl` for the run and the
dataset file for the labels.
"""

from __future__ import annotations

import json
from math import log2
from pathlib import Path

KS = (1, 3, 5, 10, 20)
BODY_PART_CHARS = 19_500
TURN_LEVEL = {"round", "roundb", "utterance"}
SESSION_LEVEL = {"session"}
PRECISION = 6


class ReconciliationError(AssertionError):
    """The two implementations disagree on a published aggregate."""


class VerifierInputError(ValueError):
    """The persisted run or dataset cannot be reconstructed."""


# --------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------

def _round_flags(turns) -> list[bool]:
    """`has_answer` per user-led exchange.

    Built by first dropping blank turns, then cutting the sequence at every
    user turn after the first.
    """
    kept = [t for t in turns if (t.get("content") or "").strip()]
    if not kept:
        return []
    boundaries = [0]
    for position in range(1, len(kept)):
        if kept[position].get("role", "user") == "user":
            boundaries.append(position)
    boundaries.append(len(kept))
    return [
        any(bool(t.get("has_answer")) for t in kept[start:stop])
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]


def _session_parts(turns) -> int:
    kept = [t for t in turns if (t.get("content") or "").strip()]
    if not kept:
        return 0
    boundaries = [0]
    for position in range(1, len(kept)):
        if kept[position].get("role", "user") == "user":
            boundaries.append(position)
    boundaries.append(len(kept))
    chunks = [
        "\n".join(
            f"{t.get('role', 'user')}: {(t.get('content') or '').strip()}"
            for t in kept[start:stop]
        )
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    size = len("\n\n".join(chunks))
    parts, remaining = 0, size
    while remaining > 0:
        parts += 1
        remaining -= BODY_PART_CHARS
    return parts


def build_labels(entry: dict, granularity: str) -> dict:
    """Flat label table for one dataset entry."""
    if granularity in TURN_LEVEL:
        level = "turn"
    elif granularity in SESSION_LEVEL:
        level = "session"
    else:
        raise VerifierInputError(f"unknown granularity {granularity!r}")

    question_id = entry["question_id"]
    abstention = question_id[-4:] == "_abs"
    labelled = set(entry.get("answer_session_ids") or [])

    # unit -> True when the unit carries a has_answer turn
    units: dict[tuple[str, int], bool] = {}
    for session_id, turns in zip(
        entry["haystack_session_ids"], entry["haystack_sessions"], strict=True
    ):
        if level == "turn":
            marks = _round_flags(turns)
        else:
            marks = [any(bool(t.get("has_answer")) for t in turns)] * _session_parts(turns)
        for index, mark in enumerate(marks):
            key = (session_id, index)
            units[key] = units.get(key, False) or mark

    if abstention:
        gains = {key: 0 for key in units}
        return {
            "question_id": question_id,
            "question_type": entry["question_type"],
            "abstention": True,
            "level": level,
            "answer_sessions": set(),
            "answer_units": set(),
            "gains": gains,
            "turn_complete": True,
            "distractors": labelled,
        }

    if not labelled <= set(entry["haystack_session_ids"]):
        raise VerifierInputError(f"{question_id}: evidence session absent from haystack")

    answer_units = {key for key, mark in units.items() if mark}
    gains = {}
    for key in units:
        if key in answer_units:
            gains[key] = 2
        elif key[0] in labelled:
            gains[key] = 1
        else:
            gains[key] = 0
    complete = level == "turn" and not (labelled - {key[0] for key in answer_units})
    return {
        "question_id": question_id,
        "question_type": entry["question_type"],
        "abstention": False,
        "level": level,
        "answer_sessions": labelled,
        "answer_units": answer_units,
        "gains": gains,
        "turn_complete": complete,
        "distractors": set(),
    }


def load_labels(data_file: Path, granularity: str) -> dict[str, dict]:
    raw = json.loads(Path(data_file).read_text())
    return {e["question_id"]: build_labels(e, granularity) for e in raw}


# --------------------------------------------------------------------------
# run records
# --------------------------------------------------------------------------

def read_slots(entry: dict, duplicates: str) -> tuple[list[dict], dict[str, int]]:
    """Ranked slots for one query, plus this query's integrity counters."""
    question_id = entry.get("question_id")
    if not question_id:
        raise VerifierInputError("run record without question_id")
    if entry.get("search_error"):
        raise VerifierInputError(f"{question_id}: search failed")

    ordered = sorted(entry.get("retrieved") or [], key=lambda h: h.get("rank", -1))
    expected = list(range(len(ordered)))
    if [h.get("rank") for h in ordered] != expected:
        raise VerifierInputError(f"{question_id}: rank slots are not 0..{len(ordered) - 1}")

    slots: list[dict] = []
    handles: list[str] = []
    units: list[tuple[str, int]] = []
    duplicate_hits = repeated_units = corpus_hits = abstraction_hits = 0

    for position, raw in enumerate(ordered):
        handle = raw.get("handle") or ""
        if not handle:
            raise VerifierInputError(f"{question_id}: rank {position} has no handle")
        session_id = raw.get("session_id")
        derived = raw.get("derived_kind")
        if session_id is not None:
            index = raw.get("round_index")
            if index is None or isinstance(index, bool) or not isinstance(index, int):
                raise VerifierInputError(f"{question_id}: {handle} has no round_index")
            kind, unit, sessions = "unit", (session_id, index), {session_id}
        elif derived == "session-abstraction":
            sessions = set(raw.get("session_ids") or [])
            if not sessions:
                raise VerifierInputError(f"{question_id}: {handle} covers no session")
            kind, unit = "session-abstraction", None
        elif derived:
            kind, unit, sessions = "corpus", None, set(raw.get("session_ids") or [])
        else:
            raise VerifierInputError(
                f"{question_id}: {handle} at rank {position} is unattributable"
            )

        duplicate = handle in handles
        if duplicate:
            duplicate_hits += 1
            if duplicates == "fail":
                raise VerifierInputError(f"{question_id}: duplicate result id {handle}")
        repeated = unit is not None and unit in units and not duplicate
        if repeated:
            repeated_units += 1
        if kind == "corpus":
            corpus_hits += 1
        if kind == "session-abstraction":
            abstraction_hits += 1

        handles.append(handle)
        if unit is not None:
            units.append(unit)
        slots.append(
            {
                "rank": position,
                "kind": kind,
                "unit": unit,
                "sessions": sessions,
                "scores": kind == "unit" and not duplicate and not repeated,
                "session_credit": kind in ("unit", "session-abstraction") and not duplicate,
            }
        )

    counters = {
        "hits": len(slots),
        "duplicate_handle_hits": duplicate_hits,
        "repeated_unit_hits": repeated_units,
        "corpus_unit_hits": corpus_hits,
        "session_abstraction_hits": abstraction_hits,
    }
    return slots, counters


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def _ideal(gain_values: list[int], k: int) -> float:
    ordered = sorted(gain_values, reverse=True)[:k]
    return sum((2**g - 1) / log2(i + 2) for i, g in enumerate(ordered) if g)


def _ideal_binary(count: int, k: int) -> float:
    return sum(1.0 / log2(i + 2) for i in range(min(count, k)))


def score_one(labels: dict, slots: list[dict], counters: dict, ks=KS) -> dict:
    stray = sorted(
        {s["unit"] for s in slots if s["kind"] == "unit" and s["unit"] not in labels["gains"]}
    )
    if stray:
        raise VerifierInputError(
            f"{labels['question_id']}: hits claim units outside the corpus: {stray}"
        )
    answer_sessions = labels["answer_sessions"]
    answer_units = labels["answer_units"]
    gains = labels["gains"]
    n_sessions = len(answer_sessions)
    n_units = len(answer_units)

    session_ok = not labels["abstention"] and n_sessions > 0
    turn_ok = not labels["abstention"] and labels["level"] == "turn" and n_units > 0
    complete_ok = turn_ok and labels["turn_complete"]
    abstain_ok = labels["abstention"] and bool(labels["distractors"])

    graded_ideal = [_ideal(list(gains.values()), k) for k in ks]
    relevant_units = sum(1 for key in gains if key[0] in answer_sessions)
    binary_ideal = [_ideal_binary(relevant_units, k) for k in ks]

    # The unique-session ranking is a collapse of the *whole* result list,
    # not of a k-truncated prefix: distinct sessions in first-appearance
    # order, then cut at k (spec §4.2).
    unique_order: list[str] = []
    for slot in slots:
        if not slot["scores"]:
            continue
        for session_id in sorted(slot["sessions"]):
            if session_id not in unique_order:
                unique_order.append(session_id)

    horizon = max(ks)
    sessions_seen: set[str] = set()
    units_seen: set[tuple[str, int]] = set()
    substrate_seen: set[str] = set()
    distractor_seen: set[str] = set()
    dcg_turn = dcg_session = 0.0
    rr_turn = rr_session = 0.0

    snapshots: dict[int, dict] = {}
    for position in range(horizon):
        if position < len(slots):
            slot = slots[position]
            if slot["session_credit"]:
                substrate_seen |= slot["sessions"]
                distractor_seen |= slot["sessions"] & labels["distractors"]
            if slot["scores"]:
                sessions_seen |= slot["sessions"]
                if slot["unit"] is not None:
                    units_seen.add(slot["unit"])
                    gain = gains.get(slot["unit"], 0)
                    dcg_turn += (2**gain - 1) / log2(position + 2)
                    if slot["unit"] in answer_units and rr_turn == 0.0:
                        rr_turn = 1.0 / (position + 1)
                if slot["sessions"] & answer_sessions:
                    dcg_session += 1.0 / log2(position + 2)
                    if rr_session == 0.0:
                        rr_session = 1.0 / (position + 1)
        if position + 1 in ks:
            snapshots[position + 1] = {
                "sessions": set(sessions_seen),
                "units": set(units_seen),
                "substrate": set(substrate_seen),
                "distractors": set(distractor_seen),
                "dcg_turn": dcg_turn,
                "dcg_session": dcg_session,
                "rr_turn": rr_turn,
                "rr_session": rr_session,
            }

    metrics: dict[str, float | None] = {}
    for position, k in enumerate(ks):
        snap = snapshots[k]
        hit_sessions = snap["sessions"] & answer_sessions
        uniq_sessions = set(unique_order[:k]) & answer_sessions
        hit_units = snap["units"] & answer_units
        substrate = snap["substrate"] & answer_sessions

        metrics[f"session_any@{k}"] = float(len(hit_sessions) > 0) if session_ok else None
        metrics[f"session_coverage@{k}"] = (
            len(hit_sessions) / n_sessions if session_ok else None
        )
        metrics[f"session_complete@{k}"] = (
            float(len(hit_sessions) == n_sessions) if session_ok else None
        )
        metrics[f"session_any_uniq@{k}"] = (
            float(len(uniq_sessions) > 0) if session_ok else None
        )
        metrics[f"session_coverage_uniq@{k}"] = (
            len(uniq_sessions) / n_sessions if session_ok else None
        )
        metrics[f"session_complete_uniq@{k}"] = (
            float(len(uniq_sessions) == n_sessions) if session_ok else None
        )
        metrics[f"turn_any@{k}"] = float(len(hit_units) > 0) if turn_ok else None
        metrics[f"turn_coverage@{k}"] = len(hit_units) / n_units if turn_ok else None
        metrics[f"turn_complete@{k}"] = (
            float(len(hit_units) == n_units) if complete_ok else None
        )
        metrics[f"ndcg_turn@{k}"] = (
            (snap["dcg_turn"] / graded_ideal[position] if graded_ideal[position] else None)
            if turn_ok
            else None
        )
        metrics[f"ndcg_session@{k}"] = (
            (snap["dcg_session"] / binary_ideal[position] if binary_ideal[position] else None)
            if session_ok
            else None
        )
        metrics[f"mrr_turn@{k}"] = snap["rr_turn"] if turn_ok else None
        metrics[f"mrr_session@{k}"] = snap["rr_session"] if session_ok else None
        metrics[f"substrate_session_any@{k}"] = (
            float(len(substrate) > 0) if session_ok else None
        )
        metrics[f"substrate_session_coverage@{k}"] = (
            len(substrate) / n_sessions if session_ok else None
        )
        metrics[f"abstention_distractor_any@{k}"] = (
            float(len(snap["distractors"]) > 0) if abstain_ok else None
        )

    return {
        "question_id": labels["question_id"],
        "question_type": labels["question_type"],
        "is_abstention": labels["abstention"],
        "evidence_sessions": n_sessions,
        "evidence_units": n_units,
        "turn_complete": labels["turn_complete"],
        "eligible": {
            "session": session_ok,
            "turn": turn_ok,
            "turn_complete": complete_ok,
            "abstention": abstain_ok,
        },
        "metrics": metrics,
        "counters": counters,
    }


def _average(rows: list[dict], keys: list[str]) -> dict:
    out: dict[str, float | None] = {}
    for key in keys:
        present = [r["metrics"][key] for r in rows if r["metrics"].get(key) is not None]
        out[key] = round(sum(present) / len(present), PRECISION) if present else None
    return out


def recompute(
    answers: list[dict],
    data_file: Path,
    granularity: str = "round",
    duplicates: str = "fail",
    ks: tuple[int, ...] = KS,
    split: str = "unspecified",
) -> dict:
    """Rebuild every published aggregate from the persisted run."""
    labels = load_labels(data_file, granularity)
    rows: list[dict] = []
    for entry in sorted(answers, key=lambda e: e["question_id"]):
        question_id = entry["question_id"]
        if question_id not in labels:
            raise VerifierInputError(f"no labels for {question_id!r}")
        slots, counters = read_slots(entry, duplicates)
        rows.append(score_one(labels[question_id], slots, counters, ks))

    keys = list(rows[0]["metrics"]) if rows else []
    totals: dict[str, int] = {}
    for row in rows:
        for key, value in row["counters"].items():
            totals[key] = totals.get(key, 0) + int(value)

    types = sorted({r["question_type"] for r in rows})
    single = [r for r in rows if not r["is_abstention"] and r["evidence_sessions"] == 1]
    multi = [r for r in rows if not r["is_abstention"] and r["evidence_sessions"] > 1]
    return {
        "spec_version": "1.0.0",
        "ks": list(ks),
        "counts": {
            "queries": len(rows),
            "abstention_queries": len([r for r in rows if r["is_abstention"]]),
            "eligible": {
                name: len([r for r in rows if r["eligible"][name]])
                for name in ("session", "turn", "turn_complete", "abstention")
            },
            "turn_incomplete_queries": len(
                [
                    r
                    for r in rows
                    if not r["is_abstention"]
                    and r["eligible"]["turn"]
                    and not r["turn_complete"]
                ]
            ),
            "by_question_type": {
                qtype: len([r for r in rows if r["question_type"] == qtype])
                for qtype in types
            },
            "by_evidence_sessions": {
                "single_session": len(single),
                "multi_session": len(multi),
            },
        },
        "integrity": totals,
        "overall": _average(rows, keys),
        "by_question_type": {
            qtype: _average([r for r in rows if r["question_type"] == qtype], keys)
            for qtype in types
        },
        "by_evidence_sessions": {
            "single_session": _average(single, keys),
            "multi_session": _average(multi, keys),
        },
        "config": {"granularity": granularity, "duplicates": duplicates, "split": split},
        "per_query": rows,
    }


def compare(primary: dict, secondary: dict, tolerance: float = 1e-9) -> list[str]:
    """Every published aggregate that the two implementations disagree on."""
    problems: list[str] = []

    def _walk(left, right, path: str) -> None:
        if isinstance(left, dict) or isinstance(right, dict):
            if not isinstance(left, dict) or not isinstance(right, dict):
                problems.append(f"{path}: shape mismatch")
                return
            for key in sorted(set(left) | set(right)):
                if key not in left:
                    problems.append(f"{path}.{key}: missing from primary")
                elif key not in right:
                    problems.append(f"{path}.{key}: missing from verifier")
                else:
                    _walk(left[key], right[key], f"{path}.{key}")
            return
        if left is None or right is None:
            if left is not right:
                problems.append(f"{path}: {left!r} vs {right!r}")
            return
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if abs(float(left) - float(right)) > tolerance:
                problems.append(f"{path}: {left!r} vs {right!r}")
            return
        if left != right:
            problems.append(f"{path}: {left!r} vs {right!r}")

    for section in ("counts", "integrity", "overall", "by_question_type", "by_evidence_sessions"):
        _walk(primary.get(section), secondary.get(section), section)
    return problems


def raise_on_mismatch(primary: dict, secondary: dict, tolerance: float = 1e-9) -> None:
    problems = compare(primary, secondary, tolerance)
    if problems:
        raise ReconciliationError(
            f"{len(problems)} aggregate(s) not reproducible:\n  "
            + "\n  ".join(problems[:40])
        )
