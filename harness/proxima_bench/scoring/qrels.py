"""Qrels: the relevance labels a run is scored against.

Every rule here is pinned in `docs/scoring-preregistration.md` §2-§4. The
short version:

* a **unit** is one ingested memory, identified by `(session_id, index)`
  where `index` is the round index (turn granularities) or the body-part
  index (session granularity);
* gain 2 = the unit covers a `has_answer` turn (the primary qrels);
* gain 1 = the unit is in an `answer_session_ids` session but covers no
  `has_answer` turn (the secondary, session-level qrels);
* gain 0 = everything else.

The corpus unit inventory is built here too, because the ideal-nDCG
denominator is a property of the corpus, never of what a run happened to
retrieve.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# Every k the harness reports. Adding one here is a preregistration change.
K_VALUES = (1, 3, 5, 10, 20)

# Granularities whose units cover turns (round-level labels apply).
TURN_GRANULARITIES = ("round", "roundb", "utterance")
# Granularities whose units cover a whole session (turn labels do not apply).
SESSION_GRANULARITIES = ("session",)

# Must equal `stages.MAX_BODY_CHARS`; the session-granularity ingest splits
# a session body into parts of this size and each part is one unit.
MAX_BODY_CHARS = 19_500

UnitKey = tuple[str, int]


class QrelsError(ValueError):
    """The dataset entry cannot produce well-formed qrels."""


@dataclass(frozen=True)
class QueryQrels:
    """Frozen relevance labels + corpus inventory for one question."""

    question_id: str
    question_type: str
    is_abstention: bool
    unit_level: str  # "turn" | "session"
    answer_sessions: frozenset[str]
    answer_units: frozenset[UnitKey]
    session_units: frozenset[UnitKey]
    corpus_units: tuple[UnitKey, ...]
    turn_complete: bool
    distractor_sessions: frozenset[str]

    def gain(self, unit: UnitKey | None) -> int:
        if unit is None:
            return 0
        if unit in self.answer_units:
            return 2
        if unit in self.session_units:
            return 1
        return 0

    def session_gain(self, session_ids: frozenset[str]) -> int:
        """Session-level credit for a unit that covers whole sessions."""
        return 1 if session_ids & self.answer_sessions else 0

    @property
    def ideal_gains(self) -> tuple[int, ...]:
        """DCG gains (`2**grade - 1`) in descending order.

        This is the ideal-DCG source vector. Its length is the corpus
        size, not the retrieved-list size: an ideal ranking may only draw
        from units that exist, and never from units a run happened to
        return.
        """
        gains = [2 ** self.gain(u) - 1 for u in self.corpus_units]
        gains.sort(reverse=True)
        return tuple(gains)

    @property
    def has_turn_labels(self) -> bool:
        return self.unit_level == "turn" and bool(self.answer_units)


def _rounds(turns: list[dict]) -> list[bool]:
    """Round grouping, identical to `dataset._to_rounds`.

    A round is a user turn plus every following non-user turn. Turns whose
    stripped content is empty are dropped before grouping. Returns one
    `has_answer` flag per round, in order.
    """
    flags: list[bool] = []
    open_round = False
    current = False
    for turn in turns:
        if not (turn.get("content") or "").strip():
            continue
        if turn.get("role", "user") == "user" and open_round:
            flags.append(current)
            current = False
        open_round = True
        current = current or bool(turn.get("has_answer"))
    if open_round:
        flags.append(current)
    return flags


def _session_part_count(turns: list[dict]) -> int:
    """Body-part count for session granularity, mirroring `_session_records`."""
    lines: list[str] = []
    current: list[str] = []
    for turn in turns:
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        role = turn.get("role", "user")
        if role == "user" and current:
            lines.append("\n".join(current))
            current = []
        current.append(f"{role}: {content}")
    if current:
        lines.append("\n".join(current))
    text = "\n\n".join(lines)
    if not text:
        return 0
    return (len(text) + MAX_BODY_CHARS - 1) // MAX_BODY_CHARS


def is_abstention_id(question_id: str) -> bool:
    """Exact suffix, never a substring search (§2.5)."""
    return question_id.endswith("_abs")


def build_qrels(entry: dict, granularity: str = "round") -> QueryQrels:
    """Build the frozen labels for one LongMemEval-S entry.

    `entry` is the raw dataset record. Duplicate haystack session ids
    (13/500 instances, byte-identical content) collapse to one unit set,
    because ingest keys them identically and Proxima stores one memory.
    """
    if granularity in TURN_GRANULARITIES:
        unit_level = "turn"
    elif granularity in SESSION_GRANULARITIES:
        unit_level = "session"
    else:
        raise QrelsError(f"unknown granularity {granularity!r}")

    question_id = entry["question_id"]
    labelled = frozenset(entry.get("answer_session_ids") or ())
    abstention = is_abstention_id(question_id)

    session_ids = entry["haystack_session_ids"]
    sessions = entry["haystack_sessions"]
    if len(session_ids) != len(sessions):
        raise QrelsError(f"{question_id}: haystack id/session length mismatch")

    corpus: dict[UnitKey, bool] = {}  # unit -> covers a has_answer turn
    for session_id, turns in zip(session_ids, sessions, strict=True):
        if unit_level == "turn":
            for index, has_answer in enumerate(_rounds(turns)):
                key = (session_id, index)
                corpus[key] = corpus.get(key, False) or has_answer
        else:
            answered = any(t.get("has_answer") for t in turns)
            for index in range(_session_part_count(turns)):
                key = (session_id, index)
                corpus[key] = corpus.get(key, False) or answered

    if abstention:
        # Abstention questions have no correct evidence: every gain is 0.
        # `answer_session_ids` labels the topic-matched *distractor*
        # session, which is scored separately (§6.5).
        return QueryQrels(
            question_id=question_id,
            question_type=entry["question_type"],
            is_abstention=True,
            unit_level=unit_level,
            answer_sessions=frozenset(),
            answer_units=frozenset(),
            session_units=frozenset(),
            corpus_units=tuple(corpus),
            turn_complete=True,
            distractor_sessions=labelled,
        )

    missing = labelled - set(session_ids)
    if missing:
        raise QrelsError(f"{question_id}: answer sessions absent from haystack: {sorted(missing)}")

    answer_units = frozenset(k for k, answered in corpus.items() if answered)
    session_units = frozenset(
        k for k in corpus if k[0] in labelled and k not in answer_units
    )
    # Evidence-set completeness (§3): turn-level Recall-all is only defined
    # when every labelled evidence session contributes >= 1 answer unit.
    covered = {k[0] for k in answer_units}
    turn_complete = unit_level == "turn" and labelled <= covered

    return QueryQrels(
        question_id=question_id,
        question_type=entry["question_type"],
        is_abstention=False,
        unit_level=unit_level,
        answer_sessions=labelled,
        answer_units=answer_units,
        session_units=session_units,
        corpus_units=tuple(corpus),
        turn_complete=turn_complete,
        distractor_sessions=frozenset(),
    )


def load_qrels(
    data_file: Path,
    granularity: str = "round",
    question_ids: set[str] | None = None,
) -> dict[str, QueryQrels]:
    """Load qrels for a dataset file, optionally restricted to a split."""
    raw = json.loads(Path(data_file).read_text())
    out: dict[str, QueryQrels] = {}
    for entry in raw:
        if question_ids is not None and entry["question_id"] not in question_ids:
            continue
        qrels = build_qrels(entry, granularity)
        out[qrels.question_id] = qrels
    return out
