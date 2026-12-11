"""LongMemEval dataset loading, sampling, and per-case owner identity."""

from __future__ import annotations

import json
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

from .oracle_guard import scrub_turn


def _owner_namespace() -> uuid.UUID:
    """Stable namespace so a question id always maps to the same owner uuid —
    re-runs against the same database dedupe via idempotency keys."""
    return uuid.UUID("6b1b0a52-9f7e-4f7d-9a5e-000000000001")


@dataclass
class Round:
    """One user/assistant exchange within a session."""

    index: int
    text: str
    has_answer: bool


@dataclass
class Session:
    session_id: str
    date: str
    rounds: list[Round]
    is_evidence: bool


@dataclass
class Case:
    question_id: str
    question_type: str
    question: str
    question_date: str
    answer: str
    sessions: list[Session]
    answer_session_ids: set[str]

    @property
    def is_abstention(self) -> bool:
        """Exact suffix: LongMemEval-S names abstention questions `<id>_abs`.

        A substring test would silently drop any future question id that
        happens to contain `_abs`.
        """
        return self.question_id.endswith("_abs")

    @property
    def haystack_session_ids(self) -> frozenset[str]:
        """Session ids the oracle guard must keep out of indexed text —
        LongMemEval names the evidence sessions `answer_*`."""
        return frozenset(s.session_id for s in self.sessions)

    def owner_uuid(self, granularity: str) -> str:
        """Owner identity is salted by ingest granularity so different
        granularity arms never share (and contaminate) a corpus."""
        return str(uuid.uuid5(_owner_namespace(), f"{granularity}:{self.question_id}"))


def _to_rounds(turns: list[dict]) -> list[tuple[str, bool]]:
    """Group alternating turns into user+assistant exchanges.

    Returns (text, has_answer) per round. `has_answer` is true when any
    grouped turn carries the dataset's evidence label — it travels beside
    the text as a label and never inside it, which is why the text is
    built from `scrub_turn` rather than from the raw turn.
    """
    rounds: list[tuple[str, bool]] = []
    current: list[str] = []
    current_has_answer = False
    for turn in turns:
        scrubbed = scrub_turn(turn)
        role = scrubbed["role"]
        content = scrubbed["content"].strip()
        if not content:
            continue
        line = f"{role}: {content}"
        if role == "user" and current:
            rounds.append(("\n".join(current), current_has_answer))
            current = []
            current_has_answer = False
        current.append(line)
        current_has_answer = current_has_answer or bool(turn.get("has_answer"))
    if current:
        rounds.append(("\n".join(current), current_has_answer))
    return rounds


def load_cases(path: Path) -> list[Case]:
    raw = json.loads(path.read_text())
    cases: list[Case] = []
    for entry in raw:
        answer_ids = set(entry.get("answer_session_ids") or [])
        sessions: list[Session] = []
        for session_id, date, turns in zip(
            entry["haystack_session_ids"],
            entry["haystack_dates"],
            entry["haystack_sessions"],
            strict=True,
        ):
            round_texts = _to_rounds(turns)
            rounds = [
                Round(index=i, text=text, has_answer=has)
                for i, (text, has) in enumerate(round_texts)
            ]
            sessions.append(
                Session(
                    session_id=session_id,
                    date=date,
                    rounds=rounds,
                    is_evidence=session_id in answer_ids,
                )
            )
        cases.append(
            Case(
                question_id=entry["question_id"],
                question_type=entry["question_type"],
                question=entry["question"],
                question_date=entry["question_date"],
                answer=str(entry["answer"]),
                sessions=sessions,
                answer_session_ids=answer_ids,
            )
        )
    return cases


def stratified_sample(cases: list[Case], n: int, seed: int = 42) -> list[Case]:
    """Deterministic stratified sample proportional to question-type counts."""
    if n >= len(cases):
        return sorted(cases, key=lambda c: c.question_id)
    by_type: dict[str, list[Case]] = {}
    for case in sorted(cases, key=lambda c: c.question_id):
        by_type.setdefault(case.question_type, []).append(case)
    rng = random.Random(seed)
    total = len(cases)
    picked: list[Case] = []
    # Largest-remainder allocation so every type is represented.
    quotas = {t: n * len(v) / total for t, v in by_type.items()}
    counts = {t: int(q) for t, q in quotas.items()}
    remainder = n - sum(counts.values())
    for t in sorted(quotas, key=lambda t: quotas[t] - counts[t], reverse=True):
        if remainder <= 0:
            break
        counts[t] += 1
        remainder -= 1
    for t, group in by_type.items():
        k = min(counts.get(t, 0), len(group))
        picked.extend(rng.sample(group, k))
    return sorted(picked, key=lambda c: c.question_id)
