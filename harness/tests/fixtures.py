"""Tiny hand-checkable LongMemEval fixtures.

Every fixture is small enough that the expected score can be derived on
paper; the derivations live in the tests that consume them. Fixtures are
Python literals rather than JSON files so the corpus, the labels and the
ranked list are all readable in one place.
"""

from __future__ import annotations


def turn(role: str, content: str, has_answer: bool = False) -> dict:
    return {"role": role, "content": content, "has_answer": has_answer}


def exchange(text: str, has_answer: bool = False) -> list[dict]:
    """One user+assistant round; `has_answer` marks the user turn."""
    return [turn("user", f"u {text}", has_answer), turn("assistant", f"a {text}")]


def entry(
    question_id: str,
    question_type: str,
    answer_session_ids: list[str],
    sessions: dict[str, list[dict]],
    question: str = "where did I leave it?",
) -> dict:
    return {
        "question_id": question_id,
        "question_type": question_type,
        "question": question,
        "question_date": "2023/06/01 (Thu) 10:00",
        "answer": "the shelf",
        "answer_session_ids": answer_session_ids,
        "haystack_session_ids": list(sessions),
        "haystack_dates": [f"2023/05/{10 + i:02d} (Wed) 09:00" for i in range(len(sessions))],
        "haystack_sessions": list(sessions.values()),
    }


def unit_hit(rank: int, session_id: str, round_index: int, handle: str | None = None) -> dict:
    return {
        "rank": rank,
        "handle": handle or f"F:{session_id}:{round_index}",
        "score": 1.0 - rank / 100,
        "session_id": session_id,
        "date": "2023/05/10 (Wed) 09:00",
        "round_index": round_index,
        "has_answer": False,
        "is_evidence": False,
    }


def derived_hit(rank: int, kind: str, session_ids: list[str], handle: str | None = None) -> dict:
    return {
        "rank": rank,
        "handle": handle or f"A:{kind}:{rank}",
        "score": 1.0 - rank / 100,
        "session_id": None,
        "session_ids": session_ids,
        "derived_kind": kind,
        "date": None,
        "round_index": None,
        "has_answer": False,
        "is_evidence": False,
    }


def with_legacy_labels(entry: dict, run: dict) -> dict:
    """Stamp the `is_evidence` / `has_answer` flags the harness writes at
    answer time, so the pre-freeze scorer can be run on a fixture.

    Fixture sessions are built from `exchange()`, so round `i` is exactly
    turns `2i` and `2i+1` and the `has_answer` flag sits on the user turn.
    """
    evidence_sessions = set(entry["answer_session_ids"])
    answer_units = {
        (session_id, index)
        for session_id, turns in zip(
            entry["haystack_session_ids"], entry["haystack_sessions"], strict=True
        )
        for index in range(len(turns) // 2)
        if turns[2 * index].get("has_answer")
    }
    hits = []
    for hit in run["retrieved"]:
        hit = dict(hit)
        session_id = hit.get("session_id")
        if session_id is not None:
            hit["is_evidence"] = session_id in evidence_sessions
            hit["has_answer"] = (session_id, hit["round_index"]) in answer_units
        else:
            covered = set(hit.get("session_ids") or [])
            hit["is_evidence"] = bool(covered & evidence_sessions)
            hit["has_answer"] = False
        hits.append(hit)
    return {**run, "retrieved": hits}


def run_record(question_id: str, question_type: str, hits: list[dict]) -> dict:
    return {
        "question_id": question_id,
        "question_type": question_type,
        "hypothesis": "",
        "search_ms": 1.0,
        "answer_ms": 0.0,
        "search_error": None,
        "degraded_to_lexical": False,
        "retrieved": hits,
        "prompt_chars": 100,
    }


# --------------------------------------------------------------------------
# G1 — multi-session evidence with several answer turns in one session
#
#   s1: r0 (has_answer), r1, r2 (has_answer)
#   s2: r0 (has_answer), r1
#   s3: r0, r1                      <- distractor session, never relevant
#
#   answer sessions = {s1, s2}                       -> 2
#   answer units    = {(s1,0), (s1,2), (s2,0)}       -> 3, gain 2 (2^2-1 = 3)
#   session units   = {(s1,1), (s2,1)}               -> 2, gain 1 (2^1-1 = 1)
#   corpus          = 7 units
# --------------------------------------------------------------------------
G1_ENTRY = entry(
    "g1",
    "multi-session",
    ["s1", "s2"],
    {
        "s1": exchange("s1r0", True) + exchange("s1r1") + exchange("s1r2", True),
        "s2": exchange("s2r0", True) + exchange("s2r1"),
        "s3": exchange("s3r0") + exchange("s3r1"),
    },
)

# ranks: 0=(s1,0) gain2 | 1=(s3,0) gain0 | 2=(s2,0) gain2
#        3=(s1,1) gain1 | 4=(s3,1) gain0 | 5=(s1,2) gain2
G1_RUN = run_record(
    "g1",
    "multi-session",
    [
        unit_hit(0, "s1", 0),
        unit_hit(1, "s3", 0),
        unit_hit(2, "s2", 0),
        unit_hit(3, "s1", 1),
        unit_hit(4, "s3", 1),
        unit_hit(5, "s1", 2),
    ],
)

# The same corpus ingested at session granularity: one unit per session
# (each fixture session is far below the 19,500-char body-part limit), so
# `round_index` is a body-part index and carries no turn meaning.
G1_SESSION_RUN = run_record(
    "g1",
    "multi-session",
    [unit_hit(0, "s1", 0), unit_hit(1, "s3", 0), unit_hit(2, "s2", 0)],
)

# --------------------------------------------------------------------------
# G2 — the same corpus, but the search returned one result id twice.
# Slot 1 repeats the rank-0 handle: it must earn nothing while still
# consuming its rank slot.
# --------------------------------------------------------------------------
G2_RUN = run_record(
    "g1",
    "multi-session",
    [
        unit_hit(0, "s1", 0, handle="DUP"),
        unit_hit(1, "s1", 0, handle="DUP"),
        unit_hit(2, "s2", 0),
        unit_hit(3, "s1", 1),
        unit_hit(4, "s3", 1),
        unit_hit(5, "s1", 2),
    ],
)

# G2b — two *different* result ids that resolve to the same logical unit
# (the 13 LongMemEval-S cases with a repeated haystack session id can
# produce this). The second occurrence is rank-slot waste, not evidence.
G2B_RUN = run_record(
    "g1",
    "multi-session",
    [
        unit_hit(0, "s1", 0, handle="H-A"),
        unit_hit(1, "s1", 0, handle="H-B"),
        unit_hit(2, "s2", 0),
        unit_hit(3, "s1", 1),
        unit_hit(4, "s3", 1),
        unit_hit(5, "s1", 2),
    ],
)

# --------------------------------------------------------------------------
# G3 — raw rank versus unique-session rank.
#
#   s1: r0..r3, r0 has_answer      s2: r0 has_answer, r1
#   Four s1 units occupy ranks 0-3; s2 only appears at rank 4.
#   Raw@3 sees one evidence session; unique@3 sees both, because s2 is the
#   second *distinct* session. Same run, two legitimate answers — which is
#   exactly why both are reported and neither is called "@k" alone.
# --------------------------------------------------------------------------
G3_ENTRY = entry(
    "g3",
    "multi-session",
    ["s1", "s2"],
    {
        "s1": exchange("s1r0", True) + exchange("s1r1") + exchange("s1r2") + exchange("s1r3"),
        "s2": exchange("s2r0", True) + exchange("s2r1"),
    },
)
G3_RUN = run_record(
    "g3",
    "multi-session",
    [
        unit_hit(0, "s1", 0),
        unit_hit(1, "s1", 1),
        unit_hit(2, "s1", 2),
        unit_hit(3, "s1", 3),
        unit_hit(4, "s2", 0),
    ],
)

# --------------------------------------------------------------------------
# G4 — abstention. LongMemEval-S abstention cases *do* carry
# `answer_session_ids`, pointing at a topic-matched session that contains
# no answer (no `has_answer` turn anywhere). Nothing is relevant, so every
# evidence metric is undefined; what we measure instead is how often the
# tempting distractor is surfaced.
# --------------------------------------------------------------------------
G4_ENTRY = entry(
    "g4_abs",
    "single-session-user",
    ["answer_d1_abs"],
    {
        "n1": exchange("n1r0") + exchange("n1r1"),
        "answer_d1_abs": exchange("d1r0") + exchange("d1r1"),
    },
)
G4_RUN = run_record(
    "g4_abs",
    "single-session-user",
    [
        unit_hit(0, "n1", 0),
        unit_hit(1, "answer_d1_abs", 0),
        unit_hit(2, "n1", 1),
    ],
)

# --------------------------------------------------------------------------
# G5 — consolidated substrate. A corpus-wide derivation covers every
# session by construction and must never earn coverage credit; a
# single-session abstraction earns the substrate diagnostic only. Both
# still consume rank slots.
# --------------------------------------------------------------------------
G5_ENTRY = entry(
    "g5",
    "temporal-reasoning",
    ["s1", "s2"],
    {
        "s1": exchange("s1r0", True) + exchange("s1r1"),
        "s2": exchange("s2r0", True) + exchange("s2r1"),
    },
)
G5_RUN = run_record(
    "g5",
    "temporal-reasoning",
    [
        derived_hit(0, "timeline", ["s1", "s2"]),
        derived_hit(1, "session-abstraction", ["s2"]),
        unit_hit(2, "s1", 0),
    ],
)


# --------------------------------------------------------------------------
# L1 / L2 — corpora sized to expose the pre-freeze scorer's defects.
#
#   L1: s1 is the one evidence session; only its round 5 carries the
#       answer. d1 is a 20-round distractor session.
#   L2: s2 is the one evidence session and *every* one of its six rounds
#       carries the answer. d2 is a 10-round distractor.
# --------------------------------------------------------------------------
L1_ENTRY = entry(
    "L1",
    "single-session-user",
    ["s1"],
    {
        "s1": sum(
            (exchange(f"s1r{i}", has_answer=(i == 5)) for i in range(6)), start=[]
        ),
        "d1": sum((exchange(f"d1r{i}") for i in range(20)), start=[]),
    },
)

# Ten distractor slots before the single evidence unit at raw rank 10.
L1_RUN_LATE_EVIDENCE = with_legacy_labels(
    L1_ENTRY,
    run_record(
        "L1",
        "single-session-user",
        [unit_hit(i, "d1", i) for i in range(10)] + [unit_hit(10, "s1", 5)],
    ),
)

# Five units from the evidence session, none of which is the answer turn.
L1_RUN_SESSION_ONLY = with_legacy_labels(
    L1_ENTRY,
    run_record(
        "L1", "single-session-user", [unit_hit(i, "s1", i) for i in range(5)]
    ),
)

# The only evidence unit sits at raw rank 15 — beyond an MRR@10 horizon.
L1_RUN_RANK_15 = with_legacy_labels(
    L1_ENTRY,
    run_record(
        "L1",
        "single-session-user",
        [unit_hit(i, "d1", i) for i in range(15)] + [unit_hit(15, "s1", 5)],
    ),
)

L2_ENTRY = entry(
    "L2",
    "multi-session",
    ["s2"],
    {
        "s2": sum((exchange(f"s2r{i}", has_answer=True) for i in range(6)), start=[]),
        "d2": sum((exchange(f"d2r{i}") for i in range(10)), start=[]),
    },
)

# Run A finds one answer unit at rank 0 and nothing else.
L2_RUN_A = with_legacy_labels(
    L2_ENTRY,
    run_record(
        "L2",
        "multi-session",
        [unit_hit(0, "s2", 0)] + [unit_hit(1 + i, "d2", i) for i in range(4)],
    ),
)

# Run B is run A plus five more answer units at ranks 5-9. Strictly more
# evidence, identical top five.
L2_RUN_B = with_legacy_labels(
    L2_ENTRY,
    run_record(
        "L2",
        "multi-session",
        [unit_hit(0, "s2", 0)]
        + [unit_hit(1 + i, "d2", i) for i in range(4)]
        + [unit_hit(5 + i, "s2", 1 + i) for i in range(5)],
    ),
)
