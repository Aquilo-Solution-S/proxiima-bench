"""The retrieval input must fail closed on every oracle field.

`answer`, `has_answer`, `answer_session_ids` and the question id all live
in the same dataset record as the conversation. These tests assert that
none of them can reach an indexed field or the query, and that the guard
rejects *unknown* keys too — the leak we cannot enumerate in advance is a
field somebody adds later.
"""

from __future__ import annotations

import pytest

import fixtures as fx

from proxima_bench.dataset import load_cases
from proxima_bench.oracle_guard import (
    OracleLeakError,
    check_ingest_args,
    check_search_args,
    scrub_turn,
)

QUESTION = "which studio do I go to?"
SESSIONS = frozenset({"answer_9398da02", "ultrachat_462"})


def clean_ingest() -> dict:
    return {
        "title": "Chat on 2023/05/30 (Tue) 15:30 — exchange 3",
        "body": "Session date: 2023/05/30 (Tue) 15:30\n\nuser: hi\nassistant: hello",
        "tags": [],
        "idempotency_key": "6ade9755/answer_9398da02/r2",
    }


def test_a_clean_ingest_call_passes():
    assert check_ingest_args(clean_ingest(), "6ade9755", SESSIONS)


@pytest.mark.parametrize(
    "key,value",
    [
        ("has_answer", True),
        ("answer", "the shelf"),
        ("answer_session_ids", ["answer_9398da02"]),
        ("question_id", "6ade9755"),
        ("is_evidence", True),
    ],
)
def test_oracle_fields_are_rejected_at_the_top_level(key, value):
    args = clean_ingest() | {key: value}
    with pytest.raises(OracleLeakError):
        check_ingest_args(args, "6ade9755", SESSIONS)


def test_oracle_fields_are_rejected_when_nested():
    args = clean_ingest()
    args["tags"] = [{"provenance": {"has_answer": True}}]
    with pytest.raises(OracleLeakError, match="has_answer"):
        check_ingest_args(args, "6ade9755", SESSIONS)


def test_an_unknown_argument_key_is_a_leak_until_proven_otherwise():
    args = clean_ingest() | {"relevance_hint": 1.0}
    with pytest.raises(OracleLeakError, match="unpermitted"):
        check_ingest_args(args, "6ade9755", SESSIONS)


def test_the_question_id_may_key_idempotency_but_not_indexed_text():
    args = clean_ingest()
    assert check_ingest_args(args, "6ade9755", SESSIONS)  # in the control key only
    args["body"] += "\n(question 6ade9755)"
    with pytest.raises(OracleLeakError, match="question id"):
        check_ingest_args(args, "6ade9755", SESSIONS)


def test_a_session_id_in_indexed_text_is_a_label_leak():
    # LongMemEval names evidence sessions `answer_*`; a session id in the
    # title would tell a lexical index which memory is gold.
    args = clean_ingest()
    args["title"] = "Chat from answer_9398da02"
    with pytest.raises(OracleLeakError, match="session id"):
        check_ingest_args(args, "6ade9755", SESSIONS)


def test_scrub_turn_drops_the_label_and_keeps_the_conversation():
    turn = fx.turn("user", "I go to Serenity Yoga", has_answer=True)
    assert scrub_turn(turn) == {"role": "user", "content": "I go to Serenity Yoga"}
    with pytest.raises(OracleLeakError, match="unexpected field"):
        scrub_turn({"role": "user", "content": "hi", "gold_span": [1, 2]})


# --------------------------------------------------------------------------
# search arguments
# --------------------------------------------------------------------------

def clean_search() -> dict:
    return {
        "query": QUESTION,
        "mode": "hybrid",
        "limit": 20,
        "include_body": True,
        "include_neighbor_edges": False,
        "kind": "Fact",
    }


def test_a_clean_search_call_passes():
    assert check_search_args(clean_search(), QUESTION, 512)


def test_the_query_must_be_the_question_verbatim():
    args = clean_search() | {"query": QUESTION + " serenity yoga"}
    with pytest.raises(OracleLeakError, match="verbatim"):
        check_search_args(args, QUESTION, 512)


def test_an_evidence_session_filter_is_rejected():
    args = clean_search() | {"session_ids": ["answer_9398da02"]}
    with pytest.raises(OracleLeakError):
        check_search_args(args, QUESTION, 512)


def test_query_truncation_is_part_of_the_contract():
    long_question = "x" * 600
    args = clean_search() | {"query": long_question[:512]}
    assert check_search_args(args, long_question, 512)
    with pytest.raises(OracleLeakError, match="verbatim"):
        check_search_args(clean_search() | {"query": long_question}, long_question, 512)


# --------------------------------------------------------------------------
# the real ingest path
# --------------------------------------------------------------------------

def test_the_real_ingest_records_pass_the_guard(tmp_path):
    """Build ingest arguments the way `stages.py` does and guard them all."""
    import json

    from proxima_bench.stages import _round_records

    data_file = tmp_path / "mini.json"
    data_file.write_text(json.dumps([fx.G1_ENTRY, fx.G4_ENTRY]))
    for case in load_cases(data_file):
        for record in _round_records(case):
            args = {
                "title": record["title"][:240],
                "body": record["body"],
                "tags": [],
                "idempotency_key": record["key"],
            }
            check_ingest_args(args, case.question_id, case.haystack_session_ids)


def test_abstention_ids_are_matched_by_suffix_not_substring(tmp_path):
    import json

    data_file = tmp_path / "mini.json"
    tricky = dict(fx.G1_ENTRY, question_id="ab_abstract_q")
    data_file.write_text(json.dumps([tricky, fx.G4_ENTRY]))
    cases = {c.question_id: c for c in load_cases(data_file)}
    assert cases["ab_abstract_q"].is_abstention is False
    assert cases["g4_abs"].is_abstention is True


def test_real_dataset_slice_ingests_without_a_leak():
    """The shipped ingest path over real LongMemEval-S records.

    A full sweep of all 500 cases (124,351 records) was run when the guard
    landed and reported zero leaks; the suite keeps a five-case slice so
    the check runs on every commit without a two-minute test.
    """
    from pathlib import Path

    from proxima_bench.stages import _round_records

    data_file = Path(__file__).resolve().parents[2] / "data" / "longmemeval_s_cleaned.json"
    if not data_file.exists():
        pytest.skip("local LongMemEval dataset not available")
    for case in load_cases(data_file)[:5]:
        for record in _round_records(case):
            args = {
                "title": record["title"][:240],
                "body": record["body"],
                "tags": [],
                "idempotency_key": record["key"],
            }
            check_ingest_args(args, case.question_id, case.haystack_session_ids)
        check_search_args(
            {"query": case.question[:512], "mode": "hybrid", "limit": 20,
             "include_body": True, "include_neighbor_edges": False, "kind": "Fact"},
            case.question,
            512,
        )


def test_consolidation_derivations_go_through_the_same_allowlist():
    from proxima_bench.oracle_guard import check_derive_args

    args = {
        "kind": "Abstraction",
        "title": "Session summary — 2023/05/30 (Tue) 15:30",
        "body": "Session date: 2023/05/30 (Tue) 15:30\n\nThe user practises yoga.",
        "source_handles": ["F:1", "F:2"],
        "model_id": "claude-haiku-4-5",
        "idempotency_key": "6ade9755/answer_9398da02/abs",
    }
    assert check_derive_args(args, "6ade9755", SESSIONS)
    # a summary that named the session would put `answer_*` into an index
    leaky = args | {"body": args["body"] + " (session answer_9398da02)"}
    with pytest.raises(OracleLeakError, match="session id"):
        check_derive_args(leaky, "6ade9755", SESSIONS)
    with pytest.raises(OracleLeakError, match="unpermitted"):
        check_derive_args(args | {"answer_hint": "yoga"}, "6ade9755", SESSIONS)
