"""Golden cases whose expected score is derived by hand in the comments.

Nothing here is a regression snapshot: every expected value is written as
the arithmetic that produces it, so a reviewer can check the number
without running the code. Discount `D(r) = 1 / log2(r + 2)` for the 0-based
rank slot `r`, exactly as in `docs/scoring-preregistration.md` §4.4.
"""

from __future__ import annotations

from math import log2

import fixtures as fx
import pytest

from proxima_bench.scoring import build_qrels, normalize_record, score_query
from proxima_bench.scoring.runrecord import RunRecordError
from proxima_bench.scoring.scorer import ScoringError

TOL = 1e-12


def D(rank: int) -> float:
    return 1.0 / log2(rank + 2)


def scored(entry: dict, run: dict, granularity: str = "round", duplicates: str = "fail") -> dict:
    qrels = build_qrels(entry, granularity)
    record = normalize_record(run, granularity, duplicates)
    return score_query(qrels, record)["metrics"]


def close(actual, expected) -> bool:
    return actual is not None and abs(actual - expected) <= TOL


# --------------------------------------------------------------------------
# G1: multi-session evidence, multiple answer turns in one session
# --------------------------------------------------------------------------

def test_g1_qrels_are_what_the_fixture_says():
    qrels = build_qrels(fx.G1_ENTRY, "round")
    assert qrels.answer_sessions == {"s1", "s2"}
    assert qrels.answer_units == {("s1", 0), ("s1", 2), ("s2", 0)}
    assert qrels.session_units == {("s1", 1), ("s2", 1)}
    assert len(qrels.corpus_units) == 7
    assert qrels.turn_complete is True
    # ideal gain vector (2**grade - 1), descending: three answer units at
    # grade 2 -> 3, two same-session units at grade 1 -> 1, two s3 units -> 0
    assert qrels.ideal_gains == (3, 3, 3, 1, 1, 0, 0)


def test_g1_session_level_recall_at_every_k():
    m = scored(fx.G1_ENTRY, fx.G1_RUN)
    # s1 enters at rank 0, s2 at rank 2 -> half the evidence by k=1,
    # all of it by k=3.
    assert m["session_any@1"] == 1.0
    assert close(m["session_coverage@1"], 1 / 2)
    assert m["session_complete@1"] == 0.0
    for k in (3, 5, 10, 20):
        assert m[f"session_any@{k}"] == 1.0
        assert close(m[f"session_coverage@{k}"], 2 / 2)
        assert m[f"session_complete@{k}"] == 1.0


def test_g1_turn_level_recall_at_every_k():
    m = scored(fx.G1_ENTRY, fx.G1_RUN)
    # answer units are (s1,0) @0, (s2,0) @2, (s1,2) @5
    expected = {1: 1 / 3, 3: 2 / 3, 5: 2 / 3, 10: 3 / 3, 20: 3 / 3}
    for k, coverage in expected.items():
        assert m[f"turn_any@{k}"] == 1.0
        assert close(m[f"turn_coverage@{k}"], coverage)
        assert m[f"turn_complete@{k}"] == (1.0 if coverage == 1.0 else 0.0)


def test_g1_graded_ndcg_uses_the_corpus_ideal_denominator():
    m = scored(fx.G1_ENTRY, fx.G1_RUN)
    # gains along the ranking: 3, 0, 3, 1, 0, 3
    dcg = {
        1: 3 * D(0),
        3: 3 * D(0) + 3 * D(2),
        5: 3 * D(0) + 3 * D(2) + 1 * D(3),
        10: 3 * D(0) + 3 * D(2) + 1 * D(3) + 3 * D(5),
    }
    dcg[20] = dcg[10]
    # ideal ranking draws from the corpus: 3,3,3,1,1,0,0
    idcg = {
        1: 3 * D(0),
        3: 3 * D(0) + 3 * D(1) + 3 * D(2),
        5: 3 * D(0) + 3 * D(1) + 3 * D(2) + 1 * D(3) + 1 * D(4),
    }
    idcg[10] = idcg[20] = idcg[5]  # only five units carry gain
    for k in (1, 3, 5, 10, 20):
        assert close(m[f"ndcg_turn@{k}"], dcg[k] / idcg[k])
    # sanity: the denominator is fixed, so nDCG cannot fall when the run
    # finds *more* evidence deeper in the same list
    assert m["ndcg_turn@20"] >= m["ndcg_turn@5"]


def test_g1_session_ndcg_and_mrr():
    m = scored(fx.G1_ENTRY, fx.G1_RUN)
    # binary session relevance along the ranking: 1, 0, 1, 1, 0, 1
    dcg = {1: D(0), 3: D(0) + D(2), 5: D(0) + D(2) + D(3)}
    dcg[10] = dcg[20] = dcg[5] + D(5)
    # five corpus units live in an evidence session
    idcg = {1: D(0), 3: D(0) + D(1) + D(2)}
    idcg[5] = idcg[10] = idcg[20] = idcg[3] + D(3) + D(4)
    for k in (1, 3, 5, 10, 20):
        assert close(m[f"ndcg_session@{k}"], dcg[k] / idcg[k])
        # the best answer unit is at rank 0 in this run
        assert m[f"mrr_turn@{k}"] == 1.0
        assert m[f"mrr_session@{k}"] == 1.0


def test_g1_abstention_metrics_are_undefined_for_an_answerable_question():
    m = scored(fx.G1_ENTRY, fx.G1_RUN)
    for k in (1, 3, 5, 10, 20):
        assert m[f"abstention_distractor_any@{k}"] is None


# --------------------------------------------------------------------------
# G2: duplicate result ids
# --------------------------------------------------------------------------

def test_duplicate_result_ids_fail_closed_by_default():
    qrels = build_qrels(fx.G1_ENTRY, "round")
    with pytest.raises(RunRecordError, match="duplicate result id DUP"):
        normalize_record(fx.G2_RUN, "round")
    assert qrels.question_id == "g1"  # qrels themselves are unaffected


def test_duplicate_result_id_earns_nothing_but_still_burns_its_slot():
    m = scored(fx.G1_ENTRY, fx.G2_RUN, duplicates="collapse")
    # rank 1 repeats the rank-0 result id: gains 3, 0, 3, 1, 0, 3 —
    # identical to G1, because the repeat contributes nothing and the
    # slot it wasted is still discounted away.
    assert close(m["ndcg_turn@3"], (3 * D(0) + 3 * D(2)) / (3 * D(0) + 3 * D(1) + 3 * D(2)))
    assert close(m["turn_coverage@3"], 2 / 3)
    assert close(m["session_coverage@3"], 2 / 2)
    record = normalize_record(fx.G2_RUN, "round", "collapse")
    assert record.counters["duplicate_handle_hits"] == 1


def test_two_result_ids_for_one_logical_unit_count_once():
    m = scored(fx.G1_ENTRY, fx.G2B_RUN)
    # distinct handles, same (session, round): the second is rank-slot
    # waste, so the numbers match the de-duplicated G2 case exactly.
    assert close(m["ndcg_turn@3"], (3 * D(0) + 3 * D(2)) / (3 * D(0) + 3 * D(1) + 3 * D(2)))
    assert close(m["turn_coverage@3"], 2 / 3)
    record = normalize_record(fx.G2B_RUN, "round")
    assert record.counters["repeated_unit_hits"] == 1
    assert record.counters["duplicate_handle_hits"] == 0


# --------------------------------------------------------------------------
# G3: raw rank versus unique-session rank
# --------------------------------------------------------------------------

def test_raw_and_unique_session_rank_disagree_and_both_are_reported():
    m = scored(fx.G3_ENTRY, fx.G3_RUN)
    # raw: ranks 0-2 are all s1, so only one of two evidence sessions
    assert close(m["session_coverage@3"], 1 / 2)
    assert m["session_complete@3"] == 0.0
    # unique: s1 is the first distinct session, s2 the second, so a
    # 3-slot unique budget already holds both — while the reader had to
    # scan five raw results to get there.
    assert close(m["session_coverage_uniq@3"], 2 / 2)
    assert m["session_complete_uniq@3"] == 1.0
    # at k=5 the raw view catches up
    assert close(m["session_coverage@5"], 2 / 2)


def test_g3_turn_metrics_track_the_answer_turns_not_the_sessions():
    m = scored(fx.G3_ENTRY, fx.G3_RUN)
    # answer units are (s1,0) @0 and (s2,0) @4
    assert close(m["turn_coverage@3"], 1 / 2)
    assert close(m["turn_coverage@5"], 2 / 2)
    assert m["turn_complete@5"] == 1.0
    assert m["mrr_turn@10"] == 1.0


# --------------------------------------------------------------------------
# G4: abstention
# --------------------------------------------------------------------------

def test_abstention_has_no_relevant_unit_and_no_evidence_metric():
    qrels = build_qrels(fx.G4_ENTRY, "round")
    assert qrels.is_abstention is True
    assert qrels.answer_sessions == frozenset()
    assert qrels.answer_units == frozenset()
    assert qrels.distractor_sessions == {"answer_d1_abs"}
    m = scored(fx.G4_ENTRY, fx.G4_RUN)
    for k in (1, 3, 5, 10, 20):
        assert m[f"session_any@{k}"] is None
        assert m[f"turn_any@{k}"] is None
        assert m[f"ndcg_turn@{k}"] is None
        assert m[f"mrr_session@{k}"] is None


def test_abstention_distractor_rate_is_measured_at_every_k():
    m = scored(fx.G4_ENTRY, fx.G4_RUN)
    # the distractor session first appears at rank 1
    assert m["abstention_distractor_any@1"] == 0.0
    for k in (3, 5, 10, 20):
        assert m[f"abstention_distractor_any@{k}"] == 1.0


# --------------------------------------------------------------------------
# G5: consolidated substrate hits
# --------------------------------------------------------------------------

def test_corpus_wide_derivation_earns_no_coverage_but_costs_a_slot():
    m = scored(fx.G5_ENTRY, fx.G5_RUN)
    # rank 0 is a corpus-wide timeline (covers every session by
    # construction) and rank 1 a single-session abstraction of s2; only
    # the rank-2 raw unit (s1,0) earns base credit.
    assert m["session_any@1"] == 0.0
    assert close(m["session_coverage@3"], 1 / 2)
    # substrate diagnostic: the s2 abstraction counts, the timeline does not
    assert m["substrate_session_any@1"] == 0.0
    assert close(m["substrate_session_coverage@3"], 2 / 2)
    # the two derived slots are still discounted away: gain 3 at rank 2
    idcg3 = 3 * D(0) + 3 * D(1) + 1 * D(2)  # corpus gains 3,3,1,1
    assert close(m["ndcg_turn@3"], 3 * D(2) / idcg3)


# --------------------------------------------------------------------------
# fail-closed run-record validation
# --------------------------------------------------------------------------

def test_unattributable_hit_makes_the_run_unscorable():
    run = fx.run_record(
        "g1",
        "multi-session",
        [{"rank": 0, "handle": "F:mystery", "score": 0.9}],
    )
    with pytest.raises(RunRecordError, match="maps to no ingested unit"):
        normalize_record(run, "round")


def test_non_contiguous_rank_slots_are_rejected():
    run = fx.run_record(
        "g1", "multi-session", [fx.unit_hit(0, "s1", 0), fx.unit_hit(2, "s2", 0)]
    )
    with pytest.raises(RunRecordError, match="contiguous"):
        normalize_record(run, "round")


def test_search_error_is_not_a_zero_score():
    run = fx.run_record("g1", "multi-session", [])
    run["search_error"] = "connection refused"
    with pytest.raises(RunRecordError, match="search failed"):
        normalize_record(run, "round")


def test_session_granularity_has_no_turn_level_credit():
    m = scored(fx.G1_ENTRY, fx.G1_SESSION_RUN, granularity="session")
    # session granularity ingests whole sessions; there is no turn to
    # credit, so turn metrics are undefined rather than silently equal to
    # the session ones (the old scorer reported them as "round recall").
    for k in (1, 3, 5, 10, 20):
        assert m[f"turn_any@{k}"] is None
        assert m[f"ndcg_turn@{k}"] is None
        assert m[f"session_any@{k}"] is not None
    assert close(m["session_coverage@1"], 1 / 2)
    assert close(m["session_coverage@3"], 2 / 2)


def test_a_hit_from_outside_the_corpus_is_refused():
    # round 7 does not exist in fixture session s1: a provenance claim the
    # corpus cannot support is an unscorable run, not a miss.
    run = fx.run_record("g1", "multi-session", [fx.unit_hit(0, "s1", 7)])
    qrels = build_qrels(fx.G1_ENTRY, "round")
    record = normalize_record(run, "round")
    with pytest.raises(ScoringError, match="absent from the corpus"):
        score_query(qrels, record)
