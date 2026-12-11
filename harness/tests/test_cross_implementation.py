"""Two implementations, one number.

`proxima_bench.scoring` and `proxima_bench.verify` are written from the
same preregistration and share no code. Any published aggregate that they
do not reproduce identically is not publishable, so this test fails on the
first disagreement rather than reporting a "close enough" delta.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import fixtures as fx
import pytest

from proxima_bench.scoring import load_qrels
from proxima_bench.scoring.scorer import load_answers, score_run
from proxima_bench.verify import compare
from proxima_bench.verify.recompute import raise_on_mismatch, recompute

BENCH_ROOT = Path(__file__).resolve().parents[2]
DATASET = BENCH_ROOT / "data" / "longmemeval_s_cleaned.json"
VERIFY_SOURCE = BENCH_ROOT / "harness" / "proxima_bench" / "verify"


@pytest.fixture
def fixture_run(tmp_path: Path) -> tuple[Path, list[dict]]:
    """A four-question run covering every fixture shape at once."""
    entries = [fx.G1_ENTRY, fx.G3_ENTRY, fx.G4_ENTRY, fx.G5_ENTRY]
    data_file = tmp_path / "mini_longmemeval.json"
    data_file.write_text(json.dumps(entries))
    answers = [fx.G1_RUN, fx.G3_RUN, fx.G4_RUN, fx.G5_RUN]
    return data_file, answers


def test_the_verifier_shares_no_code_with_the_scorer():
    """An independent implementation that imports the original is not one."""
    for path in sorted(VERIFY_SOURCE.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert "scoring" not in name, f"{path.name} imports {name}"
                assert "proxima_bench" not in name, f"{path.name} imports {name}"


def test_both_implementations_agree_on_the_fixture_run(fixture_run):
    data_file, answers = fixture_run
    qrels = load_qrels(data_file, "round")
    primary = score_run(answers, qrels, "round", split="dev")
    secondary = recompute(answers, data_file, "round", split="dev")
    raise_on_mismatch(primary, secondary)
    # not vacuous: the run really did produce numbers
    assert primary["overall"]["session_any@10"] is not None
    assert primary["counts"]["queries"] == 4


def test_per_query_values_agree_not_only_the_means(fixture_run):
    data_file, answers = fixture_run
    qrels = load_qrels(data_file, "round")
    primary = {r["question_id"]: r for r in score_run(answers, qrels, "round")["per_query"]}
    secondary = {r["question_id"]: r for r in recompute(answers, data_file, "round")["per_query"]}
    assert set(primary) == set(secondary)
    for question_id, left in primary.items():
        right = secondary[question_id]
        assert set(left["metrics"]) == set(right["metrics"])
        for name, value in left["metrics"].items():
            other = right["metrics"][name]
            if value is None or other is None:
                assert value is other, f"{question_id}/{name}: {value} vs {other}"
            else:
                assert abs(value - other) < 1e-12, f"{question_id}/{name}"


def test_a_corrupted_aggregate_is_detected(fixture_run):
    """The reconciliation must be capable of failing."""
    data_file, answers = fixture_run
    qrels = load_qrels(data_file, "round")
    primary = score_run(answers, qrels, "round")
    secondary = recompute(answers, data_file, "round")
    secondary["overall"]["session_any@5"] = 0.123456
    problems = compare(primary, secondary)
    assert any("session_any@5" in problem for problem in problems)


def test_both_implementations_agree_on_the_duplicate_collapse(fixture_run):
    data_file, _ = fixture_run
    answers = [fx.G2_RUN]
    qrels = load_qrels(data_file, "round")
    primary = score_run(answers, qrels, "round", duplicates="collapse")
    secondary = recompute(answers, data_file, "round", duplicates="collapse")
    raise_on_mismatch(primary, secondary)
    assert primary["integrity"]["duplicate_handle_hits"] == 1


def test_published_evidence_against_source():
    """Recover the public positional labels independently from the upstream data."""
    if not DATASET.exists():
        pytest.skip("fetch longmemeval for the upstream alignment check")
    from proxima_bench.verify.recompute import load_labels
    labels = load_labels(DATASET, "round")
    records = BENCH_ROOT / "results/longmemeval/evidence.jsonl"
    gold = {r["question_id"]: r["answer_rounds"] for r in map(json.loads, records.read_text().splitlines())}
    assert labels.keys() == gold.keys()
    for entry in json.loads(DATASET.read_text()):
        q = entry["question_id"]
        label = labels[q]
        if label["abstention"] or not label["turn_complete"]:
            assert gold[q] is None
        else:
            assert {(entry["haystack_session_ids"][s], i) for s, i in gold[q]} == label["answer_units"]
