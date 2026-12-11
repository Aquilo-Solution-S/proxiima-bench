import json

import pytest

from paper.analysis import index, paired, sign_flip
from paper.diagnostics import by_article
from harness.run import RECIPES, make_adapter, settings


def test_repeated_id_is_not_overwritten(tmp_path):
    path = tmp_path / "scores.jsonl"
    path.write_text((json.dumps({"qid": "q1"})+"\n")*2)
    with pytest.raises(ValueError, match="duplicate q1"):
        index(path, "qid")


def test_exact_paired_test_and_tie():
    left = {i: True for i in range(6)}
    right = {i: False for i in left}
    result = paired(left, right, left)
    assert result["p_mcnemar"] == 2/64
    assert result["interval95"] == [1, 1]
    assert paired(left, left, left)["p_mcnemar"] == 1
    with pytest.raises(ValueError, match="empty"):
        paired(left, right, [])


def test_sign_flip_preserves_within_conversation_dependence():
    left = {"a/q1": True, "a/q2": True, "b/q1": True, "c/q1": False}
    right = dict.fromkeys(left, False)
    assert sign_flip(left, right, left) == 0.5


def test_article_resampling_keeps_question_weights():
    result = by_article([1, 1, 2], [2, 2, 1], [1, 1, 2], "recall@1")
    assert result["difference"] == 0.3333
    assert result["ci95"] == [-1, 1]


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_settings_build_without_network(recipe, monkeypatch):
    monkeypatch.setenv("PROXIIMA_QUEUE_DATABASE_URL", "postgresql://localhost/bench")
    spec, retrieval, source = settings(recipe)
    assert make_adapter(spec, retrieval).name == spec["adapter"]
    if source:
        parent, source_retrieval, parent_source = settings(source)
        assert parent_source is None
        assert parent["suite"] == spec["suite"]
        assert source_retrieval == retrieval


def test_locomo_records_align_with_upstream():
    from harness.run import DATA, ROOT
    from proxima_bench.suites.locomo import load_locomo, select_questions
    if not DATA["locomo"].is_file():
        pytest.skip("fetch locomo for the upstream alignment check")
    source = select_questions(load_locomo(DATA["locomo"]), None)
    scores = index(ROOT / "results/locomo/raw-haiku/scores.jsonl", "qid")
    labels = index(ROOT / "results/locomo/evidence.jsonl", "qid")
    assert len(source) == len(scores) == len(labels)
    for _, q in source:
        r = scores[q.qid]
        assert q.category == r["category"]
        assert labels[q.qid]["resolved"] == len(q.evidence)
        assert labels[q.qid]["unresolved"] == q.unresolved_evidence
        assert ("evidence_complete" in r) == bool(q.evidence)


def test_xquad_article_numbers_match_both_languages():
    from harness.run import ROOT
    for language in ("en", "de"):
        path = ROOT / f"data/xquad/xquad.{language}.json"
        if not path.is_file():
            pytest.skip("fetch xquad for the upstream alignment check")
        articles = [i for i, a in enumerate(json.loads(path.read_text())["data"])
                    for p in a["paragraphs"] for _ in p["qas"]]
        for model in ("mistral", "titan"):
            with (ROOT / f"results/embeddings/{model}/xquad.jsonl").open() as records:
                for r in map(json.loads, records):
                    assert articles[r["question"]] == r["article"]


def test_bemula_lite_case_count():
    from harness.run import DATA
    from proxima_bench.suites.bemula import load_bemula_cases
    if not DATA["bemula"].is_dir():
        pytest.skip("fetch bemula for the upstream alignment check")
    assert len(load_bemula_cases(DATA["bemula"])) == 31
