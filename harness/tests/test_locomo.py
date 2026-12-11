"""Offline tests of the LoCoMo suite: no network, no keys, no LoCoMo data.

The fixture conversation is invented here, small enough to score by hand.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from proxima_bench.adapters import NoMemoryAdapter
from proxima_bench.adapters.base import AdapterCapabilities, MemoryAdapter, SearchHit, TurnRecord
from proxima_bench.suites import SuiteRunOptions, run_suite
from proxima_bench.suites import locomo_prompts as prompts
from proxima_bench.suites.locomo import (
    full_context_prompt,
    load_locomo,
    aggregate,
    build_report,
    parse_judge_label,
    select_questions,
)
from proxima_bench.suites.locomo_metrics import locomo_f1, mem0_bleu1, mem0_f1
from proxima_bench.verify.locomo import recompute, verify_run

BENCH_ROOT = Path(__file__).resolve().parents[2]
CANARY = "ANNOTATION-CANARY"

SAMPLE = {
    "sample_id": "conv-x",
    # Annotations made with the answers in view; a memory or reader must never see them.
    "observation": {"session_1_observation": {"Ada": [[f"{CANARY} Ada adopted a cat", "D1:1"]]}},
    "session_summary": {"session_1_summary": f"{CANARY} summary"},
    "event_summary": {"events_session_1": {"Ada": [f"{CANARY} event"]}},
    "conversation": {
        "speaker_a": "Ada",
        "speaker_b": "Ben",
        "session_1_date_time": "9:00 am on 1 March, 2024",
        "session_1": [
            {"speaker": "Ada", "dia_id": "D1:1", "text": "I adopted a cat named Miso yesterday."},
            {"speaker": "Ben", "dia_id": "D1:2", "text": "Lovely! I still walk my dog Rex every morning."},
        ],
        "session_2_date_time": "6:30 pm on 12 April, 2024",
        "session_2": [
            {
                "speaker": "Ada",
                "dia_id": "D2:1",
                "text": "Miso loves the new scratching post.",
                "blip_caption": "a photo of a grey cat on a scratching post",
            },
            {"speaker": "Ben", "dia_id": "D2:2", "text": "Rex and I started agility classes and pottery."},
        ],
    },
    "qa": [
        {"question": "What is the name of Ada's cat?", "answer": "Miso", "evidence": ["D1:1"], "category": 4},
        {"question": "When did Ada adopt her cat?", "answer": "29 February 2024", "evidence": ["D1:1"], "category": 2},
        {
            "question": "What activities did Ben start with or beside Rex?",
            "answer": "agility classes, pottery",
            "evidence": ["D2:2", "D1:2; D9:9"],
            "category": 1,
        },
        {"question": "Would Ada enjoy a cat cafe?", "answer": "Likely yes; she loves cats", "evidence": ["D:1"], "category": 3},
        {"question": "What is Ben's cat called?", "adversarial_answer": "Rex", "evidence": ["D1:2"], "category": 5},
    ],
}


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    path = tmp_path / "locomo_fixture.json"
    path.write_text(json.dumps([SAMPLE]), encoding="utf-8")
    return path


class KeywordMemory(MemoryAdapter):
    """Stores turns and ranks them by words shared with the query; ties keep ingest order."""

    name = "keyword-memory"

    def __init__(self) -> None:
        self.capabilities = AdapterCapabilities()
        self.records: dict[str, list[tuple[str, TurnRecord]]] = {}
        self.searches: list[tuple[str, str]] = []

    async def ingest(self, owner_id: str, record: TurnRecord) -> str:
        rows = self.records.setdefault(owner_id, [])
        rows.append((f"{owner_id}:{len(rows)}", record))
        return rows[-1][0]

    async def search(
        self, owner_id: str, query: str, limit: int = 20, *, kind: str | None = None
    ) -> list[SearchHit]:
        self.searches.append((owner_id, query))
        words = set(query.lower().replace("?", "").split())
        ranked = sorted(
            self.records[owner_id],
            key=lambda row: -len(words & set(row[1].text.lower().replace(".", "").split())),
        )
        return [SearchHit(memory_id=mid, text=rec.text, score=1.0) for mid, rec in ranked[:limit]]


class Scripted:
    """A model that answers each prompt by a rule and records what it was shown."""

    def __init__(self, rule) -> None:
        self.rule = rule
        self.prompts: list[str] = []
        self.systems: list[str | None] = []

    async def chat(self, model: str, prompt: str, max_tokens: int = 512, system: str | None = None) -> str:
        self.prompts.append(prompt)
        self.systems.append(system)
        return self.rule(prompt)

    def usage_summary(self) -> dict[str, Any]:
        return {"scripted": {"calls": len(self.prompts), "prompt_tokens": 10 * len(self.prompts)}}


def reader(prompt: str) -> str:
    question = prompt.split("Question:")[-1]
    if "name of Ada's cat" in question:
        return "Miso"
    if "adopt" in question:
        return "On 29 February 2024."
    if "activities" in question:
        return "pottery"
    return "I do not know."


def judge(prompt: str) -> str:
    generated = prompt.split("Generated answer:")[-1]
    if "I do not know" in generated:
        return 'She might. {"label": "WRONG"}'
    if "pottery" in generated:
        return "maybe"  # malformed: counts as wrong
    return '{"label": "CORRECT"}'


def options(tmp_path: Path, data_file: Path, name: str, adapter: str, **kw: Any) -> SuiteRunOptions:
    return SuiteRunOptions(
        suite="locomo",
        run_dir=tmp_path / name,
        adapter_name=adapter,
        data_file=data_file,
        k=2,
        answer_model="reader",
        judge_model="judge-a",
        second_judge_model="judge-b",
        llm_concurrency=4,
        case_concurrency=4,
        **kw,
    )


def run(adapter: MemoryAdapter, opts: SuiteRunOptions, **kw: Any) -> dict[str, Any]:
    return asyncio.run(run_suite(adapter, opts, **kw))


def test_prompts_are_the_upstream_strings() -> None:
    pinned = {
        "JUDGE_PROMPT": "62395dd312a631dfd9355026a0b69cc936018274c3198b6365b5c2a5c9bca9e0",
        "MEMORY_ANSWER_PROMPT": "f3c786104816bba61d03b7f41c2be45009e6c8c296a04d9712ab1a59e4ae2399",
        "FULL_CONTEXT_SYSTEM": "0c6b92630ba4c22fd29e718d095abb2d6ffba10c04d00962e94bca4a65b23249",
        "FULL_CONTEXT_PROMPT": "744495b77f2955d437017fd33a0b7156ef41426b7ae8277e5efb92382f234b78",
    }
    for name, digest in pinned.items():
        assert hashlib.sha256(getattr(prompts, name).encode()).hexdigest() == digest, name
    with pytest.raises(KeyError):
        prompts.fill(prompts.FULL_CONTEXT_PROMPT, QUESTION="q")  # CONTEXT left unfilled
    with pytest.raises(KeyError):
        prompts.fill(prompts.FULL_CONTEXT_PROMPT, QUESTION="q", CONTEXT="c", EXTRA="x")


def test_loader_reads_turns_and_scored_questions_only(data_file: Path) -> None:
    (conv,) = load_locomo(data_file)
    assert [t.dia_id for t in conv.turns] == ["D1:1", "D1:2", "D2:1", "D2:2"]
    assert conv.turns[2].body == (
        'Ada said, "Miso loves the new scratching post." '
        "and shared a photo of a grey cat on a scratching post."
    )
    assert conv.turns[0].date == "9:00 am on 1 March, 2024"
    # What an adapter gets as the date: sortable, where the dataset's own string is not.
    assert conv.turns[0].record_date == "2024/03/01 (Fri) 09:00"
    assert [q.category for q in conv.questions] == [4, 2, 1, 3]
    assert conv.adversarial == 1
    multi = conv.questions[2]
    # "D1:2; D9:9" names one real turn and one that does not exist; "D:1" names none.
    assert multi.evidence == ("D2:2", "D1:2") and multi.unresolved_evidence == 1
    assert conv.questions[3].evidence == () and conv.questions[3].unresolved_evidence == 1
    assert [q.qid for _, q in select_questions([conv], 2)] == ["conv-x/q002", "conv-x/q001"]

    broken = json.loads(data_file.read_text())
    broken[0]["qa"][0]["category"] = 7
    data_file.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="unknown category"):
        load_locomo(data_file)


def test_metrics_by_hand() -> None:
    # Mem0: token sets {on, 29, february, 2024} vs {29, february, 2024}: P 3/4, R 1.
    assert mem0_f1("On 29 February 2024.", "29 February 2024") == pytest.approx(6 / 7)
    assert mem0_f1("", "Miso") == 0.0
    # BLEU-1: 3 of 5 tokens (`on 29 february 2024 .`) match, longer than the reference.
    assert mem0_bleu1("On 29 February 2024.", "29 February 2024") == pytest.approx(3 / 5)
    # Shorter than the reference: brevity penalty exp(1 - 3/1).
    assert mem0_bleu1("pottery", "agility classes pottery") == pytest.approx(2.718281828459045 ** -2)
    assert mem0_bleu1("zebra", "Miso") == 0.0
    # LoCoMo multi-hop: gold parts `agility classes` (best 0) and `pottery` (1): mean 0.5.
    assert locomo_f1("pottery", "agility classes, pottery", 1) == pytest.approx(0.5)
    # Open-domain gold is cut at `;`: `likely yes` vs `yes she likely would`: P 2/4, R 1.
    assert locomo_f1("Yes, she likely would", "Likely yes; she loves cats", 3) == pytest.approx(2 / 3)
    # Stemming and dropped articles: `the classes` matches `a class`.
    assert locomo_f1("the classes", "a class", 4) == 1.0
    with pytest.raises(ValueError):
        locomo_f1("x", "y", 5)
    # Upstream's `regex` keeps a combining mark in the word, so `a` + U+0301 is not the article `a`.
    assert locomo_f1("a\u0301", "\u0301", 4) == 0.0


def test_a_mean_is_taken_over_unrounded_scores() -> None:
    # 2/35 and 2/23: the mean is 0.07204..., and 0.0721 if each score is first rounded to 6 places.
    rows = [{"category": 4, "f1_mem0": 2 / 35, "bleu1_mem0": 0.0, "f1_locomo": 0.0},
            {"category": 4, "f1_mem0": 2 / 23, "bleu1_mem0": 0.0, "f1_locomo": 0.0}]
    assert aggregate(rows)["by_category"]["4"]["f1_mem0"] == 0.0720


def test_judge_label_parsing() -> None:
    assert parse_judge_label('Same date. {"label": "CORRECT"}') is True
    assert parse_judge_label('```json\n{"label": "WRONG"}\n```') is False
    assert parse_judge_label('{"label": "PARTIAL"}') is None
    assert parse_judge_label('{"label": "correct"}') is None  # upstream compares with `CORRECT` exactly
    # Two labels are not one verdict, whichever comes last.
    assert parse_judge_label('{"label": "WRONG"} or rather {"label": "CORRECT"}') is None
    # A bare word decides nothing: upstream needs the JSON field, and "not CORRECT" must not score.
    assert parse_judge_label("The answers match. CORRECT") is None
    assert parse_judge_label("This is not CORRECT") is None
    assert parse_judge_label("") is None


def test_memory_run_end_to_end_and_verified_by_the_second_implementation(
    tmp_path: Path, data_file: Path
) -> None:
    memory, answer_llm, judge_a, judge_b = KeywordMemory(), Scripted(reader), Scripted(judge), Scripted(judge)
    opts = options(tmp_path, data_file, "mem", memory.name)
    report = run(memory, opts, answer_llm=answer_llm, judge_llm=judge_a, second_judge_llm=judge_b)

    # One Fact per turn, in conversation order, titled by who speaks to whom.
    (owner,) = memory.records
    assert [rec.title for _, rec in memory.records[owner]] == ["Ada to Ben", "Ben to Ada", "Ada to Ben", "Ben to Ada"]
    assert [rec.metadata["session_id"] for _, rec in memory.records[owner]] == ["session_1"] * 2 + ["session_2"] * 2
    everything_shown = json.dumps([rec.text for _, rec in memory.records[owner]]) + "".join(answer_llm.prompts)
    assert CANARY not in everything_shown

    # The reader got Mem0's prompt with the two retrieved turns listed per speaker.
    first = answer_llm.prompts[0]
    assert "Memories for user Ada:" in first and "Memories for user Ben:" in first
    assert '9:00 am on 1 March, 2024: Ada said, \\"I adopted a cat named Miso yesterday.\\"' in first

    micro = report["scores"]["overall_micro"]
    assert report["counts"] == {
        "selected": 4, "answers": 4, "judged": 4, "judged_secondary": 4,
        "adversarial_excluded": 1, "evidence_entries_unresolved": 2,
    }
    # Judge: Miso and the date are CORRECT, `pottery` gets a malformed reply, the last is WRONG.
    assert micro["j"] == 0.5 and micro["j_malformed"] == 1 and micro["j_n"] == 4
    assert report["scores"]["by_category"]["1"]["j"] == 0.0
    assert report["scores"]["by_category"]["4"]["name"] == "single-hop"
    assert report["scores"]["by_category"]["4"]["f1_mem0"] == 1.0
    assert report["judge_agreement"]["exact_agreement"] == 1.0
    assert report["mean_prompt_tokens"] == 10.0

    assert verify_run(opts.run_dir, data_file) == []
    second = recompute(opts.run_dir, data_file)
    assert second["scores"]["overall_macro"]["j"] == report["scores"]["overall_macro"]["j"] == 0.5

    # Nothing committed carries the questions, the gold answers or a turn's text.
    committed = "".join(
        (opts.run_dir / name).read_text()
        for name in ("answers.jsonl", "judged.jsonl", "judged_secondary.jsonl", "scores.jsonl", "report.json")
    )
    for leaked in ("name of Ada's cat", "agility classes", "scratching post", "Likely yes"):
        assert leaked not in committed
    assert (opts.run_dir / "judge_raw.local.jsonl").exists()

    honest = json.loads((opts.run_dir / "report.json").read_text())
    for path in (
        ("scores", "by_category", "2", "f1_mem0"),
        ("scores", "overall_micro", "j_wilson95"),
        ("judge_agreement", "cohen_kappa"),
        ("mean_prompt_tokens",),
        ("mean_prompt_chars",),
        ("latency_ms", "search", "p95_ms"),
    ):
        tampered = json.loads(json.dumps(honest))
        node = tampered
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = 0.123
        (opts.run_dir / "report.json").write_text(json.dumps(tampered))
        assert any(".".join(path) in p for p in verify_run(opts.run_dir, data_file)), path


def test_no_score_from_a_partial_run(tmp_path: Path, data_file: Path) -> None:
    memory = KeywordMemory()
    opts = options(tmp_path, data_file, "partial", memory.name)
    run(memory, opts, answer_llm=Scripted(reader), judge_llm=Scripted(judge), second_judge_llm=Scripted(judge))
    assert verify_run(opts.run_dir, data_file) == []
    # A verdict file that lost a line: neither a report nor a verification.
    path = opts.run_dir / "judged_secondary.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    assert any("3 verdicts for 4 selected" in problem for problem in verify_run(opts.run_dir, data_file))
    with pytest.raises(RuntimeError, match="partial set"):
        build_report(opts.run_dir, select_questions(load_locomo(data_file), None))


def test_a_limit_beyond_the_first_conversation_selects_what_it_has(tmp_path: Path, data_file: Path) -> None:
    memory = KeywordMemory()
    opts = options(tmp_path, data_file, "wide", memory.name, limit=1000)
    report = run(memory, opts, answer_llm=Scripted(reader), judge_llm=Scripted(judge), second_judge_llm=Scripted(judge))
    assert report["counts"]["selected"] == report["counts"]["answers"] == 4
    assert verify_run(opts.run_dir, data_file) == []


def test_phases_resume_and_a_second_reader_on_the_same_memory(tmp_path: Path, data_file: Path) -> None:
    memory = KeywordMemory()
    first = options(tmp_path, data_file, "first", memory.name, through="ingest")
    assert run(memory, first)["through"] == "ingest"
    assert len(memory.records) == 1 and memory.searches == []

    reader_one = Scripted(reader)
    first.through = "answer"
    assert run(memory, first, answer_llm=reader_one)["answers"] == 4
    first.through = "judge"
    again = Scripted(reader)
    run(memory, first, answer_llm=again, judge_llm=Scripted(judge), second_judge_llm=Scripted(judge))
    assert again.prompts == []  # answered once, never asked again
    usage = json.loads((first.run_dir / "answer_usage.json").read_text())
    assert usage["scripted"]["calls"] == 4

    reader_two = Scripted(lambda prompt: "Miso")
    second = options(tmp_path, data_file, "second", memory.name, memory_from=first.run_dir)
    second.answer_model = "another-reader"
    report = run(memory, second, answer_llm=reader_two, judge_llm=Scripted(judge), second_judge_llm=Scripted(judge))
    assert len(memory.records) == 1  # nothing ingested again
    assert {owner for owner, _ in memory.searches} == set(memory.records)
    assert report["run"]["memory_from"]["run"] == "first"
    assert not (second.run_dir / "handles").exists()
    assert reader_two.prompts == reader_one.prompts  # the reader is the only difference

    other = options(tmp_path, data_file, "third", "another-adapter", memory_from=first.run_dir)
    with pytest.raises(RuntimeError, match="not built for this run"):
        run(memory, other, answer_llm=reader_two)


def test_full_context_reads_the_whole_conversation_and_no_memory(tmp_path: Path, data_file: Path) -> None:
    answer_llm = Scripted(reader)
    opts = options(tmp_path, data_file, "full", "full-context")
    report = run(
        NoMemoryAdapter(), opts, context="full",
        answer_llm=answer_llm, judge_llm=Scripted(judge), second_judge_llm=Scripted(judge),
    )
    assert answer_llm.systems == [prompts.FULL_CONTEXT_SYSTEM] * 4
    prompt = answer_llm.prompts[0]
    assert "9:00 am on 1 March, 2024 | Ada: I adopted a cat named Miso yesterday.\n" in prompt
    assert "[shared a photo of a grey cat on a scratching post]" in prompt
    assert CANARY not in prompt
    assert report["run"]["context"] == "full" and report["latency_ms"]["search"]["count"] == 0
    assert report["scores"]["overall_micro"]["evidence_recall"] is None
    assert verify_run(opts.run_dir, data_file) == []

    (conv,) = load_locomo(data_file)
    assert "[shared" not in full_context_prompt(conv, conv.questions[0], captions=False)
    with pytest.raises(ValueError, match="captions"):
        run(KeywordMemory(), options(tmp_path, data_file, "bad", "keyword-memory"), captions=False)


def test_a_hit_that_is_not_an_ingested_turn_stops_the_run(tmp_path: Path, data_file: Path) -> None:
    class Derived(KeywordMemory):
        async def search(self, owner_id: str, query: str, limit: int = 20, *, kind: str | None = None):
            return [SearchHit(memory_id="a-summary", text="Ada has a cat.")]

    with pytest.raises(RuntimeError, match="not ingested turns"):
        run(
            Derived(),
            options(tmp_path, data_file, "derived", "keyword-memory", through="answer"),
            answer_llm=Scripted(reader),
        )


def test_the_verifier_shares_no_code_with_the_suite() -> None:
    source = (BENCH_ROOT / "harness" / "proxima_bench" / "verify" / "locomo.py").read_text()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and not (node.module or "").startswith("proxima_bench"), node.module
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("proxima_bench") for alias in node.names)
