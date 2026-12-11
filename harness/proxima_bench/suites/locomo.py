"""LoCoMo question answering, scored as the Mem0 paper scores it (arXiv:2504.19413).

Data: `locomo10.json` of snap-research/locomo (10 conversations, 5,882 turns,
1,986 questions; CC BY-NC 4.0). Nothing a run writes carries a question, a
gold answer or a turn's text: answers hold ids, the model's own output and
scores, so results can be committed without redistributing the data.

What is scored, from Mem0's `evaluation/` at `aae5989e` (see
`locomo_prompts.py` and `locomo_metrics.py`):

- Categories 1 to 4 (1,540 questions). `evals.py` skips category 5, the
  adversarial questions, which have no gold answer.
- Per answer: F1, BLEU-1 and an LLM judge's CORRECT/WRONG, with Mem0's judge
  prompt verbatim. `generate_scores.py` reports the mean per category and the
  mean over all scored questions; both are reported here, plus the unweighted
  mean of the four category means, which some accounts call "overall".
- LoCoMo's own F1 (`task_eval/evaluation.py`) beside Mem0's, because the two
  papers compute different numbers under one name.

Category names follow LoCoMo's own code (`eval_question_answering`: 1
multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial). Published
tables disagree on which column is which, so every table here also shows the
category number and its n.

Where a run differs from Mem0's scripts, beyond the memory system under test:

- Reader and judges are the models named in the run's manifest, not
  `gpt-4o-mini`, at the provider's default sampling (Mem0: temperature 0).
- Mem0 sends its memory answer prompt as the system message with no user
  message; here it is the user message. A backend without a system parameter
  gets the full-context system text and prompt in one user message.
- The reader may write 1,024 tokens and a judge 300 (Mem0 sets no cap); the
  search query is the question cut at 512 characters; the reader's answer is
  stripped of surrounding whitespace before it is judged.
- Mem0's judge call uses JSON response mode. The judges here have none, so
  `parse_judge_label` reads the reply; a label that is not exactly `CORRECT`
  counts as wrong, as upstream.
- One verdict per answer and judge, with a Wilson interval. The paper reports
  the mean and standard deviation of ten judging runs.
- Prompt tokens are the provider's count of the whole prompt. The paper
  counts the retrieved context with `cl100k_base`.
- Category 5 is dropped before answering (Mem0 answers it and drops it at
  scoring).
- Means use `math.fsum` over unrounded scores and are rounded to four places
  once, as `generate_scores.py` rounds its pandas means.

Two ways to give the reader its context:

- `memory`: every turn is one Fact in the adapter; the question retrieves
  `k`; the reader gets Mem0's memory answer prompt with the retrieved turns
  listed per speaker in conversation order, each as `<session date>: <turn>`.
- `full`: no memory system. The reader gets the whole conversation in Mem0's
  full-context prompt (`src/rag.py` with `chunk_size = -1`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from ..adapters.base import MemoryAdapter, TurnRecord
from ..metrics import _two_judge_agreement
from ..stages import MAX_QUERY_CHARS, _chat_client
from .common import (
    ConsolidationSpend,
    SuiteRunOptions,
    UsageLedger,
    _sha256_path,
    append_jsonl,
    chat_with_optional_system,
    ensure_run_manifest,
    latency_summary,
    load_jsonl,
    memory_source,
    suite_owner_id,
    write_json_atomic,
)
from .locomo_metrics import locomo_f1, mem0_bleu1, mem0_f1
from .locomo_prompts import (
    FULL_CONTEXT_PROMPT,
    FULL_CONTEXT_SYSTEM,
    JUDGE_PROMPT,
    MEMORY_ANSWER_PROMPT,
    fill,
)

CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
SCORED_CATEGORIES = (1, 2, 3, 4)
ContextMode = Literal["memory", "full"]
# Judge replies quote the gold answer; they stay on this machine.
JUDGE_RAW_FILES = ("judge_raw.local.jsonl", "judge_secondary_raw.local.jsonl")
_DIA_ID = re.compile(r"D\d+:\d+")
_SESSION_KEY = re.compile(r"session_(\d+)")


@dataclass(frozen=True)
class Turn:
    dia_id: str
    session: int
    index: int  # position within its session
    speaker: str
    text: str
    caption: str | None  # the dataset's description of a shared image
    date: str  # the session's `date_time`, verbatim: what a reader is shown
    when: datetime  # the same moment, parsed

    @property
    def record_date(self) -> str:
        """The session's moment as the adapters expect a date: sortable, day first
        in its leading ten characters (LongMemEval writes `2023/05/20 (Sat) 02:21`)."""
        return self.when.strftime("%Y/%m/%d (%a) %H:%M")

    @property
    def body(self) -> str:
        """The turn as LoCoMo's own code shows it to a model (`gpt_utils.get_input_context`)."""
        said = f'{self.speaker} said, "{self.text}"'
        return f"{said} and shared {self.caption}." if self.caption else said


@dataclass(frozen=True)
class Question:
    qid: str
    category: int
    question: str
    answer: str
    evidence: tuple[str, ...]  # the dia_ids the dataset names that exist in the conversation
    unresolved_evidence: int  # evidence entries naming no turn of the conversation


@dataclass(frozen=True)
class Conversation:
    sample_id: str
    speaker_a: str
    speaker_b: str
    turns: tuple[Turn, ...]
    questions: tuple[Question, ...]  # scored categories only
    adversarial: int  # category 5 questions, not scored

    def turn(self, dia_id: str) -> Turn:
        return self._by_id[dia_id]

    @property
    def _by_id(self) -> dict[str, Turn]:
        cached = self.__dict__.get("_turn_index")
        if cached is None:
            cached = {t.dia_id: t for t in self.turns}
            object.__setattr__(self, "_turn_index", cached)
        return cached


def load_locomo(path: Path) -> list[Conversation]:
    """Parse `locomo10.json`. Only `sample_id`, `conversation` and `qa` are read: the file's
    `observation`, `session_summary` and `event_summary` are annotations made
    with the answers in view and never reach a memory or a reader."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: expected a non-empty list of conversations")
    out: list[Conversation] = []
    for sample in raw:
        sample_id = str(sample["sample_id"])
        conv = sample["conversation"]
        speakers = (str(conv["speaker_a"]), str(conv["speaker_b"]))
        turns: list[Turn] = []
        sessions = sorted(
            int(m.group(1)) for key in conv if (m := _SESSION_KEY.fullmatch(key)) is not None
        )
        for number in sessions:
            date = str(conv[f"session_{number}_date_time"])
            try:
                when = datetime.strptime(date, "%I:%M %p on %d %B, %Y")
            except ValueError as err:
                raise ValueError(f"{sample_id} session {number}: unreadable date {date!r}") from err
            for index, item in enumerate(conv[f"session_{number}"]):
                speaker = str(item["speaker"])
                if speaker not in speakers:
                    raise ValueError(f"{sample_id} {item.get('dia_id')}: unknown speaker {speaker!r}")
                turns.append(
                    Turn(
                        dia_id=str(item["dia_id"]),
                        session=number,
                        index=index,
                        speaker=speaker,
                        text=str(item["text"]),
                        caption=str(item["blip_caption"]) if item.get("blip_caption") else None,
                        date=date,
                        when=when,
                    )
                )
        known = {t.dia_id for t in turns}
        if len(known) != len(turns):
            raise ValueError(f"{sample_id}: repeated dia_id")
        questions: list[Question] = []
        adversarial = 0
        for index, qa in enumerate(sample["qa"]):
            category = int(qa["category"])
            if category == 5:
                adversarial += 1
                continue
            if category not in SCORED_CATEGORIES:
                raise ValueError(f"{sample_id} question {index}: unknown category {category}")
            named = [d for entry in qa.get("evidence") or [] for d in _DIA_ID.findall(str(entry))]
            unresolved = sum(1 for entry in qa.get("evidence") or [] if not _DIA_ID.findall(str(entry)))
            questions.append(
                Question(
                    qid=f"{sample_id}/q{index:03d}",
                    category=category,
                    question=str(qa["question"]),
                    answer=str(qa["answer"]),
                    evidence=tuple(dict.fromkeys(d for d in named if d in known)),
                    unresolved_evidence=unresolved + sum(1 for d in named if d not in known),
                )
            )
        out.append(
            Conversation(sample_id, *speakers, tuple(turns), tuple(questions), adversarial)
        )
    return out


def select_questions(
    conversations: list[Conversation], limit: int | None
) -> list[tuple[Conversation, Question]]:
    """Every scored question, or for a pilot the first `limit` of the first
    conversation taken category by category in turn."""
    if not limit:
        return [(c, q) for c in conversations for q in c.questions]
    first = conversations[0]
    by_category = {
        cat: [q for q in first.questions if q.category == cat] for cat in SCORED_CATEGORIES
    }
    picked: list[Question] = []
    depth = 0
    while len(picked) < limit and any(depth < len(qs) for qs in by_category.values()):
        for cat in SCORED_CATEGORIES:
            if depth < len(by_category[cat]) and len(picked) < limit:
                picked.append(by_category[cat][depth])
        depth += 1
    return [(first, q) for q in picked]


def parse_judge_label(raw: str) -> bool | None:
    """CORRECT or WRONG from a judge reply; None when it does not hold exactly one label.

    Mem0's script parses the reply as JSON and counts a `label` that is not
    exactly `CORRECT` as wrong; a reply that is not JSON raises there. The
    judges here have no JSON mode and may wrap the object in prose or a code
    fence, so the reply is searched for `"label": "..."`. One such field
    decides; none, two, or any other value is malformed, and malformed
    counts as wrong. A bare word outside a label field decides nothing:
    "this is not CORRECT" must not score.
    """
    labels = re.findall(r'"label"\s*:\s*"([^"]*)"', raw)
    if len(labels) != 1:
        return None
    return {"CORRECT": True, "WRONG": False}.get(labels[0])


def memory_prompt(conversation: Conversation, question: Question, shown: list[Turn]) -> str:
    """Mem0's memory answer prompt over `shown`, per speaker in conversation order."""
    ordered = sorted(shown, key=lambda t: (t.session, t.index))

    def memories(speaker: str) -> str:
        return json.dumps([f"{t.date}: {t.body}" for t in ordered if t.speaker == speaker], indent=4)

    return fill(
        MEMORY_ANSWER_PROMPT,
        speaker_1_user_id=conversation.speaker_a,
        speaker_2_user_id=conversation.speaker_b,
        speaker_1_memories=memories(conversation.speaker_a),
        speaker_2_memories=memories(conversation.speaker_b),
        question=question.question,
    )


def full_context_prompt(conversation: Conversation, question: Question, *, captions: bool) -> str:
    """Mem0's full-context prompt: every turn as `<session date> | <speaker>: <text>`.

    Mem0's script ingests a turn's text only; `captions` adds the dataset's
    description of a shared image, as LoCoMo's own code does.
    """
    lines = []
    for t in conversation.turns:
        text = f"{t.text} [shared {t.caption}]" if captions and t.caption else t.text
        lines.append(f"{t.date} | {t.speaker}: {text}\n")
    return fill(FULL_CONTEXT_PROMPT, QUESTION=question.question, CONTEXT="".join(lines))


def _wilson(successes: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def _mean(values: list[float]) -> float | None:
    return round(math.fsum(values) / len(values), 4) if values else None


def score_rows(
    selected: list[tuple[Conversation, Question]],
    answers: dict[str, dict[str, Any]],
    judged: dict[str, dict[str, Any]],
    judged_secondary: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """One row of scores per answered question."""
    rows = []
    for _, q in selected:
        ans = answers.get(q.qid)
        if ans is None:
            continue
        hypothesis = ans["hypothesis"]
        shown = set(ans.get("context_dia_ids") or [])
        row: dict[str, Any] = {
            "qid": q.qid,
            "category": q.category,
            # Unrounded: a mean of rounded scores is not the mean upstream reports.
            "f1_mem0": mem0_f1(hypothesis, q.answer),
            "bleu1_mem0": mem0_bleu1(hypothesis, q.answer),
            "f1_locomo": locomo_f1(hypothesis, q.answer, q.category),
        }
        if ans.get("context") == "memory" and q.evidence:
            found = sum(1 for d in q.evidence if d in shown)
            row["evidence_recall"] = found / len(q.evidence)
            row["evidence_complete"] = found == len(q.evidence)
        for key, verdicts in (("j", judged), ("j_secondary", judged_secondary)):
            if q.qid in verdicts:
                label = verdicts[q.qid]["label"]
                # A malformed verdict earns no credit.
                row[key] = 1 if label is True else 0
                row[f"{key}_malformed"] = label is None
        rows.append(row)
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Means per category, over all scored questions (micro), and of the category means (macro)."""

    def block(part: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(part)}
        for key in ("f1_mem0", "bleu1_mem0", "f1_locomo", "evidence_recall"):
            out[key] = _mean([r[key] for r in part if key in r])
        complete = [r["evidence_complete"] for r in part if "evidence_complete" in r]
        out["evidence_complete"] = _mean([1.0 if c else 0.0 for c in complete])
        out["evidence_n"] = len(complete)
        for key in ("j", "j_secondary"):
            have = [r for r in part if key in r]
            out[key] = _mean([float(r[key]) for r in have])
            out[f"{key}_n"] = len(have)
            out[f"{key}_malformed"] = sum(1 for r in have if r[f"{key}_malformed"])
            out[f"{key}_wilson95"] = _wilson(sum(r[key] for r in have), len(have))
        return out

    by_category = {
        str(cat): {"name": CATEGORY_NAMES[cat], **block([r for r in rows if r["category"] == cat])}
        for cat in SCORED_CATEGORIES
    }
    macro: dict[str, Any] = {}
    for key in ("f1_mem0", "bleu1_mem0", "f1_locomo", "j", "j_secondary"):
        per = [by_category[str(cat)][key] for cat in SCORED_CATEGORIES]
        macro[key] = None if any(v is None for v in per) else round(math.fsum(per) / len(per), 4)
    return {"by_category": by_category, "overall_micro": block(rows), "overall_macro": macro}


def _render(report: dict[str, Any]) -> str:
    agg, spec = report["scores"], report["run"]
    judges = (("j", spec["judge_model"]), ("j_secondary", spec["second_judge_model"]))
    lines = [
        f"# LoCoMo report: `{spec['name']}`",
        "",
        f"- context: **{spec['context']}**, adapter `{spec['adapter']}`, k = {spec['k']}",
        f"- reader `{spec['answer_model']}`, judges `{spec['judge_model']}`"
        + (f" and `{spec['second_judge_model']}`" if spec["second_judge_model"] else ""),
        f"- questions answered: {report['counts']['answers']} of {report['counts']['selected']}"
        f" (categories 1 to 4; {report['counts']['adversarial_excluded']} adversarial excluded)",
        "",
        "| category | n | " + " | ".join(f"J {m}" for _, m in judges if m)
        + " | F1 (Mem0) | BLEU-1 (Mem0) | F1 (LoCoMo) | evidence in context |",
        "|---|---:|" + "---:|" * (sum(1 for _, m in judges if m) + 4),
    ]

    def cells(block: dict[str, Any]) -> str:
        js = " | ".join(str(block[key]) for key, model in judges if model)
        return (
            f"{js} | {block['f1_mem0']} | {block['bleu1_mem0']} | {block['f1_locomo']} "
            f"| {block.get('evidence_recall')} |"
        )

    for cat in SCORED_CATEGORIES:
        block = agg["by_category"][str(cat)]
        lines.append(f"| {cat} {block['name']} | {block['n']} | {cells(block)}")
    micro = agg["overall_micro"]
    lines.append(f"| all scored questions (micro) | {micro['n']} | {cells(micro)}")
    macro = {**agg["overall_macro"], "evidence_recall": None}
    lines.append(f"| mean of the four categories (macro) | 4 | {cells(macro)}")
    lines += ["", "A malformed judge reply counts as wrong."]
    for key, model in judges:
        if model:
            lines.append(
                f"`{model}`: {micro[key]} of {micro[f'{key}_n']} answers correct, 95 % Wilson interval "
                f"{micro[f'{key}_wilson95']}, {micro[f'{key}_malformed']} malformed. The interval treats the "
                "questions as independent; they come from 10 conversations."
            )
    if spec["context"] == "memory":
        lines.append(
            f"Every evidence turn in the reader's context: {micro['evidence_complete']} of the "
            f"{micro['evidence_n']} questions that name an existing evidence turn."
        )
    agreement = report.get("judge_agreement")
    if agreement:
        lines.append(
            f"Where both judges gave a well-formed verdict ({agreement['shared_n']} answers) they agree on "
            f"{agreement['exact_agreement']}, Cohen's kappa {agreement['cohen_kappa']}: both correct "
            f"{agreement['both_yes']}, first only {agreement['primary_only_yes']}, second only "
            f"{agreement['secondary_only_yes']}, both wrong {agreement['both_no']}."
        )
    tokens = report.get("mean_prompt_tokens")
    lines.append(f"Mean prompt tokens per answer: {tokens}.")
    latency = report["latency_ms"]
    lines.append(
        f"Search p50/p95: {latency['search']['p50_ms']} / {latency['search']['p95_ms']} ms."
        if spec["context"] == "memory"
        else "No retrieval: the reader gets the whole conversation."
    )
    if latency.get("answer"):
        lines.append(
            f"Answer p50/p95: {latency['answer']['p50_ms']} / {latency['answer']['p95_ms']} ms."
        )
    else:
        lines.append("Answer latency not reported: batch turnaround is not latency.")
    return "\n".join(lines) + "\n"


def build_report(run_dir: Path, selected: list[tuple[Conversation, Question]]) -> dict[str, Any]:
    """Everything `report.json` holds, from the run directory's own files."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    spec = manifest["spec"]
    answers = {r["qid"]: r for r in load_jsonl(run_dir / "answers.jsonl")}
    judged = {r["qid"]: r for r in load_jsonl(run_dir / "judged.jsonl")}
    judged2 = {r["qid"]: r for r in load_jsonl(run_dir / "judged_secondary.jsonl")}
    wanted = {q.qid for _, q in selected}
    for name, have in (("answers", answers), ("verdicts of the first judge", judged),
                       *((("verdicts of the second judge", judged2),) if spec["second_judge_model"] else ())):
        if set(have) != wanted:
            raise RuntimeError(
                f"{run_dir.name}: {name} cover {len(set(have) & wanted)} of {len(wanted)} selected questions; "
                "no score is computed from a partial set"
            )
    rows = score_rows(selected, answers, judged, judged2)
    usage_path = run_dir / "answer_usage.json"
    mean_tokens = None
    if usage_path.exists():
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
        entries = [v for v in usage.values() if isinstance(v, dict) and "calls" in v]
        calls = sum(e["calls"] for e in entries)
        if calls:
            mean_tokens = round(sum(e.get("prompt_tokens", 0) for e in entries) / calls, 1)
    batch = str(spec["answer_model"]).startswith("batch:")
    conversations = {c.sample_id: c for c, _ in selected}
    return {
        "suite": "locomo",
        "run": {
            "name": run_dir.name,
            "adapter": spec["adapter"],
            "context": spec["context"],
            "captions": spec["captions"],
            "k": spec["k"],
            "answer_model": spec["answer_model"],
            "judge_model": spec["judge_model"],
            "second_judge_model": spec["second_judge_model"],
            "embed_model": (spec.get("adapter_fingerprint") or {}).get("embed_model"),
            "memory_from": spec.get("memory_from"),
            "run_nonce": manifest["run_nonce"],
        },
        "counts": {
            "selected": len(selected),
            "answers": len(answers),
            "judged": len(judged),
            "judged_secondary": len(judged2),
            "adversarial_excluded": sum(c.adversarial for c in conversations.values()),
            "evidence_entries_unresolved": sum(q.unresolved_evidence for _, q in selected),
        },
        "scores": aggregate(rows),
        "judge_agreement": _two_judge_agreement(judged, judged2) if judged2 else None,
        "mean_prompt_tokens": mean_tokens,
        "mean_prompt_chars": _mean([float(a["prompt_chars"]) for a in answers.values()]),
        "latency_ms": {
            "search": latency_summary(
                [a["search_ms"] for a in answers.values() if a.get("search_ms") is not None]
            ),
            "answer": None if batch else latency_summary([a["answer_ms"] for a in answers.values()]),
        },
    }


async def run_locomo(
    adapter: MemoryAdapter,
    options: SuiteRunOptions,
    *,
    context: ContextMode = "memory",
    captions: bool = True,
    primary_judge_only: bool = False,
    answer_llm: Any = None,
    judge_llm: Any = None,
    second_judge_llm: Any = None,
) -> dict[str, Any]:
    if options.data_file is None or not options.data_file.exists():
        raise FileNotFoundError(
            f"LoCoMo not found at {options.data_file}; run `scripts/fetch-datasets.sh locomo`"
        )
    if context == "memory" and not captions:
        raise ValueError("captions can be left out of the full context only")
    conversations = load_locomo(options.data_file)
    selected = select_questions(conversations, options.limit)

    run_dir = options.run_dir
    extra_spec: dict[str, Any] = {
        "context": context,
        "captions": captions,
        "scored_categories": list(SCORED_CATEGORIES),
        "prompts_sha256": {
            name: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for name, text in (
                ("judge", JUDGE_PROMPT),
                ("memory_answer", MEMORY_ANSWER_PROMPT),
                ("full_context_system", FULL_CONTEXT_SYSTEM),
                ("full_context", FULL_CONTEXT_PROMPT),
            )
        },
    }
    memory_from = options.memory_from
    if memory_from is not None:
        if context != "memory":
            raise ValueError("--memory-from needs a memory context")
        extra_spec["memory_from"] = memory_source(
            memory_from,
            {
                "suite": options.suite,
                "adapter": options.adapter_name,
                "adapter_fingerprint": dict(options.adapter_fingerprint),
                "data_sha256": _sha256_path(options.data_file),
                "limit": options.limit,
                "seed": options.seed,
            },
            same=("suite", "adapter", "adapter_fingerprint", "data_sha256", "limit", "seed"),
        )
    run_nonce = ensure_run_manifest(run_dir, options, extra_spec=extra_spec)
    memory_dir = memory_from or run_dir
    owner_nonce = extra_spec["memory_from"]["run_nonce"] if memory_from is not None else run_nonce
    handles_dir = memory_dir / "handles"
    owners_dir = memory_dir / "owners"
    consolidation_spend = (
        ConsolidationSpend(run_dir, adapter) if context == "memory" and memory_from is None else None
    )

    answers_path = run_dir / "answers.jsonl"
    judged_paths = (run_dir / "judged.jsonl", run_dir / "judged_secondary.jsonl")
    raw_paths = tuple(run_dir / name for name in JUDGE_RAW_FILES)
    answers = {r["qid"]: r for r in load_jsonl(answers_path)}
    verdicts = [{r["qid"]: r for r in load_jsonl(path)} for path in judged_paths]

    owns_http = answer_llm is None or judge_llm is None or (
        options.second_judge_model and second_judge_llm is None
    )
    http = httpx.AsyncClient(timeout=240.0) if owns_http else None
    try:
        if options.through != "ingest":
            if answer_llm is None and any(q.qid not in answers for _, q in selected):
                answer_llm = _chat_client(options.answer_model, http)
            if options.through == "judge":
                if judge_llm is None and any(q.qid not in verdicts[0] for _, q in selected):
                    judge_llm = _chat_client(options.judge_model, http)
                if (
                    not primary_judge_only
                    and options.second_judge_model
                    and second_judge_llm is None
                    and any(q.qid not in verdicts[1] for _, q in selected)
                ):
                    second_judge_llm = _chat_client(options.second_judge_model, http)
        judges = (
            (options.judge_model, judge_llm, verdicts[0], judged_paths[0], raw_paths[0]),
            (options.second_judge_model, second_judge_llm, verdicts[1], judged_paths[1], raw_paths[1]),
        )
        llm_sem = asyncio.Semaphore(options.llm_concurrency)
        question_sem = asyncio.Semaphore(max(1, options.case_concurrency))
        write_lock = asyncio.Lock()
        handle_maps: dict[str, dict[str, str]] = {}  # sample_id -> handle -> dia_id

        def owner_of(conversation: Conversation) -> str:
            return suite_owner_id("locomo", adapter.name, conversation.sample_id, run_nonce=owner_nonce)

        async def ingest(conversation: Conversation) -> None:
            owner = owner_of(conversation)
            handle_file = handles_dir / f"{conversation.sample_id}.json"
            owner_file = owners_dir / f"{conversation.sample_id}.json"
            if handle_file.exists():
                handle_maps[conversation.sample_id] = json.loads(handle_file.read_text())
                token = json.loads(owner_file.read_text())["token"] if owner_file.exists() else None
                adapter.reopen_owner(owner, token)
                return
            if consolidation_spend is None:
                raise RuntimeError(
                    f"{memory_dir} holds no ingested memory for {conversation.sample_id}; "
                    "finish that run first"
                )
            await adapter.reset_owner(owner)
            other = {conversation.speaker_a: conversation.speaker_b,
                     conversation.speaker_b: conversation.speaker_a}
            handle_map: dict[str, str] = {}
            for turn in conversation.turns:
                handle = await adapter.ingest(
                    owner,
                    TurnRecord(
                        record_id=f"{conversation.sample_id}/{turn.dia_id}",
                        title=f"{turn.speaker} to {other[turn.speaker]}",
                        text=turn.body,
                        date=turn.record_date,
                        metadata={"session_id": f"session_{turn.session}", "date": turn.record_date},
                    ),
                )
                handle_map[handle] = turn.dia_id
            await adapter.wait_indexed(owner)
            consolidated = await adapter.consolidate(owner, on_call=consolidation_spend.record)
            if consolidated:
                await adapter.wait_indexed(owner)
                async with write_lock:
                    append_jsonl(
                        run_dir / "consolidate_stats.jsonl",
                        {"case_id": conversation.sample_id, **consolidated},
                    )
            token = adapter.owner_token(owner)
            if token is not None:
                write_json_atomic(owner_file, {"token": token})
            write_json_atomic(handle_file, handle_map)
            handle_maps[conversation.sample_id] = handle_map

        async def answer(conversation: Conversation, question: Question) -> None:
            row: dict[str, Any] = {
                "qid": question.qid,
                "sample_id": conversation.sample_id,
                "category": question.category,
                "context": context,
            }
            system = None
            if context == "memory":
                handle_map = handle_maps[conversation.sample_id]
                t0 = time.monotonic()
                hits = await adapter.search(
                    owner_of(conversation), question.question[:MAX_QUERY_CHARS], limit=options.k
                )
                row["search_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
                unknown = [h.memory_id for h in hits if h.memory_id not in handle_map]
                if unknown:
                    raise RuntimeError(
                        f"{question.qid}: search returned {len(unknown)} memories that are not "
                        "ingested turns; this suite shows the reader Facts only"
                    )
                row["retrieved"] = [
                    {
                        "rank": rank,
                        "handle": h.memory_id,
                        "dia_id": handle_map[h.memory_id],
                        "score": h.score,
                        "lane": h.metadata.get("lane", "fact"),
                    }
                    for rank, h in enumerate(hits)
                ]
                shown = list(dict.fromkeys(handle_map[h.memory_id] for h in hits))
                row["context_dia_ids"] = shown
                prompt = memory_prompt(conversation, question, [conversation.turn(d) for d in shown])
            else:
                system = FULL_CONTEXT_SYSTEM
                prompt = full_context_prompt(conversation, question, captions=captions)
            async with llm_sem:
                t1 = time.monotonic()
                hypothesis = await chat_with_optional_system(
                    answer_llm, options.answer_model, prompt, max_tokens=1024, system=system
                )
                row["answer_ms"] = round((time.monotonic() - t1) * 1000.0, 1)
            row["hypothesis"] = hypothesis.strip()
            row["prompt_chars"] = len(prompt) + len(system or "")
            row["prompt_sha256"] = hashlib.sha256(((system or "") + prompt).encode("utf-8")).hexdigest()
            async with write_lock:
                append_jsonl(answers_path, row)
                answers[question.qid] = row

        async def judge(question: Question) -> None:
            prompt = JUDGE_PROMPT.format(
                question=question.question,
                gold_answer=question.answer,
                generated_answer=answers[question.qid]["hypothesis"],
            )
            for model, llm, done, path, raw_path in judges:
                if not model or llm is None or question.qid in done:
                    continue
                async with llm_sem:
                    raw = (await llm.chat(model, prompt, max_tokens=300)).strip()
                label = parse_judge_label(raw)
                entry = {
                    "qid": question.qid,
                    "category": question.category,
                    "judge_model": model,
                    "label": label,
                    "malformed": label is None,
                    "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                }
                async with write_lock:
                    append_jsonl(path, entry)
                    append_jsonl(raw_path, {"qid": question.qid, "raw": raw})
                    done[question.qid] = entry

        async def one(conversation: Conversation, question: Question) -> None:
            async with question_sem:
                if question.qid not in answers:
                    await answer(conversation, question)
                if options.through == "judge":
                    await judge(question)

        ledgers = (
            (UsageLedger(run_dir / "answer_usage.json"), answer_llm),
            (UsageLedger(run_dir / "judge_usage.json"), judge_llm),
            (UsageLedger(run_dir / "judge_secondary_usage.json"), second_judge_llm),
        )
        try:
            if context == "memory":
                # One conversation at a time: a consolidating adapter reads its Facts in ingest order.
                for conversation in dict.fromkeys(c for c, _ in selected):
                    await ingest(conversation)
            if options.through != "ingest":
                await asyncio.gather(*(one(c, q) for c, q in selected))
        finally:
            for ledger, client in ledgers:
                ledger.record(client)
        if consolidation_spend is not None:
            consolidation_spend.record()
    finally:
        if http is not None:
            await http.aclose()

    if options.through != "judge" or primary_judge_only:
        return {
            "suite": "locomo",
            "adapter": adapter.name,
            "through": "primary-judge" if primary_judge_only else options.through,
            "questions": len(selected),
            "answers": len(answers),
            "judged_primary": len(verdicts[0]),
            "judged_secondary": len(verdicts[1]),
        }
    report = build_report(run_dir, selected)
    report["options"] = options.to_dict()
    write_json_atomic(run_dir / "report.json", report, indent=2)
    with (run_dir / "scores.jsonl").open("w", encoding="utf-8") as fh:
        for row in score_rows(selected, answers, verdicts[0], verdicts[1]):
            fh.write(json.dumps(row) + "\n")
    (run_dir / "report.md").write_text(_render(report), encoding="utf-8")
    return report


__all__ = [
    "CATEGORY_NAMES",
    "SCORED_CATEGORIES",
    "Conversation",
    "Question",
    "Turn",
    "aggregate",
    "build_report",
    "full_context_prompt",
    "load_locomo",
    "memory_prompt",
    "parse_judge_label",
    "run_locomo",
    "score_rows",
    "select_questions",
]
