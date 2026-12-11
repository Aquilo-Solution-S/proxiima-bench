"""Second implementation of every LoCoMo aggregate, from the run's raw files.

Written from the definitions in `suites/locomo_metrics.py`'s docstring and
the two upstream scripts, sharing no code with the suite: it reads the
dataset, `answers.jsonl` and the two verdict files itself, recomputes each
answer's F1 (both definitions) and BLEU-1, every mean and interval, the
judges' agreement, the prompt sizes and the latencies, and compares them
with `report.json`. A run whose report it does not reproduce is not
publishable.
"""

from __future__ import annotations

import json
import math
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

import nltk
import regex
from nltk.stem import PorterStemmer

_NLTK_DATA = Path(__file__).resolve().parents[3] / "data" / "nltk_data"
if str(_NLTK_DATA) not in nltk.data.path:
    nltk.data.path.insert(0, str(_NLTK_DATA))

_SCORED = (1, 2, 3, 4)
_METRICS = ("f1_mem0", "bleu1_mem0", "f1_locomo")
_SEPARATORS = str.maketrans({".": " ", ",": " ", "!": " ", "?": " "})
_PUNCT = str.maketrans("", "", string.punctuation)
_stem = PorterStemmer().stem


def _gold(data_file: Path) -> list[dict[str, dict[str, Any]]]:
    """Per conversation: qid -> category, answer and resolvable evidence, scored categories only.
    Each conversation's count of unscored (category 5) questions is under the key `""`."""
    per_conversation: list[dict[str, dict[str, Any]]] = []
    for sample in json.loads(data_file.read_text(encoding="utf-8")):
        out: dict[str, dict[str, Any]] = {}
        per_conversation.append(out)
        out[""] = {"unscored": len([qa for qa in sample["qa"] if int(qa["category"]) not in _SCORED])}
        conversation = sample["conversation"]
        turn_ids = {
            turn["dia_id"]
            for key, value in conversation.items()
            if re.fullmatch(r"session_\d+", key)
            for turn in value
        }
        for position, qa in enumerate(sample["qa"]):
            if int(qa["category"]) not in _SCORED:
                continue
            entries = [str(e) for e in qa.get("evidence") or []]
            named = [d for entry in entries for d in re.findall(r"D\d+:\d+", entry)]
            out[f"{sample['sample_id']}/q{position:03d}"] = {
                "category": int(qa["category"]),
                "answer": str(qa["answer"]),
                "evidence": sorted({d for d in named if d in turn_ids}),
                # Entries that name no turn at all, and named turns the conversation does not have.
                "unresolved": len([e for e in entries if not re.search(r"D\d+:\d+", e)])
                + len([d for d in named if d not in turn_ids]),
            }
    return per_conversation


def _selected(per_conversation: list[dict[str, dict[str, Any]]], limit: int | None) -> list[str]:
    """The ids a run with this `limit` is meant to answer: all of them, or a
    pilot's first `limit` of the first conversation, one category after the other."""
    if not limit:
        return [qid for conversation in per_conversation for qid in conversation if qid]
    queues = [
        [qid for qid, g in per_conversation[0].items() if qid and g["category"] == category]
        for category in _SCORED
    ]
    picked: list[str] = []
    for depth in range(max(len(q) for q in queues)):
        picked += [q[depth] for q in queues if depth < len(q)]
    return picked[:limit]


def _wilson(successes: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z2 = 1.959964**2
    p = successes / n
    denominator = 1 + z2 / n
    middle = (p + z2 / (2 * n)) / denominator
    spread = math.sqrt(z2 * (p * (1 - p) / n + z2 / (4 * n * n))) / denominator
    return [round(middle - spread, 4), round(middle + spread, 4)]


def _agreement(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any] | None:
    """Exact agreement and Cohen's kappa over answers both judges gave a well-formed verdict."""
    pairs = [(first[q], second[q]) for q in first if q in second
             and first[q] is not None and second[q] is not None]
    if not pairs:
        return None
    n = len(pairs)
    table = Counter(pairs)
    observed = (table[True, True] + table[False, False]) / n
    yes_1 = (table[True, True] + table[True, False]) / n
    yes_2 = (table[True, True] + table[False, True]) / n
    expected = yes_1 * yes_2 + (1 - yes_1) * (1 - yes_2)
    return {
        "shared_n": n,
        "exact_agreement": round(observed, 4),
        "cohen_kappa": None if expected >= 1.0 - 1e-12 else round((observed - expected) / (1 - expected), 4),
        "both_yes": table[True, True],
        "primary_only_yes": table[True, False],
        "secondary_only_yes": table[False, True],
        "both_no": table[False, False],
    }


def _nearest_rank(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return round(ordered[max(1, math.ceil(share * len(ordered))) - 1], 3)


def _latency(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    return {
        "count": len(values),
        "p50_ms": _nearest_rank(values, 0.50),
        "p95_ms": _nearest_rank(values, 0.95),
        "mean_ms": round(math.fsum(values) / len(values), 3),
    }


def _f1_sets(prediction: str, reference: str) -> float:
    if not prediction or not reference:
        return 0.0
    a = set(prediction.strip().lower().translate(_SEPARATORS).split())
    b = set(reference.strip().lower().translate(_SEPARATORS).split())
    shared = len(a & b)
    if not a or not b or shared == 0:
        return 0.0
    return 2 * shared / (len(a) + len(b))  # harmonic mean of shared/|a| and shared/|b|


def _bleu1(prediction: str, reference: str) -> float:
    hyp = nltk.word_tokenize(prediction.lower())
    ref = nltk.word_tokenize(reference.lower())
    if not hyp:
        return 0.0
    matches = sum((Counter(hyp) & Counter(ref)).values())
    if matches == 0:
        return 0.0
    brevity = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / len(hyp))
    return brevity * matches / len(hyp)


def _stems(text: str) -> Counter[str]:
    # `regex`, not `re`: the definition is upstream's, whose `\b` keeps a combining mark in the word.
    cleaned = regex.sub(r"\b(a|an|the|and)\b", " ", text.replace(",", "").lower().translate(_PUNCT))
    return Counter(_stem(w) for w in cleaned.split())


def _f1_stems(prediction: str, reference: str) -> float:
    p, r = _stems(prediction), _stems(reference)
    shared = sum((p & r).values())
    if shared == 0:
        return 0.0
    return 2 * shared / (sum(p.values()) + sum(r.values()))


def _f1_locomo(prediction: str, reference: str, category: int) -> float:
    if category == 1:
        parts = [x.strip() for x in prediction.split(",")]
        golds = [x.strip() for x in reference.split(",")]
        return math.fsum(max(_f1_stems(p, g) for p in parts) for g in golds) / len(golds)
    if category == 3:
        reference = reference.split(";")[0].strip()
    return _f1_stems(prediction, reference)


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _avg(values: list[float]) -> float | None:
    return round(math.fsum(values) / len(values), 4) if values else None


def recompute(run_dir: Path, data_file: Path) -> dict[str, Any]:
    """Every number of the report, recomputed; raises on an id the run was not meant to answer."""
    per_conversation = _gold(data_file)
    gold = {qid: g for conversation in per_conversation for qid, g in conversation.items() if qid}
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    answers = _read(run_dir / "answers.jsonl")
    ids = [a["qid"] for a in answers]
    if len(ids) != len(set(ids)):
        raise ValueError("answers.jsonl answers a question twice")
    selected = _selected(per_conversation, manifest["spec"].get("limit"))
    unknown = sorted(set(ids) - set(selected))
    if unknown:
        raise ValueError(f"answers.jsonl holds ids this run was not meant to answer: {unknown[:3]}")
    verdict_files = {"j": _read(run_dir / "judged.jsonl"), "j_secondary": _read(run_dir / "judged_secondary.jsonl")}
    verdicts: dict[str, dict[str, Any]] = {}
    for key, rows in verdict_files.items():
        verdicts[key] = {r["qid"]: r["label"] for r in rows}
        if len(verdicts[key]) != len(rows) or set(verdicts[key]) - set(ids):
            raise ValueError(f"{key}: a verdict is repeated or has no answer")
        if rows and set(verdicts[key]) != set(selected):
            raise ValueError(f"{key}: {len(rows)} verdicts for {len(selected)} selected questions")
    if set(ids) != set(selected) or not verdict_files["j"]:
        raise ValueError(f"{len(ids)} answers and {len(verdict_files['j'])} verdicts for {len(selected)} selected questions")

    rows = []
    for a in answers:
        g = gold[a["qid"]]
        row: dict[str, Any] = {
            "category": g["category"],
            "f1_mem0": _f1_sets(a["hypothesis"], g["answer"]),
            "bleu1_mem0": _bleu1(a["hypothesis"], g["answer"]),
            "f1_locomo": _f1_locomo(a["hypothesis"], g["answer"], g["category"]),
        }
        if a.get("context") == "memory" and g["evidence"]:
            shown = set(a.get("context_dia_ids") or [])
            found = len([d for d in g["evidence"] if d in shown])
            row["evidence_recall"] = found / len(g["evidence"])
            row["evidence_complete"] = found == len(g["evidence"])
        for key in verdicts:
            if a["qid"] in verdicts[key]:
                row[key] = verdicts[key][a["qid"]]
        rows.append(row)

    def block(part: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(part)}
        for metric in (*_METRICS, "evidence_recall"):
            out[metric] = _avg([r[metric] for r in part if metric in r])
        complete = [r["evidence_complete"] for r in part if "evidence_complete" in r]
        out["evidence_complete"] = _avg([float(c) for c in complete])
        out["evidence_n"] = len(complete)
        for key in verdicts:
            have = [r[key] for r in part if key in r]
            out[key] = _avg([1.0 if label is True else 0.0 for label in have])
            out[f"{key}_n"] = len(have)
            out[f"{key}_malformed"] = sum(1 for label in have if label is None)
            out[f"{key}_wilson95"] = _wilson(sum(1 for label in have if label is True), len(have))
        return out

    by_category = {str(c): block([r for r in rows if r["category"] == c]) for c in _SCORED}
    macro = {}
    for metric in (*_METRICS, "j", "j_secondary"):
        per = [by_category[str(c)][metric] for c in _SCORED]
        macro[metric] = None if any(v is None for v in per) else round(math.fsum(per) / len(per), 4)

    mean_tokens = None
    usage_path = run_dir / "answer_usage.json"
    if usage_path.exists():
        models = [v for v in json.loads(usage_path.read_text(encoding="utf-8")).values()
                  if isinstance(v, dict) and "calls" in v]
        calls = sum(m["calls"] for m in models)
        if calls:
            mean_tokens = round(sum(m.get("prompt_tokens", 0) for m in models) / calls, 1)
    batch = str(manifest["spec"]["answer_model"]).startswith("batch:")
    return {
        "counts": {
            "selected": len(selected),
            "answers": len(answers),
            "judged": len(verdict_files["j"]),
            "judged_secondary": len(verdict_files["j_secondary"]),
            "adversarial_excluded": sum(
                c[""]["unscored"] for c in per_conversation if any(qid in c for qid in selected)),
            "evidence_entries_unresolved": sum(gold[qid]["unresolved"] for qid in selected),
        },
        "scores": {"by_category": by_category, "overall_micro": block(rows), "overall_macro": macro},
        "judge_agreement": _agreement(verdicts["j"], verdicts["j_secondary"]) if verdicts["j_secondary"] else None,
        "mean_prompt_tokens": mean_tokens,
        "mean_prompt_chars": _avg([float(a["prompt_chars"]) for a in answers]),
        "latency_ms": {
            "search": _latency([a["search_ms"] for a in answers if a.get("search_ms") is not None]),
            "answer": None if batch else _latency([a["answer_ms"] for a in answers]),
        },
    }


def compare(report: dict[str, Any], second: dict[str, Any]) -> list[str]:
    """Every number of `second` that `report` does not hold identically."""
    problems: list[str] = []

    def walk(path: str, mine: Any, theirs: Any) -> None:
        if isinstance(mine, dict):
            for key, value in mine.items():
                if not isinstance(theirs, dict) or key not in theirs:
                    problems.append(f"{path}.{key}: missing from report.json")
                else:
                    walk(f"{path}.{key}", value, theirs[key])
        elif mine != theirs:
            problems.append(f"{path}: report.json {theirs!r}, recomputed {mine!r}")

    for section, mine in second.items():
        walk(section, mine, report.get(section))
    return problems


def verify_run(run_dir: Path, data_file: Path) -> list[str]:
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    try:
        second = recompute(run_dir, data_file)
    except ValueError as err:  # an incomplete or inconsistent run has no report to reproduce
        return [str(err)]
    return compare(report, second)
