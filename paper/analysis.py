"""Recompute the paper's comparisons from question-level records."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import comb, fsum
from pathlib import Path
import csv
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def index(path, key):
    records = {}
    for row in rows(path):
        q = row[key]
        if q in records:
            raise ValueError(f"{path}: duplicate {q}")
        records[q] = row
    return records


def check(context, actual, expected):
    if actual != expected:
        raise ValueError(f"{context}: calculated {actual!r}, expected {expected!r}")


def paired(left, right, ids):
    """Two-sided exact McNemar test and percentile interval on paired differences."""
    ids = sorted(ids)
    if not ids:
        raise ValueError("empty comparison")
    diff = np.array([int(left[q]) - int(right[q]) for q in ids])
    b, c = int((diff > 0).sum()), int((diff < 0).sum())
    p = min(1.0, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2**(b + c))
    rng = np.random.default_rng(26)
    # Batching keeps the peak allocation small and preserves the draw order.
    means = [diff[rng.integers(len(ids), size=(500, len(ids)))].mean(axis=1) for _ in range(20)]
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return dict(n=len(ids), left_total=sum(left[q] for q in ids),
                right_total=sum(right[q] for q in ids), left_only=b, right_only=c,
                difference=float(diff.mean()), interval95=[float(lo), float(hi)], p_mcnemar=p)


def sign_flip(left, right, ids):
    """Flip a conversation's entire net change together, including tied conversations."""
    net = defaultdict(int)
    for q in ids:
        net[q.split("/")[0]] += int(left[q]) - int(right[q])
    observed = abs(sum(net.values()))
    extreme = sum(abs(sum(s * d for s, d in zip(signs, net.values()))) >= observed
                  for signs in product((-1, 1), repeat=len(net)))
    return extreme / 2**len(net)


@dataclass
class Run:
    scores: dict
    categories: dict
    codex: dict
    haiku: dict
    evidence: dict
    ledger: dict


def load_run(path, labels):
    lme = path.parent.name == "longmemeval"
    key, cat = ("question_id", "question_type") if lme else ("qid", "category")
    report = read(path / "report.json")
    receipt = read(path / "receipt.json")
    scores = index(path / "scores.jsonl", key)
    categories = {q: r[cat] for q, r in scores.items()}
    check(path.name, len(scores), 500 if lme else 1540)
    if lme:
        check(path.name, sorted(scores), sorted(labels))
        evidence = {q: all(hit in scores[q]["shown"] for hit in r["answer_rounds"])
                    for q, r in labels.items() if r["answer_rounds"] is not None}
    else:
        evidence = {q: r["evidence_complete"] for q, r in scores.items() if "evidence_complete" in r}
        check("LoCoMo IDs", set(labels) ^ set(scores), set())
        if path.name.startswith("fullctx"):
            check(path.name, len(evidence), 0)
        else:
            for q, label in labels.items():
                n = label["resolved"]
                check(q, q in evidence, n > 0)
                if n:
                    fraction = scores[q]["evidence_recall"]
                    if not (0 <= fraction <= 1) or abs(n*fraction-round(n*fraction)) > 1e-9:
                        raise ValueError(f"{q}: invalid coverage of {n} turns")
                    check(q, evidence[q], fraction == 1)
    ledger = {}
    values = {}
    valid = set(scores)
    for name, suffix, model in [("codex", "", "judge_model"), ("haiku", "_secondary", "second_judge_model")]:
        judgments = index(path / f"judged{suffix}.jsonl", key)
        check(f"{path.name} {name} IDs", set(judgments) ^ set(scores), set())
        for q, r in judgments.items():
            check(q, r[cat], categories[q])
            check(q, r["judge_model"], receipt["spec"][model])
            if r["label"] is not None and type(r["label"]) is not bool:
                raise ValueError(f"{q}: invalid label")
            check(q, r["malformed"], r["label"] is None)
            if r["malformed"]:
                valid.discard(q)
            if not lme:
                check(q, scores[q]["j" + suffix], int(r["label"] is True))
                check(q, scores[q]["j" + suffix + "_malformed"], r["malformed"])
        values[name] = v = {q: r["label"] is True for q, r in judgments.items()}
        micro = sum(v.values()) / len(v)
        groups = defaultdict(list)
        for q in v:
            groups[categories[q]].append(v[q])
        by_type = {str(k): sum(x) / len(x) for k, x in groups.items()}
        macro = fsum(by_type.values()) / len(groups)
        if lme:
            ref = report["qa"] if not suffix else report["qa"]["secondary"]
            expected = ref["overall_accuracy"]
            for k, acc in by_type.items():
                check(k, round(acc, 4), ref["per_type"][k]["accuracy"])
        else:
            expected = report["scores"]["overall_micro"]["j" + suffix]
            for k, acc in by_type.items():
                check(k, round(acc, 4), report["scores"]["by_category"][k]["j" + suffix])
        check(f"{path.name} {name} micro", round(micro, 4), expected)
        ledger[name] = dict(correct=sum(v.values()), micro=micro, macro=macro, per_type=by_type,
                            malformed=sum(r["malformed"] for r in judgments.values()))
    a, b = values.values()
    n = len(valid)
    observed = sum(a[q] == b[q] for q in valid) / n
    x, y = sum(a[q] for q in valid) / n, sum(b[q] for q in valid) / n
    chance = x*y + (1-x)*(1-y)
    ledger["kappa"] = (observed-chance)/(1-chance)
    agreement = report["qa"]["agreement"] if lme else report["judge_agreement"]
    check(path.name, round(ledger["kappa"], 4), agreement["cohen_kappa"])
    usage = receipt["usage"]["answer_usage"].values()
    ledger["calls"] = sum(x["calls"] for x in usage)
    ledger["prompt_tokens"] = sum(x["prompt_tokens"] for x in usage) / ledger["calls"]
    if "consolidation" in receipt["usage"]:
        spend = receipt["usage"]["consolidation"]
        derived = index(path / "consolidation.jsonl", "case_id")
        check("consolidated cases", len(derived), 500 if lme else 10)
        totals = {k: sum(r[k] for r in derived.values()) for k in ("abstractions", "perspectives", "refused")}
        check("derivations", totals, dict(abstractions=27962 if lme else 282,
                                          perspectives=500 if lme else 10, refused=0))
        cost = (spend["prompt_tokens"] * 0.1 + spend["completion_tokens"] * 0.5) / 1e6
        check("estimated list cost", round(cost, 2), round(spend["estimated_cost_usd"], 2))
        ledger["consolidation"] = {**totals, **spend}
    if not lme:
        check(path.name, round(ledger["prompt_tokens"], 1), report["mean_prompt_tokens"])
        for k in ("f1_locomo", "f1_mem0", "bleu1_mem0"):
            check(k, round(fsum(r[k] for r in scores.values()) / len(scores), 4), report["scores"]["overall_micro"][k])
    return Run(scores, categories, a, b, evidence, ledger)


class Study:
    def __init__(self, suite):
        self.suite = suite
        root = RESULTS / suite
        lme = suite == "longmemeval"
        labels = index(root / "evidence.jsonl", "question_id" if lme else "qid")
        self.runs = {p.parent.name: load_run(p.parent, labels) for p in sorted(root.glob("*/receipt.json"))}
        check(suite, len(self.runs), 6 if lme else 9)
        raw = self.runs["raw-haiku"]
        for name, run in self.runs.items():
            if raw.categories != run.categories:
                raise ValueError(f"{name}: category or ID mismatch")
        self.groups = {"all": set(raw.scores)}
        if lme:
            self.groups["strict"] = {q for q, r in labels.items() if r["held_out"] and not r["tuning"]}
            self.groups["strict-unshared"] = {q for q in self.groups["strict"] if not labels[q]["shared_transcript"]}
            self.groups["eligible"] = set(raw.evidence)
            self.groups["strict-evidence"] = self.groups["strict"] & self.groups["eligible"]
            self.groups["multi-session"] = {q for q, k in raw.categories.items() if k == "multi-session"}
        else:
            self.groups["multi-hop"] = {q for q, k in raw.categories.items() if k == 1}
            self.groups["complete"] = {q for q, v in raw.evidence.items() if v}
            self.groups["complement"] = self.groups["all"] - self.groups["complete"]
        for arm in ("raw", "raw-k26", "fap"):
            h, s = (self.runs[f"{arm}-{reader}"] for reader in ("haiku", "sonnet"))
            if h.evidence != s.evidence:
                raise ValueError(f"{arm}: evidence changed with reader")
            if lme:
                for q in raw.scores:
                    check(f"{arm} {q}", h.scores[q]["shown"], s.scores[q]["shown"])

    def contrast(self, left, right, group, measure):
        a = getattr(self.runs[left], measure)
        b = getattr(self.runs[right], measure)
        ids = self.groups[group]
        stats = paired(a, b, ids)
        if self.suite == "locomo":
            stats["p_conversation"] = sign_flip(a, b, ids)
        return stats


def table7(studies):
    """Use the first five columns as the design, check the rest at printed precision."""
    with (ROOT / "paper/table7.csv").open() as file:
        for row in csv.DictReader(file):
            design = {k: row[k] for k in ("left", "right", "group", "measure")}
            stats = studies[row["suite"]].contrast(**design)
            result = dict(suite=row["suite"], **design, **stats)
            points = [100 * x for x in [stats["difference"], *stats["interval95"]]]
            for key, v in zip(("delta_pts", "low_pts", "high_pts"), points):
                check(f"{design} {key}", round(v, 2), float(row[key]))
            for key in ("n", "left_total", "right_total", "left_only", "right_only"):
                check(f"{design} {key}", stats[key], int(row[key]))
            for key in ("p_mcnemar", "p_conversation"):
                if row[key]:
                    precision = ".1e" if "e" in row[key] else ".4f"
                    check(f"{design} {key}", float(format(stats[key], precision)), float(row[key]))
            yield result
