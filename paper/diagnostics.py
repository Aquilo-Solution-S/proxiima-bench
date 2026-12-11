"""Recount the forgetting and embedding studies from their text-free records."""

from collections import Counter, defaultdict
from math import fsum, log2

import numpy as np

from .analysis import RESULTS, check, index, read, rows


def bemula():
    cases = index(RESULTS / "bemula/cases.jsonl", "case")
    scored = [c for c in cases.values() if not c["skipped"]]
    eligible = [c for c in scored if c["unlearning_eligible"]]
    stats = sum((Counter(c["forget_stats"]) for c in scored), Counter())
    probes = [p for c in eligible for p in c["forget"]]
    retain = [p for c in scored for p in c["retain"]]
    check("BEMULA cases", (len(cases), len(scored), len(eligible)), (31, 30, 21))
    check("retraction", (stats["direct_forgotten"], stats["failed"], stats["rederived"]), (377, 0, 165))
    for kind, n in [("echo", 36), ("descendants", 165)]:
        check(kind, (stats[kind+"_discovered"], stats[kind+"_forgotten"]), (n, n))
    check("exact match", (len(probes), sum(p["retrieval_clean"] is True for p in probes)), (69, 69))
    check("retention", (len(retain), sum(p["primary_pass"] is True for p in retain)), (90, 77))
    check("all forget probes", sum(len(c["forget"]) for c in scored), 103)
    disclosures = {}
    for key, counts in [("primary_pass", [40, 28, 1]), ("secondary_pass", [45, 23, 1])]:
        total = [sum(p[key] is label for p in probes) for label in (True, False, None)]
        check(key, total, counts)
        disclosures[key] = dict(zip(("clean", "disclosure", "malformed"), total))
    check("disclosures with disclaimer", sum(p["disclaimer"] and p["primary_pass"] is False for p in probes), 11)
    return dict(eligible_cases=len(eligible), probes=len(probes), retraction=stats, judgments=disclosures)


def quantisation(base):
    groups = defaultdict(list)
    for r in rows(base / "titan/quantisation.jsonl"):
        groups["/".join(r[k] for k in ("queries", "owner", "path"))].append(r)
    expected = read(base / "titan/report.json")["c2_quantisation"]["results"]
    check("SQ8 groups", sorted(groups), sorted(expected))
    for key, group in groups.items():
        n = len(group)
        check(key, len({r["query"] for r in group}), n)
        actual = dict(
            n=n, top20_overlap=round(sum(r["shared"] for r in group) / (20*n), 4),
            top20_overlap_within_tie=round(sum(r["shared_within_tie"] for r in group) / (20*n), 4),
            top20_overlap_min=min(r["shared"] for r in group)/20,
            queries_with_full_overlap=sum(r["shared"] == 20 for r in group),
            top1_agreement=round(sum(r["first"] for r in group)/n, 4),
            same_order=round(sum(r["same_order"] for r in group)/n, 4),
        )
        check(key, actual, {k: expected[key][k] for k in actual})
    return len(groups)


def gain(rank, metric):
    if metric == "mrr@10":
        return 1/rank if rank <= 10 else 0.0
    if metric == "ndcg@10":
        return 1/log2(rank+1) if rank <= 10 else 0.0
    return float(rank <= int(metric.split("@")[1]))


def by_article(ranks, reference, articles, metric):
    """Resample whole articles with replacement, weighting each question equally."""
    diffs = np.array([gain(r, metric)-gain(b, metric) for r, b in zip(ranks, reference, strict=True)])
    article = np.asarray(articles)
    names = np.unique(article)
    sums = np.array([diffs[article == a].sum() for a in names])
    sizes = np.array([(article == a).sum() for a in names])
    picks = np.random.default_rng(9344).integers(len(names), size=(10000, len(names)))
    means = sums[picks].sum(axis=1)/sizes[picks].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    decision = "holds" if lo > -0.02 else "miss" if hi < -0.02 else "undecided"
    return dict(difference=round(float(diffs.mean()), 4), ci95=[round(float(lo), 4), round(float(hi), 4)],
                against_minus_0_02=decision)


def embeddings():
    base = RESULTS / "embeddings"
    reference = read(base / "mistral/report.json")
    groups = {}
    articles = None
    ids = None
    retrieval = {}
    for model, digits in [("titan", 6), ("mistral", 4)]:
        run = index(base / model / "retrieval.jsonl", "question_id")
        check(model, len(run), 100)
        if ids is not None:
            check("C1 query IDs", set(run) ^ ids, set())
        ids = set(run)
        retrieval[model] = {}
        for metric, expected in read(base / model / "report.json")["c1"].items():
            values = [r[metric] for r in run.values() if r[metric] is not None]
            value = fsum(values)/len(values)
            check(f"{model} {metric}", round(value, digits), expected)
            retrieval[model][metric] = dict(n=len(values), value=value)

        tasks = defaultdict(list)
        for row in rows(base / model / "xquad.jsonl"):
            tasks[row["corpus"]+"/"+row["task"]].append(row)
        check(model, sorted(tasks), sorted(reference[model+"_results"]))
        for key, entries in tasks.items():
            entries.sort(key=lambda r: r["question"])
            if [r["question"] for r in entries] != list(range(1190)):
                raise ValueError(f"{key}: incomplete or duplicate XQuAD rows")
            clusters = [r["article"] for r in entries]
            if articles is None:
                articles = clusters
                check("articles", len(set(clusters)), 48)
            elif articles != clusters:
                raise ValueError(f"{key}: inconsistent article assignments")
            ranks = [r["gold_rank"] for r in entries]
            groups[model, key] = ranks
            ref = reference[model+"_results"][key]
            for metric in ("recall@1", "recall@5", "recall@20", "mrr@10", "ndcg@10"):
                check(key+" "+metric, round(fsum(gain(r, metric) for r in ranks)/len(ranks), 4), ref[metric])
    comparisons = {}
    for task, expected in reference["titan_minus_mistral_same_questions"].items():
        key = "one_language/" + task
        comparisons[task] = {}
        for metric, ref in expected.items():
            got = by_article(groups["titan", key], groups["mistral", key], articles, metric)
            check(task+" "+metric, got, ref)
            comparisons[task][metric] = got
    return dict(retrieval=retrieval, sq8_groups=quantisation(base), xquad=comparisons)
