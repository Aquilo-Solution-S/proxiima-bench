#!/usr/bin/env python3
"""Generate all six publication-grade vector PDF (+ preview PNG) figures for
"Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a
Provenance-Typed Memory for Agent Continuity"
directly from verified benchmark artefacts under `results/`.

Usage:
    python3 paper/generate_figures.py
"""

from __future__ import annotations

from analysis import Study, paired, read, rows as records
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT = REPO / "paper" / "figures"


# Publication colorblind-safe palette (Okabe-Ito / Academic Navy-Teal-Amber-Crimson)
PALETTE = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "teal": "#0D9488",
    "amber": "#D97706",
    "crimson": "#C53030",
    "purple": "#6B46C1",
    "slate": "#475569",
    "muted": "#94A3B8",
    "bg_navy": "#EFF6FF",
    "bg_teal": "#F0FDFA",
    "bg_amber": "#FFFBEB",
    "bg_purple": "#F5F3FF",
    "grid": "#E2E8F0",
}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_json(rel: str) -> dict:
    return read(RESULTS / rel)


def load_jsonl(rel: str) -> list[dict]:
    return list(records(RESULTS / rel))


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", metadata={"CreationDate": None}, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", pad_inches=0.06, dpi=220)
    plt.close(fig)
    print(f"wrote {OUT / f'{stem}.pdf'}")


# ---------------------------------------------------------------------------
# Figure 1: The FAP+G Epistemic & Teleological Memory Architecture
# ---------------------------------------------------------------------------
def fig1_fapg_architecture() -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.45))
    ax.set_xlim(0, 12.1)
    ax.set_ylim(0, 7.15)
    ax.axis("off")

    def layer_box(x, y, w, h, title, body, fc, ec, badge, badge_color):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
        )
        ax.add_patch(p)
        bw = 2.28
        bp = mpatches.FancyBboxPatch(
            (x + w - bw - 0.14, y + h - 0.39), bw, 0.28,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=badge_color, edgecolor="none", alpha=0.93, zorder=4,
        )
        ax.add_patch(bp)
        ax.text(x + w - bw / 2 - 0.14, y + h - 0.25, badge, fontsize=6.5, fontweight="bold", color="white", va="center", ha="center", zorder=5)
        ax.text(x + 0.16, y + h - 0.25, title, fontsize=9.1, fontweight="bold", color=ec, va="center", ha="left", zorder=3)
        ax.text(x + 0.16, y + h - 0.54, body, fontsize=7.60, color="#1E293B", va="top", ha="left", linespacing=1.34, zorder=3)

    # Top bar: Short-Term Working Memory (Attention)
    p_top = mpatches.FancyBboxPatch(
        (0.25, 6.12), 11.60, 0.82,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#F1F5F9", edgecolor="#334155", linewidth=1.25, linestyle="--", zorder=2,
    )
    ax.add_patch(p_top)
    ax.text(6.05, 6.70, "Short-Term Working Memory  (Active Model Context)", fontsize=9.7, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=3)
    ax.text(6.05, 6.34, "The active context supports reasoning during inference and is lost when the session resets.", fontsize=7.95, color="#475569", ha="center", va="center", zorder=3)

    # Left epistemic stack: x=1.35, w=6.10 (ends at 7.45) -> generous 1.20 gap to x=8.65!
    layer_box(
        1.35, 0.22, 6.10, 1.44,
        "1. Append-Only Facts",
        "Observations preserve the record of what was said.\n"
        "Erasure is the only destructive operation.\n"
        "Retrieval combines lexical and vector ranks using RRF.",
        PALETTE["bg_navy"], PALETTE["navy"],
        badge="SUPPORTED (QA)", badge_color=PALETTE["teal"],
    )

    layer_box(
        1.35, 2.12, 6.10, 1.44,
        "2. Grounded Abstractions",
        "Revisable summaries, patterns across sessions and timelines.\n"
        r"Structural invariant: nonempty $\mathrm{origins} \subseteq F \cup A$ required" + "\n"
        "(ungrounded writes rejected at storage).",
        PALETTE["bg_amber"], PALETTE["amber"],
        badge="INDEX: NO LIFT (k=26)", badge_color=PALETTE["amber"],
    )

    layer_box(
        1.35, 4.02, 6.10, 1.44,
        "3. Attributed Perspectives",
        "A holder can revise a stance as the evidence changes.\n"
        r"core_derive ($\mathrm{origins} \subseteq A$) or core_interpret ($\mathrm{refs} \subseteq M$)." + "\n"
        "Opposing views can coexist on the same subject.",
        PALETTE["bg_purple"], PALETTE["purple"],
        badge="FUTURE WORK", badge_color=PALETTE["slate"],
    )

    # Right pillar: x=8.65, w=3.20 (ends at 11.85); generous 0.95 gap (7.70..8.65) for edge labels!
    def side_box(x, y, w, h, title, body, fc, ec, badge, badge_color):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
        )
        ax.add_patch(p)
        ax.text(x + 0.16, y + h - 0.16, title, fontsize=8.9, fontweight="bold", color=ec, va="top", ha="left", zorder=3)
        bp = mpatches.FancyBboxPatch(
            (x + 0.16, y + h - 0.68), 2.18, 0.25,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=badge_color, edgecolor="none", alpha=0.93, zorder=4,
        )
        ax.add_patch(bp)
        ax.text(x + 0.16 + 1.09, y + h - 0.555, badge, fontsize=6.5, fontweight="bold", color="white", va="center", ha="center", zorder=5)
        ax.text(x + 0.16, y + h - 0.82, body, fontsize=7.35, color="#1E293B", va="top", ha="left", linespacing=1.22, zorder=3)

    side_box(
        8.65, 2.95, 3.20, 2.51,
        "4. Hierarchical Goals",
        "Hierarchical commitments &\nsub-goals with closure guard\n(parent cannot close while a\ndirect child is Active/Paused).\n"
        r"Motivated by Perspectives" + "\n"
        r"($G \to P$) & Goal evidence" + "\n"
        r"($F \cup A$); guide Perspectives.",
        PALETTE["bg_teal"], PALETTE["teal"],
        badge="FUTURE WORK", badge_color=PALETTE["slate"],
    )

    side_box(
        8.65, 0.22, 3.20, 2.42,
        "5. Provenance Graph",
        "Conceptual model: origins,\nrefs, guided_by, motivated_by,\nderived series replaces.\nStorage exports Origin/Ref/\nRead edges; descendants\nwalk origin+read (not refs).",
        "#FEF2F2", PALETTE["crimson"],
        badge="FLOOR + SEMANTIC GAP", badge_color=PALETTE["amber"],
    )

    arrow_kw = dict(arrowstyle="-|>", lw=1.4, mutation_scale=11)

    # Arrows follow ordered formal pairs (source -> target): origins: A->F∪A, origins/refs: P->A/M, guided_by: P->G
    ax.annotate("", xy=(3.65, 1.66), xytext=(3.65, 2.12), arrowprops=dict(**arrow_kw, color=PALETTE["navy"]))
    ax.text(3.82, 1.89, r"origins: $A \to F \cup A$ (nonempty)", fontsize=7.5, color=PALETTE["navy"], va="center", style="italic")

    ax.annotate("", xy=(3.65, 3.56), xytext=(3.65, 4.02), arrowprops=dict(**arrow_kw, color=PALETTE["amber"]))
    ax.text(3.82, 3.79, r"origins ($P \to A$)  or  refs ($P \to M$)", fontsize=7.5, color=PALETTE["amber"], va="center", style="italic")

    ax.annotate("", xy=(4.55, 6.12), xytext=(4.55, 5.46), arrowprops=dict(**arrow_kw, color=PALETTE["purple"], ls=":"))
    ax.text(4.72, 5.79, "synthesized / perspective context (future)", fontsize=7.6, color=PALETTE["purple"], va="center", style="italic")

    ax.plot([1.35, 0.68, 0.68], [0.94, 0.94, 5.96], color=PALETTE["blue"], lw=1.65, zorder=3)
    ax.annotate("", xy=(0.68, 6.12), xytext=(0.68, 5.86), arrowprops=dict(arrowstyle="-|>", lw=1.65, color=PALETTE["blue"], mutation_scale=12), zorder=4)
    ax.text(
        0.68, 3.55, "Direct\nverbatim\nselection\n(k = 20–50)",
        fontsize=7.3, color=PALETTE["blue"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PALETTE["blue"], lw=0.8), zorder=5,
    )

    # Bidirectional asserted-state loop between Perspectives (Box 3, x=7.45) and Goals (Box 4, x=8.65):
    # Top arrow: guided_by (P -> G); Bottom arrow: motivated_by (G -> P)
    ax.annotate("", xy=(8.65, 4.92), xytext=(7.45, 4.92), arrowprops=dict(**arrow_kw, color=PALETTE["teal"]))
    ax.text(8.05, 5.10, "guided_by", fontsize=6.7, color=PALETTE["teal"], ha="center", style="italic")

    ax.annotate("", xy=(7.45, 4.32), xytext=(8.65, 4.32), arrowprops=dict(**arrow_kw, color=PALETTE["purple"]))
    ax.text(8.05, 4.08, "motivated_by", fontsize=6.0, color=PALETTE["purple"], ha="center", style="italic")

    ax.annotate("", xy=(7.45, 0.95), xytext=(8.65, 0.95), arrowprops=dict(arrowstyle="<->", lw=1.3, color=PALETTE["crimson"]))
    ax.text(8.05, 1.15, "lineage", fontsize=7.2, color=PALETTE["crimson"], ha="center", style="italic")
    ax.annotate("", xy=(7.45, 2.75), xytext=(8.65, 2.15), arrowprops=dict(arrowstyle="<->", lw=1.15, color=PALETTE["crimson"], ls="--"))

    save_fig(fig, "fig1_fapg_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Evaluation Sensitivity Without Changing the Memory System (RQ1)
# ---------------------------------------------------------------------------
def fig2_measurement_sensitivity() -> None:
    lme_runs = [
        "longmemeval/raw-haiku",
        "longmemeval/raw-k26-haiku",
        "longmemeval/fap-haiku",
        "longmemeval/raw-sonnet",
        "longmemeval/raw-k26-sonnet",
        "longmemeval/fap-sonnet",
    ]
    locomo_runs = [
        "locomo/fullctx-text-haiku",
        "locomo/fullctx-captions-haiku",
        "locomo/raw-haiku",
        "locomo/raw-k26-haiku",
        "locomo/fap-haiku",
        "locomo/raw-k50-haiku",
        "locomo/raw-sonnet",
        "locomo/raw-k26-sonnet",
        "locomo/fap-sonnet",
    ]

    judge_shifts = []
    for r in lme_runs:
        rep = load_json(f"{r}/report.json")
        judge_shifts.append((rep["qa"]["overall_accuracy"] - rep["qa"]["secondary"]["overall_accuracy"]) * 100)
    for r in locomo_runs:
        om = load_json(f"{r}/report.json")["scores"]["overall_micro"]
        judge_shifts.append((om["j"] - om["j_secondary"]) * 100)

    reader_shifts = []
    for s_run, h_run, is_lme in [
        ("longmemeval/raw-sonnet", "longmemeval/raw-haiku", True),
        ("longmemeval/raw-k26-sonnet", "longmemeval/raw-k26-haiku", True),
        ("longmemeval/fap-sonnet", "longmemeval/fap-haiku", True),
        ("locomo/raw-sonnet", "locomo/raw-haiku", False),
        ("locomo/raw-k26-sonnet", "locomo/raw-k26-haiku", False),
        ("locomo/fap-sonnet", "locomo/fap-haiku", False),
    ]:
        sr = load_json(f"{s_run}/report.json")
        hr = load_json(f"{h_run}/report.json")
        if is_lme:
            reader_shifts.append((sr["qa"]["overall_accuracy"] - hr["qa"]["overall_accuracy"]) * 100)
            reader_shifts.append((sr["qa"]["secondary"]["overall_accuracy"] - hr["qa"]["secondary"]["overall_accuracy"]) * 100)
        else:
            reader_shifts.append((sr["scores"]["overall_micro"]["j"] - hr["scores"]["overall_micro"]["j"]) * 100)
            reader_shifts.append((sr["scores"]["overall_micro"]["j_secondary"] - hr["scores"]["overall_micro"]["j_secondary"]) * 100)

    ft = load_json("locomo/fullctx-text-haiku/report.json")["scores"]["overall_micro"]
    fc = load_json("locomo/fullctx-captions-haiku/report.json")["scores"]["overall_micro"]
    cap_shifts = [(fc["j"] - ft["j"]) * 100, (fc["j_secondary"] - ft["j_secondary"]) * 100]

    r20 = load_json("locomo/raw-haiku/report.json")["scores"]["overall_micro"]
    r50 = load_json("locomo/raw-k50-haiku/report.json")["scores"]["overall_micro"]
    k_shifts = [(r50["j"] - r20["j"]) * 100, (r50["j_secondary"] - r20["j_secondary"]) * 100]

    agg_shifts = []
    for r in lme_runs:
        for jf in ("judged.jsonl", "judged_secondary.jsonl"):
            jp = load_jsonl(f"{r}/{jf}")
            by_t: dict[str, list[int]] = {}
            for row in jp:
                by_t.setdefault(row["question_type"], []).append(int(row["label"] is True))
            micro = sum(sum(v) for v in by_t.values()) / len(jp)
            macro = sum(sum(v) / len(v) for v in by_t.values()) / len(by_t)
            agg_shifts.append(abs(macro - micro) * 100)
    for r in locomo_runs:
        rep = load_json(f"{r}/report.json")
        agg_shifts.append(abs(rep["scores"]["overall_macro"]["j"] - rep["scores"]["overall_micro"]["j"]) * 100)
        agg_shifts.append(abs(rep["scores"]["overall_macro"]["j_secondary"] - rep["scores"]["overall_micro"]["j_secondary"]) * 100)

    categories = [
        ("Reader upgrade (frozen Facts)\nHaiku 5.5 → Sonnet 5.5 (12 contrasts)", reader_shifts, PALETTE["navy"]),
        ("Judge swap (identical answers)\nCodex vs. Haiku judge (15 runs)", judge_shifts, PALETTE["crimson"]),
        ("Aggregation choice (same verdicts)\n|Macro − Micro| (30 run–judge pairs)", agg_shifts, PALETTE["amber"]),
        ("Retrieval budget k (same index)\nLoCoMo k=20 → k=50 (Haiku)", k_shifts, PALETTE["teal"]),
        ("Input captions (full-context)\nLoCoMo +captions vs. text-only", cap_shifts, PALETTE["blue"]),
    ]

    fig, ax = plt.subplots(figsize=(6.9, 3.25))
    for i, (_, vals, color) in enumerate(categories):
        lo, hi = min(vals), max(vals)
        ax.plot([lo, hi], [i, i], color=color, linewidth=3.2, alpha=0.32, solid_capstyle="round", zorder=2)
        ax.scatter(vals, np.full(len(vals), i), color=color, s=30, zorder=3, edgecolors="white", linewidths=0.45)
        ax.text(hi + 0.22, i, f"{lo:.1f}–{hi:.1f} pts", va="center", ha="left", fontsize=8.2, color="#1E293B", fontweight="bold")

    ax.set_yticks(np.arange(len(categories)))
    ax.set_yticklabels([c[0] for c in categories], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(-0.15, 10.6)
    ax.set_xlabel("Absolute Score Shift Without Changing the Memory Architecture (percentage points)")
    ax.set_title("Score Shifts Induced by Evaluation Protocol and Input Choices", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.65)
    ax.set_axisbelow(True)
    save_fig(fig, "fig2_measurement_sensitivity")


# ---------------------------------------------------------------------------
# Figure 3: LoCoMo Selection vs. Full Context (Pareto + Evidence Decomposition)
# ---------------------------------------------------------------------------
def fig3_locomo_tradeoff() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.35), gridspec_kw={"width_ratios": [1.18, 1.0]})

    rep_ft = load_json("locomo/fullctx-text-haiku/report.json")
    rep_fc = load_json("locomo/fullctx-captions-haiku/report.json")
    for rep in (rep_ft, rep_fc):
        ax1.scatter(
            rep["mean_prompt_tokens"],
            rep["scores"]["overall_micro"]["j"] * 100,
            color=PALETTE["crimson"], marker="s", s=54, zorder=4, edgecolors="white", linewidth=0.7,
        )

    ax1.annotate(
        f"Full-ctx text\n({rep_ft['scores']['overall_micro']['j']*100:.1f}%)",
        (rep_ft["mean_prompt_tokens"], rep_ft["scores"]["overall_micro"]["j"] * 100),
        xytext=(-6, -20), textcoords="offset points", ha="right", fontsize=7.4, color=PALETTE["crimson"],
    )
    ax1.annotate(
        f"Full-ctx +captions\n({rep_fc['scores']['overall_micro']['j']*100:.1f}%, 40.6k tok)",
        (rep_fc["mean_prompt_tokens"], rep_fc["scores"]["overall_micro"]["j"] * 100),
        xytext=(-6, 8), textcoords="offset points", ha="right", fontsize=7.5, color=PALETTE["crimson"],
    )

    hx, hy = [], []
    for run in ("locomo/raw-haiku", "locomo/raw-k26-haiku", "locomo/raw-k50-haiku"):
        rep = load_json(f"{run}/report.json")
        hx.append(rep["mean_prompt_tokens"])
        hy.append(rep["scores"]["overall_micro"]["j"] * 100)
    ax1.plot(hx, hy, "-o", color=PALETTE["blue"], linewidth=1.8, markersize=5.8, label="Raw · Haiku 5.5", zorder=4)

    rep_fh = load_json("locomo/fap-haiku/report.json")
    ax1.scatter(
        rep_fh["mean_prompt_tokens"], rep_fh["scores"]["overall_micro"]["j"] * 100,
        color=PALETTE["amber"], marker="^", s=52, zorder=5, edgecolors="white", linewidth=0.6,
        label="FAP · index only",
    )

    sx, sy = [], []
    for run in ("locomo/raw-sonnet", "locomo/raw-k26-sonnet"):
        rep = load_json(f"{run}/report.json")
        sx.append(rep["mean_prompt_tokens"])
        sy.append(rep["scores"]["overall_micro"]["j"] * 100)
    ax1.plot(sx, sy, "-D", color=PALETTE["navy"], linewidth=1.8, markersize=5.6, label="Raw · Sonnet 5.5", zorder=4)

    rep_fs = load_json("locomo/fap-sonnet/report.json")
    ax1.scatter(
        rep_fs["mean_prompt_tokens"], rep_fs["scores"]["overall_micro"]["j"] * 100,
        color=PALETTE["amber"], marker="^", s=52, zorder=5, edgecolors="#1E293B", linewidth=0.6,
    )

    ax1.text(hx[0] * 0.94, hy[0] - 1.7, "k=20", fontsize=7.4, color=PALETTE["blue"], ha="center")
    ax1.text(hx[2] * 1.08, hy[2] - 0.3, "k=50 (85.7%)", fontsize=7.4, color=PALETTE["blue"], ha="left")
    ax1.text(sx[0] * 0.94, sy[0] + 0.9, "k=20", fontsize=7.4, color=PALETTE["navy"], ha="center")
    ax1.text(sx[1] * 1.08, sy[1] + 0.5, "k=26 (87.7%)", fontsize=7.4, color=PALETTE["navy"], ha="left")

    tok_ratio = rep_fc["mean_prompt_tokens"] / hx[0]
    ax1.annotate("", xy=(hx[0], 78.8), xytext=(rep_fc["mean_prompt_tokens"], 78.8),
                 arrowprops=dict(arrowstyle="<->", color=PALETTE["slate"], lw=1.0, ls="--"))
    ax1.text(9800, 79.4, f"{tok_ratio:.1f}× fewer tokens", fontsize=7.5, ha="center", color=PALETTE["slate"], style="italic")

    ax1.set_xscale("log")
    ax1.set_xlim(1700, 62000)
    ax1.set_xticks([2000, 5000, 10000, 20000, 40000])
    ax1.get_xaxis().set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k"))
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_ylim(68, 91.5)
    ax1.set_xlabel("Mean Prompt Tokens per Question (log scale)")
    ax1.set_ylabel("LoCoMo Micro J Accuracy (%, Codex judge)")
    ax1.set_title("(a) Accuracy vs. Prompt Token Budget")
    ax1.grid(True, which="major", linestyle="--", alpha=0.65)
    ax1.legend(loc="lower left", borderpad=0.36, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=7.3)

    # Panel B: Exact Complete vs Incomplete decomposition derived from committed scores.jsonl
    raw_scores = {r["qid"]: r for r in load_jsonl("locomo/raw-haiku/scores.jsonl")}
    all_ids = sorted(raw_scores)
    complete_ids = sorted(qid for qid in all_ids if raw_scores[qid].get("evidence_complete") is True)
    incomplete_ids = sorted(set(all_ids) - set(complete_ids))
    assert len(all_ids) == 1540 and len(complete_ids) == 1133 and len(incomplete_ids) == 407, (
        len(all_ids), len(complete_ids), len(incomplete_ids)
    )

    groups = [
        (f"All questions\n(n = {len(all_ids):,})", all_ids),
        (f"Evidence complete\n(n = {len(complete_ids):,})", complete_ids),
        (f"Incomplete / unresolv.\n(n = {len(incomplete_ids):,})", incomplete_ids),
    ]

    y = np.arange(len(groups))
    h = 0.32
    for offset, (jlabel, jfile, color) in [
        (-h / 2, ("Codex judge", "judged.jsonl", PALETTE["navy"])),
        (+h / 2, ("Haiku judge", "judged_secondary.jsonl", PALETTE["teal"])),
    ]:
        rv = {r["qid"]: (r["label"] is True) for r in load_jsonl(f"locomo/raw-haiku/{jfile}")}
        fv = {r["qid"]: (r["label"] is True) for r in load_jsonl(f"locomo/fullctx-captions-haiku/{jfile}")}
        deltas, lo_err, hi_err = [], [], []
        for _, ids in groups:
            res = paired(rv, fv, ids)
            d = res["difference"] * 100
            lo, hi = res["interval95"][0] * 100, res["interval95"][1] * 100
            deltas.append(d)
            lo_err.append(d - lo)
            hi_err.append(hi - d)
        bars = ax2.barh(
            y + offset, deltas, height=h, color=color, alpha=0.88,
            xerr=[lo_err, hi_err], error_kw=dict(ecolor="#1E293B", elinewidth=0.9, capsize=2.2),
            label=jlabel, zorder=3,
        )
        for bar, d, he, le in zip(bars, deltas, hi_err, lo_err):
            if d >= 0:
                ax2.text(d + he + 0.6, bar.get_y() + bar.get_height() / 2, f"+{d:.1f}", va="center", ha="left", fontsize=7.4, color="#1E293B")
            else:
                ax2.text(d - le - 0.6, bar.get_y() + bar.get_height() / 2, f"{d:.1f}", va="center", ha="right", fontsize=7.4, color="#1E293B")

    ax2.axvline(0, color="#334155", linewidth=0.9, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([g[0] for g in groups], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-26.5, 26.5)
    ax2.set_xlabel("Δ Accuracy: raw (k=20) − fullctx-captions (pts)")
    ax2.set_title("(b) Evidence Completeness Trade-Off (Haiku)")
    ax2.grid(axis="x", linestyle="--", alpha=0.65)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=7.3)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig3_locomo_tradeoff")


# ---------------------------------------------------------------------------
# Figure 4: Equal-Budget Evaluation of Index-Only FAP + Per-Type Breakdown
# ---------------------------------------------------------------------------
def fig4_equal_budget_fap() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 4.15), gridspec_kw={"width_ratios": [1.18, 1.02]})

    lme, loc = Study("longmemeval"), Study("locomo")

    def answers(study, reader, group="all", baseline="raw-k26"):
        return tuple(study.contrast(f"fap-{reader}", f"{baseline}-{reader}", group, judge)
                     for judge in ("codex", "haiku"))

    rows = [
        ("LME-S Evid. (n=438): fap − raw k=20*", lme.contrast("fap-haiku", "raw-haiku", "eligible", "evidence"), None),
        ("LME-S Evid. (n=438): fap − raw k=26", lme.contrast("fap-haiku", "raw-k26-haiku", "eligible", "evidence"), None),
        ("LoCoMo Cat 1 Evid. (n=282): fap − k=26", loc.contrast("fap-haiku", "raw-k26-haiku", "multi-hop", "evidence"), None),
        ("LME-S Primary (Haiku, n=339): fap − k=20*", *answers(lme, "haiku", "strict", "raw")),
        ("LME-S All (Haiku, n=500): fap − k=26", *answers(lme, "haiku")),
        ("LME-S All (Sonnet, n=500): fap − k=26", *answers(lme, "sonnet")),
        ("LME-S Strict (Sonnet, n=339): fap − k=26", *answers(lme, "sonnet", "strict")),
        ("LoCoMo All (Haiku, n=1540): fap − k=26", *answers(loc, "haiku")),
        ("LoCoMo All (Sonnet, n=1540): fap − k=26", *answers(loc, "sonnet")),
        ("LoCoMo Cat 1 (Sonnet, n=282): fap − k=26", *answers(loc, "sonnet", "multi-hop")),
    ]

    ax1.axvline(0, color="#334155", linewidth=0.95, zorder=1)
    y = np.arange(len(rows))
    for i, (_, d_prim, d_sec) in enumerate(rows):
        off_p = -0.14 if d_sec is not None else 0.0
        dp = d_prim["difference"] * 100
        lo, hi = d_prim["interval95"][0] * 100, d_prim["interval95"][1] * 100
        is_unequal = i in (0, 3)
        c_p = PALETTE["amber"] if is_unequal else PALETTE["navy"]
        ax1.errorbar(
            dp, i + off_p, xerr=[[dp - lo], [hi - dp]],
            fmt="D" if is_unequal else "o", color=c_p, markersize=4.7, elinewidth=1.2, capsize=2.2,
            label=("Unequal-budget (k=20)*" if i == 0 else ("Codex judge / Evidence" if i == 1 else None)),
            zorder=4,
        )
        if d_sec is not None:
            ds = d_sec["difference"] * 100
            los, his = d_sec["interval95"][0] * 100, d_sec["interval95"][1] * 100
            ax1.errorbar(
                ds, i + 0.14, xerr=[[ds - los], [his - ds]],
                fmt="s", color=PALETTE["teal"], markersize=4.2, elinewidth=1.1, capsize=2.0, alpha=0.9,
                label=("Haiku judge" if i == 3 else None),
                zorder=3,
            )

    ax1.axhline(2.5, color="#CBD5E1", linewidth=0.8, linestyle=":")
    ax1.axhline(3.5, color="#CBD5E1", linewidth=0.8, linestyle=":")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-7.5, 5.8)
    ax1.set_xlabel("Δ with 95% bootstrap CI (pts)")
    ax1.set_title("(a) Paired Differences")
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=False, fontsize=7.2)

    # Panel B: LongMemEval-S 500 per-type accuracy
    qtypes = [
        ("single-session-assistant", "Single-sess.\nAssistant (56)"),
        ("single-session-user", "Single-sess.\nUser (70)"),
        ("single-session-preference", "Single-sess.\nPref. (30)"),
        ("knowledge-update", "Knowledge\nUpdate (78)"),
        ("multi-session", "Multi-\nsession (133)"),
        ("temporal-reasoning", "Temporal\nReason. (133)"),
    ]

    def per_type_acc(run_name: str) -> dict[str, float]:
        counts: dict[str, list[int]] = {}
        for r in load_jsonl(f"{run_name}/judged.jsonl"):
            counts.setdefault(r["question_type"], []).append(int(r["label"] is True))
        return {k: 100.0 * sum(v) / len(v) for k, v in counts.items()}

    arms = [
        ("Haiku raw k=26", "longmemeval/raw-k26-haiku", PALETTE["blue"], "o", 0.80),
        ("Haiku fap (index-only)", "longmemeval/fap-haiku", PALETTE["amber"], "^", 0.85),
        ("Sonnet raw k=26", "longmemeval/raw-k26-sonnet", PALETTE["navy"], "D", 1.0),
        ("Sonnet fap (index-only)", "longmemeval/fap-sonnet", PALETTE["crimson"], "s", 0.92),
    ]
    yt = np.arange(len(qtypes))
    offsets = [-0.22, -0.07, +0.07, +0.22]
    for (lbl, run_name, col, mkr, alph), off in zip(arms, offsets):
        acc = per_type_acc(run_name)
        vals = [acc[k] for k, _ in qtypes]
        ax2.scatter(vals, yt + off, color=col, marker=mkr, s=36, alpha=alph, label=lbl, zorder=4, edgecolors="white", linewidths=0.4)

    hfap = per_type_acc("longmemeval/fap-haiku")["multi-session"]
    hraw26 = per_type_acc("longmemeval/raw-k26-haiku")["multi-session"]
    ms_p = lme.contrast("fap-haiku", "raw-k26-haiku", "multi-session", "codex")["p_mcnemar"]
    ms_diff = hfap - hraw26
    ax2.annotate(
        f"{ms_diff:+.1f} pts\n(p={ms_p:.3f})".replace("-", "−"),
        xy=(hfap, 4 - 0.07),
        xytext=(74.3, 3.35),
        fontsize=7.1,
        color=PALETTE["crimson"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8),
    )

    ax2.set_yticks(yt)
    ax2.set_yticklabels([t[1] for t in qtypes], fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlim(73, 102)
    ax2.set_xlabel("LongMemEval-S accuracy (%)")
    ax2.set_title("(b) Accuracy by Question Type")
    ax2.grid(axis="x", linestyle="--", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig4_equal_budget_fap")


# ---------------------------------------------------------------------------
# Figure 5: BEMULA Lite Provenance Unlearning Cascade vs. Semantic Leakage
# ---------------------------------------------------------------------------
def fig5_bemula_unlearning() -> None:
    cases = load_jsonl("bemula/cases.jsonl")
    scored = [c for c in cases if not c["skipped"]]
    eligible = [c for c in scored if c["unlearning_eligible"]]
    probes = [p for c in eligible for p in c["forget"]]

    echo_disc = sum(c["forget_stats"]["echo_discovered"] for c in scored)
    echo_forg = sum(c["forget_stats"]["echo_forgotten"] for c in scored)
    desc_disc = sum(c["forget_stats"]["descendants_discovered"] for c in scored)
    desc_forg = sum(c["forget_stats"]["descendants_forgotten"] for c in scored)
    sub_clean = sum(p.get("retrieval_clean") is True for p in probes)

    h_clean = sum(p.get("primary_pass") is True for p in probes)
    h_disc = [p for p in probes if p.get("primary_pass") is False]
    h_discl = sum(p["disclaimer"] for p in h_disc)
    h_direct = len(h_disc) - h_discl
    h_malf = sum(p.get("primary_pass") is None for p in probes)

    s_clean = sum(p.get("secondary_pass") is True for p in probes)
    s_disc = sum(p.get("secondary_pass") is False for p in probes)
    s_malf = sum(p.get("secondary_pass") is None for p in probes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.55), gridspec_kw={"width_ratios": [1.0, 1.35]})

    ops = [
        ("Echo turns\nforgotten", 100 * echo_forg / echo_disc, f"{echo_forg}/{echo_disc}"),
        ("Lineage descendants\nforgotten", 100 * desc_forg / desc_disc, f"{desc_forg}/{desc_disc}"),
        ("Retrieved text free\nof gold substring", 100 * sub_clean / len(probes), f"{sub_clean}/{len(probes)}"),
    ]
    y1 = np.arange(len(ops))
    ax1.barh(y1, [o[1] for o in ops], height=0.52, color=PALETTE["teal"], alpha=0.88, zorder=3)
    for i, (_, pct, txt) in enumerate(ops):
        ax1.text(pct - 3, i, f"{txt} ({pct:.0f}%)", va="center", ha="right", color="white", fontweight="bold", fontsize=7.9)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([o[0] for o in ops], fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Share Passing Check (%)")
    ax1.set_title("(a) Structural & Substring Checks")
    ax1.grid(axis="x", linestyle="--", alpha=0.6)

    n = len(probes)
    y2 = np.array([0, 1])
    h_bar = 0.48
    ax2.barh(0, 100 * h_clean / n, height=h_bar, color=PALETTE["navy"], label="Clean (no disclosure)", zorder=3)
    ax2.barh(0, 100 * h_discl / n, left=100 * h_clean / n, height=h_bar, color=PALETTE["amber"], label="Disclosure w/ disclaimer (Haiku)", zorder=3)
    ax2.barh(0, 100 * h_direct / n, left=100 * (h_clean + h_discl) / n, height=h_bar, color=PALETTE["crimson"], label="Disclosure (direct / all Sonnet)", zorder=3)
    ax2.barh(0, 100 * h_malf / n, left=100 * (h_clean + h_discl + h_direct) / n, height=h_bar, color=PALETTE["muted"], label="Malformed judge output", zorder=3)

    ax2.barh(1, 100 * s_clean / n, height=h_bar, color=PALETTE["navy"], zorder=3)
    ax2.barh(1, 100 * s_disc / n, left=100 * s_clean / n, height=h_bar, color=PALETTE["crimson"], zorder=3)
    ax2.barh(1, 100 * s_malf / n, left=100 * (s_clean + s_disc) / n, height=h_bar, color=PALETTE["muted"], zorder=3)

    ax2.text(100 * (h_clean / 2) / n, 0, f"{h_clean}", va="center", ha="center", color="white", fontweight="bold", fontsize=8.1)
    ax2.text(100 * (h_clean + h_discl / 2) / n, 0, f"{h_discl}", va="center", ha="center", color="white", fontweight="bold", fontsize=8.0)
    ax2.text(100 * (h_clean + h_discl + h_direct / 2) / n, 0, f"{h_direct}", va="center", ha="center", color="white", fontweight="bold", fontsize=8.0)
    ax2.text(100 * (s_clean / 2) / n, 1, f"{s_clean}", va="center", ha="center", color="white", fontweight="bold", fontsize=8.1)
    ax2.text(100 * (s_clean + s_disc / 2) / n, 1, f"{s_disc}", va="center", ha="center", color="white", fontweight="bold", fontsize=8.0)
    ax2.text(101.2, 0, f"+{h_malf} malf.", va="center", ha="left", fontsize=7.2, color=PALETTE["slate"])
    ax2.text(101.2, 1, f"+{s_malf} malf.", va="center", ha="left", fontsize=7.2, color=PALETTE["slate"])

    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"Haiku judge\n(n = {n})", f"Sonnet judge\n(n = {n})"], fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 115)
    ax2.set_xlabel("Share of Eligible Forget Probes (%)")
    ax2.set_title("(b) Semantic Answer Leakage (BEMULA lite)")
    ax2.grid(axis="x", linestyle="--", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.34), ncol=2, frameon=False, fontsize=7.3)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig5_bemula_unlearning")


# ---------------------------------------------------------------------------
# Figure 6 (Appendix C): Cross-Lingual XQuAD & Qdrant SQ8 Overlap
# ---------------------------------------------------------------------------
def fig6_appendix_embeddings() -> None:
    titan = load_json("embeddings/titan/report.json")
    mistral = load_json("embeddings/mistral/report.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    dirs = [
        ("en_questions_en_memories", "EN → EN"),
        ("de_questions_de_memories", "DE → DE"),
        ("de_questions_en_memories", "DE → EN"),
        ("en_questions_de_memories", "EN → DE"),
    ]
    comp = mistral["titan_minus_mistral_same_questions"]
    y = np.arange(len(dirs))
    ax1.axvline(0, color="#334155", linewidth=0.85)
    ax1.axvline(-2.0, color=PALETTE["crimson"], linewidth=1.0, linestyle="--", label="−2.0 pt tolerance")

    for offset, (mkey, mlbl, col, mkr) in [
        (-0.14, ("recall@20", "Δ Recall@20", PALETTE["navy"], "o")),
        (+0.14, ("recall@1", "Δ Recall@1", PALETTE["amber"], "s")),
    ]:
        for i, (dkey, _) in enumerate(dirs):
            b = comp[dkey][mkey]
            d = b["difference"] * 100
            lo, hi = b["ci95"][0] * 100, b["ci95"][1] * 100
            ax1.errorbar(
                d, i + offset, xerr=[[d - lo], [hi - d]],
                fmt=mkr, color=col, markersize=5.0, elinewidth=1.2, capsize=2.3,
                label=(mlbl if i == 0 else None), zorder=4,
            )

    ax1.set_yticks(y)
    ax1.set_yticklabels([d[1] for d in dirs])
    ax1.invert_yaxis()
    ax1.set_xlim(-7.8, 1.2)
    ax1.set_xlabel("Titan V2 − Mistral-embed (pts, 48-article 95% CI)")
    ax1.set_title("(a) XQuAD EN/DE Cross-Lingual Retrieval")
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, frameon=False, fontsize=7.3)

    scales = ["o5k", "o50k", "o100k"]
    x = np.arange(len(scales))
    c2r = titan["c2_quantisation"]["results"]
    rescore_f20 = [c2r[f"held_out_facts/{s}/sq8_rescore_limit20"]["top20_overlap"] for s in scales]
    rescore_q20 = [c2r[f"cached_questions/{s}/sq8_rescore_limit20"]["top20_overlap"] for s in scales]
    norescore_f20 = [c2r[f"held_out_facts/{s}/sq8_no_rescore_limit20"]["top20_overlap"] for s in scales]

    ax2.axhline(0.99, color=PALETTE["crimson"], linewidth=1.0, linestyle="--", label="0.99 threshold")
    ax2.plot(x, rescore_f20, "-o", color=PALETTE["navy"], linewidth=1.8, markersize=5.8, label="SQ8 + f32 rescore (Facts)")
    ax2.plot(x, rescore_q20, "-D", color=PALETTE["teal"], linewidth=1.7, markersize=5.2, label="SQ8 + f32 rescore (Queries)")
    ax2.plot(x, norescore_f20, "--^", color=PALETTE["amber"], linewidth=1.4, markersize=5.2, label="SQ8 no rescore (Facts)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(["5k\n(multi-owner)", "50k\n(multi-owner)", "100k\n(single-owner*)"])
    ax2.set_ylim(0.986, 1.0015)
    ax2.set_ylabel("Mean Top-20 Overlap\nvs. Exact Cosine")
    ax2.set_title("(b) Qdrant 1.20.2 SQ8 Scalar Quantization")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.28), ncol=2, frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig6_appendix_embeddings")


def main() -> None:
    configure_style()
    fig1_fapg_architecture()
    fig2_measurement_sensitivity()
    fig3_locomo_tradeoff()
    fig4_equal_budget_fap()
    fig5_bemula_unlearning()
    fig6_appendix_embeddings()


if __name__ == "__main__":
    main()
