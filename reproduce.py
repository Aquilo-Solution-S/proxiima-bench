"""Reproduce the published numerical comparisons without datasets, credentials or model calls."""

import json
from pathlib import Path
from paper.analysis import Study, check, table7
from paper.diagnostics import bemula, embeddings


def main():
    studies = {s: Study(s) for s in ("longmemeval", "locomo")}
    ledger = {f"{s}/{arm}": run.ledger for s, study in studies.items() for arm, run in study.runs.items()}
    n = sum(len(run.scores) for study in studies.values() for run in study.runs.values())
    print(f"Checked {len(ledger)} QA runs, {n:,} responses and {2*n:,} verdicts")
    comparisons = list(table7(studies))
    check("Table 7 rows", len(comparisons), 20)
    print("Table 7 · paired differences in percentage points")
    for row in comparisons:
        print(f'{row["suite"]:13} {row["left"]:14} vs {row["right"]:22} {row["group"]:14} '
              f'{row["measure"]:8} {100*row["difference"]:+6.2f}  p={row["p_mcnemar"]:.4g}')
    upgrades = {}
    for suite, study in studies.items():
        for arm in ("raw", "raw-k26", "fap"):
            for judge in ("codex", "haiku"):
                contrast = study.contrast(arm+"-sonnet", arm+"-haiku", "all", judge)
                upgrades[f"{suite}/{arm}/{judge}"] = contrast
                if contrast["difference"] <= 0 or contrast["p_mcnemar"] >= 0.05:
                    raise ValueError(f"{suite}/{arm}/{judge}: reader effect failed to reproduce")
    print(f"Checked {len(upgrades)} paired reader comparisons")
    lme = studies["longmemeval"]
    sensitivity = {
        "unshared": lme.contrast("fap-haiku", "raw-haiku", "strict-unshared", "codex"),
        "strict_k20": lme.contrast("fap-haiku", "raw-haiku", "strict-evidence", "evidence"),
        "strict_k26": lme.contrast("fap-haiku", "raw-k26-haiku", "strict-evidence", "evidence"),
    }
    unshared = sensitivity["unshared"]
    check("strict without shared transcripts", (unshared["n"], unshared["left_only"], unshared["right_only"]),
          (291, 12, 8))
    for k, expected in [("strict_k20", 274), ("strict_k26", 281)]:
        row = sensitivity[k]
        check(k, (row["n"], row["left_total"], row["right_total"]), (301, 282, expected))
    print("Checked the shared-transcript sensitivity and both strict evidence comparisons")
    forgetting = bemula()
    print("Checked BEMULA lite retraction and probe counts")
    diagnostics = embeddings()
    print(f'Checked both retrieval pilots, {diagnostics["sq8_groups"]} SQ8 groups and '
          f'{len(diagnostics["xquad"])} paired XQuAD directions')
    output = Path("build/reproduction.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(dict(runs=ledger, contrasts=comparisons, readers=upgrades, sensitivity=sensitivity,
                                      bemula=forgetting, embeddings=diagnostics),
                                 indent=2, allow_nan=False)+"\n")
    print(f"Verified. Full results written to {output}")


if __name__ == "__main__":
    main()
