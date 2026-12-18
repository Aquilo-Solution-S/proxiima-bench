# Proxiima Bench

How much of a conversation should an agent read to answer a question? And when does a summary help it find the right evidence?

This repository accompanies **[Substrate Before Synthesis](https://arxiv.org/abs/2612.28614)** by Heinrich von Helmolt, available on arXiv as 2612.28614. It contains the evaluation harness, the records behind the paper and the code to check its results. [Read the paper on GitHub](paper/substrate-before-synthesis.md) · [Inspect the protocols](docs/protocols.md) · [Run a new experiment](docs/running.md)

## Reproduce the results

With [uv](https://docs.astral.sh/uv/) installed, run the following from the repository root.

```sh
uv run --frozen python reproduce.py
```

The first run installs the locked Python dependencies. The calculation itself runs offline, with no model calls, credentials, database or benchmark downloads. It checks 33,720 verdicts across 15 QA runs, prints all 20 paired comparisons in [Table 7](paper/table7.csv) and writes full-precision results to `build/reproduction.json`. It also checks the reader comparisons, BEMULA counts and embedding studies. A discrepancy exits with an error.

## What the experiments found

| Question | Comparison | Result |
| --- | --- | --- |
| Does retrieval help on LoCoMo? | 20 retrieved turns vs the full captioned transcript, Haiku reader | 1,287 vs 1,156 correct out of 1,540, **+8.51 points** |
| Does the answer depend on finding the evidence? | Same comparison, split by what retrieval found | **+15.98 points** with complete evidence, **−12.29** on the remaining questions |
| Do summaries help at the same retrieval budget? | A summary index vs 26 directly retrieved rounds, LongMemEval-S | Both recover all labeled evidence on **409 of 438** questions. Each succeeds on seven the other misses. |
| Does retracting stored material prevent disclosure? | BEMULA lite, 69 eligible probes | All 165 listed descendants were retracted. The two judges still flagged 28 and 23 disclosures. |

The first two rows use the Codex judge. The retrieval and full-context pipelines use different prompts, so the comparison measures both selection and presentation. The evidence split is descriptive. On the pre-specified LongMemEval-S primary comparison, the summary index scored 299/339 against 294/339 for 20 direct rounds (paired `p = 0.4049`).

![LoCoMo accuracy and prompt length, with paired differences by evidence completeness](paper/figures/fig3_locomo_tradeoff.png)

## Inspect the evidence

- [QA records](docs/data.md) include per-question verdicts, non-text scores and run settings. Source conversations and generated answers stay outside this repository. Checking how a judge interpreted an answer requires new inference.
- [LongMemEval-S](results/longmemeval) includes retrieval positions and evidence labels. [LoCoMo](results/locomo) includes three lexical metrics and turn-coverage scores.
- [BEMULA lite](results/bemula) distinguishes storage operations from semantic judgments. [Embedding diagnostics](results/embeddings) cover dense retrieval, scalar quantization and cross-lingual XQuAD.
- [The harness](harness) supports new experiments with the [Proxiima engine](https://github.com/Aquilo-Solution-S/Proxiima). The [run guide](docs/running.md) covers setup, tests, model access and costs.

## Rebuild the paper

```sh
uv run --frozen python paper/generate_figures.py
```

This regenerates six PDF and PNG figures from the committed inputs. With TeX Live, `latexmk` and BibTeX installed, `./paper/build.sh` regenerates the figures and compiles [the manuscript](paper/main.tex). The [reference manifest](paper/references/manifest.json) records the bibliography checks.

## Citation and licensing

Please cite [the paper on arXiv](https://arxiv.org/abs/2612.28614) and identify the commit used for a reproduction. GitHub's *Cite this repository* button exports the entry from [CITATION.cff](CITATION.cff) as BibTeX or APA. Original benchmark code is licensed under [Apache-2.0](LICENSE). The paper, result records and third-party material are separate. See [NOTICE](NOTICE) and [dataset sources](docs/data.md#sources).
