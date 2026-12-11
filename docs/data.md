# Reading the results

Every record in [results](../results) is a projection of a benchmark output or a derived label. The [reproduction command](../reproduce.py) performs arithmetic on these records. It never submits a question to a model.

## QA runs

The path identifies the dataset, retrieval policy and reader. For example, [locomo/raw-haiku](../results/locomo/raw-haiku) is the 20-turn baseline. `raw-k26` and `raw-k50` change the maximum number of items. `fap` denotes the summary index. `fullctx` denotes the two transcript controls.

| File | How to use it |
| --- | --- |
| `receipt.json` | Inspect models, dataset fingerprint, budget, token usage and available engine build metadata. The historical benchmark checkout had uncommitted changes. Binary hashes refer to those runs. |
| `scores.jsonl` | Match by `question_id` on LongMemEval-S or `qid` on LoCoMo. File order can differ between stages. |
| `judged.jsonl` and `judged_secondary.jsonl` | Read the Codex and Haiku verdicts. A null label marks a malformed verdict. |
| `report.json` | Compare recalculated results with the stored aggregate metrics. Timings are historical measurements. |
| `consolidation.jsonl` | Inspect the Abstractions, Perspectives, session parts and refused writes per case on the two original summary-index runs. |

On LongMemEval-S, `shown` holds ordered pairs of zero-based session and round positions within a question. Identical session IDs map to the last occurrence in the haystack. `lanes` distinguishes direct retrieval and additional origins. [Evidence records](../results/longmemeval/evidence.jsonl) use the same positions. Null `answer_rounds` excludes that question from evidence scoring. `shared_transcript` marks a question whose sorted set of evidence-session conversations is shared with another question. No transcript text is included.

On LoCoMo, `j` and `j_secondary` are binary credits. `evidence_complete` and `evidence_recall` are present on resolvable memory questions. The [annotation counts](../results/locomo/evidence.jsonl) distinguish resolved turn IDs from unresolved references. Four questions have both. The denominator for each is the number of distinct resolved IDs. A question with no resolved IDs has no coverage score. `f1_mem0`, `bleu1_mem0` and `f1_locomo` retain the individual lexical scores. The [metric definitions](../harness/proxima_bench/suites/locomo_metrics.py) explain the two F1 conventions.

The 1,540 Sonnet verdicts per LoCoMo run correspond to 1,529 unique answer requests because prompts can repeat. Token averages use the recorded call count. The historical Haiku consolidation estimates use $0.10 per million input tokens and $0.50 per million output tokens. They exclude embedding, storage, reading and judging. Current provider charges may differ.

## Forgetting and embedding records

[BEMULA lite](../results/bemula/cases.jsonl) uses sequential case numbers, operation counts and probe outcomes. `primary_pass` and `secondary_pass` are clean-pass flags from Haiku and Sonnet on forget probes. `disclaimer` marks the case-insensitive substring “do not have that information” in an answer. The analysis uses it only on disclosures.

Each model's `retrieval.jsonl` under [embeddings](../results/embeddings) stores per-query LongMemEval-S pilot scores. Null metrics are ineligible. Titan's `quantisation.jsonl` records overlap with the exact top 20, grouped by query type, owner size and search setting. Each `xquad.jsonl` records language direction, corpus, zero-based question and article indices, one-based gold rank and whether the translation came first. The Mistral report contains the paired reference values for both models.

## Reproduction boundary

The public records omit conversations, questions, reference answers, generated answers, free-text judge output, raw host logs, database endpoints, live memory handles, embeddings and source datasets. Some LoCoMo answers quoted entire source turns. The published per-question scores permit re-aggregation under a different grouping or statistical test. Reconstructing prompts, re-judging text, measuring retrieval latency and rebuilding the vector index require additional data or fresh runs. The released embedding analysis starts from ranks, overlaps and per-query metrics.

## Sources

- [LongMemEval-S cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) and [LongMemEval code](https://github.com/xiaowu0162/LongMemEval) by Wu et al. Prompt templates retain their [MIT notice](../LICENSES/LongMemEval.txt).
- [LoCoMo](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376) by Maharana et al., CC BY-NC 4.0. The evaluation uses prompts from [Mem0](https://github.com/mem0ai/mem0/tree/aae5989e78a6188b3b047c104d960c9ad0927e75/evaluation) under [Apache-2.0](../LICENSES/Mem0.txt).
- [BEMULA](https://github.com/Nboxff/bemula-benchmark) by Xie et al. The download script pins an upstream snapshot for new runs. The historical run has no recorded upstream revision in its released receipt.
- [XQuAD](https://github.com/google-deepmind/xquad/tree/7d30520c717524000f0d9d2f9c10a069acd9d285) by Artetxe et al., CC BY-SA 4.0. Only numerical outcomes and article groupings are included here.
- The [reference manifest](../paper/references/manifest.json) records source metadata and checks. Each `citation_id` matches a BibTeX entry. Its local filenames describe the verification process. The source papers are not bundled.

Check upstream terms before downloading or using any corpus. The [fetch script](../scripts/fetch-datasets.sh) keeps datasets and the NLTK tokenizer outside version control.
