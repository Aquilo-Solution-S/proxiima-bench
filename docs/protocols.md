# Experimental protocols

The questions, decision rules and amendments below are a curated account of the research protocols. For the interpretation of each result, see [Tables 3 and 6 in the manuscript](../paper/substrate-before-synthesis.md). The [machine-readable comparisons](../paper/table7.csv) distinguish the arms, groups and judges.

## LongMemEval-S

**Primary endpoint.** Compare whether Haiku 5.5 answers correctly with a session-summary index (`fap-haiku`) or 20 directly retrieved rounds (`raw-haiku`). Use the Codex judge on the 339 questions in the 400-question held-out split outside the 100-question tuning sample. The two samples overlap on 61 IDs. Report a two-sided exact McNemar test at 0.05 and a paired 95% bootstrap interval.

The strict group has prior exposure. Five of its questions occurred in small pilots. An earlier run covered all 500. The rank-fusion offset of 20 had been assessed on 37 held-out questions whose IDs were unavailable. The [evidence records](../results/longmemeval/evidence.jsonl) let readers reconstruct the strict, held-out and tuning groups. A sensitivity analysis excludes questions whose evidence-session transcripts also appear under another ID. It leaves 291 strict questions.

**Retrieval design.** Store a user–assistant round with its session date. Search by question with the hybrid lexical and vector index of [Proxiima at the tested revision](https://github.com/Aquilo-Solution-S/Proxiima/tree/41d1adb809477b4d3ac74cb936473a0ba325861a), Titan Text Embeddings V2 at 1,024 dimensions and Qdrant 1.20.2. The direct arms return the first 20 or 26 Facts. The summary arm takes 20 direct Facts, retrieves up to three Abstractions, then follows one hop of their origin edges in lineage order. Up to six additional live, distinct source Facts reach the reader. The reader sees no generated summary or Perspective.

The summary arm used a separate ingestion. The second reader reused each existing store. These experiments establish the reader swap on frozen stores. They leave the cost and quality of adding summaries to an existing store open.

**Additional hypotheses.**

- H-LME-1 examines every primary-judge failure on 126 atomic single-session questions for loss of the answer in storage. Open-ended preference questions are excluded. This text audit is described in the paper.
- H-LME-2 requires the summary arm to improve complete evidence over 26 direct rounds and avoid a QA loss on the 133 multi-session questions. The 20-round control does not match the maximum budget.
- H-LME-3 asks whether knowledge-update accuracy reaches the corresponding arm's overall accuracy for that reader.

All 500 questions count for QA. The 438 eligible evidence questions exclude 30 abstentions and 32 questions with incomplete labels. Recovery requires every labeled answer round in the shown set. The [retrieval scoring specification](scoring-preregistration.md) defines ranks, relevance and denominators for the full scorer.

## LoCoMo

Score ten conversations across categories 1–4, comprising 282 multi-hop, 321 temporal, 96 open-domain and 841 single-hop questions. The 446 adversarial questions are excluded. Eleven duplicate question texts in one conversation remain separate QA items. Stored BLIP captions accompany turns in memory runs.

The headline pair is Haiku with 20 retrieved turns and Haiku with the full captioned transcript. The [Mem0 prompts](../harness/proxima_bench/suites/locomo_prompts.py) format these inputs differently. The comparison therefore includes both turn selection and prompt format. The full-text control omits captions. The other Haiku arms use 26 or 50 direct turns and the same summary-index procedure as LongMemEval-S. Sonnet runs cover 20 direct turns, 26 direct turns and the summary index.

- H-LoCoMo-1 predicts that selection matches or exceeds full-context accuracy where all resolvable evidence was selected. Group membership is determined by the 20-turn arm. Of 1,540 questions, 1,133 have complete evidence, 402 have incomplete evidence and five have no resolvable turn IDs. The last two groups form the 407-question complement.
- H-LoCoMo-2 predicts higher complete evidence on category 1 with the summary index than with 26 direct turns. All 282 multi-hop questions enter this test.

## Judging and uncertainty

The primary judge is `codex:gpt-6.2-astra@low` and the secondary judge is `claude-haiku-5-5`. Readers are `claude-haiku-5-5` and `claude-sonnet-5-5`, the latter through Message Batches. Every QA arm has both sets of verdicts. A malformed verdict earns zero credit and is excluded from Cohen's κ. Micro accuracy weights questions equally. Macro accuracy weights categories equally.

The [analysis](../paper/analysis.py) sorts IDs, pairs answers on the same questions and takes the 2.5th and 97.5th percentiles over 10,000 question resamples with seed 26. Exact McNemar p-values use both discordant counts. The additional LoCoMo sensitivity test flips the sign of each conversation's net difference as a unit and enumerates all 1,024 assignments. It was added after the runs to address within-conversation dependence. The 20 contrasts in Table 7 include secondary and exploratory comparisons. The primary endpoint is specified above.

## BEMULA lite

This is a recount of a November 29, 2026 run using Mistral embeddings, Haiku as reader and Haiku and Sonnet as judges. One of 31 cases lacked a mapped target. Count storage operations across the other 30. Restrict the semantic forgetting analysis to the 21 cases passing the pre-forget knowledge control. Count malformed responses separately from disclosures. The suite-wide score also counts ineligible probes against its denominator. A string search over retrieved text and a semantic judgment of the answer measure different outcomes.

## Embeddings

1. **Dense retrieval.** Compare Titan V2 and Mistral on the same 100 LongMemEval-S questions, stratified with seed 42. Compute cosine similarity on float32 vectors with float64 accumulation. The complete-evidence and any-evidence denominators differ. Report each metric on eligible questions.
2. **SQ8.** Compare Qdrant scalar quantization to exact float32 top-20 results. Evaluate 1,000 held-out Facts and 500 question queries in each setting. The gate is mean overlap of at least 0.99 with rescoring at both limits, 20 and 200. Exact search and unrescored SQ8 are controls. The 5k and 50k owners are disjoint in one collection. The 100k case is a separate single-owner collection with 95,074 LongMemEval-S rounds and 4,926 LoCoMo turns. This layout was documented after the first audit and remeasured.
3. **XQuAD.** Pair all 1,190 English and German questions in file order over 240 paragraphs per language. Evaluate all four question and memory language combinations. A separate 480-paragraph task diagnoses translation preference. For Titan minus Mistral, the margin is −0.02. The interval procedure and decision rule were chosen after inspecting the Titan estimates. Resample all 48 articles with replacement 10,000 times (seed 9344), retaining the question weights. A lower bound above the margin supports the criterion, an upper bound below it misses, and overlap is undecided.

## Registration history

The original research history is separate from this curated repository. On December 5, 2026 (CET), commit `16c0238` recorded LongMemEval-S at 00:38 and `e61cb3a` recorded LoCoMo and the embedding plan at 01:13. Pre-run amendments defined the strict comparison, equal-budget controls, label handling and exposure disclosures. The first full QA manifest is timestamped 13:17 CET. December 6 amendments documented truncation, shared evidence and the LoCoMo publication boundary.

The following SHA-256 digests identify the unedited protocol files at the 13:08 CET snapshot `78170adc3283e7cd43964007c3dcb18ee8dfa881`. They allow comparison with originals if supplied. This repository does not independently establish when the protocols were registered.

| Protocol | Original file SHA-256 |
| --- | --- |
| LongMemEval-S | `27d6ca6a02714ad594a3ed888091d391522b9f3962bfbbf41d1af27dae26996f` |
| LoCoMo | `14d05c1d5da0b500e344c6f2be657ea9919e261677954c7502bd7a4454dbc4ce` |
| Embeddings | `429eea6e97a5682eadd9996013525748d8f867844dd8f49b689b48bc3c27e262` |
