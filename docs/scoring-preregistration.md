# LongMemEval retrieval scoring — preregistration

This is a curated extract of the frozen scoring specification. It covers the scoring rules and omits the historical migration notes.

Registered 2026-08-10, before any held-out result was
computed under this specification. Spec version `1.0.0`, implemented by
`harness/proxima_bench/scoring/` and independently reproduced by
`harness/proxima_bench/verify/`.

This document exists so that two people who have never spoken can
implement the same scorer and get the same number. Where a choice was
available, the choice is written down together with the reason, so a
later reader can tell a decision from an accident.

Changing anything below is a new spec version and invalidates comparison
with runs scored under `1.0.0`. Section numbers are referenced from the
code.

---

## 1. Scope and what a score may not depend on

The scorer turns **(qrels, persisted run record)** into numbers. It never
reads model output, judge verdicts, timings, or which split a question
belongs to.

- The split label (`dev`, `held_out`, `all`, `unspecified`) is passed in
  by the caller and recorded in the artefact. The scorer never infers it,
  so no metric can be conditioned on it.
- The `held_out` flag in [the evidence records](../results/longmemeval/evidence.jsonl)
  gives the frozen development split (100 development, 400 held out,
  stratified by question type, seed 42). The tuning sample was drawn separately.

---

## 2. Qrels

### 2.1 Primary qrels are turn-level

A **turn qrel** is a `(session_id, unit_index)` pair whose ingested unit
contains at least one dataset turn with `has_answer: true`.

Headline retrieval scores use turn labels. Session-level scores are reported separately.

### 2.2 Secondary qrels are session-level

A **session qrel** is a `session_id` in `answer_session_ids`.

### 2.3 Graded relevance

| grade | meaning | DCG gain (`2^g − 1`) |
|---|---|---|
| 2 | the unit covers a `has_answer` turn | 3 |
| 1 | the unit is in an evidence session but covers no `has_answer` turn | 1 |
| 0 | everything else | 0 |

Grade 1 exists because a neighbouring exchange of the evidence session is
genuinely more useful to a reader than an unrelated session, but it is not
the answer. Collapsing it to 0 would make the two indistinguishable;
collapsing it to 2 is exactly the defect this spec replaces (§9.3).

### 2.4 Units

A **unit** is one ingested memory, keyed `(session_id, index)`.

| granularity | unit | `index` | turn credit |
|---|---|---|---|
| `round`, `roundb` | one user+assistant exchange | round index | yes |
| `utterance` | one turn, labelled with its round's flag | round index | yes, as an upper bound |
| `session` | one body part of a whole session | body-part index | **no** |

- Round grouping: drop turns whose stripped `content` is empty, then start
  a new round at every `user` turn after the first. A round's `has_answer`
  is the OR over its grouped turns. This is exactly
  `dataset._to_rounds`, and both scorer implementations reimplement it
  independently.
- Session parts: the ingest text is `"\n\n".join(round texts)` cut into
  slices of **19,500 characters** (`stages.MAX_BODY_CHARS`); part `i` is
  unit `(session_id, i)`.
- `session` granularity produces no turn-level credit at all. Turn
  metrics are reported as `null`, not as the session metric under a
  different name.
- The `utterance` arm inherits its round's label, so every utterance of an
  answer-bearing round counts as relevant. Its turn metrics are an upper
  bound and are labelled as such in the run journal.

### 2.5 Abstention questions

LongMemEval-S names abstention questions `<id>_abs` — matched by **exact
suffix**, never by substring. All 30 of them carry a non-empty
`answer_session_ids` pointing at a topic-matched session that contains no
`has_answer` turn anywhere.

For an abstention question:

- every unit has grade 0; there is no correct evidence to retrieve;
- all evidence metrics are **undefined** (`null`), not 0.0;
- the labelled session is recorded as the **distractor**, and the only
  retrieval metric reported is how often it surfaces (§6.5).

### 2.6 Duplicate haystack sessions

13 of the 500 cases repeat a `session_id` inside their own haystack, with
byte-identical content. Ingest keys those repeats identically, so Proxima
stores one memory. The corpus inventory therefore de-duplicates by unit
key: a repeated session contributes its units once.

---

## 3. Evidence-set completeness

The dataset's session labels are complete: `answer_session_ids` is the
whole evidence set at session level, and no `has_answer` turn exists
outside those sessions (verified over all 500 cases).

The **turn** labels are not always complete. A question is
**turn-complete** when every session in `answer_session_ids` contributes
at least one answer-bearing unit. 32 of the 470 answerable questions fail
this (20 temporal-reasoning, 10 multi-session, 2 knowledge-update): a
labelled evidence session carries no turn flag at all.

Rule:

- `turn_complete@k` — "did the run recover *all* the answer turns?" — is
  computed only for turn-complete questions. The other 32 are excluded and
  counted in `counts.turn_incomplete_queries`. Scoring them would compare
  a run against an evidence set the dataset does not fully specify.
- `turn_any@k` and `turn_coverage@k` are computed for every question with
  at least one answer unit, because a partial gold set still supports
  "did you find *some* of it" and "what fraction of the *known* answer
  units did you find".
- `session_complete@k` uses the complete session labels and is computed
  for all 470 answerable questions.

---

## 4. Ranking semantics

### 4.1 Rank slots

Hits are 0-based `rank` positions in the order `core_search_memories`
returned them. A persisted result list must be a contiguous permutation of
`0..n-1`; anything else is an unscorable run (§5).

`@k` without a qualifier always means **raw rank slots** `rank < k` — the
positions a reader actually pays for.

### 4.2 Unique-session ranking

The unique-session ranking is the distinct sessions covered by base units,
in first-appearance order over the **whole** result list, cut at `k`. It is
reported under names ending `_uniq` and never as plain `@k`.

Both views are published because they answer different questions:
`session_any@5` is "was evidence in the first five results", while
`session_any_uniq@5` is "was evidence among the first five *distinct*
sessions the tool surfaced, however deep it had to go". A gap between them
is rank-slot waste. Publishing only the collapsed view under an `@k` label
overstates retrieval — see §9.1.

Ordering rule for a unit that covers several sessions: its sessions enter
the unique list in sorted order at that rank.

### 4.3 Repeated units and duplicate result ids

- **Duplicate result id** — the same handle twice in one result list. The
  run gate refuses to score it (`duplicates="fail"`). The
  audit policy `duplicates="collapse"` scores the run with the repeat
  earning nothing, and reports `integrity.duplicate_handle_hits`.
- **Repeated unit** — two different handles that resolve to the same
  `(session_id, index)`. Only the first appearance earns gain; later ones
  are rank-slot waste and are counted in `integrity.repeated_unit_hits`.
- In both cases the wasted slot is **not** removed from the ranking. Its
  discount still applies to everything below it, which is what makes
  same-unit waste visible in nDCG instead of free.

### 4.4 Discount

`D(r) = 1 / log2(r + 2)` for a 0-based rank slot `r`. `DCG@k = Σ_{r<k}
gain(r) · D(r)`.

### 4.5 The ideal-nDCG denominator

`IDCG@k` is built from the **corpus**, not from what the run returned:

1. take the grade of every unit in this question's corpus under the run's
   granularity;
2. map to gains `2^g − 1`, sort descending;
3. `IDCG@k = Σ_{i<min(k, |corpus|)} gain_sorted[i] · D(i)`.

`nDCG@k = DCG@k / IDCG@k`, and is undefined (`null`) when `IDCG@k = 0`.

Consequences, all of them intended:

- the denominator is a constant of the question, so a run cannot lower its
  own score by finding *more* relevant units (§9.2);
- nDCG is comparable across arms and across k;
- when fewer than `k` relevant units exist, the denominator stops growing
  rather than assuming `k` relevant units exist.

**Only base-corpus units enter the ideal ranking.** Consolidated
derivations (session abstractions, timelines, preference perspectives) are
an arm-specific addition to the substrate; letting them enlarge the ideal
would make the denominator depend on the arm, and letting them earn gain
against a base-corpus ideal would allow nDCG > 1. They are measured
separately (§6.6).

---

## 5. What makes a run unscorable

Fail closed. Each of these raises rather than degrading to a zero:

1. **Search error** on the query. A failed search is not a miss.
2. **Rank slots** that are not a contiguous `0..n-1` permutation.
3. **Unattributable hit** — a result that maps to no ingested unit and
   carries no derivation provenance. Silently scoring it as irrelevant
   would hide an ingest/handle-map bug as a retrieval result.
4. **Duplicate result id** under the default policy (§4.3).
5. **Provenance mismatch** — a hit claiming a unit the question's corpus
   does not contain (`(session_id, index)` outside the inventory).
6. **Missing qrels** for a question present in the run.

---

## 6. Metrics

Every metric is computed per query, then **macro-averaged** over the
queries eligible for it. `null` means "not eligible", never 0.0, and an
ineligible query is excluded from the mean rather than counted as a miss.

`K = {1, 3, 5, 10, 20}` — every k the harness reports. All metrics below
are defined at all five.

### 6.1 Eligibility

| family | eligible when |
|---|---|
| `session_*` | not abstention, `answer_session_ids` non-empty |
| `turn_*`, `ndcg_turn`, `mrr_turn` | not abstention, turn-level granularity, ≥1 answer unit |
| `turn_complete` | as above **and** turn-complete (§3) |
| `abstention_*` | abstention with a labelled distractor session |

### 6.2 Session level (secondary qrels)

Over base units at `rank < k`, `E` = `answer_session_ids`, `C` = evidence
sessions covered:

- `session_any@k` = `1` if `C` non-empty
- `session_coverage@k` = `|C| / |E|`
- `session_complete@k` = `1` if `C = E`
- `session_any_uniq@k`, `session_coverage_uniq@k`,
  `session_complete_uniq@k` — the same three over the unique-session
  prefix (§4.2)

`session_complete@k` is complete multi-session evidence recovery; read it
on the `multi_session` group of `by_evidence_sessions`.

### 6.3 Turn level (primary qrels)

Over base units at `rank < k`, `A` = answer units, `F` = answer units
found:

- `turn_any@k` = `1` if `F` non-empty
- `turn_coverage@k` = `|F| / |A|`
- `turn_complete@k` = `1` if `F = A` (turn-complete questions only)

### 6.4 nDCG and MRR

- `ndcg_turn@k` — graded (§2.3) over base units, corpus ideal (§4.5).
  This is the headline nDCG.
- `ndcg_session@k` — binary session relevance over base units, corpus
  ideal counted over units living in an evidence session.
- `mrr_turn@k` — `1/(r+1)` for the first base unit at `rank < k` covering
  an answer turn, else `0`. **Capped at k**: evidence at rank 15 scores
  `0` at `mrr_turn@10` and `1/16` at `mrr_turn@20`. `MRR@10` is the
  reported headline.
- `mrr_session@k` — the same on session credit.

### 6.5 Abstention

- `abstention_distractor_any@k` = `1` if a unit of the labelled
  `answer_*_abs` session appears at `rank < k`.

There is no correct evidence for these questions, so this is not a recall
metric: it measures how often the tempting near-miss is placed in front of
the reader, which is the retrieval-side driver of a forced false positive.
Answer-side abstention accuracy stays in the QA block.

### 6.6 Substrate diagnostic

- `substrate_session_any@k`, `substrate_session_coverage@k` — session
  credit counting base units **plus** single-session derived abstractions.

Corpus-wide derivations (timeline, preference perspective) never earn
coverage credit in any metric: they cover every session by construction,
so crediting them would pin recall at 1.0 whenever one is retrieved. Their
retrieval frequency is reported in `integrity.corpus_unit_hits`.

### 6.7 Integrity counters

`hits`, `duplicate_handle_hits`, `repeated_unit_hits`, `corpus_unit_hits`,
`session_abstraction_hits` — summed over the run and published with the
scores. A run with a non-zero `duplicate_handle_hits` was scored under the
audit policy and says so.

### 6.8 Breakdowns

`overall`, `by_question_type`, and `by_evidence_sessions`
(`single_session` = exactly one evidence session, `multi_session` = more
than one; abstention questions in neither). Group sizes are published
alongside in `counts`.

---

## 7. Aggregation and reproducibility

- Queries are processed in **question-id sorted order**, so the summation
  order of every mean is fixed.
- A published aggregate is `round(sum(values) / len(values), 6)`.
- Two implementations agree when every aggregate matches within `1e-9`
  absolute. The second implementation in `harness/proxima_bench/verify/` performs this check and
  raises an error on disagreement.
- On fresh runs both scorers consume the dataset and `answers.jsonl`.
  Published records omit answer text. The [data guide](data.md) describes
  the separate calculation of the paired complete-evidence endpoint.

---

## 8. Oracle-field rejection

`answer`, `has_answer`, `answer_session_ids`, `question_id`,
`question_type`, `is_evidence` and friends may never reach the ingest or
the query. `harness/proxima_bench/oracle_guard.py` is the single choke
point for the LongMemEval-S ingestion and search checks.

The guard is an **allowlist**: an argument key that is not explicitly
permitted is rejected, because the leak we cannot enumerate in advance is
a field somebody adds later.

- Every ingest lane is covered: `core_remember`, `core_record_utterance`
  and the consolidate stage's `core_derive`. A model-written session
  summary is still ingest input.
- Indexed surfaces — `title`, `body`, `tags` (memories) and `text`
  (utterances) — must contain no oracle key at any depth, no question id,
  and no haystack session id. LongMemEval names evidence sessions
  `answer_*`, so a session id in indexed text is a label leak. Matching is
  at token boundaries, not bare substring.
- Control surfaces — `idempotency_key` and `source_batch_key` — may carry
  the question id and session id as a namespace, because they are not
  indexed. The guard excludes `conversation_id` because it is indexed.
- The query must be the user's question verbatim, truncated to
  `MAX_QUERY_CHARS`. No rewriting, expansion, or filter argument.
- `scrub_turn` is the only sanctioned way to turn a dataset turn into
  ingest text; it returns `role` and `content` and raises on any other
  field.

Verified over all 500 cases and 124,351 round-granularity ingest records:
zero leaks. The test suite keeps a five-case slice of the same check.
