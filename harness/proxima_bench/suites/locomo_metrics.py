"""LoCoMo answer metrics, as two published evaluations compute them.

The Mem0 paper (arXiv:2504.19413) and the LoCoMo paper (arXiv:2402.17753)
both report "F1", and they are not the same number:

- **Mem0** (`evaluation/metrics/utils.py` at `aae5989e`, borrowed from A-Mem):
  F1 over the *sets* of tokens after lowercasing and replacing `. , ! ?` by
  spaces; BLEU-1 is `nltk.sentence_bleu` with weights `(1, 0, 0, 0)` and
  smoothing method 1 over `nltk.word_tokenize` of the lowercased strings.
- **LoCoMo** (`task_eval/evaluation.py` at `3eb6f2c5`): F1 over the *multiset*
  of Porter-stemmed tokens after removing punctuation, commas and the words
  `a an the and`; a multi-hop answer (category 1) is split at commas and each
  gold part takes its best-matching predicted part; an open-domain gold answer
  (category 3) is cut at its first `;`.

Both are computed for every answer, so a row can be read against either paper.

Known difference: upstream averages with `numpy.mean` and pandas, this module
with `math.fsum`. The two can differ in the last bit of a float, which a mean
rounded to four places shows only on an exact tie.
"""

from __future__ import annotations

import math
import string
from collections import Counter
from pathlib import Path

import nltk
import regex
from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

# `nltk.word_tokenize` needs the `punkt_tab` tables; `scripts/fetch-datasets.sh
# locomo` puts them here, so no run downloads anything.
NLTK_DATA = Path(__file__).resolve().parents[3] / "data" / "nltk_data"
if str(NLTK_DATA) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA))

_STEMMER = PorterStemmer()
_PUNCTUATION = set(string.punctuation)
# `regex`, as upstream: its `\b` counts a combining mark as part of the word,
# the standard library's `re` does not.
_ARTICLES = regex.compile(r"\b(a|an|the|and)\b")


def _mem0_tokens(text: str) -> list[str]:
    """`simple_tokenize` of Mem0's `metrics/utils.py`."""
    return (
        str(text).lower().replace(".", " ").replace(",", " ").replace("!", " ").replace("?", " ").split()
    )


def mem0_f1(prediction: str, reference: str) -> float:
    """Token-set F1 as in Mem0's `calculate_metrics`; an empty side scores 0."""
    if not prediction or not reference:
        return 0.0
    pred = set(_mem0_tokens(prediction.strip()))
    ref = set(_mem0_tokens(reference.strip()))
    if not pred or not ref:
        return 0.0
    common = len(pred & ref)
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def mem0_bleu1(prediction: str, reference: str) -> float:
    """BLEU-1 as in Mem0's `calculate_bleu_scores`."""
    pred = nltk.word_tokenize(prediction.lower())
    ref = [nltk.word_tokenize(reference.lower())]
    if not pred:
        return 0.0
    return float(
        sentence_bleu(ref, pred, weights=(1, 0, 0, 0), smoothing_function=SmoothingFunction().method1)
    )


def _locomo_tokens(text: str) -> list[str]:
    """Stemmed tokens of LoCoMo's `normalize_answer`, in its order of steps."""
    text = text.replace(",", "").lower()
    text = "".join(ch for ch in text if ch not in _PUNCTUATION)
    text = _ARTICLES.sub(" ", text)
    return [_STEMMER.stem(word) for word in text.split()]


def _locomo_f1_single(prediction: str, reference: str) -> float:
    pred, ref = _locomo_tokens(prediction), _locomo_tokens(reference)
    same = sum((Counter(pred) & Counter(ref)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def locomo_f1(prediction: str, reference: str, category: int) -> float:
    """F1 as in LoCoMo's `eval_question_answering` for the scored categories 1 to 4."""
    if category == 1:
        predictions = [p.strip() for p in prediction.split(",")]
        references = [r.strip() for r in reference.split(",")]
        return math.fsum(
            max(_locomo_f1_single(p, r) for p in predictions) for r in references
        ) / len(references)
    if category == 3:
        reference = reference.split(";")[0].strip()
    if category in (2, 3, 4):
        return _locomo_f1_single(prediction, reference)
    raise ValueError(f"category {category} is not scored")
