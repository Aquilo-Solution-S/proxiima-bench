"""Frozen LongMemEval retrieval scorer (primary implementation).

Definitions live in `docs/scoring-preregistration.md`; this package is the
executable form of that document. The independent reconstruction that must
agree with it lives in `proxima_bench.verify` and shares no code with it.
"""

from .qrels import K_VALUES, QueryQrels, build_qrels, load_qrels
from .runrecord import Hit, RunRecord, RunRecordError, normalize_record
from .scorer import score_query, score_run

__all__ = [
    "K_VALUES",
    "Hit",
    "QueryQrels",
    "RunRecord",
    "RunRecordError",
    "build_qrels",
    "load_qrels",
    "normalize_record",
    "score_query",
    "score_run",
]
