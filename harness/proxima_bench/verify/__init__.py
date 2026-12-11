"""Independent reconstruction of the LongMemEval retrieval aggregates.

Written from `docs/scoring-preregistration.md` alone. It shares no code
with `proxima_bench.scoring` — importing anything from that package here
would defeat the purpose and is asserted against in the test suite. A
score that only one implementation can produce is not publishable.
"""

from .recompute import ReconciliationError, compare, recompute

__all__ = ["ReconciliationError", "compare", "recompute"]
