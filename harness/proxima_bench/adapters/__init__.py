"""Multi-system memory adapter registry."""

from __future__ import annotations

from .base import (
    AdapterCapabilities,
    AdapterConfig,
    ForgetOutcome,
    GroundingRefusalError,
    MemoryAdapter,
    MemoryRecord,
    NoMemoryAdapter,
    SearchHit,
    TurnRecord,
)
from .consolidation import (
    ConsolidationStrategy,
    LmeSessionStrategy,
    SessionProfileStrategy,
)
from .proxiima import (
    CascadeForget,
    FapSettings,
    ProxiimaAdapter,
    ProxiimaRetrieval,
    lexical_echo,
)
