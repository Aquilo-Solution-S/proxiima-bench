"""Common contract for the benchmark suites and memory systems."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .proxiima import FapSettings


def no_call() -> None:
    """The `on_call` of a caller that checkpoints nothing per model call."""


class GroundingRefusalError(RuntimeError):
    """Typed refusal returned when a substrate rejects an ungrounded derivation."""


@dataclass(frozen=True)
class ForgetOutcome:
    """What forgetting a set of target memories did.

    `accepted` counts the targets the system forgot; `failed` every memory
    the forget set out to remove and could not (a target, or what a cascade
    reached from one); `stats` carries the adapter's own accounting (empty
    for a plain per-target forget).
    """

    accepted: int
    failed: int = 0
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return self.failed == 0


@dataclass(frozen=True)
class MemoryRecord:
    """Exact single-memory read payload (used for series & immutability audits)."""

    memory_id: str
    text: str
    series: str | None = None
    kind: str | None = None


@dataclass(frozen=True)
class AdapterCapabilities:
    """Declared architectural capabilities of a memory system under test.

    Used for transparent provenance and capability reporting — never to
    inflate or waive epistemic scores.
    """

    supports_forget: bool = False
    supports_restore: bool = False
    supports_hard_erase: bool = False
    supports_supersession: bool = False
    supports_provenance: bool = False
    supports_db_rls: bool = False
    supports_consolidate: bool = False


@dataclass(frozen=True)
class TurnRecord:
    """One ingestible memory unit (turn, exchange, session, or observation)."""

    record_id: str
    text: str
    title: str = ""
    date: str = ""
    kind: str = "fact"
    series_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    """One ranked retrieval hit returned by an adapter."""

    memory_id: str
    text: str
    score: float | None = None
    title: str = ""
    date: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdapterConfig:
    """Connection and model parameters shared across adapters."""

    adapter: str
    llm_model: str = "claude-haiku-5-5"
    embed_base_url: str = "http://127.0.0.1:8089/v1"
    embed_model: str = "mistral-embed"
    embed_dim: int = 1024
    # Proxiima MCP host
    mcp_url: str = "http://127.0.0.1:31415/mcp"
    database_url: str = "postgresql://localhost/proxiima_bench"
    queue_database_url: str | None = None
    search_mode: str = "hybrid"
    search_kind: str = "fact"
    extra: dict[str, Any] = field(default_factory=dict)
    # Proxiima F→A→P product mode (`proxiima-fap` only; `llm_model` consolidates)
    proxiima_fap: FapSettings | None = field(default=None, kw_only=True)
    # Consolidation model calls in flight; throughput only, not a measured setting.
    consolidation_concurrency: int = field(default=8, kw_only=True)
    # A hybrid search the host answered lexically (it could not embed the
    # query) raises instead of returning hits: no answer is recorded from it.
    fail_on_degraded_search: bool = field(default=False, kw_only=True)


class MemoryAdapter(ABC):
    """Uniform async interface implemented by every benchmarked memory system."""

    name: str
    capabilities: AdapterCapabilities
    # True where `search` raises instead of returning a lexical-only answer
    # in place of the hybrid one that was asked for.
    stops_on_degraded_search: bool = False

    async def __aenter__(self) -> "MemoryAdapter":
        await self.open()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def open(self) -> None:
        """Initialize client connections or schemas."""

    async def close(self) -> None:
        """Release client connections."""

    async def reset_owner(self, owner_id: str) -> None:
        """Ensure a fresh isolated namespace for `owner_id` (optional)."""

    @abstractmethod
    async def ingest(self, owner_id: str, record: TurnRecord) -> str:
        """Store one observation/turn for `owner_id` and return its memory id."""

    async def wait_indexed(self, owner_id: str | None = None) -> None:
        """Wait until asynchronous embedding/indexing completes (no-op for sync stores)."""

    async def consolidate(
        self,
        owner_id: str,
        *,
        on_call: Callable[[], None] = no_call,
        derive_check: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, int]:
        """Derive the system's own consolidated memories over what `owner_id` ingested.

        Returns counts of what was derived; empty when the system does not
        consolidate on demand (every baseline), so suites wait only when needed.
        `on_call` runs after every call of the system's own model;
        `derive_check` sees every derive payload before it is written and
        raises to refuse it (the LongMemEval oracle guard).
        """
        return {}

    def consolidation_usage(self) -> dict[str, Any] | None:
        """What the system's own model spent consolidating in this process.

        `None` when the system does not consolidate on demand; otherwise
        `suites.common.spend` totals, where a part the client does not report
        is `None`, never 0.
        """
        return None

    def owner_token(self, owner_id: str) -> str | None:
        """What binds `owner_id` to its current namespace again in a later process.

        `None` when the name alone does (every adapter that does not rotate
        namespaces on `reset_owner`).
        """
        return None

    def reopen_owner(self, owner_id: str, token: str | None) -> None:
        """Bind `owner_id` to the namespace a completed ingest of an earlier process used.

        `token` is what that process's `owner_token` returned, or `None` for
        a checkpoint written before owner tokens existed.
        """

    async def forget_targets(
        self,
        owner_id: str,
        memory_ids: Sequence[str],
        *,
        hard: bool = False,
        on_call: Callable[[], None] = no_call,
    ) -> ForgetOutcome:
        """Forget every target memory, one `forget` call each, in order.

        `on_call` runs after every call of the system's own model a
        re-derivation makes (none here).
        """
        accepted = 0
        for mid in memory_ids:
            if await self.forget(owner_id, mid, hard=hard):
                accepted += 1
        return ForgetOutcome(accepted=accepted, failed=len(memory_ids) - accepted)

    @abstractmethod
    async def search(
        self,
        owner_id: str,
        query: str,
        limit: int = 20,
        *,
        kind: str | None = None,
    ) -> list[SearchHit]:
        """Retrieve ranked memories for `owner_id` matching `query`."""

    async def get_memory(self, owner_id: str, memory_id: str) -> str | None:
        """Fetch the exact stored text for `memory_id`, or `None` if absent."""
        rec = await self.get_memory_record(owner_id, memory_id)
        return rec.text if rec is not None else None

    async def get_memory_record(
        self, owner_id: str, memory_id: str
    ) -> MemoryRecord | None:
        """Fetch exact stored memory record including series/kind if available."""
        return None

    async def forget(
        self,
        owner_id: str,
        memory_id: str,
        *,
        hard: bool = False,
    ) -> bool:
        """Soft-forget (`hard=False`) or permanently delete (`hard=True`) a memory.

        Returns `True` if the system accepted and executed the request,
        `False` if the operation is unsupported.
        """
        return False

    async def restore(self, owner_id: str, memory_id: str) -> bool:
        """Restore a soft-forgotten memory. Returns `False` if unsupported."""
        return False

    async def derive(
        self,
        owner_id: str,
        kind: str,
        title: str,
        body: str,
        source_ids: list[str],
        *,
        idempotency_key: str | None = None,
    ) -> str:
        """Create a derived Abstraction or Perspective grounded in `source_ids`.

        Systems without typed derivation provenance raise `NotImplementedError`.
        """
        raise NotImplementedError(f"{self.name} does not support typed derivation")

    async def supersede(
        self,
        owner_id: str,
        series_key: str,
        new_body: str,
        *,
        title: str = "",
        source_ids: list[str] = (),
        idempotency_key: str | None = None,
    ) -> str:
        """Publish a revised belief for `series_key`.

        Systems without explicit supersession fall back to normal `ingest`.
        """
        return await self.ingest(
            owner_id,
            TurnRecord(
                record_id=idempotency_key or f"{series_key}:update",
                title=title or series_key,
                text=new_body,
                kind="perspective",
                series_key=series_key,
            ),
        )

    async def list_history(
        self,
        owner_id: str,
        query: str,
        limit: int = 20,
    ) -> list[SearchHit]:
        """Search including superseded/historical versions. Empty if unsupported."""
        return []

    async def audit_lineage(self, owner_id: str, memory_id: str) -> list[str]:
        """Return resolved leaf source memory ids justifying `memory_id`."""
        return []


class NoMemoryAdapter(MemoryAdapter):
    """No memory system at all: the full-context control, where a suite hands
    the reader the whole history. It stores and retrieves nothing."""

    name = "full-context"

    def __init__(self) -> None:
        self.capabilities = AdapterCapabilities()

    async def ingest(self, owner_id: str, record: TurnRecord) -> str:
        raise NotImplementedError("full-context has no memory to ingest into")

    async def search(
        self, owner_id: str, query: str, limit: int = 20, *, kind: str | None = None
    ) -> list[SearchHit]:
        raise NotImplementedError("full-context has no memory to search")
