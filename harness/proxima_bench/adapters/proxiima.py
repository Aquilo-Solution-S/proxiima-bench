"""Proxiima v0.1.1+ MCP adapter (`proxiima-raw`, `proxiima-consolidated`, `proxiima-fap`).

Talks to `proxima-bench-host` over Streamable HTTP MCP (`ProximaMcpClient`)
using the exact v0.1.1 core tool + resource contracts:
  - Tools:
      - `core_remember`
      - `core_derive` (including `supersedes` for versioned Perspective/Abstraction updates)
      - `core_search_memories` (`supersession`: `heads_only` | `all`, `kind`: `Fact` | `Abstraction` | `Perspective`)
      - `core_forget` / `core_restore`
  - Resources (`resources/read`):
      - `proxiima://memory/{id}?version=exact`
      - `proxiima://memory/{id}/lineage?direction=ancestors|descendants&depth=…&limit=…`

`proxiima-fap` is the F→A→P product mode, configured by one `FapSettings`: a
`ConsolidationStrategy` derives over what the owner ingested, `ProxiimaRetrieval`
searches one lane per kind (with optional 1-hop `origin` grounding), and
`CascadeForget` forgets every lineage descendant of a forgotten Fact and
re-derives what it forgot from the survivors.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import re
import time
import urllib.parse
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..mcpclient import (
    McpProtocolError,
    McpResourceNotFoundError,
    McpToolError,
    ProximaMcpClient,
)
from ..stages import _chat_client, _ensure_queue_inspection_role, _psql
from .base import (
    AdapterCapabilities,
    AdapterConfig,
    ForgetOutcome,
    GroundingRefusalError,
    MemoryAdapter,
    MemoryRecord,
    SearchHit,
    TurnRecord,
    no_call,
)
from ..suites.common import spend
from .consolidation import (
    ConsolidationStrategy,
    Consolidator,
    OwnerLedger,
    session_date,
    strip_session_header,
)

_OWNER_NS = uuid.UUID("6b1b0a52-9f7e-4f7d-9a5e-0000000000a1")
_MODES = ("raw", "consolidated", "fap")


@dataclass(frozen=True)
class ProxiimaRetrieval:
    """`proxiima-fap` retrieval: one search per kind, so derived memories never take a Fact slot.

    The result is the Fact lane in date order, then the active Abstractions,
    then the active Perspectives, each handle once. `expand_origins_from_abs`
    follows `origin` edges one hop up from that many top Abstraction hits and
    adds at most `max_origin_facts` live grounding Facts the Fact lane missed
    (verified settings: 2 / 5 for a Haiku answerer, 3 / 10 for Sonnet).
    """

    fact_k: int | None = None  # None: the caller's `limit`
    abstraction_k: int = 5
    perspective_k: int = 2
    expand_origins_from_abs: int = 0
    max_origin_facts: int = 0
    derived_as_index_only: bool = False

    def __post_init__(self) -> None:
        if self.fact_k is not None and self.fact_k < 1:
            raise ValueError("fact_k must be >= 1")
        for name in ("abstraction_k", "perspective_k", "expand_origins_from_abs", "max_origin_facts"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if (self.expand_origins_from_abs > 0) != (self.max_origin_facts > 0):
            raise ValueError("expand_origins_from_abs and max_origin_facts are set together")
        if self.expand_origins_from_abs > self.abstraction_k:
            raise ValueError("expand_origins_from_abs cannot exceed abstraction_k: it walks retrieved Abstractions")
        if self.derived_as_index_only and not self.expand_origins_from_abs:
            raise ValueError(
                "derived_as_index_only needs expand_origins_from_abs > 0: "
                "Abstractions act only as a provenance index for origin Facts"
            )
        if self.derived_as_index_only and self.perspective_k > 0:
            raise ValueError("derived_as_index_only omits Perspectives; set perspective_k=0")


EchoVerifier = Callable[[str, str], Awaitable[bool]]

_ECHO_STOPWORDS = frozenset(
    "user assistant that this with from have your about what when will would there their they "
    "them been were just like also some into more very really here know want make sure thanks "
    "thank sounds great good could should which where while than then because".split()
)
_ECHO_WORD = re.compile(r"\w+")
_SENTENCE_END = frozenset(".!?:\n")


def _echo_words(text: str) -> tuple[set[str], set[str]]:
    """`text`'s (content words, value words), lowercased.

    A value word carries what the sentence states: a number, an identifier
    (`pin_998877`) or a name capitalized inside a sentence (`Berlin`). Content
    words are the value words and every other word of four or more letters,
    common ones aside.
    """
    content: set[str] = set()
    values: set[str] = set()
    end = 0
    for match in _ECHO_WORD.finditer(text):
        word, low = match.group(), match.group().lower()
        initial = end == 0 or any(ch in _SENTENCE_END for ch in text[end : match.start()])
        end = match.end()
        if any(ch.isdigit() for ch in word) or "_" in word or (word[0].isupper() and not initial and word != "I"):
            values.add(low)
            content.add(low)
        elif len(low) >= 4 and low not in _ECHO_STOPWORDS:
            content.add(low)
    return content, values


async def lexical_echo(target: str, candidate: str) -> bool:
    """Default echo verifier: `candidate` repeats every value word and most content words of `target`.

    "Yes, I noted that you live in Berlin." repeats "I live in Berlin.";
    "I live in London." does not, for all the words they share.
    """
    content, values = _echo_words(target)
    seen = {w.lower() for w in _ECHO_WORD.findall(candidate)}
    return bool(content) and values <= seen and 2 * len(content & seen) > len(content)


@dataclass(frozen=True)
class CascadeForget:
    """`proxiima-fap` forgetting: each target with every lineage descendant, then re-derivation.

    Soft only: a hard erase is refused. Only a complete cascade re-derives,
    and only the units it forgot; one that left a memory behind reports
    `failed` and rebuilds nothing. With `discover_echo_turns`, the Facts among
    the top `echo_search_k` hits for a target's text that `echo_verifier`
    judges a repetition of it are forgotten and cascaded too. Off by default:
    only the mapped targets go.
    """

    discover_echo_turns: bool = False
    echo_search_k: int = 10
    echo_verifier: EchoVerifier = lexical_echo


@dataclass(frozen=True)
class FapSettings:
    """What `proxiima-fap` adds to the raw mode; a combination that cannot work is refused here."""

    retrieval: ProxiimaRetrieval = field(default_factory=ProxiimaRetrieval)
    consolidation: ConsolidationStrategy | None = None
    cascade: CascadeForget | None = None

    def __post_init__(self) -> None:
        if self.retrieval.expand_origins_from_abs and self.consolidation is None:
            raise ValueError(
                "expand_origins_from_abs walks Abstractions, and a Fact-only run derives none: "
                "choose a consolidation strategy"
            )
        if self.cascade is not None and self.consolidation is not None and not self.consolidation.grounds_every_read:
            raise ValueError(
                f"{self.consolidation.name} does not ground every Fact it reads, "
                "so a cascade forget would leave their text behind"
            )

_GROUNDING_REFUSAL_MARKERS = (
    "source_handles must be nonempty",
    "cannot be derived from",
    "layering",
    "invalid_input",
    "not found",
    "not_found",
    "unknown memory",
    "origins",
)


def _to_owner_uuid(owner_id: str, epoch: int = 0) -> str:
    """The owner namespace of a never-reset owner (epoch 0).

    Epoch 1 is where the harness put an owner after its first `reset_owner`
    before owner tokens existed; `reopen_owner` finds such a checkpoint there.
    """
    if epoch == 0:
        try:
            return str(uuid.UUID(owner_id))
        except ValueError:
            return str(uuid.uuid5(_OWNER_NS, owner_id))
    return str(uuid.uuid5(_OWNER_NS, f"{owner_id}#epoch:{epoch}"))


def _mcp_kind(kind: str | None) -> str | None:
    if kind is None:
        return None
    mapping = {
        "fact": "Fact",
        "abstraction": "Abstraction",
        "perspective": "Perspective",
    }
    return mapping.get(kind.strip().lower(), kind)


class DegradedSearchError(RuntimeError):
    """The host answered a semantic or hybrid search with lexical results only."""


class ProxiimaAdapter(MemoryAdapter):
    """Live Proxiima v0.1.1+ adapter over Streamable HTTP MCP."""

    def __init__(
        self,
        config: AdapterConfig,
        *,
        mode: str = "raw",
        http: httpx.AsyncClient | None = None,
        llm: Any = None,
    ) -> None:
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {', '.join(_MODES)}, got {mode!r}")
        self._config = config
        self.stops_on_degraded_search = config.fail_on_degraded_search
        self._mode = mode
        self._owns_http = http is None
        self._http = http
        self._clients: dict[str, ProximaMcpClient] = {}
        self._client_locks: dict[str, asyncio.Lock] = {}
        # owner_id -> its namespace since `reset_owner` or `reopen_owner`.
        self._owners: dict[str, str] = {}
        # Track series head handles for `supersede`: (owner_uuid, series_key) -> handle
        self._series_heads: dict[tuple[str, str], str] = {}
        if mode != "fap" and config.proxiima_fap is not None:
            raise ValueError(f"proxiima_fap settings need mode 'fap', not {mode!r}")
        fap = (config.proxiima_fap or FapSettings()) if mode == "fap" else None
        self._retrieval = fap.retrieval if fap else None
        self._consolidation = fap.consolidation if fap else None
        self._cascade = fap.cascade if fap else None
        self._ledgers: dict[str, OwnerLedger] = {}  # owner_uuid -> what it holds
        self._llm = llm  # the consolidation model's client; built on first use
        self._llm_sem = asyncio.Semaphore(config.consolidation_concurrency)
        self.name = f"proxiima-{mode}"
        self.capabilities = AdapterCapabilities(
            supports_forget=True,
            supports_restore=True,
            # MCP surface exposes soft-forget + restore; physical owner erase
            # is exercised via the Rust Engine (`causa-bench` T3).
            supports_hard_erase=False,
            supports_supersession=True,
            supports_provenance=True,
            supports_db_rls=True,
            supports_consolidate=mode in ("consolidated", "fap"),
        )

    async def open(self) -> None:
        if self._http is None:
            limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
            self._http = httpx.AsyncClient(timeout=120.0, limits=limits)

    async def close(self) -> None:
        for client in list(self._clients.values()):
            await client.close()
        self._clients.clear()
        self._client_locks.clear()
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    def _effective_owner_uuid(self, owner_id: str) -> str:
        return self._owners.get(owner_id) or _to_owner_uuid(owner_id)

    def owner_token(self, owner_id: str) -> str | None:
        return self._effective_owner_uuid(owner_id)

    def reopen_owner(self, owner_id: str, token: str | None) -> None:
        self._owners[owner_id] = str(uuid.UUID(token)) if token is not None else _to_owner_uuid(owner_id, 1)

    async def _client_for(self, owner_id: str) -> ProximaMcpClient:
        owner_uuid = self._effective_owner_uuid(owner_id)
        client = self._clients.get(owner_uuid)
        if client is not None:
            return client
        lock = self._client_locks.setdefault(owner_uuid, asyncio.Lock())
        async with lock:
            client = self._clients.get(owner_uuid)
            if client is None:
                assert self._http is not None
                client = ProximaMcpClient(self._config.mcp_url, owner_uuid, self._http)
                await client.initialize()
                self._clients[owner_uuid] = client
            return client

    async def reset_owner(self, owner_id: str) -> None:
        old_uuid = self._effective_owner_uuid(owner_id)
        old = self._clients.pop(old_uuid, None)
        self._client_locks.pop(old_uuid, None)
        if old is not None:
            await old.close()
        for key in [k for k in self._series_heads if k[0] == old_uuid]:
            self._series_heads.pop(key, None)
        self._ledgers.pop(old_uuid, None)
        # A namespace no process used before: a retry after a crash never
        # lands in what the crashed process wrote, or replays its keys.
        self._owners[owner_id] = str(uuid.uuid4())

    async def ingest(self, owner_id: str, record: TurnRecord) -> str:
        client = await self._client_for(owner_id)
        title = (record.title or record.record_id or "Memory")[:240]
        body = (
            f"Session date: {record.date}\n\n{record.text}"
            if record.date and not record.text.startswith("Session date:")
            else record.text
        )[:19_500]
        args: dict[str, Any] = {
            "title": title,
            "body": body,
            "tags": [],
            "idempotency_key": record.record_id[:200],
        }
        out = await client.call_tool("core_remember", args)
        handle = out.get("handle") or out.get("memory") or ""
        if not handle:
            raise RuntimeError(f"core_remember returned no handle: {out!r}")
        if self._consolidation is not None:
            # What a prompt reads is what Proxiima stored, never more.
            self._ledger(owner_id).facts.setdefault(str(handle), dataclasses.replace(record, text=body))
        return str(handle)

    def _ledger(self, owner_id: str) -> OwnerLedger:
        return self._ledgers.setdefault(self._effective_owner_uuid(owner_id), OwnerLedger())

    def _consolidator(
        self,
        owner_id: str,
        on_call: Callable[[], None],
        derive_check: Callable[[dict[str, Any]], Any] | None = None,
    ) -> Consolidator:
        if self._llm is None:
            assert self._http is not None
            self._llm = _chat_client(self._config.llm_model, self._http)
        return Consolidator(
            owner_id=owner_id,
            ledger=self._ledger(owner_id),
            llm=self._llm,
            model=self._config.llm_model,
            semaphore=self._llm_sem,
            derive_fn=functools.partial(self.derive, owner_id, check=derive_check),
            on_call=on_call,
        )

    async def consolidate(
        self,
        owner_id: str,
        *,
        on_call: Callable[[], None] = no_call,
        derive_check: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, int]:
        if self._consolidation is None:
            return {}
        return await self._consolidation.consolidate(self._consolidator(owner_id, on_call, derive_check))

    def consolidation_usage(self) -> dict[str, Any] | None:
        if self._consolidation is None:
            return None
        if self._llm is None:  # nothing consolidated in this process
            return {"model": self._config.llm_model, **spend({})}
        summary = self._llm.usage_summary() if hasattr(self._llm, "usage_summary") else None
        return {"model": self._config.llm_model, **spend(summary)}

    async def derive(
        self,
        owner_id: str,
        kind: str,
        title: str,
        body: str,
        source_ids: list[str],
        *,
        idempotency_key: str | None = None,
        supersedes: str | None = None,
        check: Callable[[dict[str, Any]], Any] | None = None,
    ) -> str:
        client = await self._client_for(owner_id)
        mcp_kind = _mcp_kind(kind) or kind
        args: dict[str, Any] = {
            "kind": mcp_kind,
            "title": (title or "Derived memory")[:240],
            "body": body[:19_500],
            "source_handles": list(source_ids),
            "model_id": self._config.llm_model[:120],
        }
        if idempotency_key:
            args["idempotency_key"] = idempotency_key[:200]
        if supersedes:
            args["supersedes"] = supersedes
        if check is not None:
            check(args)  # raises to refuse the payload as it would be sent
        try:
            out = await client.call_tool("core_derive", args)
        except McpProtocolError:
            raise
        except McpToolError as err:
            msg_lower = str(err).lower()
            if any(marker in msg_lower for marker in _GROUNDING_REFUSAL_MARKERS):
                raise GroundingRefusalError(str(err)) from err
            raise
        handle = out.get("handle") or out.get("memory") or ""
        if not handle:
            raise RuntimeError(f"core_derive returned no handle: {out!r}")
        return str(handle)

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
        """Publish or revise a grounded Perspective on `series_key`.

        Respects Proxiima's strict `F -> A -> P` layering: derives a grounding
        Abstraction over `source_ids` first and then derives (or supersedes)
        the Perspective from that Abstraction.
        """
        owner_uuid = self._effective_owner_uuid(owner_id)
        src_list = list(source_ids)
        if not src_list:
            f_id = await self.ingest(
                owner_id,
                TurnRecord(
                    record_id=f"{idempotency_key or series_key}:fact",
                    title=title or series_key,
                    text=new_body,
                ),
            )
            src_list = [f_id]

        abs_key = (
            f"{idempotency_key}:abs"
            if idempotency_key
            else f"{series_key}:abs:{uuid.uuid4().hex[:8]}"
        )
        abs_handle = await self.derive(
            owner_id,
            "Abstraction",
            title=f"Abstraction — {title or series_key}",
            body=new_body,
            source_ids=src_list,
            idempotency_key=abs_key,
        )

        prev_head = self._series_heads.get((owner_uuid, series_key))
        persp_key = (
            f"{idempotency_key}:persp"
            if idempotency_key
            else f"{series_key}:persp:{uuid.uuid4().hex[:8]}"
        )
        persp_handle = await self.derive(
            owner_id,
            "Perspective",
            title=title or series_key,
            body=new_body,
            source_ids=[abs_handle],
            idempotency_key=persp_key,
            supersedes=prev_head,
        )
        self._series_heads[(owner_uuid, series_key)] = persp_handle
        return persp_handle

    async def search(
        self,
        owner_id: str,
        query: str,
        limit: int = 20,
        *,
        kind: str | None = None,
    ) -> list[SearchHit]:
        if self._retrieval is None or kind is not None:
            return await self._search_impl(
                owner_id, query, limit=limit, kind=kind, supersession="heads_only"
            )
        return await self._search_lanes(owner_id, query, limit, self._retrieval)

    async def _search_lanes(
        self, owner_id: str, query: str, limit: int, plan: ProxiimaRetrieval
    ) -> list[SearchHit]:
        lanes = [
            (lane, kind, k)
            for lane, kind, k in (
                ("fact", "Fact", plan.fact_k or limit),
                ("abstraction", "Abstraction", plan.abstraction_k),
                ("perspective", "Perspective", plan.perspective_k),
            )
            if k > 0
        ]
        results = await asyncio.gather(
            *(
                self._search_impl(owner_id, query, limit=k, kind=kind, supersession="heads_only")
                for _, kind, k in lanes
            )
        )
        seen: set[str] = set()
        by_lane: dict[str, list[SearchHit]] = {"fact": [], "abstraction": [], "perspective": []}
        for (lane, _, _), hits in zip(lanes, results):
            for hit in hits:
                if hit.memory_id not in seen:
                    seen.add(hit.memory_id)
                    by_lane[lane].append(
                        dataclasses.replace(
                            hit, date=session_date(hit.text), metadata={**hit.metadata, "lane": lane}
                        )
                    )
        facts = by_lane["fact"]
        if plan.max_origin_facts:
            facts += await self._origin_facts(
                owner_id,
                by_lane["abstraction"][: plan.expand_origins_from_abs],
                seen,
                plan.max_origin_facts,
            )
        # Stable: Facts of one date keep their rank order; undated Facts stay in rank order.
        facts.sort(key=lambda h: h.date)
        if plan.derived_as_index_only:
            return facts
        return facts + by_lane["abstraction"] + by_lane["perspective"]

    async def _origin_facts(
        self,
        owner_id: str,
        abstractions: list[SearchHit],
        seen: set[str],
        budget: int,
    ) -> list[SearchHit]:
        """Live Facts one `origin` edge above `abstractions` that are not in `seen`.

        Only `origin` edges ground: a `reference` (a declared subject) or a
        `read` (what the writing session looked at) is not what the
        Abstraction was made from.
        """
        found: list[SearchHit] = []
        for abstraction in abstractions:
            nodes, edges = await self._lineage(
                owner_id, abstraction.memory_id, direction="ancestors", depth=1, limit=50
            )
            origins = {
                str(e.get("target"))
                for e in edges
                if e.get("kind") == "origin" and e.get("source") == abstraction.memory_id
            }
            for node in nodes:
                if len(found) >= budget:
                    return found
                handle = str(node.get("memory") or "")
                if (
                    handle not in origins
                    or handle in seen
                    or node.get("status")
                    or str(node.get("kind") or "").lower() != "fact"
                ):
                    continue
                seen.add(handle)
                record = await self.get_memory_record(owner_id, handle)
                if record is None:  # forgotten since the Abstraction was derived
                    continue
                found.append(
                    SearchHit(
                        memory_id=handle,
                        text=record.text,
                        date=session_date(record.text),
                        metadata={"kind": "Fact", "lane": "origins", "via": abstraction.memory_id},
                    )
                )
        return found

    async def list_history(
        self,
        owner_id: str,
        query: str,
        limit: int = 20,
    ) -> list[SearchHit]:
        return await self._search_impl(
            owner_id, query, limit=limit, kind=None, supersession="all"
        )

    async def _search_impl(
        self,
        owner_id: str,
        query: str,
        *,
        limit: int,
        kind: str | None,
        supersession: str,
    ) -> list[SearchHit]:
        client = await self._client_for(owner_id)
        args: dict[str, Any] = {
            "query": query[:512],
            "mode": self._config.search_mode,
            "limit": min(limit, 50),
            "supersession": supersession,
            "include_body": True,
            "include_neighbor_edges": False,
        }
        effective_kind = kind
        if (
            effective_kind is None
            and supersession == "heads_only"
            and self._mode == "raw"
            and self._config.search_kind == "fact"
        ):
            effective_kind = "Fact"
        if effective_kind is not None:
            args["kind"] = _mcp_kind(effective_kind)
        out = await client.call_tool("core_search_memories", args)
        if self._config.fail_on_degraded_search and out.get("degraded_to_lexical"):
            raise DegradedSearchError(
                f"{self._config.search_mode} search for owner {owner_id} was answered lexically: "
                "the host could not embed the query"
            )
        rows = out.get("memories") or out.get("results") or []
        hits: list[SearchHit] = []
        for row in rows:
            handle = str(row.get("memory") or row.get("handle") or row.get("id") or "")
            body = str(row.get("body") or row.get("snippet") or "")
            hits.append(
                SearchHit(
                    memory_id=handle,
                    text=body,
                    score=row.get("score"),
                    title=str(row.get("snippet") or ""),
                    metadata={
                        "kind": row.get("kind"),
                        "series": row.get("series"),
                        "degraded_to_lexical": bool(out.get("degraded_to_lexical")),
                    },
                )
            )
        return hits

    async def get_memory_record(
        self, owner_id: str, memory_id: str
    ) -> MemoryRecord | None:
        """Read exact memory via MCP resource `proxiima://memory/{id}?version=exact`.

        Returns `None` only on `McpResourceNotFoundError`; unexpected MCP
        protocol errors propagate loudly.
        """
        client = await self._client_for(owner_id)
        uri = f"proxiima://memory/{memory_id}?version=exact"
        try:
            out = await client.read_resource(uri)
        except McpResourceNotFoundError:
            return None
        body = out.get("body")
        if body is None:
            body = out.get("text")
        if body is None:
            return None
        return MemoryRecord(
            memory_id=str(out.get("memory") or out.get("handle") or memory_id),
            text=str(body),
            series=str(out["series"]) if out.get("series") else None,
            kind=str(out["kind"]) if out.get("kind") else None,
        )

    async def forget(
        self,
        owner_id: str,
        memory_id: str,
        *,
        hard: bool = False,
    ) -> bool:
        if hard:
            return False
        client = await self._client_for(owner_id)
        try:
            out = await client.call_tool("core_forget", {"memory": memory_id})
            return bool(out.get("ok", True))
        except McpProtocolError:
            raise
        except McpToolError:
            return False

    async def restore(self, owner_id: str, memory_id: str) -> bool:
        client = await self._client_for(owner_id)
        try:
            out = await client.call_tool("core_restore", {"memory": memory_id})
            return bool(out.get("ok", True))
        except McpProtocolError:
            raise
        except McpToolError:
            return False

    async def forget_targets(
        self,
        owner_id: str,
        memory_ids: Sequence[str],
        *,
        hard: bool = False,
        on_call: Callable[[], None] = no_call,
    ) -> ForgetOutcome:
        if hard and self._mode == "fap":
            raise ValueError("proxiima-fap forgets softly: this MCP surface erases nothing")
        cascade = self._cascade
        if cascade is None:
            return await super().forget_targets(owner_id, memory_ids, hard=hard)
        targets = list(memory_ids)
        echoes = await self._echo_turns(owner_id, targets, cascade) if cascade.discover_echo_turns else []
        seeds = set(targets) | set(echoes)
        # Discover before forgetting: the lineage of a forgotten Fact may hide.
        derived: dict[str, None] = {}
        for seed in [*targets, *echoes]:
            nodes, _ = await self._lineage(owner_id, seed, direction="descendants", depth=8)
            for node in nodes:
                handle = str(node.get("memory") or "")
                kind = str(node.get("kind") or "").lower()
                # A node with a `status` is forgotten already: nothing to do.
                if handle and handle not in seeds and not node.get("status") and kind in ("abstraction", "perspective"):
                    derived.setdefault(handle)
        direct = await self._forget_each(owner_id, targets)
        echo_forgotten = await self._forget_each(owner_id, echoes)
        derived_forgotten = await self._forget_each(owner_id, list(derived))
        failed = len(targets) + len(echoes) + len(derived) - len(direct) - len(echo_forgotten) - len(derived_forgotten)
        rederived = await self._rederive(
            owner_id, {*direct, *echo_forgotten}, set(derived_forgotten), complete=failed == 0, on_call=on_call
        )
        return ForgetOutcome(
            accepted=len(direct),
            failed=failed,
            stats={
                "direct_forgotten": len(direct),
                "echo_discovered": len(echoes),
                "echo_forgotten": len(echo_forgotten),
                "descendants_discovered": len(derived),
                "descendants_forgotten": len(derived_forgotten),
                "failed": failed,
                "cascade_complete": int(failed == 0),
                "rederived": rederived,
            },
        )

    async def _forget_each(self, owner_id: str, memory_ids: list[str]) -> list[str]:
        """The memories of `memory_ids` the substrate forgot, in order."""
        return [mid for mid in memory_ids if await self.forget(owner_id, mid)]

    async def _echo_turns(
        self, owner_id: str, targets: list[str], cascade: CascadeForget
    ) -> list[str]:
        """Facts that repeat a target (an assistant restating it, say), as `echo_verifier` judges."""
        ledger = self._ledgers.get(self._effective_owner_uuid(owner_id))
        echoes: list[str] = []
        for target in targets:
            record = ledger.facts.get(target) if ledger is not None else None
            text = record.text if record is not None else await self.get_memory(owner_id, target)
            if not text:
                continue
            text = strip_session_header(text)
            hits = await self._search_impl(
                owner_id, text, limit=cascade.echo_search_k, kind="Fact", supersession="heads_only"
            )
            for hit in hits:
                if hit.memory_id in targets or hit.memory_id in echoes:
                    continue
                if await cascade.echo_verifier(text, strip_session_header(hit.text)):
                    echoes.append(hit.memory_id)
        return echoes

    async def _rederive(
        self, owner_id: str, facts: set[str], units: set[str], *, complete: bool, on_call: Callable[[], None]
    ) -> int:
        """Drop the forgotten `facts` and `units` from the ledger; rebuild the units if `complete`.

        After an incomplete cascade a stale derivation may still be live, and a
        rebuild beside it would read it again: nothing is rebuilt then.
        """
        ledger = self._ledgers.get(self._effective_owner_uuid(owner_id))
        if self._consolidation is None or ledger is None:
            return 0
        for handle in facts:
            ledger.facts.pop(handle, None)
        gone = {k: u for k, u in ledger.units.items() if u.handle in units}
        for key in gone:
            del ledger.units[key]
        if not gone or not complete:
            return 0
        ledger.generation += 1
        return await self._consolidation.rederive(self._consolidator(owner_id, on_call), gone)

    async def _lineage(
        self,
        owner_id: str,
        memory_id: str,
        *,
        direction: str,
        depth: int,
        limit: int = 200,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Every (node, edge) of `proxiima://memory/{id}/lineage`, following its cursor."""
        client = await self._client_for(owner_id)
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {"direction": direction, "depth": depth, "limit": limit}
            if cursor:
                params["cursor"] = cursor
            qs = urllib.parse.urlencode(params)
            out = await client.read_resource(f"proxiima://memory/{memory_id}/lineage?{qs}")
            nodes.extend(out.get("nodes") or [])
            edges.extend(out.get("edges") or [])
            if not out.get("has_more") or not out.get("next_cursor"):
                return nodes, edges
            cursor = str(out["next_cursor"])

    async def audit_lineage(self, owner_id: str, memory_id: str) -> list[str]:
        """The live Facts `memory_id` was made from: its ancestors along `origin` edges only.

        The walk also follows `reference` and `read` pins (what a memory is
        about, what its writer looked at); neither is what it was made from.
        """
        nodes, edges = await self._lineage(owner_id, memory_id, direction="ancestors", depth=8)
        kinds = {str(n.get("memory")): str(n.get("kind") or "").lower() for n in nodes if not n.get("status")}
        origins: dict[str, list[str]] = {}
        for edge in edges:
            if edge.get("kind") == "origin":
                origins.setdefault(str(edge.get("source")), []).append(str(edge.get("target")))
        leaves: list[str] = []
        seen, frontier = {memory_id}, [memory_id]
        while frontier:
            reached = [t for h in frontier for t in origins.get(h, []) if t in kinds and t not in seen]
            frontier = list(dict.fromkeys(reached))
            seen.update(frontier)
            leaves += [t for t in frontier if kinds[t] == "fact"]
        return leaves

    async def wait_indexed(
        self,
        owner_id: str | None = None,
        *,
        poll_seconds: float = 0.5,
        timeout_seconds: float = 1800.0,
    ) -> None:
        """Wait until `proxiima_core.embedding_jobs` is completely drained.

        Fails closed if the inspection connection lacks BYPASSRLS or if any
        jobs remain permanently failed.
        """
        inspect_url = self._config.queue_database_url or self._config.database_url
        await asyncio.to_thread(_ensure_queue_inspection_role, inspect_url)
        where_clause = ""
        if owner_id is not None:
            owner_uuid = str(uuid.UUID(self._effective_owner_uuid(owner_id)))
            where_clause = f"WHERE owner_id = '{owner_uuid}'::uuid "
        query = (
            "SELECT status::text, count(*) FROM proxiima_core.embedding_jobs "
            f"{where_clause}GROUP BY 1 ORDER BY 1"
        )
        deadline = time.monotonic() + timeout_seconds
        while True:
            raw = await asyncio.to_thread(_psql, inspect_url, query)
            by_status: dict[str, int] = {}
            for line in raw.splitlines():
                if "|" in line:
                    status, count = line.split("|", 1)
                    by_status[status.strip()] = int(count.strip())
            pending = by_status.get("pending", 0) + by_status.get("processing", 0)
            failed = by_status.get("failed", 0) + by_status.get("failed_permanent", 0)
            if pending == 0:
                if failed > 0:
                    raise RuntimeError(
                        f"proxiima_core.embedding_jobs finished with {failed} failed job(s): {by_status}"
                    )
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for proxiima_core.embedding_jobs to drain: {by_status}"
                )
            await asyncio.sleep(poll_seconds)
