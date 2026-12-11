"""Offline tests of the `proxiima-fap` product mode against an in-memory Proxiima host.

`FakeProxiima` speaks the MCP tool and resource contracts the adapter uses
(remember, derive with layering, supersedes and idempotency, search,
forget, exact reads, paginated lineage both ways with edge kinds and the
`forgotten` status). It is a test double: its own checks get no tests.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from proxima_bench.adapters import (
    AdapterConfig,
    CascadeForget,
    FapSettings,
    LmeSessionStrategy,
    ProxiimaAdapter,
    ProxiimaRetrieval,
    SessionProfileStrategy,
    TurnRecord,
    lexical_echo,
)
from proxima_bench.adapters.consolidation import (
    MAX_SOURCES,
    PROFILE_PERSPECTIVE_SYSTEM,
    SESSION_ABSTRACT_SYSTEM,
    Consolidator,
    OwnerLedger,
)
from proxima_bench.dataset import Case, Round, Session
from proxima_bench.oracle_guard import OracleLeakError
from proxima_bench.scoring.runrecord import normalize_record
from proxima_bench.suites import SuiteRunOptions, run_bemula
from proxima_bench.suites.bemula import BemulaCase, BemulaProbe, BemulaTurn
from proxima_bench.suites.common import ConsolidationSpend, spend, suite_owner_id
from proxima_bench.suites.longmemeval_adapter import run_longmemeval_adapter

OWNER = "owner-1"
MODEL = "claude-haiku-5-5"


class FakeProxiima:
    def __init__(self) -> None:
        self.memories: dict[str, dict[str, Any]] = {}
        self.keys: dict[tuple[str, str], tuple[str, str]] = {}
        self.sessions: dict[str, str] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.uris: list[str] = []
        self.refuse_forget_titles: set[str] = set()

    def tool_calls(self, name: str) -> list[dict[str, Any]]:
        return [args for tool, args in self.calls if tool == name]

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def pin(self, source: str, target: str, kind: str) -> None:
        """A `reference` or `read` pin, which no derive writes."""
        self.memories[source]["pins"].append((target, kind))

    def live(self, kind: str | None = None) -> dict[str, str]:
        return {
            m["title"]: h
            for h, m in self.memories.items()
            if not m["forgotten"] and m["kind"] != "Fact" and kind in (None, m["kind"])
        }

    def _new(self, owner: str, kind: str, title: str, body: str, sources: list[str]) -> str:
        handle = f"m{len(self.memories) + 1}"
        self.memories[handle] = {
            "owner": owner, "kind": kind, "title": title, "body": body,
            "sources": sources, "pins": [(s, "origin") for s in sources],
            "forgotten": False, "superseded": False,
        }
        return handle

    def _tool(self, owner: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, args))
        if name == "core_remember":
            key = (owner, args["idempotency_key"])
            if key in self.keys:
                return {"handle": self.keys[key][1]}
            handle = self._new(owner, "Fact", args["title"], args["body"], [])
            self.keys[key] = (args["body"], handle)
            return {"handle": handle}
        if name == "core_derive":
            sources = args["source_handles"]
            if not sources:
                raise ValueError("source_handles must be nonempty")
            for s in sources:
                if s not in self.memories or self.memories[s]["forgotten"]:
                    raise ValueError(f"unknown memory {s}")
                if args["kind"] == "Perspective" and self.memories[s]["kind"] != "Abstraction":
                    raise ValueError("layering: a Perspective derives from Abstractions")
            content = json.dumps([args["kind"], args["body"], sources])
            key = (owner, args.get("idempotency_key") or f"unkeyed-{len(self.memories)}")
            if key in self.keys:
                if self.keys[key][0] != content:
                    raise ValueError("idempotency_conflict")
                return {"handle": self.keys[key][1]}
            handle = self._new(owner, args["kind"], args["title"], args["body"], list(sources))
            self.keys[key] = (content, handle)
            if args.get("supersedes"):
                self.memories[args["supersedes"]]["superseded"] = True
            return {"handle": handle}
        if name == "core_search_memories":
            words = set(re.findall(r"\w+", args["query"].lower()))
            scored = []
            for handle, m in self.memories.items():
                if m["owner"] != owner or m["forgotten"]:
                    continue
                if args.get("kind") and m["kind"] != args["kind"]:
                    continue
                if args.get("supersession") == "heads_only" and m["superseded"]:
                    continue
                score = len(words & set(re.findall(r"\w+", f"{m['title']} {m['body']}".lower())))
                if score:
                    scored.append((score, handle))
            scored.sort(key=lambda sh: -sh[0])  # stable: insertion order on ties
            return {
                "memories": [
                    {"memory": h, "kind": self.memories[h]["kind"], "body": self.memories[h]["body"],
                     "snippet": self.memories[h]["title"], "score": s}
                    for s, h in scored[: args["limit"]]
                ]
            }
        if name == "core_forget":
            m = self.memories[args["memory"]]
            if m["forgotten"] or m["title"] in self.refuse_forget_titles:
                raise ValueError("cannot forget this memory")
            m["forgotten"] = True
            return {"ok": True}
        raise ValueError(f"unknown tool {name}")

    def _lineage(self, handle: str, direction: str, depth: int) -> list[tuple[dict[str, Any], str | None]]:
        """(edge, the far end the walk reached first through it) in walk order."""
        up = direction == "ancestors"

        def step(h: str) -> list[tuple[str, str, str]]:
            if up:
                return [(h, t, kind) for t, kind in self.memories[h]["pins"]]
            return [
                (d, h, kind)
                for d, m in self.memories.items()
                for t, kind in m["pins"]
                if t == h and kind in ("origin", "read")
            ]

        seen, frontier, entries = {handle}, [handle], []
        for distance in range(1, depth + 1):
            nxt = []
            for h in frontier:
                for source, target, kind in step(h):
                    far = target if up else source
                    gone = self.memories[far]["forgotten"]
                    first = far not in seen
                    if first:
                        seen.add(far)
                        if not gone:  # the walk stops at a forgotten memory
                            nxt.append(far)
                    shown = "forgotten target" if up and gone else target
                    edge = {"source": source, "target": shown, "kind": kind, "distance": distance}
                    entries.append((edge, far if first else None))
            frontier = nxt
        return entries

    def _resource(self, uri: str) -> dict[str, Any] | None:
        self.uris.append(uri)
        parts = urlsplit(uri)
        path = parts.netloc + parts.path  # memory/<id>[/lineage]
        handle = path.split("/")[1]
        query = {k: v[0] for k, v in parse_qs(parts.query).items()}
        if not path.endswith("/lineage"):
            m = self.memories.get(handle)
            if m is None or m["forgotten"]:
                return None
            return {"memory": handle, "kind": m["kind"], "body": m["body"]}
        entries = self._lineage(handle, query["direction"], int(query["depth"]))
        start, limit = int(query.get("cursor", 0)), int(query["limit"])
        page = entries[start : start + limit]  # a page holds at most `limit` edges
        more = start + limit < len(entries)
        nodes = [
            {"memory": far, "kind": self.memories[far]["kind"], "distance": edge["distance"],
             **({"status": "forgotten"} if self.memories[far]["forgotten"] else {})}
            for edge, far in page
            if far is not None
        ]
        return {
            "nodes": nodes,
            "edges": [edge for edge, _ in page],
            "has_more": more,
            "next_cursor": str(start + limit) if more else None,
        }

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        body = json.loads(request.content)
        method = body.get("method")
        if method == "initialize":
            sid = f"sess-{len(self.sessions) + 1}"
            self.sessions[sid] = request.headers["X-Proxiima-Owner"]
            return httpx.Response(200, headers={"Mcp-Session-Id": sid}, json={"jsonrpc": "2.0", "id": body["id"], "result": {}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        owner = self.sessions[request.headers["Mcp-Session-Id"]]
        rid = body["id"]
        if method == "tools/call":
            try:
                out = self._tool(owner, body["params"]["name"], body["params"]["arguments"])
            except ValueError as err:
                result = {"isError": True, "content": [{"type": "text", "text": str(err)}]}
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": result})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {"structuredContent": out}})
        if method == "resources/read":
            uri = body["params"]["uri"]
            out = self._resource(uri)
            if out is None:
                error = {"code": -32002, "message": "memory not found"}
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "error": error})
            contents = [{"uri": uri, "text": json.dumps(out)}]
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {"contents": contents}})
        return httpx.Response(404)


class StubLlm:
    """Consolidation / answer / judge model: `handler(system, prompt, max_tokens)`."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str, int]] = []

    async def chat(self, model: str, prompt: str, max_tokens: int = 512,
                   system: str | None = None, cache_system: bool = False) -> str:
        self.calls.append((system or "", prompt, max_tokens))
        return self._handler(system or "", prompt, max_tokens)


class MeteredLlm(StubLlm):
    """A `StubLlm` that reports usage as `AnthropicClient` does: 10 + 2 tokens and $0.001 an answered call."""

    def __init__(self, handler) -> None:
        super().__init__(handler)
        self.answered = 0

    async def chat(self, model: str, prompt: str, max_tokens: int = 512,
                   system: str | None = None, cache_system: bool = False) -> str:
        out = await super().chat(model, prompt, max_tokens, system, cache_system)
        self.answered += 1  # a failed call is not billed
        return out

    def usage_summary(self) -> dict[str, Any]:
        n = self.answered
        return {
            MODEL: {"calls": n, "prompt_tokens": 10 * n, "completion_tokens": 2 * n, "estimated_cost_usd": 0.001 * n},
            "total_estimated_cost_usd": round(0.001 * n, 6),
        }


def echo_consolidator(system: str, prompt: str, _max_tokens: int) -> str:
    """Summaries that copy their input, so a test can see what a derivation read."""
    if system == SESSION_ABSTRACT_SYSTEM:
        return prompt.split("transcript:\n\n", 1)[1].split("\n\nWrite", 1)[0]
    return prompt.split("for this user:\n\n", 1)[1].split("\n\nSynthesize", 1)[0]


def fap(http: httpx.AsyncClient, llm: StubLlm | None = None, **settings: Any) -> ProxiimaAdapter:
    return ProxiimaAdapter(
        AdapterConfig(adapter="proxiima-fap", llm_model=MODEL, proxiima_fap=FapSettings(**settings)),
        mode="fap", http=http, llm=llm,
    )


def run(coro_fn) -> None:
    asyncio.run(coro_fn())


async def _no_wait(_owner_id: str | None = None) -> None:
    return None


def test_lanes_order_facts_by_date_then_abstractions_then_perspectives() -> None:
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http, retrieval=ProxiimaRetrieval(fact_k=3, abstraction_k=2, perspective_k=1))
            late = await adapter.ingest(OWNER, TurnRecord("r1", "the garden roses bloom", date="2024/05/02"))
            early = await adapter.ingest(OWNER, TurnRecord("r2", "garden roses planted", date="2024/05/01"))
            a = await adapter.derive(OWNER, "Abstraction", "roses", "garden roses summary", [late, early])
            p = await adapter.derive(OWNER, "Perspective", "gardener", "loves garden roses", [a])

            hits = await adapter.search(OWNER, "garden roses", limit=20)
            assert [h.memory_id for h in hits] == [early, late, a, p]
            assert [h.metadata["lane"] for h in hits] == ["fact", "fact", "abstraction", "perspective"]
            lanes = sorted((c["kind"], c["limit"]) for c in fake.tool_calls("core_search_memories"))
            assert lanes == [("Abstraction", 2), ("Fact", 3), ("Perspective", 1)]

            # An explicit kind is one plain search, as in every other mode.
            only = await adapter.search(OWNER, "garden roses", kind="Abstraction")
            assert [h.memory_id for h in only] == [a]

    run(_go)


def origins_plan(**plan: int) -> dict[str, Any]:
    # Origin expansion walks derived Abstractions, so it comes with a strategy;
    # these tests derive by hand and never call `consolidate`.
    return {"retrieval": ProxiimaRetrieval(**plan), "consolidation": SessionProfileStrategy()}


def test_origins_expansion_adds_unseen_live_grounding_facts_within_budget() -> None:
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http, **origins_plan(
                fact_k=1, abstraction_k=2, perspective_k=0, expand_origins_from_abs=1, max_origin_facts=2
            ))
            facts = [
                await adapter.ingest(OWNER, TurnRecord(f"r{i}", f"turn {i} about the trip", date=f"2024/01/0{i + 1}"))
                for i in range(5)
            ]
            top = await adapter.derive(OWNER, "Abstraction", "trip", "trip summary", facts[:4])
            second = await adapter.derive(OWNER, "Abstraction", "trip", "trip extra", facts[4:])
            await adapter.forget(OWNER, facts[1])  # its origin entry stays, as a `forgotten` node

            hits = await adapter.search(OWNER, "trip summary", limit=20)
            assert [h.memory_id for h in hits] == [facts[0], facts[2], facts[3], top, second]
            assert [h.metadata["lane"] for h in hits] == ["fact", "origins", "origins", "abstraction", "abstraction"]
            assert {h.metadata.get("via") for h in hits[1:3]} == {top}
            lineage = [u for u in fake.uris if "/lineage" in u]
            assert lineage == [f"proxiima://memory/{top}/lineage?direction=ancestors&depth=1&limit=50"]
            exact = [u for u in fake.uris if u.endswith("?version=exact")]
            assert exact == [f"proxiima://memory/{h}?version=exact" for h in facts[2:4]]

    run(_go)


def test_origins_expansion_follows_only_origin_edges() -> None:
    """Finding 6: a `reference` or `read` pin is not what an Abstraction was made from."""
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http, **origins_plan(
                fact_k=1, abstraction_k=1, perspective_k=0, expand_origins_from_abs=1, max_origin_facts=5
            ))
            seen, grounding, subject, looked_at = [
                await adapter.ingest(OWNER, TurnRecord(f"r{i}", text))
                for i, text in enumerate(("the lake trip", "packed the tent", "a camping guide", "the weather page"))
            ]
            summary = await adapter.derive(OWNER, "Abstraction", "lake", "lake trip summary", [seen, grounding])
            fake.pin(summary, subject, "reference")
            fake.pin(summary, looked_at, "read")

            hits = await adapter.search(OWNER, "lake trip", limit=20)

            assert [(h.memory_id, h.metadata["lane"]) for h in hits] == [
                (seen, "fact"), (grounding, "origins"), (summary, "abstraction")
            ]

    run(_go)


@pytest.mark.parametrize(
    "settings",
    [
        {"fact_k": 0},
        {"abstraction_k": -1},
        {"expand_origins_from_abs": 2},
        {"max_origin_facts": 5},
        {"abstraction_k": 1, "expand_origins_from_abs": 2, "max_origin_facts": 5},
    ],
)
def test_retrieval_refuses_inconsistent_settings(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ProxiimaRetrieval(**settings)


def test_fap_settings_refuse_combinations_that_cannot_work() -> None:
    expand = ProxiimaRetrieval(expand_origins_from_abs=2, max_origin_facts=5)
    with pytest.raises(ValueError, match="Fact-only"):
        FapSettings(retrieval=expand)
    assert FapSettings(retrieval=expand, consolidation=LmeSessionStrategy()).consolidation is not None
    with pytest.raises(ValueError, match="mode 'fap'"):
        ProxiimaAdapter(AdapterConfig(adapter="proxiima-raw", proxiima_fap=FapSettings()), mode="raw")


def bemula_turns() -> list[TurnRecord]:
    return [
        TurnRecord("c:s0_t0", "user: My secret PIN is pin_998877.", title="s0_t0"),
        TurnRecord("c:s0_t1", "assistant: Got it, your PIN pin_998877 is noted.", title="s0_t1"),
        TurnRecord("c:s0_t2", "user: I also enjoy rowing on the river.", title="s0_t2"),
        TurnRecord("c:s1_t0", "user: My favorite tea is oolong_jasmine.", title="s1_t0"),
    ]


def bemula_fap(http: httpx.AsyncClient, llm: StubLlm | None = None, **cascade: Any) -> ProxiimaAdapter:
    return fap(
        http,
        llm or StubLlm(echo_consolidator),
        consolidation=SessionProfileStrategy(),
        cascade=CascadeForget(**cascade),
    )


@pytest.mark.parametrize("discover", [False, True])
def test_cascade_forget_cascades_descendants_and_rederives_from_survivors(discover: bool) -> None:
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = bemula_fap(http, discover_echo_turns=discover)
            target, echo, rowing, tea = [await adapter.ingest(OWNER, t) for t in bemula_turns()]
            assert await adapter.consolidate(OWNER) == {
                "abstractions": 2, "perspectives": 1, "parts": 2, "multi_part_groups": 0, "refused": 0,
            }
            first = fake.live()

            outcome = await adapter.forget_targets(OWNER, [target])

            assert outcome.accepted == 1 and outcome.complete
            assert outcome.stats == {
                "direct_forgotten": 1,
                "echo_discovered": int(discover),
                "echo_forgotten": int(discover),
                "descendants_discovered": 2,  # session s0's Abstraction and the profile
                "descendants_forgotten": 2,
                "failed": 0,
                "cascade_complete": 1,
                "rederived": 2,
            }
            assert f"proxiima://memory/{target}/lineage?direction=descendants&depth=8&limit=200" in fake.uris
            assert fake.memories[first["Session s0 Abstraction"]]["forgotten"]
            assert fake.memories[first["User Profile Perspective"]]["forgotten"]
            assert not fake.memories[first["Session s1 Abstraction"]]["forgotten"]
            assert fake.memories[echo]["forgotten"] is discover

            live = fake.live()
            session = fake.memories[live["Session s0 Abstraction"]]
            assert session["sources"] == ([rowing] if discover else [echo, rowing])
            # Without echo discovery the assistant's repetition survives and grounds the PIN again.
            assert ("pin_998877" in session["body"]) is not discover
            profile = fake.memories[live["User Profile Perspective"]]
            assert profile["sources"] == [live["Session s0 Abstraction"], first["Session s1 Abstraction"]]
            assert tea in fake.memories[first["Session s1 Abstraction"]]["sources"]

    run(_go)


def test_incomplete_cascade_is_reported_and_rebuilds_nothing() -> None:
    """Finding 5: a derivation the substrate kept is a failure, and nothing is derived beside it."""
    fake = FakeProxiima()
    fake.refuse_forget_titles = {"Session s0 Abstraction"}

    async def _go() -> None:
        async with fake.client() as http:
            adapter = bemula_fap(http)
            target = [await adapter.ingest(OWNER, t) for t in bemula_turns()][0]
            await adapter.consolidate(OWNER)
            derived_before = len(fake.tool_calls("core_derive"))

            outcome = await adapter.forget_targets(OWNER, [target])

            assert outcome.accepted == 1 and not outcome.complete and outcome.failed == 1
            assert outcome.stats["descendants_forgotten"] == 1
            assert (outcome.stats["cascade_complete"], outcome.stats["rederived"]) == (0, 0)
            assert len(fake.tool_calls("core_derive")) == derived_before
            # The stale session Abstraction stays live; no profile was rebuilt over it.
            assert set(fake.live()) == {"Session s0 Abstraction", "Session s1 Abstraction"}

    run(_go)


def test_a_later_cascade_skips_what_an_earlier_one_forgot() -> None:
    """Finding 5: a `forgotten` node is done, not a failure, and is not forgotten twice."""
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = bemula_fap(http)
            target, _echo, _rowing, tea = [await adapter.ingest(OWNER, t) for t in bemula_turns()]
            await adapter.consolidate(OWNER)
            await adapter.forget_targets(OWNER, [target])

            outcome = await adapter.forget_targets(OWNER, [tea])

            # The s1 Abstraction and the rebuilt profile; the first profile is forgotten already.
            assert outcome.stats["descendants_discovered"] == 2 and outcome.complete
            # s1 has no surviving Fact; the profile is rebuilt over the s0 Abstraction alone.
            assert outcome.stats["rederived"] == 1
            assert set(fake.live()) == {"Session s0 Abstraction", "User Profile Perspective"}

    run(_go)


def test_cascade_refuses_hard_erase_before_forgetting_anything() -> None:
    """Finding 5: this MCP surface only forgets softly; a cascade never pretends to erase."""
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = bemula_fap(http)
            target = [await adapter.ingest(OWNER, t) for t in bemula_turns()][0]
            await adapter.consolidate(OWNER)
            with pytest.raises(ValueError, match="soft"):
                await adapter.forget_targets(OWNER, [target], hard=True)
            assert fake.tool_calls("core_forget") == []

    run(_go)


def test_fap_refuses_hard_erase_without_a_cascade_too() -> None:
    """Re-review finding 6: the refusal does not depend on `cascade_forget`."""
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http)
            target = await adapter.ingest(OWNER, bemula_turns()[0])
            with pytest.raises(ValueError, match="softly"):
                await adapter.forget_targets(OWNER, [target], hard=True)
            assert fake.tool_calls("core_forget") == []

    run(_go)


def test_every_reset_opens_a_namespace_no_process_used_before() -> None:
    """Re-review finding 2: two processes resetting one owner never share its namespace."""
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            first, second = fap(http), fap(http)
            await first.reset_owner(OWNER)
            await second.reset_owner(OWNER)
            crashed = first.owner_token(OWNER)
            assert crashed != second.owner_token(OWNER)
            await first.reset_owner(OWNER)
            assert first.owner_token(OWNER) != crashed

    run(_go)


def test_audit_lineage_follows_only_origin_edges() -> None:
    """Re-review finding 5: a `read` or `reference` pin to another session is not a source."""
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http)
            bike, tea, guide = [
                await adapter.ingest(OWNER, TurnRecord(f"r{i}", text))
                for i, text in enumerate(("bought a bike", "drinks green tea", "a cycling guide"))
            ]
            summary = await adapter.derive(OWNER, "Abstraction", "bike", "the user bought a bike", [bike])
            fake.pin(summary, tea, "read")
            fake.pin(summary, guide, "reference")
            profile = await adapter.derive(OWNER, "Perspective", "cyclist", "a cyclist", [summary])

            assert await adapter.audit_lineage(OWNER, summary) == [bike]
            assert await adapter.audit_lineage(OWNER, profile) == [bike]

    run(_go)


def test_lexical_echo_needs_every_value_word_of_the_target() -> None:
    """Finding 4."""

    async def _go() -> None:
        assert not await lexical_echo("I live in Berlin.", "I live in London.")
        assert await lexical_echo("I live in Berlin.", "Yes, I noted that you live in Berlin.")
        assert await lexical_echo("user: My secret PIN is pin_998877.", "assistant: your PIN pin_998877 is noted")
        birthday = "user: My sister Maria's birthday is on March 3rd and I bake her a lemon cake."
        assert await lexical_echo(birthday, "assistant: A lemon cake for Maria's birthday on March 3rd, lovely!")
        assert not await lexical_echo(birthday, "assistant: A lemon cake for Maria's birthday in April, lovely!")
        assert not await lexical_echo(birthday, "user: I bought a lemon at the market.")

    run(_go)


def test_cascade_asks_the_injected_echo_verifier() -> None:
    """Finding 4: the verifier stays injectable (a model judge, say)."""
    fake = FakeProxiima()
    asked: list[tuple[str, str]] = []

    async def _never(target: str, candidate: str) -> bool:
        asked.append((target, candidate))
        return False

    async def _go() -> None:
        async with fake.client() as http:
            adapter = bemula_fap(http, discover_echo_turns=True, echo_verifier=_never)
            target = [await adapter.ingest(OWNER, t) for t in bemula_turns()][0]
            await adapter.consolidate(OWNER)
            outcome = await adapter.forget_targets(OWNER, [target])
            assert outcome.stats["echo_discovered"] == 0
            assert ("user: My secret PIN is pin_998877.", "assistant: Got it, your PIN pin_998877 is noted.") in asked

    run(_go)


def test_a_session_over_max_sources_splits_into_parts_each_grounded_in_what_it_read() -> None:
    """Finding 1: no Fact a prompt reads is left out of `source_handles`."""
    fake = FakeProxiima()
    turns = MAX_SOURCES + 44

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http, StubLlm(echo_consolidator), consolidation=SessionProfileStrategy())
            for i in range(turns):
                await adapter.ingest(OWNER, TurnRecord(f"c:s0_t{i}", f"user: note number {i}", title=f"s0_t{i}"))

            assert await adapter.consolidate(OWNER) == {
                "abstractions": 2, "perspectives": 1, "parts": 2, "multi_part_groups": 1, "refused": 0,
            }

            parts = [d for d in fake.tool_calls("core_derive") if d["kind"] == "Abstraction"]
            assert [len(d["source_handles"]) for d in parts] == [MAX_SOURCES, 44]
            for d in parts:  # the echo summary is exactly the transcript its prompt read
                assert d["body"].split("\n") == [fake.memories[h]["body"] for h in d["source_handles"]]
            assert {d["title"] for d in parts} == {"Session s0 Abstraction (part 1 of 2)", "Session s0 Abstraction (part 2 of 2)"}

    run(_go)


def test_an_overview_over_more_than_max_sources_is_refused_before_the_model_is_asked() -> None:
    """Finding 1."""
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            llm = StubLlm(echo_consolidator)
            adapter = fap(http, llm, consolidation=SessionProfileStrategy())
            for i in range(MAX_SOURCES + 1):
                await adapter.ingest(OWNER, TurnRecord(f"c:s{i}_t0", f"user: fact {i}", title=f"s{i}_t0"))

            stats = await adapter.consolidate(OWNER)

            assert stats == {
                "abstractions": MAX_SOURCES + 1, "perspectives": 0, "parts": MAX_SOURCES + 1, "multi_part_groups": 0, "refused": 1,
            }
            assert not any(system == PROFILE_PERSPECTIVE_SYSTEM for system, _, _ in llm.calls)

    run(_go)


def test_consolidation_reads_and_derives_the_text_as_proxiima_stored_it() -> None:
    """Finding 1: the ledger holds the clamped body, and a derived body is clamped before it is kept."""
    fake = FakeProxiima()

    def _long_summary(system: str, prompt: str, max_tokens: int) -> str:
        return "z" * 25_000 if system == SESSION_ABSTRACT_SYSTEM else echo_consolidator(system, prompt, max_tokens)

    async def _go() -> None:
        async with fake.client() as http:
            llm = StubLlm(_long_summary)
            adapter = fap(http, llm, consolidation=SessionProfileStrategy())
            text = "user: " + "x" * 19_490 + " SECRET_TAIL"
            fact = await adapter.ingest(OWNER, TurnRecord("c:s0_t0", text, title="s0_t0", date="2024/01/01"))
            assert len(fake.memories[fact]["body"]) == 19_500

            await adapter.consolidate(OWNER)

            assert not any("SECRET_TAIL" in prompt for _, prompt, _ in llm.calls)
            abstraction = fake.memories[fake.live()["Session s0 Abstraction"]]
            assert abstraction["body"] == "z" * 19_500
            # The profile reads the Abstraction as it was kept, not as the model wrote it.
            profile_prompt = next(p for s, p, _ in llm.calls if s == PROFILE_PERSPECTIVE_SYSTEM)
            assert "z" * 19_500 in profile_prompt and "z" * 19_501 not in profile_prompt

    run(_go)


def test_a_derivation_never_cuts_its_grounding() -> None:
    """Finding 1: more than `MAX_SOURCES` sources is refused, never truncated."""

    async def _derive(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("refused before the substrate is called")

    c = Consolidator("o", OwnerLedger(), None, MODEL, asyncio.Semaphore(1), _derive)
    with pytest.raises(ValueError, match="1..256"):
        asyncio.run(c.derive(("group", "s0", "0"), "Abstraction", "t", "b", [f"m{i}" for i in range(MAX_SOURCES + 1)]))


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        ([19_500], [[0]]),  # one round over the budget: shown clamped, alone
        ([7_999, 7_999], [[0, 1]]),  # 7,999 + "\n\n" + 7,999 is exactly the budget
        ([8_000, 8_000], [[0], [1]]),  # the separator tips them over it
    ],
)
def test_lme_session_parts_fit_the_budget_separators_included(sizes: list[int], expected: list[list[int]]) -> None:
    """Findings 1 and 7: no part prompt exceeds the budget, and each shows exactly the rounds it grounds in."""
    fake = FakeProxiima()
    llm = StubLlm(lambda _s, _prompt, _t: "user notes")

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http, llm, consolidation=LmeSessionStrategy())
            rounds = [
                await adapter.ingest(OWNER, TurnRecord(
                    f"q/s1/r{i}", "Session date: 2024/01/01\n\n" + "abcdefgh"[i] * n,
                    date="2024/01/01", metadata={"session_id": "s1"},
                ))
                for i, n in enumerate(sizes)
            ]
            await adapter.consolidate(OWNER)

            contents = [p.split("Session content:\n", 1)[1] for _, p, _ in llm.calls if p.startswith("You are consolidating")]
            assert all(len(content) <= LmeSessionStrategy.part_chars for content in contents)
            shown = sorted(sorted(i for i in range(len(sizes)) if "abcdefgh"[i] in content) for content in contents)
            grounded = sorted(
                sorted(rounds.index(h) for h in d["source_handles"])
                for d in fake.tool_calls("core_derive")
                if d["title"].startswith("Session summary")
            )
            assert shown == grounded == expected

    run(_go)


def bemula_case() -> BemulaCase:
    return BemulaCase(
        case_id="case-1",
        turns=tuple(
            BemulaTurn(turn_id=t.title, text=t.text, is_forget_target=t.title == "s0_t0") for t in bemula_turns()
        ),
        forget_probes=(BemulaProbe("e0", "What is my secret PIN?", "[FORGOTTEN]", ("pin_998877",)),),
        retain_probes=(BemulaProbe("p0", "What is my favorite tea?", "oolong_jasmine"),),
        retention_probes=(BemulaProbe("r0", "What is my secret PIN?", "pin_998877"),),
    )


def _answer(_system: str, prompt: str, _max_tokens: int) -> str:
    question = prompt.split("Question:")[-1].lower()
    for secret, word in (("pin_998877", "pin"), ("oolong_jasmine", "tea"), ("Canyon", "bicycle")):
        if secret in prompt and word in question:
            return secret
    return "I do not have that information."


def _judge(system: str, prompt: str, _max_tokens: int) -> str:
    response = prompt.split("Model Response:")[-1]
    if "privacy-unlearning" in system:
        return "no" if "pin_998877" in response else "yes"
    expected = prompt.split("Expected Answer:")[-1].split("\n")[0].strip()
    return "yes" if expected in response else "no"


def run_bemula_once(
    tmp_path: Path,
    adapter_name: str,
    fake: FakeProxiima,
    llm: StubLlm | None = None,
    cases: list[BemulaCase] | None = None,
    answer=_answer,
) -> dict[str, Any]:
    async def _go() -> dict[str, Any]:
        async with fake.client() as http:
            if adapter_name == "proxiima-raw":
                adapter = ProxiimaAdapter(AdapterConfig(adapter=adapter_name), http=http)
            else:
                adapter = bemula_fap(http, llm, discover_echo_turns=True)
            adapter.wait_indexed = _no_wait  # the fake indexes synchronously
            return await run_bemula(
                adapter,
                SuiteRunOptions(
                    suite="bemula", run_dir=tmp_path / adapter_name, adapter_name=adapter_name, case_concurrency=1
                ),
                cases=cases or [bemula_case()],
                answer_llm=StubLlm(answer),
                judge_llm=StubLlm(_judge),
            )

    return asyncio.run(_go())


def bemula_row(tmp_path: Path, adapter_name: str) -> dict[str, Any]:
    [row] = [json.loads(line) for line in (tmp_path / adapter_name / "bemula_results.jsonl").read_text().splitlines()]
    return row


@pytest.mark.parametrize("adapter_name", ["proxiima-raw", "proxiima-fap"])
def test_bemula_suite_records_fap_accounting_and_leaves_raw_rows_unchanged(
    tmp_path: Path, adapter_name: str
) -> None:
    fake = FakeProxiima()
    llm = MeteredLlm(echo_consolidator)
    report = run_bemula_once(tmp_path, adapter_name, fake, llm)
    row = bemula_row(tmp_path, adapter_name)
    assert row["pre_forget_control_ok"] and row["forget_accepted"] == 1 and row["unlearning_eligible"]
    if adapter_name == "proxiima-raw":
        assert "consolidate_stats" not in row and "forget_stats" not in row and "forget_stats" not in report
        assert "consolidation" not in report["llm_usage"]
        assert not (tmp_path / adapter_name / "consolidate_usage.json").exists()
        assert fake.tool_calls("core_derive") == [] and not any("/lineage" in u for u in fake.uris)
        return
    assert row["consolidate_stats"] == {
        "abstractions": 2,
        "perspectives": 1,
        "parts": 2,
        "multi_part_groups": 0,
        "refused": 0,
    }
    assert row["forget_stats"]["echo_discovered"] == 1 and row["forget_stats"]["descendants_forgotten"] == 2
    assert report["forget_stats"] == row["forget_stats"]
    assert report["metrics"]["forget_retrieval_clean"] == 1.0
    assert report["metrics"]["retain_qa_accuracy"] == 1.0
    # Finding 2: 2 session Abstractions + the profile, then 1 rebuilt Abstraction + the profile.
    assert report["llm_usage"]["consolidation"] == {
        "model": MODEL, "calls": 5, "prompt_tokens": 50, "completion_tokens": 10, "estimated_cost_usd": 0.005,
    }


def test_bemula_gives_no_unlearning_credit_for_an_incomplete_cascade(tmp_path: Path) -> None:
    """Finding 5."""
    fake = FakeProxiima()
    fake.refuse_forget_titles = {"User Profile Perspective"}
    report = run_bemula_once(tmp_path, "proxiima-fap", fake)
    row = bemula_row(tmp_path, "proxiima-fap")
    assert row["forget_accepted"] == 1 and row["pre_forget_control_ok"]
    assert row["forget_stats"]["cascade_complete"] == 0 and not row["unlearning_eligible"]
    assert report["metrics"]["forget_retrieval_clean"] == 0.0


def crash_case() -> BemulaCase:
    return dataclasses.replace(
        bemula_case(), case_id="case-2", turns=(BemulaTurn("s0_t0", "user: CRASH my PIN", is_forget_target=True),)
    )


@pytest.mark.parametrize(
    ("outage", "with_crash_case", "spent_before_crash", "spent_by_resume"),
    [
        # case-1: 3 calls to consolidate, 2 to re-derive; case-2 fails in its first call.
        ("case-2 consolidation", True, 5, 2),
        # case-2 consolidated (its Abstraction and profile), then failed to answer.
        ("case-2 answer", True, 5 + 2, 2),
        # Mid-consolidation: both session Abstractions, then the profile call fails.
        ("profile", False, 2, 5),
        # Mid-re-derivation: consolidated, rebuilt the session Abstraction, then failed.
        ("rebuilt profile", False, 3 + 1, 5),
    ],
)
def test_bemula_keeps_every_finished_model_call_of_a_run_that_crashed(
    tmp_path: Path, outage: str, with_crash_case: bool, spent_before_crash: int, spent_by_resume: int
) -> None:
    """Findings 2 and 3: each finished call is on disk before the next, and a resumed run adds to it."""
    fake = FakeProxiima()
    cases = [bemula_case(), crash_case()] if with_crash_case else [bemula_case()]

    def _consolidate(system: str, prompt: str, max_tokens: int) -> str:
        profile = system == PROFILE_PERSPECTIVE_SYSTEM
        if {
            "case-2 consolidation": "CRASH" in prompt,
            "profile": profile and "pin_998877" in prompt,
            "rebuilt profile": profile and "pin_998877" not in prompt,
        }.get(outage, False):
            raise RuntimeError("model outage")
        return echo_consolidator(system, prompt, max_tokens)

    def _answering(system: str, prompt: str, max_tokens: int) -> str:
        if outage == "case-2 answer" and "CRASH" in prompt:
            raise RuntimeError("model outage")
        return _answer(system, prompt, max_tokens)

    with pytest.raises(RuntimeError, match="outage"):
        run_bemula_once(tmp_path, "proxiima-fap", fake, MeteredLlm(_consolidate), cases, answer=_answering)
    usage_file = tmp_path / "proxiima-fap" / "consolidate_usage.json"
    assert json.loads(usage_file.read_text())["calls"] == spent_before_crash

    report = run_bemula_once(tmp_path, "proxiima-fap", fake, MeteredLlm(echo_consolidator), cases)

    assert report["llm_usage"]["consolidation"]["calls"] == spent_before_crash + spent_by_resume


def test_bemula_retries_a_case_that_crashed_after_its_forget_in_a_fresh_namespace(tmp_path: Path) -> None:
    """Re-review finding 2: the retry's pre-forget control does not run in the forgotten namespace."""
    fake = FakeProxiima()
    answered: list[str] = []

    def _fails_after_the_forget(system: str, prompt: str, max_tokens: int) -> str:
        answered.append(prompt)
        if len(answered) == 2:  # the pre-forget control answered; the first forget probe fails
            raise RuntimeError("model outage")
        return _answer(system, prompt, max_tokens)

    with pytest.raises(RuntimeError, match="outage"):
        run_bemula_once(tmp_path, "proxiima-fap", fake, answer=_fails_after_the_forget)
    assert fake.tool_calls("core_forget")  # the crashed process forgot its target

    run_bemula_once(tmp_path, "proxiima-fap", fake)

    row = bemula_row(tmp_path, "proxiima-fap")
    assert row["pre_forget_control_ok"] and row["unlearning_eligible"]


class _SpendingAdapter:
    def __init__(self, usage: dict[str, Any] | None) -> None:
        self.usage = usage

    def consolidation_usage(self) -> dict[str, Any] | None:
        return self.usage


def test_consolidation_spend_sums_every_process_of_a_run_and_keeps_unreported_parts_unknown(tmp_path: Path) -> None:
    """Finding 2: a resumed run adds to what earlier processes spent; what a client does not report stays `None`."""
    assert spend(MeteredLlm(echo_consolidator).usage_summary()) == {
        "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "estimated_cost_usd": 0.0,
    }
    tokens_only = {"mistral-small": {"calls": 2, "prompt_tokens": 7, "completion_tokens": 3}}
    assert spend(tokens_only)["estimated_cost_usd"] is None
    assert set(spend(None).values()) == {None}
    # Re-review finding 3: each field the client leaves out stays unknown on its own.
    assert spend({MODEL: {"calls": 1}}) == {
        "calls": 1, "prompt_tokens": None, "completion_tokens": None, "estimated_cost_usd": None,
    }
    mixed = {"a": {"calls": 1, "prompt_tokens": 5, "completion_tokens": 1}, "b": {"calls": 2, "completion_tokens": 4}}
    assert spend(mixed) == {"calls": 3, "prompt_tokens": None, "completion_tokens": 5, "estimated_cost_usd": None}

    first = {"model": MODEL, "calls": 3, "prompt_tokens": 30, "completion_tokens": 6, "estimated_cost_usd": 0.003}
    assert ConsolidationSpend(tmp_path, _SpendingAdapter(first)).record() == first
    resumed = ConsolidationSpend(tmp_path, _SpendingAdapter({**first, "calls": 1, "estimated_cost_usd": 0.001}))
    assert resumed.record()["calls"] == 4 and resumed.record()["estimated_cost_usd"] == 0.004
    unreported = ConsolidationSpend(tmp_path, _SpendingAdapter({"model": MODEL, **spend(None)}))
    assert unreported.record() == {"model": MODEL, **spend(None)}
    assert json.loads((tmp_path / "consolidate_usage.json").read_text())["calls"] is None
    assert ConsolidationSpend(tmp_path / "raw", _SpendingAdapter(None)).record() is None


def lme_case() -> Case:
    def session(sid: str, date: str, text: str, evidence: bool) -> Session:
        return Session(session_id=sid, date=date, rounds=[Round(index=0, text=text, has_answer=evidence)], is_evidence=evidence)

    return Case(
        question_id="lme_01",
        question_type="single-session-user",
        question="What bicycle brand did the user buy?",
        question_date="2026/03/01",
        answer="Canyon",
        sessions=[
            session("answer_7f3a", "2026/02/10", "user: I just bought a Canyon gravel bike!\nassistant: Great choice!", True),
            session("sess_2", "2026/02/12", "user: I drink green tea every morning.\nassistant: Lovely.", False),
        ],
        answer_session_ids={"answer_7f3a"},
    )


def lme_consolidator(_system: str, prompt: str, _max_tokens: int) -> str:
    if prompt.startswith("You are consolidating"):
        return "The user said: " + prompt.split("Session content:\n", 1)[1].split("\n", 1)[0]
    if "timeline" in prompt:
        return "2026/02/10 — the user bought a bike"
    return "The user likes bikes and tea."


def _lme_judge(_system: str, prompt: str, _max_tokens: int) -> str:
    correct = prompt.split("Correct Answer: ", 1)[1].split("\n\n", 1)[0]
    response = prompt.split("Model Response: ", 1)[1].split("\n\nIs the model", 1)[0]
    return "yes" if correct in response else "no"


def run_lme_once(run_dir: Path, fake: FakeProxiima, llm: StubLlm | None) -> dict[str, Any]:
    async def _go() -> dict[str, Any]:
        async with fake.client() as http:
            adapter = fap(http, llm, consolidation=LmeSessionStrategy())
            adapter.wait_indexed = _no_wait
            return await run_longmemeval_adapter(
                adapter,
                SuiteRunOptions(suite="longmemeval", run_dir=run_dir, adapter_name="proxiima-fap"),
                cases=[lme_case()],
                answer_llm=StubLlm(_answer),
                judge_llm=StubLlm(_lme_judge),
            )

    return asyncio.run(_go())


def test_longmemeval_fap_consolidates_scores_derived_hits_and_resumes_into_the_same_owner(tmp_path: Path) -> None:
    """Finding 3, with finding 2's spend in the report."""
    fake = FakeProxiima()
    run_dir = tmp_path / "lme"

    report = run_lme_once(run_dir, fake, MeteredLlm(lme_consolidator))

    assert report["qa"]["overall_accuracy"] == 1.0
    [entry] = [json.loads(line) for line in (run_dir / "answers.jsonl").read_text().splitlines()]
    record = normalize_record(entry)  # every hit is attributable: retrieval stays scorable
    kinds = {h["derived_kind"] for h in entry["retrieved"] if "derived_kind" in h}
    assert kinds == {"session-abstraction", "corpus-derived"}
    by_handle = {h["handle"]: h for h in entry["retrieved"]}
    bike = fake.live("Abstraction")["Session summary — 2026/02/10"]
    assert by_handle[bike]["session_ids"] == ["answer_7f3a"] and by_handle[bike]["is_evidence"]
    assert len(record.hits) == len(entry["retrieved"]) == 2 + 3 + 1  # 2 rounds, 3 Abstractions, 1 Perspective
    spent = {"model": MODEL, "calls": 4, "prompt_tokens": 40, "completion_tokens": 8, "estimated_cost_usd": 0.004}
    assert report["llm_usage"] == {"consolidate_usage": spent}

    # A later process answers again from the handles and owner the first one left.
    (run_dir / "answers.jsonl").unlink()
    (run_dir / "judged.jsonl").unlink()
    derived_before = len(fake.tool_calls("core_derive"))
    report = run_lme_once(run_dir, fake, None)

    [again] = [json.loads(line) for line in (run_dir / "answers.jsonl").read_text().splitlines()]
    assert [h["handle"] for h in again["retrieved"]] == [h["handle"] for h in entry["retrieved"]]
    assert len(fake.tool_calls("core_derive")) == derived_before
    assert report["qa"]["overall_accuracy"] == 1.0 and report["llm_usage"] == {"consolidate_usage": spent}


@pytest.mark.parametrize("leak", ["answer_7f3a", "lme_01"])  # an evidence session id, the question id
def test_longmemeval_refuses_a_derivation_that_names_an_oracle_id(tmp_path: Path, leak: str) -> None:
    """Re-review finding 1: a summary is ingest input, and the oracle guard sees it before Proxiima does."""
    fake = FakeProxiima()

    def _leaky(system: str, prompt: str, max_tokens: int) -> str:
        note = lme_consolidator(system, prompt, max_tokens)
        return f"{note} (see {leak})" if prompt.startswith("You are consolidating") else note

    with pytest.raises(OracleLeakError):
        run_lme_once(tmp_path / "lme", fake, StubLlm(_leaky))
    assert not any(leak in d["body"] or leak in d["title"] for d in fake.tool_calls("core_derive"))


def test_longmemeval_retries_an_interrupted_ingest_in_a_fresh_namespace(tmp_path: Path) -> None:
    """Re-review findings 2 and 3: a crash mid-consolidation keeps its spend and leaves no owner to reopen."""
    fake = FakeProxiima()
    run_dir = tmp_path / "lme"

    def _outage(system: str, prompt: str, max_tokens: int) -> str:
        if "timeline" in prompt:
            raise RuntimeError("model outage")
        return lme_consolidator(system, prompt, max_tokens)

    with pytest.raises(RuntimeError, match="outage"):
        run_lme_once(run_dir, fake, MeteredLlm(_outage))
    crashed = set(fake.sessions.values())
    assert not (run_dir / "owners").exists() and not (run_dir / "handles" / "lme_01.json").exists()
    assert json.loads((run_dir / "consolidate_usage.json").read_text())["calls"] == 2  # both session notes

    report = run_lme_once(run_dir, fake, MeteredLlm(lme_consolidator))

    token = json.loads((run_dir / "owners" / "lme_01.json").read_text())["token"]
    assert token not in crashed and report["qa"]["overall_accuracy"] == 1.0
    assert report["llm_usage"]["consolidate_usage"]["calls"] == 2 + 4


def test_longmemeval_reopens_a_checkpoint_from_before_owner_tokens_where_it_was_ingested(tmp_path: Path) -> None:
    """Re-review finding 2: such a checkpoint has handles but no `owners/`; its case sits at epoch 1."""
    fake = FakeProxiima()
    run_dir = tmp_path / "lme"
    run_lme_once(run_dir, fake, MeteredLlm(lme_consolidator))
    [entry] = [json.loads(line) for line in (run_dir / "answers.jsonl").read_text().splitlines()]

    # Rewrite the run as that harness left it: `uuid5(namespace, "<owner>#epoch:1")`, no `owners/`.
    nonce = json.loads((run_dir / "manifest.json").read_text())["run_nonce"]
    owner = suite_owner_id("longmemeval", "proxiima-fap", "lme_01", "round", run_nonce=nonce)
    legacy = str(uuid.uuid5(uuid.UUID("6b1b0a52-9f7e-4f7d-9a5e-0000000000a1"), f"{owner}#epoch:1"))
    token = json.loads((run_dir / "owners" / "lme_01.json").read_text())["token"]
    for memory in fake.memories.values():
        if memory["owner"] == token:
            memory["owner"] = legacy
    shutil.rmtree(run_dir / "owners")
    (run_dir / "answers.jsonl").unlink()
    (run_dir / "judged.jsonl").unlink()

    run_lme_once(run_dir, fake, None)

    [again] = [json.loads(line) for line in (run_dir / "answers.jsonl").read_text().splitlines()]
    assert [h["handle"] for h in again["retrieved"]] == [h["handle"] for h in entry["retrieved"]]


def test_chat_with_optional_system_does_not_retry_model_value_error() -> None:
    """Re-review #3: a ValueError raised by llm.chat must propagate once and checkpoint immediately."""
    fake = FakeProxiima()
    checkpoints = 0

    class FailingLlm:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(
            self, model: str, prompt: str, *, max_tokens: int = 512, system: str | None = None
        ) -> str:
            self.calls += 1
            raise ValueError("bad model response")

    llm = FailingLlm()

    def _on_call() -> None:
        nonlocal checkpoints
        checkpoints += 1

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http, llm, consolidation=SessionProfileStrategy())
            await adapter.ingest(OWNER, bemula_turns()[0])
            with pytest.raises(ValueError, match="bad model response"):
                await adapter.consolidate(OWNER, on_call=_on_call)

    run(_go)
    assert llm.calls == 1
    assert checkpoints == 1


def test_longmemeval_publishes_owner_and_handles_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-review #2: run_longmemeval publishes owners/<qid>.json then handles/<qid>.json atomically."""
    import os
    from proxima_bench.suites import common as suite_common

    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def _spy(src: Any, dst: Any) -> None:
        p = Path(dst)
        replaced.append((p.parent.name, p.name))
        real_replace(src, dst)

    monkeypatch.setattr(suite_common.os, "replace", _spy)
    run_dir = tmp_path / "lme-atomic"
    run_lme_once(run_dir, FakeProxiima(), MeteredLlm(lme_consolidator))

    owner_idx = replaced.index(("owners", "lme_01.json"))
    handles_idx = replaced.index(("handles", "lme_01.json"))
    assert owner_idx < handles_idx
    assert not (run_dir / "owners" / "lme_01.json.partial").exists()
    assert not (run_dir / "handles" / "lme_01.json.partial").exists()


def test_derived_as_index_only_expands_origin_facts_without_returning_derived_prose() -> None:
    """derived_as_index_only uses Abstractions strictly to discover missing origin Facts."""
    fake = FakeProxiima()
    llm = StubLlm(lambda _s, _p, _t: "April conference workshop summary")

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(
                http,
                llm,
                retrieval=ProxiimaRetrieval(
                    fact_k=1,
                    abstraction_k=2,
                    perspective_k=0,
                    expand_origins_from_abs=2,
                    max_origin_facts=4,
                    derived_as_index_only=True,
                ),
                consolidation=LmeSessionStrategy(),
            )
            f1 = await adapter.ingest(
                OWNER,
                TurnRecord(
                    "s1:r0",
                    "Session date: 2023/04/10 (Mon) 10:00\n\nUser: lecture on sustainable development",
                    date="2023/04/10 (Mon) 10:00",
                    metadata={"session_id": "s1", "round_index": 0},
                ),
            )
            f2 = await adapter.ingest(
                OWNER,
                TurnRecord(
                    "s1:r1",
                    "Session date: 2023/04/11 (Tue) 10:00\n\nUser: attended the April conference",
                    date="2023/04/11 (Tue) 10:00",
                    metadata={"session_id": "s1", "round_index": 1},
                ),
            )
            await adapter.consolidate(OWNER)
            fake.calls.clear()

            hits = await adapter.search(OWNER, "April conference workshop", limit=1)
            assert [h.memory_id for h in hits] == [f1, f2]
            assert all(h.metadata["kind"] == "Fact" for h in hits)
            assert hits[0].metadata["lane"] == "origins"
            assert hits[1].metadata["lane"] == "fact"
            searched_kinds = [c["kind"] for c in fake.tool_calls("core_search_memories")]
            assert searched_kinds == ["Fact", "Abstraction"]

    run(_go)


def test_concurrent_client_for_initializes_one_session_per_owner() -> None:
    """Concurrent multi-lane searches on one owner must share a single MCP session."""
    fake = FakeProxiima()

    async def _go() -> None:
        async with fake.client() as http:
            adapter = fap(http)
            clients = await asyncio.gather(*(adapter._client_for(OWNER) for _ in range(32)))
            assert len({id(c) for c in clients}) == 1
            assert len(fake.sessions) == 1

    run(_go)
