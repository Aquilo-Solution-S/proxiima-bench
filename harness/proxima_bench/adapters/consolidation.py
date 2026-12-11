"""Consolidation strategies for `proxiima-fap`: what to derive over an owner's Facts.

The adapter records every Fact it persists in the owner's `OwnerLedger`, with
the text as Proxiima stored it. A strategy turns those Facts into grounded
`Abstraction`s and `Perspective`s through a `Consolidator`, the only way a
strategy reaches the model or the substrate. Where a strategy's
`grounds_every_read` holds, every
Fact a prompt reads is a `source_handles` entry of what that prompt derives,
and no other Fact is, so forgetting a Fact reaches everything its text went
into. The prompts are the ones of the verified 2026-11-29 runs and of
`consolidate.py`.

  - `bemula-sessions`: an Abstraction per dialogue session, a user-profile
    Perspective over them (BEMULA unlearning).
  - `lme-sessions`: an Abstraction per chat session, a timeline Abstraction
    and a preference Perspective over them (LongMemEval).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

from ..consolidate import PERSPECTIVE_PROMPT, SESSION_SUMMARY_PROMPT, TIMELINE_PROMPT
from ..stages import MAX_BODY_CHARS
from ..suites.common import chat_with_optional_system
from .base import GroundingRefusalError, TurnRecord, no_call

MAX_SOURCES = 256  # the most `source_handles` one derivation declares
OVERVIEW_CHARS = 200_000  # the most Abstraction text one overview prompt reads
SESSION_HEADER = "Session date: "

UnitKey = tuple[str, ...]
OwnedFact = tuple[str, TurnRecord]  # (handle, the record as persisted)


def strip_session_header(body: str) -> str:
    return body.split("\n\n", 1)[-1] if body.startswith(SESSION_HEADER) else body


def session_date(body: str) -> str:
    if not body.startswith(SESSION_HEADER):
        return ""
    return body.split("\n", 1)[0].removeprefix(SESSION_HEADER)


@dataclass(frozen=True)
class DerivedUnit:
    handle: str
    body: str  # as persisted
    sources: tuple[str, ...]


@dataclass
class OwnerLedger:
    """What one owner holds: live Facts as persisted, in ingest order, and the current derivations."""

    facts: dict[str, TurnRecord] = field(default_factory=dict)
    units: dict[UnitKey, DerivedUnit] = field(default_factory=dict)
    # Bumped before every re-derivation so its idempotency keys are new.
    generation: int = 0

    def fact_list(self) -> list[OwnedFact]:
        return list(self.facts.items())


@dataclass
class Consolidator:
    """One owner's consolidation: ask the consolidation model, derive grounded units."""

    owner_id: str
    ledger: OwnerLedger
    llm: Any
    model: str
    semaphore: asyncio.Semaphore
    derive_fn: Callable[..., Awaitable[str]]
    # Called after every model call, answered or failed, so what it spent is
    # checkpointed before the next one starts.
    on_call: Callable[[], None] = no_call

    async def ask(self, prompt: str, *, system: str | None, max_tokens: int) -> str:
        async with self.semaphore:
            try:
                out = await chat_with_optional_system(
                    self.llm, self.model, prompt, max_tokens=max_tokens, system=system
                )
            finally:
                self.on_call()
        return out.strip()

    async def derive(
        self,
        unit: UnitKey,
        kind: str,
        title: str,
        body: str,
        sources: Sequence[str],
        *,
        supersedes: str | None = None,
    ) -> str:
        grounding = list(dict.fromkeys(sources))
        if not 0 < len(grounding) <= MAX_SOURCES:
            # Never cut the list: a source left out would escape a cascade.
            raise ValueError(f"{unit}: a derivation grounds in 1..{MAX_SOURCES} memories, not {len(grounding)}")
        persisted = body[:MAX_BODY_CHARS]
        key = ":".join((self.owner_id, *unit, f"g{self.ledger.generation}"))
        handle = await self.derive_fn(
            kind, title, persisted, grounding, idempotency_key=key, supersedes=supersedes
        )
        self.ledger.units[unit] = DerivedUnit(handle=handle, body=persisted, sources=tuple(grounding))
        return handle


class ConsolidationStrategy(Protocol):
    name: ClassVar[str]
    # Whether every Fact a prompt reads is a source of what it derives, so a
    # cascade from a forgotten Fact reaches everything its text went into.
    grounds_every_read: ClassVar[bool]

    async def consolidate(self, c: Consolidator) -> dict[str, int]:
        """Derive over the ledger's Facts; return counts, empty if nothing was derived."""
        ...

    async def rederive(self, c: Consolidator, gone: dict[UnitKey, DerivedUnit]) -> int:
        """Rebuild, from the surviving Facts, exactly the forgotten units `gone`; return how many."""
        ...


class _GroupedStrategy:
    """Abstractions over groups of Facts, then overviews over all of those Abstractions.

    Every Fact of a group lands in exactly one part. A part holds at most
    `MAX_SOURCES` Facts whose shown texts, joined by `separator`, fit
    `part_chars`; a Fact longer than that is shown clamped to it, alone. A
    part's prompt is given exactly that joined `content` and its Abstraction
    grounds in exactly those Facts. An overview over more than `MAX_SOURCES`
    Abstractions, or more than `OVERVIEW_CHARS` of their text, is refused
    before the model is asked.
    """

    name: ClassVar[str]
    grounds_every_read: ClassVar[bool] = True
    allow_truncate_single: ClassVar[bool] = True
    overviews: ClassVar[tuple[str, ...]]
    part_chars: ClassVar[int]
    separator: ClassVar[str] = "\n"

    def groups(self, facts: list[OwnedFact]) -> dict[str, list[OwnedFact]]:
        raise NotImplementedError

    def render(self, key: str, record: TurnRecord) -> str:
        """What a prompt shows of `record` in group `key`, before the part budget."""
        return record.text

    def _shown(self, key: str, record: TurnRecord) -> str:
        text = self.render(key, record)
        if not self.allow_truncate_single and len(text) > self.part_chars:
            raise ValueError(f"rendered Fact exceeds part_chars ({len(text)} > {self.part_chars})")
        return text[: self.part_chars]

    def parts(self, key: str, facts: list[OwnedFact]) -> list[list[OwnedFact]]:
        parts: list[list[OwnedFact]] = []
        part: list[OwnedFact] = []
        size = 0
        for fact in facts:
            n = len(self._shown(key, fact[1]))
            joined = size + len(self.separator) + n if part else n
            if part and (len(part) == MAX_SOURCES or joined > self.part_chars):
                parts.append(part)
                part, joined = [], n
            part.append(fact)
            size = joined
        return [*parts, part] if part else parts

    def content(self, key: str, part: list[OwnedFact]) -> str:
        return self.separator.join(self._shown(key, record) for _, record in part)

    async def abstraction(
        self, c: Consolidator, key: str, part: list[OwnedFact], content: str
    ) -> tuple[str, str]:
        """(title, body) of the Abstraction over `part`, whose prompt shows `content` and nothing else."""
        raise NotImplementedError

    async def overview(
        self, c: Consolidator, name: str, units: list[tuple[str, DerivedUnit]]
    ) -> tuple[str, str, str] | None:
        """(kind, title, body) of overview `name` over the group Abstractions, or None."""
        raise NotImplementedError

    def _group_units(self, c: Consolidator) -> list[tuple[str, DerivedUnit]]:
        order = {k: i for i, k in enumerate(self.groups(c.ledger.fact_list()))}
        units = [(k, u) for k, u in c.ledger.units.items() if k[0] == "group"]
        units.sort(key=lambda ku: (order.get(ku[0][1], len(order)), int(ku[0][2])))
        return [(k[1], u) for k, u in units]

    async def _derive_part(self, c: Consolidator, unit: UnitKey, part: list[OwnedFact], suffix: str = "") -> None:
        title, body = await self.abstraction(c, unit[1], part, self.content(unit[1], part))
        await c.derive(unit, "Abstraction", title + suffix, body, [h for h, _ in part])

    async def _derive_parts(self, c: Consolidator, key: str, facts: list[OwnedFact]) -> tuple[int, int]:
        refused = 0
        if not self.allow_truncate_single:
            fit: list[OwnedFact] = []
            for fact in facts:
                if len(self.render(key, fact[1])) > self.part_chars:
                    refused += 1
                else:
                    fit.append(fact)
            facts = fit
        if not facts:
            return 0, refused
        parts = self.parts(key, facts)
        await asyncio.gather(
            *(
                self._derive_part(
                    c, ("group", key, str(i)), part, f" (part {i + 1} of {len(parts)})" if len(parts) > 1 else ""
                )
                for i, part in enumerate(parts)
            )
        )
        return len(parts), refused

    async def _derive_overview(self, c: Consolidator, name: str) -> str | None:
        """The kind derived, `"refused"`, or None when there is nothing to overview."""
        units = self._group_units(c)
        if not units:
            return None
        if len(units) > MAX_SOURCES or sum(len(u.body) for _, u in units) > OVERVIEW_CHARS:
            return "refused"
        out = await self.overview(c, name, units)
        if out is None:
            return None
        kind, title, body = out
        await c.derive(("overview", name), kind, title, body, [u.handle for _, u in units])
        return kind

    async def consolidate(self, c: Consolidator) -> dict[str, int]:
        groups = self.groups(c.ledger.fact_list())
        if not groups:
            return {}
        results = await asyncio.gather(*(self._derive_parts(c, k, fs) for k, fs in groups.items()))
        stats = {
            "abstractions": sum(n for n, _ in results),
            "perspectives": 0,
            "parts": sum(n for n, _ in results),
            "multi_part_groups": sum(1 for n, _ in results if n > 1),
            "refused": sum(r for _, r in results),
        }
        for name in self.overviews:
            outcome = await self._derive_overview(c, name)
            if outcome == "Abstraction":
                stats["abstractions"] += 1
            elif outcome == "Perspective":
                stats["perspectives"] += 1
            elif outcome == "refused":
                stats["refused"] += 1
        return stats

    async def _rebuild_group(self, c: Consolidator, unit: UnitKey, gone: DerivedUnit) -> int:
        # The survivors are a subset of one part, so they fit its budget.
        survivors = [(h, c.ledger.facts[h]) for h in gone.sources if h in c.ledger.facts]
        if not survivors:
            return 0
        await self._derive_part(c, unit, survivors)
        return 1

    async def rederive(self, c: Consolidator, gone: dict[UnitKey, DerivedUnit]) -> int:
        rebuilt = sum(
            await asyncio.gather(
                *(self._rebuild_group(c, k, u) for k, u in gone.items() if k[0] == "group")
            )
        )
        for name in self.overviews:
            if ("overview", name) in gone:
                rebuilt += await self._derive_overview(c, name) in ("Abstraction", "Perspective")
        return rebuilt


SESSION_ABSTRACT_SYSTEM = (
    "You are a precise episodic memory consolidator summarizing one conversation session "
    "into a factual, self-contained Abstraction grounded strictly in that session. "
    "Preserve EVERY concrete user fact, preference, avoidance, habit, routine, occupation, "
    "relationship, family/caregiving detail, financial/budget link, health/allergy note, "
    "location, move/date, hobby, club/event, and personal constraint mentioned by the user. "
    "Never invent details not present in the provided session turns. Be thorough yet concise."
)

PROFILE_PERSPECTIVE_SYSTEM = (
    "You are synthesizing a cohesive user-profile Perspective grounded strictly in the provided "
    "session Abstractions. Organize into clear thematic sections (Identity & Career, Home & "
    "Location, Family & Caregiving Roles, Finances/Budget/Savings Relationships, Habits/Fitness/"
    "Hobbies & Character, Food/Lifestyle Preferences & Avoidances, Health/Allergies & Routines). "
    "Explicitly synthesize cross-session connections (for example how savings and household "
    "contributions fit together, or overall character of hobbies/routines/family roles), while "
    "strictly using ONLY facts present in the provided session Abstractions. Never invent facts."
)


@dataclass(frozen=True)
class SessionProfileStrategy(_GroupedStrategy):
    name: ClassVar[str] = "bemula-sessions"
    overviews: ClassVar[tuple[str, ...]] = ("profile",)
    part_chars: ClassVar[int] = 120_000

    def groups(self, facts: list[OwnedFact]) -> dict[str, list[OwnedFact]]:
        out: dict[str, list[OwnedFact]] = {}
        for handle, record in facts:
            # The BEMULA suite titles each turn `s<session>_t<turn>`.
            key = record.title.split("_", 1)[0] if "_" in record.title else "s0"
            out.setdefault(key, []).append((handle, record))
        return out

    def render(self, key: str, record: TurnRecord) -> str:
        text = strip_session_header(record.text)
        if text.lower().startswith("assistant:") and len(text) > 500:
            text = text[:500] + "..."
        return f"[{record.date[:10]}] {text}" if record.date else text

    async def abstraction(
        self, c: Consolidator, key: str, part: list[OwnedFact], content: str
    ) -> tuple[str, str]:
        prompt = (
            f"Session {key} transcript:\n\n"
            + content
            + "\n\nWrite a concise, comprehensive bulleted Abstraction capturing every concrete "
            "user fact, preference, habit, relationship, date, and detail from this session."
        )
        body = await c.ask(prompt, system=SESSION_ABSTRACT_SYSTEM, max_tokens=700)
        return f"Session {key} Abstraction", body or f"Session {key} notes."

    async def overview(
        self, c: Consolidator, name: str, units: list[tuple[str, DerivedUnit]]
    ) -> tuple[str, str, str] | None:
        blocks = [f"### {key}\n{u.body}" for key, u in units]
        prompt = (
            "Grounded session Abstractions for this user:\n\n"
            + "\n\n".join(blocks)
            + "\n\nSynthesize a cohesive, thorough, well-structured User Profile Perspective "
            "strictly grounded in the Abstractions above (max 900 words)."
        )
        body = await c.ask(prompt, system=PROFILE_PERSPECTIVE_SYSTEM, max_tokens=1400)
        return ("Perspective", "User Profile Perspective", body) if body else None


@dataclass(frozen=True)
class LmeSessionStrategy(_GroupedStrategy):
    """`consolidate.py`'s corpus, derived inside the suite: sessions, a timeline, a preference profile."""

    name: ClassVar[str] = "lme-sessions"
    overviews: ClassVar[tuple[str, ...]] = ("timeline", "preferences")
    part_chars: ClassVar[int] = 16_000  # as `consolidate.py` caps one session's content
    separator: ClassVar[str] = "\n\n"

    def groups(self, facts: list[OwnedFact]) -> dict[str, list[OwnedFact]]:
        out: dict[str, list[OwnedFact]] = {}
        for handle, record in facts:
            # The LongMemEval suite tags each round with its `session_id`.
            out.setdefault(str(record.metadata.get("session_id") or "unknown"), []).append((handle, record))
        return out

    def render(self, key: str, record: TurnRecord) -> str:
        return strip_session_header(record.text)

    async def abstraction(
        self, c: Consolidator, key: str, part: list[OwnedFact], content: str
    ) -> tuple[str, str]:
        date = part[0][1].date
        note = await c.ask(
            SESSION_SUMMARY_PROMPT.format(date=date, content=content), system=None, max_tokens=512
        )
        return f"Session summary — {date}", f"{SESSION_HEADER}{date}\n\n{note}"

    async def overview(
        self, c: Consolidator, name: str, units: list[tuple[str, DerivedUnit]]
    ) -> tuple[str, str, str] | None:
        notes = "\n\n".join(u.body for _, u in sorted(units, key=lambda ku: session_date(ku[1].body)))
        if name == "timeline":
            kind, title, prompt = "Abstraction", "Timeline of user events", TIMELINE_PROMPT
        else:
            kind, title, prompt = "Perspective", "User preference profile", PERSPECTIVE_PROMPT
        body = await c.ask(prompt.format(summaries=notes), system=None, max_tokens=1024)
        return (kind, title, body) if body else None
