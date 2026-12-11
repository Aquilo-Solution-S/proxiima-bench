"""Normalisation and integrity validation of one persisted per-query run.

The scorer never reads `answers.jsonl` shapes directly: everything goes
through `normalize_record`, which rejects unmapped hits, non-contiguous
ranks and duplicate result IDs by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .qrels import SESSION_GRANULARITIES, TURN_GRANULARITIES, UnitKey

# What to do when the same result id comes back twice in one result list.
# "fail" is the run-gate default (fail closed on duplicate result
# ids); "collapse" is the audit mode that keeps scoring while making the
# wasted rank slot visible.
DUPLICATE_POLICIES = ("fail", "collapse")

# Unit kinds. "unit" = a raw ingested memory (the base corpus);
# "session-abstraction" = a derived memory whose provenance covers exactly
# one session; "corpus" = a derived memory covering the whole corpus.
UNIT = "unit"
SESSION_ABSTRACTION = "session-abstraction"
CORPUS = "corpus"


class RunRecordError(ValueError):
    """The persisted run record is not scorable as-is."""


@dataclass(frozen=True)
class Hit:
    rank: int  # 0-based slot in the tool's result list
    handle: str
    kind: str
    session_ids: frozenset[str]
    unit_key: UnitKey | None
    duplicate_handle: bool = False  # this slot repeats an earlier result id
    repeated_unit: bool = False  # this slot repeats an earlier logical unit

    @property
    def scores(self) -> bool:
        """Only the first appearance of a base-corpus unit earns gain (§4.3).

        Repeats still consume their rank slot, which is what makes
        same-unit rank-slot waste visible in the score.
        """
        return self.kind == UNIT and not self.duplicate_handle and not self.repeated_unit

    @property
    def covers_sessions_for_credit(self) -> bool:
        """Substrate-diagnostic credit: base units plus single-session
        derivations. Corpus-wide derivations cover every session by
        construction, so crediting them would saturate recall at k=1."""
        return self.kind in (UNIT, SESSION_ABSTRACTION) and not self.duplicate_handle


@dataclass(frozen=True)
class RunRecord:
    question_id: str
    question_type: str
    hits: tuple[Hit, ...]
    counters: dict[str, int] = field(default_factory=dict)


def unit_level(granularity: str) -> str:
    if granularity in TURN_GRANULARITIES:
        return "turn"
    if granularity in SESSION_GRANULARITIES:
        return "session"
    raise RunRecordError(f"unknown granularity {granularity!r}")


def normalize_record(
    entry: dict,
    granularity: str = "round",
    duplicates: str = "fail",
) -> RunRecord:
    """Validate one `answers.jsonl` entry and return its normalised hits.

    Raises `RunRecordError` on: a search error, a rank list that is not a
    contiguous 0..n-1 permutation, a hit that maps to neither an ingested
    unit nor a known derivation, or (under the default policy) a repeated
    result id.
    """
    if duplicates not in DUPLICATE_POLICIES:
        raise RunRecordError(f"unknown duplicate policy {duplicates!r}")
    unit_level(granularity)

    question_id = entry.get("question_id")
    if not question_id:
        raise RunRecordError("run record has no question_id")
    if entry.get("search_error"):
        raise RunRecordError(f"{question_id}: search failed: {entry['search_error']}")

    raw_hits = entry.get("retrieved") or []
    ranks = [h.get("rank") for h in raw_hits]
    if any(not isinstance(r, int) for r in ranks) or sorted(ranks) != list(range(len(raw_hits))):
        raise RunRecordError(
            f"{question_id}: ranks are not a contiguous 0..{len(raw_hits) - 1} "
            f"permutation: {ranks}"
        )

    seen_handles: set[str] = set()
    seen_units: set[UnitKey] = set()
    duplicate_hits = 0
    repeated_units = 0
    hits: list[Hit] = []

    for raw in sorted(raw_hits, key=lambda h: h["rank"]):
        handle = raw.get("handle") or ""
        if not handle:
            raise RunRecordError(f"{question_id}: hit at rank {raw['rank']} has no handle")

        session_id = raw.get("session_id")
        derived_kind = raw.get("derived_kind")
        covered = raw.get("session_ids")

        if session_id is not None:
            index = raw.get("round_index")
            if not isinstance(index, int):
                raise RunRecordError(
                    f"{question_id}: unit hit {handle} has no integer round_index"
                )
            kind: str = UNIT
            unit_key: UnitKey | None = (session_id, index)
            sessions = frozenset({session_id})
        elif derived_kind == SESSION_ABSTRACTION:
            sessions = frozenset(covered or ())
            if not sessions:
                raise RunRecordError(
                    f"{question_id}: session-abstraction {handle} covers no session"
                )
            kind, unit_key = SESSION_ABSTRACTION, None
        elif derived_kind:
            kind, unit_key, sessions = CORPUS, None, frozenset(covered or ())
        else:
            # Fail closed: a hit we cannot attribute is not "irrelevant",
            # it makes the whole run unscorable (§5).
            raise RunRecordError(
                f"{question_id}: hit {handle} at rank {raw['rank']} maps to no "
                "ingested unit and carries no derivation provenance"
            )

        is_duplicate = handle in seen_handles
        if is_duplicate:
            duplicate_hits += 1
            if duplicates == "fail":
                raise RunRecordError(
                    f"{question_id}: duplicate result id {handle} at rank {raw['rank']}"
                )
        seen_handles.add(handle)

        is_repeat = unit_key is not None and unit_key in seen_units and not is_duplicate
        if is_repeat:
            repeated_units += 1
        if unit_key is not None:
            seen_units.add(unit_key)

        hits.append(
            Hit(
                rank=raw["rank"],
                handle=handle,
                kind=kind,
                session_ids=sessions,
                unit_key=unit_key,
                duplicate_handle=is_duplicate,
                repeated_unit=is_repeat,
            )
        )

    return RunRecord(
        question_id=question_id,
        question_type=entry.get("question_type", "unknown"),
        hits=tuple(hits),
        counters={
            "hits": len(hits),
            "duplicate_handle_hits": duplicate_hits,
            "repeated_unit_hits": repeated_units,
            "corpus_unit_hits": sum(1 for h in hits if h.kind == CORPUS),
            "session_abstraction_hits": sum(
                1 for h in hits if h.kind == SESSION_ABSTRACTION
            ),
        },
    )
