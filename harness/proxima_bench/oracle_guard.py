"""Fail-closed rejection of oracle fields in retrieval input.

LongMemEval ships the answer, the evidence session ids and per-turn
`has_answer` flags in the same record as the conversation. A retrieval
benchmark that lets any of that reach the ingest or query path is
measuring nothing. This module is the single choke point: `stages.py`
builds no MCP argument without passing it through here first.

Fail-closed means *allowlist*: an argument key that is not explicitly
permitted is a leak until proven otherwise, because the failure mode we
are guarding against is a future edit that adds a field.
"""

from __future__ import annotations

import re

# Dataset keys that carry the answer, the labels, or the query identity.
ORACLE_KEYS = frozenset(
    {
        "answer",
        "answer_session_id",
        "answer_session_ids",
        "has_answer",
        "is_evidence",
        "evidence",
        "gold",
        "gold_answer",
        "label",
        "qrels",
        "question_id",
        "question_type",
        "question_date",
        "relevance",
        "session_ids",
        "derived_kind",
    }
)

# `core_remember` / `core_record_utterance` arguments the bench may set.
INGEST_ALLOWED_KEYS = frozenset(
    {
        "title",
        "body",
        "tags",
        "idempotency_key",
        "speaker",
        "conversation_id",
        "text",
    }
)

# `core_derive` arguments the consolidate stage may set.
DERIVE_ALLOWED_KEYS = frozenset(
    {
        "kind",
        "title",
        "body",
        "source_handles",
        "model_id",
        "idempotency_key",
    }
)

# `core_search_memories` arguments the bench may set.
SEARCH_ALLOWED_KEYS = frozenset(
    {
        "query",
        "mode",
        "limit",
        "kind",
        "include_body",
        "include_neighbor_edges",
    }
)

# Ingest surfaces Proxima indexes (lexically and/or semantically). Nothing
# derived from the labels may appear here.
#
# `conversation_id` IS one of them, which is not obvious from the schema and
# was got wrong once: `UtteranceV1::render()` writes
# "[speaker] conversation:<id>\n<text>" into `memories.text`, which is the
# generated `memories.search_tsv` and the text the embedding job loads.
# Re-verified against the pinned Proxima commit f9cb50c; the reference chain
# is docs/scoring-preregistration.md section 8.1. A leak that arrives
# through a payload's own rendering is invisible in the column list, so this
# set is what has to carry the knowledge.
SEARCHABLE_KEYS = frozenset({"title", "body", "tags", "text", "conversation_id"})

# Control-plane surfaces: hashed into ids before storage and read by no
# index. These may carry the question id as a namespace so re-runs replay
# instead of duplicating.
CONTROL_KEYS = frozenset({"idempotency_key"})

# Turn fields the bench is allowed to read when building ingest text.
TURN_ALLOWED_KEYS = frozenset({"role", "content"})


class OracleLeakError(AssertionError):
    """An oracle field reached retrieval input. The run is not valid."""


def _walk_keys(value, path: str = "") -> list[tuple[str, str]]:
    """Every (dotted path, key) pair in a nested payload."""
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            here = f"{path}.{key}" if path else str(key)
            found.append((here, str(key)))
            found.extend(_walk_keys(child, here))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found.extend(_walk_keys(child, f"{path}[{index}]"))
    return found


def assert_no_oracle_keys(payload, where: str) -> None:
    """Reject any oracle-named key anywhere in a nested payload."""
    leaks = [path for path, key in _walk_keys(payload) if key in ORACLE_KEYS]
    if leaks:
        raise OracleLeakError(f"{where}: oracle field(s) present: {sorted(leaks)}")


def _mentions(text: str, identifier: str) -> bool:
    """Whole-identifier match.

    A bare substring test is too eager: a two-character fixture session id
    matches inside ordinary prose. Identifiers are matched at token
    boundaries so `s1` does not fire on `s1r0` while `answer_9398da02`
    still fires wherever it really appears.
    """
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(identifier)}(?![A-Za-z0-9_])"
    return re.search(pattern, text) is not None


def _searchable_text(args: dict) -> str:
    parts: list[str] = []
    for key in sorted(SEARCHABLE_KEYS & set(args)):
        value = args[key]
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, (list, tuple)):
            parts.extend(str(v) for v in value)
    return "\n".join(parts)


def scrub_turn(turn: dict) -> dict:
    """The only sanctioned way to turn a dataset turn into ingest input.

    Returns just role and content; `has_answer` is dropped here rather
    than downstream, so no caller can accidentally carry it along.
    """
    unknown = set(turn) - TURN_ALLOWED_KEYS - {"has_answer"}
    if unknown:
        raise OracleLeakError(f"turn carries unexpected field(s): {sorted(unknown)}")
    return {"role": turn.get("role", "user"), "content": turn.get("content") or ""}


def check_ingest_args(
    args: dict,
    question_id: str,
    session_ids: frozenset[str] | set[str] = frozenset(),
    allowed: frozenset[str] = INGEST_ALLOWED_KEYS,
    where: str = "ingest args",
) -> dict:
    """Validate one ingest tool call. Returns `args` unchanged or raises.

    Rejects: unknown argument keys, oracle-named keys at any depth, the
    question id in a searchable surface, and any haystack session id in a
    searchable surface (LongMemEval names evidence sessions `answer_*`,
    so a session id in indexed text is a label leak).
    """
    unknown = set(args) - allowed
    if unknown:
        raise OracleLeakError(f"{where} carry unpermitted key(s): {sorted(unknown)}")
    assert_no_oracle_keys(args, where)

    text = _searchable_text(args)
    if question_id and _mentions(text, question_id):
        raise OracleLeakError(
            f"{where}: question id {question_id!r} appears in searchable text"
        )
    leaked = sorted(sid for sid in session_ids if sid and _mentions(text, sid))
    if leaked:
        raise OracleLeakError(
            f"{where}: haystack session id(s) in searchable text: {leaked}"
        )
    for key in CONTROL_KEYS & set(args):
        if not isinstance(args[key], str):
            raise OracleLeakError(f"{where}: {key} must be a string")
    return args


def check_derive_args(
    args: dict,
    question_id: str,
    session_ids: frozenset[str] | set[str] = frozenset(),
) -> dict:
    """Validate a `core_derive` call from the consolidate stage.

    Consolidation bodies are model summaries of the same conversation
    text, so they go through the same allowlist: a summary that named a
    session id would put an `answer_*` token into an indexed field.
    """
    return check_ingest_args(
        args, question_id, session_ids, allowed=DERIVE_ALLOWED_KEYS, where="derive args"
    )


def check_search_args(args: dict, question: str, max_query_chars: int) -> dict:
    """Validate the retrieval call. The query is the user's question, verbatim.

    Any rewriting, expansion or filtering that could encode knowledge of
    the evidence is rejected here rather than discovered in the results.
    """
    unknown = set(args) - SEARCH_ALLOWED_KEYS
    if unknown:
        raise OracleLeakError(f"search args carry unpermitted key(s): {sorted(unknown)}")
    assert_no_oracle_keys(args, "search args")
    expected = question[:max_query_chars]
    if args.get("query") != expected:
        raise OracleLeakError(
            "search args: query is not the verbatim question "
            f"(first {max_query_chars} chars)"
        )
    return args
