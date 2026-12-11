"""Shared record formatting, queue checks and model clients."""
from __future__ import annotations
import os
import re
import shutil
import subprocess
from pathlib import Path

import httpx

from .anthropic_client import AnthropicClient
from .anthropic_batch import BATCH_PREFIX, AnthropicBatchClient
from .claudecli import ClaudeCliClient
from .codexcli import PREFIX as CODEX_PREFIX
from .codexcli import CodexCliClient
from .dataset import Case
from .mistral import MistralClient
MAX_BODY_CHARS = 19_500
MAX_QUERY_CHARS = 512
# --------------------------------------------------------------------------

def _round_records(case: Case) -> list[dict]:
    """Flatten a case's sessions into ingestable records for the granularity."""
    records: list[dict] = []
    seen_sids: dict[str, int] = {}
    for session in case.sessions:
        occ = seen_sids.get(session.session_id, 0)
        seen_sids[session.session_id] = occ + 1
        sid_key = session.session_id if occ == 0 else f"{session.session_id}#dup{occ}"
        for rnd in session.rounds:
            body = f"Session date: {session.date}\n\n{rnd.text}"
            records.append(
                {
                    "key": f"{case.question_id}/{sid_key}/r{rnd.index}",
                    "title": f"Chat on {session.date} — exchange {rnd.index + 1}",
                    "body": body[:MAX_BODY_CHARS],
                    "session_id": session.session_id,
                    "date": session.date,
                    "round_index": rnd.index,
                    "has_answer": rnd.has_answer,
                    "is_evidence": session.is_evidence,
                }
            )
    return records

def _psql(database_url: str, sql: str) -> str:
    psql_bin = (
        "/opt/homebrew/opt/postgresql@18/bin/psql"
        if Path("/opt/homebrew/opt/postgresql@18/bin/psql").exists()
        else (shutil.which("psql") or "psql")
    )
    result = subprocess.run(
        [psql_bin, database_url, "-t", "-A", "-c", sql],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _ensure_queue_inspection_role(database_url: str) -> None:
    """Refuse to poll `embedding_jobs` with a role constrained by owner RLS.

    Under Proxiima v0.1.x split-role PostgreSQL RLS, connecting as
    `proxiima_runtime` or `proxiima_platform` without an owner scope sees zero
    rows in `proxiima_core.embedding_jobs` even when jobs are pending.
    """
    can_read_all = _psql(
        database_url,
        "SELECT (rolsuper OR rolbypassrls)::text FROM pg_roles WHERE rolname = current_user",
    )
    if can_read_all.lower() not in ("t", "true"):
        raise RuntimeError(
            "wait cannot inspect proxiima_core.embedding_jobs through a "
            "NOSUPERUSER NOBYPASSRLS role (owner RLS hides pending rows); "
            "pass --queue-database-url or set PROXIIMA_QUEUE_DATABASE_URL "
            "to an admin/BYPASSRLS database URL"
        )


def _chat_client(model: str, http: httpx.AsyncClient):
    """Backend by model name:
    - `claude*` -> direct Anthropic Messages API (`ANTHROPIC_API_KEY`, exact
      temperature=0.0) when set, else headless Claude Code (`CLAUDE_CODE_OAUTH_TOKEN`).
    - `codex:<model>[@effort]` -> headless Codex (`codex exec`, ChatGPT login).
    - `ollama:*` -> local Ollama via native `/api/chat`.
    - otherwise -> Mistral OpenAI-compatible API (`MISTRAL_API_KEY`).
    """
    if model.startswith(CODEX_PREFIX):
        return CodexCliClient()
    if model.startswith(BATCH_PREFIX):
        return AnthropicBatchClient.from_env(http)
    if model.startswith("claude"):
        if os.environ.get("ANTHROPIC_API_KEY", "").strip():
            return AnthropicClient.from_env(http)
        if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "").strip():
            return ClaudeCliClient.from_env()
        raise RuntimeError(
            "ANTHROPIC_API_KEY (recommended, temperature=0.0) or "
            "CLAUDE_CODE_OAUTH_TOKEN is required for claude-* models"
        )
    # ollama:* models route per-call inside MistralClient.chat, so the
    # same client serves local and API models in one stage.
    return MistralClient.from_env(http)
