"""Chat backend via headless Codex (`codex exec`), for an OpenAI-family judge.

Model names are `codex:<model>` or `codex:<model>@<reasoning effort>`, e.g.
`codex:gpt-6-luna@low`. Each call is a fresh, ephemeral, read-only Codex
session in an empty directory with the user's config and rules ignored, so no
MCP server, AGENTS.md or prior thread can reach the judge. Auth is the
ChatGPT login `codex login` left in `~/.codex`.

Deviations vs an HTTP API judge: temperature and max_tokens are not
controllable, and Codex prepends its own agent system prompt (~15k tokens per
call). The judge prompt demands a one-word verdict and the caller parses it
strictly, so a chatty reply is scored malformed, never as credit.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .mistral import Usage

PREFIX = "codex:"
DEFAULT_EFFORT = "low"


def parse_codex_model(model: str) -> tuple[str, str]:
    """`codex:gpt-6-luna@low` -> (`gpt-6-luna`, `low`)."""
    if not model.startswith(PREFIX):
        raise ValueError(f"not a codex model: {model!r}")
    name, _, effort = model[len(PREFIX) :].partition("@")
    if not name:
        raise ValueError(f"codex model has no name: {model!r}")
    return name, effort or DEFAULT_EFFORT


def _usage_from_jsonl(stdout: str) -> dict[str, int]:
    """Token counts from `codex exec --json`'s `turn.completed` event."""
    for line in reversed(stdout.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "turn.completed":
            u = event.get("usage") or {}
            return {
                "prompt_tokens": int(u.get("input_tokens") or 0),
                "completion_tokens": int(u.get("output_tokens") or 0),
            }
    return {"prompt_tokens": 0, "completion_tokens": 0}


@dataclass
class CodexCliClient:
    max_retries: int = 4
    timeout_seconds: float = 300.0
    usage: dict[str, Usage] = field(default_factory=dict)

    async def chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        name, effort = parse_codex_model(model)
        delay = 2.0
        last_error = ""
        for _ in range(self.max_retries):
            with tempfile.TemporaryDirectory(prefix="codex-judge-") as work:
                out_file = Path(work) / "last.txt"
                proc = await asyncio.create_subprocess_exec(
                    "codex", "exec",
                    "--ignore-user-config", "--ignore-rules", "--ephemeral",
                    "--skip-git-repo-check", "--sandbox", "read-only",
                    "--json", "-C", work,
                    "-m", name, "-c", f'model_reasoning_effort="{effort}"',
                    "-o", str(out_file), "-",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=work,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(prompt.encode()), timeout=self.timeout_seconds
                    )
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    last_error = f"codex exec timed out after {self.timeout_seconds}s"
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                out = stdout.decode(errors="replace")
                if proc.returncode == 0 and out_file.exists():
                    self.usage.setdefault(model, Usage()).add(_usage_from_jsonl(out))
                    return out_file.read_text()
                err = stderr.decode(errors="replace")
                last_error = f"exit {proc.returncode}: {(out + err)[-600:]!r}"
                if "usage limit" in (out + err).lower():
                    raise RuntimeError(
                        f"codex usage limit reached; resume this stage after the "
                        f"window resets: {last_error}"
                    )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)
        raise RuntimeError(f"codex exec failed after {self.max_retries} attempts: {last_error}")

    def usage_summary(self) -> dict:
        return {
            model: {
                "calls": u.calls,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "billing": "ChatGPT subscription (codex login), no per-token cost",
            }
            for model, u in self.usage.items()
        }
