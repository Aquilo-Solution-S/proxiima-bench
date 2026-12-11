"""Chat backend via headless Claude Code (`claude -p`).

Uses a CLAUDE_CODE_OAUTH_TOKEN (subscription auth) instead of a raw API key —
the sanctioned path for programmatic use of a Claude subscription. Mirrors the
MistralClient.chat interface so stages.py can swap backends by model name.

Deviations vs the HTTP backend: temperature and max_tokens are not
controllable through the CLI (temperature is 0-ish but not pinned; outputs
are short because the prompts demand short answers).
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field

from .mistral import Usage


@dataclass
class ClaudeCliClient:
    oauth_token: str
    max_retries: int = 4
    timeout_seconds: float = 180.0
    usage: dict[str, Usage] = field(default_factory=dict)
    cost_usd: float = 0.0

    @classmethod
    def from_env(cls) -> "ClaudeCliClient":
        token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "").strip()
        if not token:
            raise RuntimeError("CLAUDE_CODE_OAUTH_TOKEN is not set")
        return cls(oauth_token=token)

    async def chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        env["CLAUDE_CODE_OAUTH_TOKEN"] = self.oauth_token
        delay = 2.0
        last_error = ""
        for attempt in range(self.max_retries):
            proc = await asyncio.create_subprocess_exec(
                "claude", "-p", "--model", model, "--output-format", "json",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(prompt.encode()), timeout=self.timeout_seconds
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                last_error = f"claude -p timed out after {self.timeout_seconds}s"
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            if proc.returncode == 0:
                data = json.loads(stdout.decode())
                if not data.get("is_error"):
                    self.usage.setdefault(model, Usage()).add(
                        {
                            "prompt_tokens": data.get("usage", {}).get("input_tokens", 0),
                            "completion_tokens": data.get("usage", {}).get("output_tokens", 0),
                        }
                    )
                    self.cost_usd += data.get("total_cost_usd") or 0.0
                    return data.get("result", "")
                last_error = f"is_error result: {json.dumps(data)[:400]}"
            else:
                # The subscription usage-limit message arrives on STDOUT with
                # exit 1; capture both streams so the cause is visible, and
                # fail fast on limits — retrying inside a closed window only
                # burns time, and every stage is resumable once it reopens.
                out_tail = stdout.decode(errors="replace")[:400]
                err_tail = stderr.decode(errors="replace")[:400]
                last_error = f"exit {proc.returncode}: stdout={out_tail!r} stderr={err_tail!r}"
                lowered = (out_tail + err_tail).lower()
                if "usage limit" in lowered or "rate limit" in lowered:
                    raise RuntimeError(
                        f"claude subscription limit reached; resume this stage "
                        f"after the window resets: {last_error}"
                    )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)
        raise RuntimeError(f"claude -p failed after {self.max_retries} attempts: {last_error}")

    def usage_summary(self) -> dict:
        summary = {
            model: {
                "calls": u.calls,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
            }
            for model, u in self.usage.items()
        }
        if self.cost_usd:
            summary["total_cost_usd"] = round(self.cost_usd, 4)
        return summary
