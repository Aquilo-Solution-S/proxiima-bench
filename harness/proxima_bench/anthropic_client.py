"""Direct async Anthropic Messages API client with model-aware sampling,
backoff, prompt-caching support, and token/cost accounting.

Important Claude 5.5 note: Anthropic rejects non-default sampling parameters
(`temperature`, `top_p`, `top_k`) with HTTP 400 on Claude 5.5 models
(`claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`). This client
automatically omits `temperature` for those models and records the actual
sampling regime (`provider-default` vs `temperature=0.0`) in `usage_summary()`.
"""

from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass, field
from typing import Any

import httpx

DEFAULT_BASE = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
# Anthropic Haiku 5.5 requires >= 512 cacheable tokens for prompt caching;
# shorter system prompts are sent uncached rather than attaching a no-op
# `cache_control` breakpoint. (~2,400 chars conservatively clears 512 tokens.)
MIN_PROMPT_CACHE_CHARS = 2400

# Standard per-1M-token USD rates (prompts <= 100k tokens) for transparent
# local cost tracking in usage summaries. Unknown models report cost_usd = None.
# Checked 2026-12-05 against Anthropic's model table (cached 2026-11-03):
# Haiku 5.5 $0.10 / $0.50 up to 100k prompt tokens and $0.50 / $2.50 beyond,
# which this table does not model, so keep Haiku prompts under 100k tokens;
# Sonnet 5.5 $2 / $10 with cache reads at $0.10.
MODEL_RATES_USD_PER_MTOK: dict[str, tuple[float, float, float, float]] = {
    # model prefix -> (input, output, cache_read, cache_write)
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-haiku-4-5": (1.00, 5.00, 0.10, 1.25),
    "claude-haiku-3-5": (0.80, 4.00, 0.08, 1.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-4-5": (3.00, 15.00, 0.30, 3.75),
    "claude-sonnet-4": (3.00, 15.00, 0.30, 3.75),
}


def supports_sampling_params(model: str) -> bool:
    """Return False for Claude 5.5+ models where Anthropic rejects `temperature`."""
    lower = model.strip().lower()
    return not any(
        lower.startswith(prefix)
        for prefix in ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
    )


def _no_thinking_config(model: str) -> dict[str, str] | None:
    """Return the provider-accepted thinking-off payload for Claude 5.5 models."""
    lower = model.strip().lower()
    if lower.startswith("claude-haiku-5-5"):
        return {"type": "disabled"}
    if lower.startswith(("claude-sonnet-5-5", "claude-opus-5-5")):
        return {"type": "between_tools"}
    return None


def message_text(data: dict[str, Any]) -> str:
    """The concatenated text blocks of a Messages API response."""
    blocks = data.get("content") or []
    return "".join(
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _rates_for(model: str) -> tuple[float, float, float, float] | None:
    # The Message Batches API bills every token class at half the price.
    if model.startswith("batch:"):
        rates = _rates_for(model.removeprefix("batch:"))
        return None if rates is None else tuple(r / 2 for r in rates)  # type: ignore[return-value]
    for prefix, rates in MODEL_RATES_USD_PER_MTOK.items():
        if model.startswith(prefix):
            return rates
    return None


@dataclass
class AnthropicUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    calls: int = 0
    sampling_mode: str = "provider-default"
    prompt_cache_attached_calls: int = 0
    prompt_cache_skipped_short_prefix_calls: int = 0

    def add(
        self,
        usage: dict[str, Any],
        sampling_mode: str,
        *,
        cache_attached: bool = False,
        cache_skipped_short: bool = False,
    ) -> None:
        self.prompt_tokens += int(usage.get("input_tokens") or 0)
        self.completion_tokens += int(usage.get("output_tokens") or 0)
        self.cache_read_tokens += int(usage.get("cache_read_input_tokens") or 0)
        self.cache_creation_tokens += int(usage.get("cache_creation_input_tokens") or 0)
        self.calls += 1
        self.sampling_mode = sampling_mode
        if cache_attached:
            self.prompt_cache_attached_calls += 1
        if cache_skipped_short:
            self.prompt_cache_skipped_short_prefix_calls += 1

    def estimated_cost_usd(self, model: str) -> float | None:
        rates = _rates_for(model)
        if rates is None:
            return None
        in_r, out_r, cr_r, cw_r = rates
        cost = (
            (self.prompt_tokens * in_r)
            + (self.completion_tokens * out_r)
            + (self.cache_read_tokens * cr_r)
            + (self.cache_creation_tokens * cw_r)
        ) / 1_000_000.0
        return round(cost, 6)


@dataclass
class AnthropicClient:
    api_key: str
    client: httpx.AsyncClient
    base_url: str = DEFAULT_BASE
    max_retries: int = 14
    usage: dict[str, AnthropicUsage] = field(default_factory=dict)

    @classmethod
    def from_env(cls, client: httpx.AsyncClient) -> "AnthropicClient":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        base = os.environ.get("ANTHROPIC_BASE_URL", DEFAULT_BASE).rstrip("/")
        return cls(api_key=key, client=client, base_url=base)

    def build_body(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float | None = 0.0,
        system: str | None = None,
        cache_system: bool = False,
    ) -> tuple[dict[str, Any], str, bool, bool]:
        """The Messages request body, plus `(sampling_mode, cache_attached,
        cache_skipped_short)` for usage accounting."""
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if temperature is not None and supports_sampling_params(model):
            body["temperature"] = temperature
            sampling_mode = f"temperature={temperature}"
        else:
            sampling_mode = "provider-default (sampling params omitted for model)"
        thinking_cfg = _no_thinking_config(model)
        if thinking_cfg is not None:
            # Disable adaptive thinking on Claude 5.5 models so short-budget
            # calls (such as 16-token binary judges) never exhaust max_tokens
            # inside a ThinkingBlock and emit empty text.
            body["thinking"] = thinking_cfg

        cache_attached = False
        cache_skipped_short = False
        if system:
            if cache_system and len(system) >= MIN_PROMPT_CACHE_CHARS:
                body["system"] = [
                    {
                        "type": "text",
                        "text": system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
                cache_attached = True
            else:
                if cache_system:
                    cache_skipped_short = True
                body["system"] = system
        return body, sampling_mode, cache_attached, cache_skipped_short

    def headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

    async def chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float | None = 0.0,
        system: str | None = None,
        cache_system: bool = False,
    ) -> str:
        body, sampling_mode, cache_attached, cache_skipped_short = self.build_body(
            model, prompt, max_tokens, temperature, system, cache_system
        )
        url = f"{self.base_url}/v1/messages"
        delay = 1.0
        for attempt in range(self.max_retries):
            try:
                response = await self.client.post(url, headers=self.headers(), json=body)
            except httpx.HTTPError:
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2, 30.0)
                continue

            if response.status_code in (429, 500, 502, 503, 504, 529):
                if attempt == self.max_retries - 1:
                    response.raise_for_status()
                retry_after = response.headers.get("retry-after")
                try:
                    parsed = float(retry_after) if retry_after else 0.0
                except ValueError:
                    parsed = 0.0
                # Combine server Retry-After with exponential backoff + jitter so
                # concurrent workers do not thundering-herd on short retry windows.
                wait = max(parsed, delay) + random.uniform(0.5, 2.5)
                await asyncio.sleep(min(wait, 60.0))
                delay = min(delay * 2, 30.0)
                continue

            response.raise_for_status()
            data = response.json()
            self.usage.setdefault(model, AnthropicUsage()).add(
                data.get("usage") or {},
                sampling_mode,
                cache_attached=cache_attached,
                cache_skipped_short=cache_skipped_short,
            )
            return message_text(data)
        raise RuntimeError("unreachable")

    def usage_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        total_cost = 0.0
        all_known = True
        for model, u in self.usage.items():
            cost = u.estimated_cost_usd(model)
            if u.cache_read_tokens > 0 or u.cache_creation_tokens > 0:
                cache_status = "active"
            elif u.prompt_cache_attached_calls > 0:
                cache_status = "requested_no_hits"
            else:
                cache_status = "uncached"
            entry: dict[str, Any] = {
                "calls": u.calls,
                "sampling_mode": u.sampling_mode,
                "prompt_cache_status": cache_status,
                "prompt_cache_attached_calls": u.prompt_cache_attached_calls,
                "prompt_cache_skipped_short_prefix_calls": u.prompt_cache_skipped_short_prefix_calls,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "cache_read_tokens": u.cache_read_tokens,
                "cache_creation_tokens": u.cache_creation_tokens,
            }
            if cost is not None:
                entry["estimated_cost_usd"] = cost
                total_cost += cost
            else:
                all_known = False
            out[model] = entry
        if self.usage and all_known:
            out["total_estimated_cost_usd"] = round(total_cost, 6)
        return out
