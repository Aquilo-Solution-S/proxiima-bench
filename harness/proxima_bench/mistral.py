"""Thin async Mistral chat client with backoff and usage accounting."""

from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass, field

import httpx

DEFAULT_BASE = "https://api.mistral.ai/v1"


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def add(self, usage: dict) -> None:
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.calls += 1


@dataclass
class MistralClient:
    api_key: str
    client: httpx.AsyncClient
    base_url: str = DEFAULT_BASE
    max_retries: int = 8
    usage: dict[str, Usage] = field(default_factory=dict)

    @classmethod
    def from_env(cls, client: httpx.AsyncClient) -> "MistralClient":
        key = os.environ.get("MISTRAL_API_KEY", "").strip()
        if not key:
            raise RuntimeError("MISTRAL_API_KEY is not set")
        return cls(api_key=key, client=client,
                   base_url=os.environ.get("MISTRAL_API_BASE", DEFAULT_BASE))

    async def chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        if model.startswith("ollama:"):
            return await self._chat_ollama(model, prompt, max_tokens, temperature)
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        delay = 1.0
        for attempt in range(self.max_retries):
            try:
                response = await self.client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=body,
                )
            except httpx.HTTPError:
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2, 30)
                continue
            if response.status_code in (429, 500, 502, 503, 504):
                if attempt == self.max_retries - 1:
                    response.raise_for_status()
                retry_after = response.headers.get("retry-after")
                wait = float(retry_after) if retry_after else delay + random.random()
                await asyncio.sleep(min(wait, 60))
                delay = min(delay * 2, 30)
                continue
            response.raise_for_status()
            data = response.json()
            self.usage.setdefault(model, Usage()).add(data.get("usage", {}))
            return data["choices"][0]["message"]["content"]
        raise RuntimeError("unreachable")

    async def _chat_ollama(
        self, model: str, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        """Local Ollama via the native API — the OpenAI shim ignores `think`,
        and Qwen-style models burn the whole token budget on reasoning.

        Reads the host from OLLAMA_API_BASE (not `self.base_url`) so one
        client instance can serve `ollama:*` and Mistral models in the
        same stage — e.g. local session summaries + API timelines."""
        host = os.environ.get("OLLAMA_API_BASE", "http://127.0.0.1:11434").removesuffix("/v1")
        body = {
            "model": model.removeprefix("ollama:"),
            "stream": False,
            "think": os.environ.get("OLLAMA_THINK", "") == "1",
            "options": {
                "temperature": temperature,
                "num_predict": int(os.environ.get("OLLAMA_NUM_PREDICT", max_tokens)),
            },
            "messages": [{"role": "user", "content": prompt}],
        }
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                response = await self.client.post(f"{host}/api/chat", json=body,
                                                  timeout=httpx.Timeout(600.0))
                if response.status_code >= 500:
                    response.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2, 60)
        response.raise_for_status()
        data = response.json()
        self.usage.setdefault(model, Usage()).add({
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
        })
        return data["message"]["content"]

    def usage_summary(self) -> dict:
        return {
            model: {
                "calls": u.calls,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
            }
            for model, u in self.usage.items()
        }
