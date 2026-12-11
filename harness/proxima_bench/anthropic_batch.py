"""Claude through the Message Batches API: half the token price, results in
minutes to hours instead of seconds.

Model names are `batch:<claude model>`, e.g. `batch:claude-sonnet-5-5`, so a
run's manifest says which mode answered. `chat()` keeps the synchronous
client's signature: each call queues its request and waits for the batch
that carries it. The queue is sent as one batch when it holds `max_batch`
requests or its oldest request has waited `linger_seconds`; several batches
can be in flight.

Every result is stored under the SHA-256 of its request body, and every sent
batch is journaled before its results are fetched. A process that stops
mid-run therefore loses nothing it paid for: on restart it collects the
journaled batches, and an identical request is answered from the store
without a new charge. Store and journal live in `ANTHROPIC_BATCH_STATE`
(default `data/anthropic_batches/`).

Run the suite with `--llm-concurrency` at least `--case-concurrency`, and the
case concurrency high enough to fill a batch: a case holds its slot while its
answer waits, so batches are only as large as the number of cases in flight.
`answer_ms` in such a run is batch turnaround, not model latency.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .anthropic_client import AnthropicClient, AnthropicUsage, message_text

BATCH_PREFIX = "batch:"
_DEFAULT_STATE = Path(__file__).resolve().parents[2] / "data" / "anthropic_batches"


def body_key(body: dict[str, Any]) -> str:
    """The store key of a request body; also its batch `custom_id` (64 hex chars)."""
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


@dataclass
class AnthropicBatchClient(AnthropicClient):
    state_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("ANTHROPIC_BATCH_STATE") or _DEFAULT_STATE)
    )
    max_batch: int = 256
    linger_seconds: float = 90.0
    poll_seconds: float = 30.0
    reused_results: int = 0
    _results: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    _waiting: dict[str, asyncio.Future] = field(default_factory=dict, init=False)
    _queue: list[tuple[str, dict[str, Any]]] = field(default_factory=list, init=False)
    _oldest_queued_at: float | None = field(default=None, init=False)
    _flusher: asyncio.Task | None = field(default=None, init=False)
    _tasks: set[asyncio.Task] = field(default_factory=set, init=False)
    _started: bool = field(default=False, init=False)
    _sampling_mode: dict[str, str] = field(default_factory=dict, init=False)

    @property
    def _store(self) -> Path:
        return self.state_dir / "results.jsonl"

    @property
    def _journal(self) -> Path:
        return self.state_dir / "batches.jsonl"

    def _start(self) -> None:
        """Load the store and resume collecting every journaled batch whose
        results are not all stored yet."""
        if self._started:
            return
        self._started = True
        self.state_dir.mkdir(parents=True, exist_ok=True)
        for row in _read_jsonl(self._store):
            self._results[row["key"]] = row["message"]
        for row in _read_jsonl(self._journal):
            missing = [k for k in row["keys"] if k not in self._results]
            if not missing:
                continue
            loop = asyncio.get_running_loop()
            for k in missing:
                self._waiting.setdefault(k, loop.create_future())
            self._spawn(self._collect(row["batch_id"], row["keys"], row["model"]))

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def chat(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float | None = 0.0,
        system: str | None = None,
        cache_system: bool = False,
    ) -> str:
        if not model.startswith(BATCH_PREFIX):
            raise ValueError(f"batch client needs a {BATCH_PREFIX!r} model, got {model!r}")
        self._start()
        body, sampling_mode, _, _ = self.build_body(
            model[len(BATCH_PREFIX) :], prompt, max_tokens, temperature, system, cache_system
        )
        self._sampling_mode[model] = sampling_mode
        key = body_key(body)
        if key in self._results:
            self.reused_results += 1
            return message_text(self._results[key])
        fut = self._waiting.get(key)
        if fut is None:
            fut = asyncio.get_running_loop().create_future()
            self._waiting[key] = fut
            self._queue.append((key, body))
            if self._oldest_queued_at is None:
                self._oldest_queued_at = time.monotonic()
            if self._flusher is None or self._flusher.done():
                self._flusher = asyncio.create_task(self._flush_loop(model))
        data = await asyncio.shield(fut)
        return message_text(data)

    async def _flush_loop(self, model: str) -> None:
        while self._queue:
            assert self._oldest_queued_at is not None
            waited = time.monotonic() - self._oldest_queued_at
            if len(self._queue) < self.max_batch and waited < self.linger_seconds:
                await asyncio.sleep(min(5.0, self.linger_seconds - waited))
                continue
            batch, self._queue = self._queue[: self.max_batch], self._queue[self.max_batch :]
            self._oldest_queued_at = time.monotonic() if self._queue else None
            try:
                batch_id = await self._submit(batch)
            except Exception as err:
                for key, _ in batch:
                    self._fail(key, RuntimeError(f"batch submit failed: {err}"))
                continue
            keys = [k for k, _ in batch]
            _append_jsonl(self._journal, {"batch_id": batch_id, "keys": keys, "model": model})
            self._spawn(self._collect(batch_id, keys, model))

    async def _request(self, method: str, url: str, **kw: Any) -> httpx.Response:
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                resp = await self.client.request(method, url, headers=self.headers(), **kw)
            except httpx.HTTPError:
                if attempt == self.max_retries - 1:
                    raise
            else:
                if resp.status_code not in (429, 500, 502, 503, 504, 529):
                    resp.raise_for_status()
                    return resp
                if attempt == self.max_retries - 1:
                    resp.raise_for_status()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)
        raise RuntimeError("unreachable")

    async def _submit(self, batch: list[tuple[str, dict[str, Any]]]) -> str:
        resp = await self._request(
            "POST",
            f"{self.base_url}/v1/messages/batches",
            json={"requests": [{"custom_id": k, "params": b} for k, b in batch]},
        )
        return resp.json()["id"]

    async def _collect(self, batch_id: str, keys: list[str], model: str) -> None:
        try:
            while True:
                status = (
                    await self._request("GET", f"{self.base_url}/v1/messages/batches/{batch_id}")
                ).json()
                if status.get("processing_status") == "ended":
                    break
                await asyncio.sleep(self.poll_seconds)
            lines = (await self._request("GET", status["results_url"])).text.splitlines()
        except Exception as err:
            for key in keys:
                self._fail(key, RuntimeError(f"batch {batch_id} could not be collected: {err}"))
            return
        seen: set[str] = set()
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            key, result = row["custom_id"], row["result"]
            seen.add(key)
            if result.get("type") == "succeeded":
                message = result["message"]
                if key not in self._results:
                    self._results[key] = message
                    _append_jsonl(self._store, {"key": key, "batch_id": batch_id, "message": message})
                    self.usage.setdefault(model, AnthropicUsage()).add(
                        message.get("usage") or {}, self._sampling_mode.get(model, "batch")
                    )
                fut = self._waiting.pop(key, None)
                if fut is not None and not fut.done():
                    fut.set_result(message)
            else:
                detail = json.dumps(result.get("error") or {})[:400]
                self._fail(key, RuntimeError(f"batch {batch_id}: {result.get('type')} {detail}"))
        for key in set(keys) - seen:
            self._fail(key, RuntimeError(f"batch {batch_id} returned no result for {key}"))

    def _fail(self, key: str, err: Exception) -> None:
        # Dropped from waiting, so the case's resumed run queues it again.
        fut = self._waiting.pop(key, None)
        if fut is not None and not fut.done():
            fut.set_exception(err)

    def usage_summary(self) -> dict[str, Any]:
        out = super().usage_summary()
        out["batch"] = {
            "api": "message-batches (50% of standard token price)",
            "results_reused_from_store": self.reused_results,
            "state_dir": str(self.state_dir),
        }
        return out
