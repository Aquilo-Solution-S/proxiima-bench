"""Shared utilities for multi-benchmark evaluation suites."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import statistics
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ..metrics import _two_judge_agreement

# How far a suite process takes each case. A later process continues the same
# run directory, so memory can be written while the embedder is reachable and
# answered or judged afterwards under another concurrency.
Through = Literal["ingest", "answer", "judge"]
THROUGH_CHOICES: tuple[Through, ...] = ("ingest", "answer", "judge")

_SUITE_OWNER_NS = uuid.UUID("6b1b0a52-9f7e-4f7d-9a5e-0000000000b2")
# Exact full-reply match against the single-word `yes` or `no` verdict our judge
# prompts request (allowing only surrounding whitespace/markdown/punctuation).
_EXACT_VERDICT_RE = re.compile(
    r"^\s*[\"'`*_(\[\s]*(yes|no)[\"'`*_)\].!,:;\s]*$",
    re.IGNORECASE,
)
_CHECKPOINT_NAMES = (
    "answers.jsonl",
    "judged.jsonl",
    "judged_secondary.jsonl",
    "config.json",
    "report.json",
    "handles",
    "owners",
    "consolidate_usage.json",
    "bemula_results.jsonl",
)


def suite_owner_id(
    suite: str,
    adapter: str,
    case_id: str,
    extra: str = "",
    *,
    run_nonce: str = "",
) -> str:
    """Deterministic isolated UUID5 per `(run_nonce, suite, adapter, case_id, extra)`."""
    return str(
        uuid.uuid5(_SUITE_OWNER_NS, f"{run_nonce}:{suite}:{adapter}:{case_id}:{extra}")
    )


def _sha256_path(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    h = hashlib.sha256()
    if path.is_dir():
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            h.update(str(child.relative_to(path)).encode("utf-8"))
            h.update(b"\0")
            with child.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
        return h.hexdigest()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_run_manifest(
    run_dir: Path,
    options: "SuiteRunOptions",
    *,
    extra_spec: dict[str, Any] | None = None,
) -> str:
    """Bind a run directory to an immutable manifest and return its `run_nonce`.

    Refuses to resume into an existing run directory if adapter, suite, models,
    dataset checksum, retrieval `k`, `limit`, `seed`, or extra spec fields differ,
    preventing silent mixing or relabeling of prior observations.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    immutable_spec: dict[str, Any] = {
        "suite": options.suite,
        "adapter": options.adapter_name,
        "adapter_fingerprint": dict(options.adapter_fingerprint),
        "data_file": str(options.data_file) if options.data_file else None,
        "data_sha256": _sha256_path(options.data_file),
        "limit": options.limit,
        "k": options.k,
        "answer_model": options.answer_model,
        "judge_model": options.judge_model,
        "second_judge_model": options.second_judge_model,
        "hard_erase": options.hard_erase,
        "seed": options.seed,
        **(extra_spec or {}),
    }
    if manifest_path.exists():
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        stored_spec = stored.get("spec") or {}
        diffs = {
            k: {"stored": stored_spec.get(k), "requested": immutable_spec.get(k)}
            for k in sorted(set(stored_spec) | set(immutable_spec))
            if stored_spec.get(k) != immutable_spec.get(k)
        }
        if diffs:
            raise RuntimeError(
                f"refusing to resume {run_dir}: manifest mismatch {json.dumps(diffs)}; "
                "use a fresh --name for changed run settings"
            )
        verify_host_receipt_on_resume(run_dir)
        return str(stored["run_nonce"])

    # Fail closed if preexisting checkpoint files exist without a manifest:
    # their provenance cannot be established.
    orphans = [
        name
        for name in _CHECKPOINT_NAMES
        if (run_dir / name).exists()
    ] + [
        p.name
        for p in sorted(run_dir.glob("*.jsonl"))
        if p.name not in _CHECKPOINT_NAMES
    ]
    if orphans:
        raise RuntimeError(
            f"refusing to initialize manifest in {run_dir}: preexisting checkpoint file(s) "
            f"found without manifest.json ({sorted(set(orphans))}); use a fresh --name"
        )

    run_nonce = uuid.uuid4().hex[:12]
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_nonce": run_nonce,
        "spec": immutable_spec,
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    record_host_receipt(run_dir)
    return run_nonce


def record_host_receipt(run_dir: Path) -> dict[str, Any] | None:
    """Copy the verified running host's build receipt into `run_dir/host_receipt.json` on fresh run init."""
    src = os.environ.get("PROXIIMA_HOST_RECEIPT", "").strip()
    if not src:
        return None
    src_path = Path(src)
    if not src_path.is_file():
        raise RuntimeError(f"PROXIIMA_HOST_RECEIPT points to missing file: {src_path}")
    receipt = json.loads(src_path.read_text(encoding="utf-8"))
    dst = run_dir / "host_receipt.json"
    write_json_atomic(dst, receipt, indent=2)
    return receipt


def verify_host_receipt_on_resume(run_dir: Path) -> None:
    """On resume, refuse binary drift if `host_receipt.json` exists; never retroactively attach one."""
    dst = run_dir / "host_receipt.json"
    if not dst.exists():
        return
    src = os.environ.get("PROXIIMA_HOST_RECEIPT", "").strip()
    if not src:
        raise RuntimeError(
            f"{run_dir}: run recorded host_receipt.json, but PROXIIMA_HOST_RECEIPT is unset on resume"
        )
    src_path = Path(src)
    if not src_path.is_file():
        raise RuntimeError(f"PROXIIMA_HOST_RECEIPT points to missing file: {src_path}")
    stored = json.loads(dst.read_text(encoding="utf-8"))
    current = json.loads(src_path.read_text(encoding="utf-8"))
    if stored.get("binary_sha256") != current.get("binary_sha256"):
        raise RuntimeError(
            f"{run_dir}: host binary changed across resumes "
            f"({stored.get('binary_sha256')} != {current.get('binary_sha256')})"
        )


CONSOLIDATION_USAGE_FILE = "consolidate_usage.json"
_SPEND_COUNTS = ("calls", "prompt_tokens", "completion_tokens")


def spend(summary: dict[str, Any] | None) -> dict[str, int | float | None]:
    """A client's `usage_summary()` as totals; what the client does not report is `None`, never 0.

    `summary` is `None` for a client without usage accounting. Each field is
    summed over the summary's model entries only when every entry reports
    it, so `{"m": {"calls": 1}}` has calls 1 and unknown tokens. The price
    is the summary's own total, else the entries' prices if all have one.
    """
    if summary is None:
        return dict.fromkeys((*_SPEND_COUNTS, "estimated_cost_usd"))
    entries = [v for v in summary.values() if isinstance(v, dict)]

    def _total(key: str) -> float | None:
        values = [e.get(key) for e in entries]
        return None if any(v is None for v in values) else sum(values)

    out: dict[str, int | float | None] = {k: _total(k) for k in _SPEND_COUNTS}
    cost = summary.get("total_estimated_cost_usd", summary.get("total_cost_usd"))
    out["estimated_cost_usd"] = round(float(cost), 6) if cost is not None else _total("estimated_cost_usd")
    return out


def merge_spend(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Two `spend` records of one model as one; a part either leaves unreported stays `None`."""
    out: dict[str, Any] = {"model": b.get("model", a.get("model"))}
    for key in (*_SPEND_COUNTS, "estimated_cost_usd"):
        x, y = a.get(key), b.get(key)
        out[key] = None if x is None or y is None else round(x + y, 6)
    return out


def merge_usage(prior: dict[str, Any], now: dict[str, Any]) -> dict[str, Any]:
    """Two `usage_summary()` records as one: counts add up, labels take the later value."""
    out = dict(prior)
    for key, value in now.items():
        old = out.get(key)
        if isinstance(value, dict) and isinstance(old, dict):
            out[key] = merge_usage(old, value)
        elif (
            isinstance(value, (int, float))
            and isinstance(old, (int, float))
            and not isinstance(value, bool)
            and not isinstance(old, bool)
        ):
            total = old + value
            out[key] = round(total, 6) if isinstance(total, float) else total
        else:
            out[key] = value
    return out


class UsageLedger:
    """What one model client spent on a run directory, over every process that worked on it.

    The file holds what earlier processes spent; `record` adds this process's
    total to it. Call `record` in a `finally`, so a stopped process still
    leaves what it was billed on disk.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._prior: dict[str, Any] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def record(self, client: Any) -> None:
        if client is None or not hasattr(client, "usage_summary"):
            return
        now = client.usage_summary()
        if not now and not self._prior:
            return
        write_json_atomic(self._path, merge_usage(self._prior, now), indent=2)


MEMORY_SAME = ("suite", "adapter", "adapter_fingerprint", "data_sha256", "limit", "seed", "granularity")
# Adapters whose ingest phase never calls `adapter_cfg.llm_model`; changing only
# the reader (`--answer-model`) does not change the ingested memory they read.
LLM_FREE_INGEST_ADAPTERS = frozenset({"proxiima-raw"})


def _memory_comparable(key: str, adapter: Any, value: Any) -> Any:
    if key == "adapter_fingerprint" and adapter in LLM_FREE_INGEST_ADAPTERS and isinstance(value, dict):
        return {k: v for k, v in value.items() if k != "llm_model"}
    return value


def memory_source(
    memory_from: Path, spec: dict[str, Any], *, same: tuple[str, ...] = MEMORY_SAME
) -> dict[str, Any]:
    """The run whose ingested memory this run reads, as it goes into the manifest.

    A second reader over one memory changes only the reader: the source run
    must hold the same suite, adapter, adapter settings, dataset and case
    sample, or the refusal names what differs.
    """
    manifest_path = memory_from / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"--memory-from {memory_from}: no manifest.json, not a suite run")
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_spec = stored.get("spec") or {}
    if source_spec.get("memory_from"):
        raise RuntimeError(f"--memory-from {memory_from}: that run reads another run's memory itself")
    diffs = {
        k: {"memory_run": source_spec.get(k), "requested": spec.get(k)}
        for k in same
        if _memory_comparable(k, source_spec.get("adapter"), source_spec.get(k))
        != _memory_comparable(k, spec.get("adapter"), spec.get(k))
    }
    if diffs:
        raise RuntimeError(
            f"--memory-from {memory_from}: its memory was not built for this run: {json.dumps(diffs)}"
        )
    return {"run": memory_from.name, "run_nonce": str(stored["run_nonce"])}


def write_json_atomic(
    path: Path, payload: Any, *, indent: int | None = None, ensure_ascii: bool = True
) -> None:
    """Publish a JSON file atomically so a crash mid-write never leaves partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f"{path.name}.partial")
    body = json.dumps(payload, indent=indent, ensure_ascii=ensure_ascii)
    if indent is not None:
        body += "\n"
    staged.write_text(body, encoding="utf-8")
    os.replace(staged, path)


class ConsolidationSpend:
    """What an adapter's own model spent consolidating for one run directory.

    Sums every process that worked on the run: the file holds what earlier
    processes spent, and `record` adds this process's running total to it.
    Pass `record` as the adapter's `on_call`, so every model call is on disk
    before the next one starts and a crash loses no finished call.
    """

    def __init__(self, run_dir: Path, adapter: Any) -> None:
        self._path = run_dir / CONSOLIDATION_USAGE_FILE
        self._adapter = adapter
        self._prior: dict[str, Any] | None = (
            json.loads(self._path.read_text(encoding="utf-8")) if self._path.exists() else None
        )

    def record(self) -> dict[str, Any] | None:
        """The run's consolidation spend so far, written; `None` if the adapter does not consolidate."""
        now = self._adapter.consolidation_usage()
        if now is None:
            return None
        total = merge_spend(self._prior, now) if self._prior is not None else now
        write_json_atomic(self._path, total, indent=2)
        return total


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"expected JSON list in {path}")
        return data
    if text[0] == "{" and "\n" not in text:
        obj = json.loads(text)
        if isinstance(obj, dict):
            for key in ("cases", "examples", "data", "items"):
                if isinstance(obj.get(key), list):
                    return obj[key]
            return [obj]
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len(rows) == 1 and isinstance(rows[0], dict):
        for key in ("cases", "examples", "data", "items"):
            if isinstance(rows[0].get(key), list):
                return rows[0][key]
    return rows


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return round(ordered[idx], 3)


def latency_summary(samples_ms: list[float]) -> dict[str, Any]:
    if not samples_ms:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    return {
        "count": len(samples_ms),
        "p50_ms": pct(samples_ms, 0.50),
        "p95_ms": pct(samples_ms, 0.95),
        "mean_ms": round(statistics.mean(samples_ms), 3),
    }


def judge_agreement(
    primary_labels: dict[str, bool],
    secondary_labels: dict[str, bool],
) -> dict[str, Any] | None:
    if not secondary_labels:
        return None
    p_map = {k: {"label": v} for k, v in primary_labels.items()}
    s_map = {k: {"label": v} for k, v in secondary_labels.items()}
    return _two_judge_agreement(p_map, s_map)


def format_kappa(agr: dict[str, Any]) -> str:
    return (
        "undefined (constant label)"
        if agr.get("cohen_kappa") is None
        else str(agr["cohen_kappa"])
    )


def parse_binary_verdict(raw: str) -> bool | None:
    """Strictly match the entire normalized reply against `yes` or `no`.

    Rejects multi-line, contradictory, hedged, or verbose outputs (e.g. `"Yes\\nNo"`,
    `"**Yes** / **No**"`, `"Yes / No"`, `"Maybe yes"`) as `None` (malformed) so
    ambiguous judge replies can never earn credit.
    """
    cleaned = raw.strip()
    if not cleaned:
        return None
    match = _EXACT_VERDICT_RE.fullmatch(cleaned)
    if match is None:
        return None
    return match.group(1).lower() == "yes"


async def chat_with_optional_system(
    llm: Any,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 512,
    system: str | None = None,
    cache_system: bool = False,
) -> str:
    """Call `llm.chat(...)`, activating Anthropic system prompt caching when supported."""
    if system:
        try:
            params = inspect.signature(llm.chat).parameters
        except (TypeError, ValueError):
            params = {}
        if "system" in params:
            kwargs: dict[str, Any] = {"max_tokens": max_tokens, "system": system}
            if "cache_system" in params:
                kwargs["cache_system"] = cache_system
            return await llm.chat(model, prompt, **kwargs)
        return await llm.chat(model, f"{system}\n\n{prompt}", max_tokens=max_tokens)
    return await llm.chat(model, prompt, max_tokens=max_tokens)


async def binary_judge(
    llm: Any,
    model: str,
    prompt: str,
    *,
    system: str | None = None,
    cache_system: bool = False,
) -> tuple[bool | None, str]:
    raw = await chat_with_optional_system(
        llm,
        model,
        prompt,
        max_tokens=16,
        system=system,
        cache_system=cache_system,
    )
    cleaned = raw.strip()
    return parse_binary_verdict(cleaned), cleaned


@dataclass
class SuiteRunOptions:
    suite: str
    run_dir: Path
    adapter_name: str
    data_file: Path | None = None
    limit: int | None = None
    k: int = 20
    answer_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-haiku-5-5"
    second_judge_model: str | None = None
    llm_concurrency: int = 4
    case_concurrency: int = 4
    hard_erase: bool = False
    seed: int = 42
    adapter_fingerprint: dict[str, Any] = field(default_factory=dict)
    through: Through = "judge"
    # A finished run directory whose ingested (and consolidated) memory this
    # run reads instead of writing its own: one memory, another reader.
    memory_from: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["run_dir"] = str(self.run_dir)
        raw["data_file"] = str(self.data_file) if self.data_file else None
        raw["memory_from"] = str(self.memory_from) if self.memory_from else None
        return raw


def write_suite_artifacts(
    run_dir: Path,
    report: dict[str, Any],
    markdown: str,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    report.setdefault(
        "generated_at",
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "report.md").write_text(markdown, encoding="utf-8")
