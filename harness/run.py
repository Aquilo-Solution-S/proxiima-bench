"""Start a new local experiment from a published arm's settings."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from proxima_bench.adapters import (
    AdapterConfig, CascadeForget, FapSettings, LmeSessionStrategy, NoMemoryAdapter,
    ProxiimaAdapter, ProxiimaRetrieval, SessionProfileStrategy,
)
from proxima_bench.suites import SuiteRunOptions, run_suite
from proxima_bench.suites.common import _sha256_path

ROOT = Path(__file__).resolve().parents[1]
DATA = {
    "longmemeval": ROOT / "data/longmemeval_s_cleaned.json",
    "locomo": ROOT / "data/locomo/locomo10.json",
    "bemula": ROOT / "data/bemula/data/lite",
}
RECIPES = {str(f.parent.relative_to(ROOT / "results")): f
           for f in (ROOT / "results").glob("**/receipt.json")}


def settings(recipe):
    receipt = json.loads(RECIPES[recipe].read_text())
    spec = receipt["spec"]
    retrieval = receipt["retrieval"]
    adapter = spec["adapter"]
    source = None
    if spec["suite"] != "bemula" and adapter != "full-context":
        first = spec["suite"] + "/" + adapter.removeprefix("proxiima-") + "-haiku"
        if first != recipe:
            source = first
    return spec, retrieval, source


def make_adapter(spec, retrieval):
    adapter = spec["adapter"]
    if adapter == "full-context":
        return NoMemoryAdapter()
    fap = None
    if adapter == "proxiima-fap":
        strategy = {"lme-sessions": LmeSessionStrategy, "bemula-sessions": SessionProfileStrategy}[
            retrieval["proxiima_consolidation"]["strategy"]]
        cascade = retrieval.get("proxiima_cascade")
        fap = FapSettings(
            retrieval=ProxiimaRetrieval(**retrieval["proxiima_retrieval"]),
            consolidation=strategy(),
            cascade=CascadeForget(discover_echo_turns=cascade["discover_echo_turns"],
                                  echo_search_k=cascade["echo_search_k"]) if cascade else None,
        )
    db = os.environ.get("PROXIIMA_QUEUE_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not db:
        raise ValueError("Set PROXIIMA_QUEUE_DATABASE_URL or DATABASE_URL for the local benchmark database")
    config = AdapterConfig(
        adapter=adapter, database_url=db, proxiima_fap=fap, fail_on_degraded_search=True,
        embed_model=retrieval["embed_model"], embed_dim=retrieval["embed_dim"],
        search_mode=retrieval["search_mode"], search_kind=retrieval["search_kind"],
        mcp_url=f"http://127.0.0.1:{int(os.environ.get('BENCH_PORT', '31415'))}/mcp",
    )
    return ProxiimaAdapter(config, mode=adapter.removeprefix("proxiima-"))


async def run(recipe, limit):
    spec, retrieval, source = settings(recipe)
    suite = spec["suite"]
    path = DATA[suite]
    if not path.exists():
        raise FileNotFoundError(f"Run scripts/fetch-datasets.sh {suite} first")
    if "data_sha256" in spec and _sha256_path(path) != spec["data_sha256"]:
        raise ValueError(f"{path}: dataset differs from published input")
    root = ROOT / "runs" / (f"pilot-{limit}" if limit else "full")
    if spec["answer_model"].startswith("batch:"):
        cases, calls = 64, 256
    elif spec["adapter"] == "full-context":
        cases, calls = 8, 8
    else:
        cases, calls = 6, 12
    options = SuiteRunOptions(
        case_concurrency=cases, llm_concurrency=calls,
        suite=suite, run_dir=root / recipe, adapter_name=spec["adapter"], data_file=path,
        k=spec["k"], seed=spec["seed"], limit=limit, answer_model=spec["answer_model"],
        judge_model=spec["judge_model"], second_judge_model=spec["second_judge_model"],
        adapter_fingerprint=retrieval, memory_from=root / source if source else None,
    )
    kwargs = {k: spec[k] for k in ("context", "captions", "granularity", "split") if k in spec}
    async with make_adapter(spec, retrieval) as adapter:
        await run_suite(adapter, options, **kwargs)
    print(f"Results in {options.run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=sorted(RECIPES))
    parser.add_argument("--limit", type=int, help="size of a separate pilot run")
    parser.add_argument("--execute", action="store_true", help="run inference and judging, which can incur charges")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.execute:
        asyncio.run(run(args.recipe, args.limit))
    else:
        spec, retrieval, source = settings(args.recipe)
        print(json.dumps(dict(spec=spec, retrieval=retrieval, memory_from=source), indent=2))
        print("Dry run. Add --execute to contact services and run inference.")
