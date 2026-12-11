"""Memory evaluation suites."""

from .common import SuiteRunOptions
from .bemula import run_bemula
from .locomo import run_locomo
from .longmemeval_adapter import run_longmemeval_adapter

SUITES = {
    "bemula": run_bemula,
    "locomo": run_locomo,
    "longmemeval": run_longmemeval_adapter,
}


async def run_suite(adapter, options: SuiteRunOptions, **kwargs):
    return await SUITES[options.suite](adapter, options, **kwargs)
