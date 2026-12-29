"""Opt-in wall-clock and CUDA-stream timings for the NG pipeline.

CUDA events are queued on the current stream, without synchronizing each
region. Synchronize once at report time. Host times include enqueue work and
any host waits already present in the implementation; CUDA elapsed times
include any stream gaps. Nested regions are inclusive, not additive.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
import math
import statistics
import time

import torch


@dataclass
class _Record:
    name: str
    host_ms: float
    start: torch.cuda.Event | None
    end: torch.cuda.Event | None


def distribution(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {"count": len(values), "total": sum(values), "mean": statistics.mean(values),
            "p50": statistics.median(values), "p95": ordered[math.ceil(0.95 * len(values)) - 1],
            "max": ordered[-1]}


class StageProfiler:
    """Disposable collector for a few profiled training batches."""

    def __init__(self, device: str | torch.device) -> None:
        self.device = torch.device(device)
        self._prefix = ""
        self._records: list[_Record] = []
        self._observations: dict[str, list[float]] = defaultdict(list)

    def scoped(self, prefix: str) -> StageProfiler:
        """A namespaced view sharing the same collector and CUDA events."""
        view = copy(self)
        view._prefix = self._prefix + prefix + "."
        return view

    def observe(self, name: str, value: float) -> None:
        self._observations[self._prefix + name].append(float(value))

    @contextmanager
    def region(self, name: str):
        start = end = stream = None
        tick = time.perf_counter()
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
        try:
            yield
        finally:
            if end is not None:
                end.record(stream)
            self._records.append(_Record(self._prefix + name, (time.perf_counter() - tick) * 1e3,
                                         start, end))

    def report(self) -> dict:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        host = defaultdict(list)
        cuda = defaultdict(list)
        for item in self._records:
            host[item.name].append(item.host_ms)
            if item.start is not None:
                cuda[item.name].append(item.start.elapsed_time(item.end))
        regions = {name: {"host_ms": distribution(values),
                          "cuda_elapsed_ms": distribution(cuda[name]) if name in cuda else None}
                   for name, values in sorted(host.items())}
        return {"regions": regions,
                "observations": {name: distribution(values) for name, values in sorted(self._observations.items())},
                "timing_note": "Regions are inclusive; CUDA event times include stream gaps, not just kernel execution."}


def timed(profiler: StageProfiler | None, name: str):
    """No CUDA events or synchronizations on normal, unprofiled training."""
    return nullcontext() if profiler is None else profiler.region(name)
