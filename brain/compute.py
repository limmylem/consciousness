"""Compute meter: steps per second, ETA to a target step, GPU memory and system RAM.

Read-only measurements for the compute panel and the life log (`compute/*` metrics).
"""

from __future__ import annotations

import os
import time
from collections import deque
from typing import Any


class RateMeter:
    """Control steps per wall second over a sliding window (default 30 s)."""

    def __init__(self, window_s: float = 30.0):
        self.window_s = window_s
        self.marks: deque[tuple[float, int]] = deque()

    def mark(self, step: int, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.marks.append((now, step))
        while len(self.marks) > 2 and now - self.marks[0][0] > self.window_s:
            self.marks.popleft()

    def reset(self) -> None:
        self.marks.clear()

    @property
    def rate(self) -> float:
        if len(self.marks) < 2:
            return 0.0
        (t0, s0), (t1, s1) = self.marks[0], self.marks[-1]
        return (s1 - s0) / (t1 - t0) if t1 > t0 else 0.0

    def eta_s(self, step: int, target: int | None) -> float | None:
        r = self.rate
        if target is None or r <= 0:
            return None
        return max(target - step, 0) / r


def _kb_field(path: str, key: str) -> float | None:
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(key + ":"):
                    return float(line.split()[1])
    except OSError:
        return None
    return None


def ram_mb(child_pids: list[int] | None = None) -> dict[str, float]:
    """Resident memory of this process (+ worker processes) and the machine's total/available RAM."""
    out: dict[str, float] = {}
    rss = _kb_field("/proc/self/status", "VmRSS")
    if rss is not None:
        rss += sum(_kb_field(f"/proc/{p}/status", "VmRSS") or 0.0 for p in (child_pids or []))
        out["compute/ram_rss_mb"] = rss / 1024
    tot = _kb_field("/proc/meminfo", "MemTotal")
    avail = _kb_field("/proc/meminfo", "MemAvailable")
    if tot is not None:
        out["compute/ram_total_mb"] = tot / 1024
    if avail is not None:
        out["compute/ram_avail_mb"] = avail / 1024
    return out


def gpu_mb() -> dict[str, float]:
    """CUDA memory held by this process's tensors and by PyTorch's cache (nothing without a GPU)."""
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    dev = torch.cuda.current_device()
    mb = 1024 * 1024
    return {"compute/gpu_alloc_mb": torch.cuda.memory_allocated(dev) / mb,
            "compute/gpu_reserved_mb": torch.cuda.memory_reserved(dev) / mb,
            "compute/gpu_peak_mb": torch.cuda.max_memory_allocated(dev) / mb,
            "compute/gpu_total_mb": torch.cuda.get_device_properties(dev).total_memory / mb}


def gpu_name() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.get_device_name() if torch.cuda.is_available() else None


def stats(meter: RateMeter, step: int, bodies: int, target: int | None, dt: float,
          child_pids: list[int] | None = None) -> dict[str, Any]:
    r = meter.rate
    eta = meter.eta_s(step, target)
    out: dict[str, Any] = {"compute/steps_per_s": r, "compute/body_steps_per_s": r * bodies,
                           "compute/world_speed": r * dt,  # world-seconds per wall-second, per body
                           "compute/cpus": float(os.cpu_count() or 0)}
    if target is not None:
        out["compute/target_steps"] = float(target)
        out["compute/eta_s"] = -1.0 if eta is None else eta
    out.update(ram_mb(child_pids))
    out.update(gpu_mb())
    return out
