"""Compute governor (part of the immutable core).

Enforces the budgets in config. When a limit is hit the agent slows down or is sent to
sleep rather than crashing: training is skipped, and `pressure` rises so the runtime can
force rest.
"""

from __future__ import annotations

import time

from .config import GovernorCfg, ModelCfg


class BudgetError(RuntimeError):
    pass


class Governor:
    def __init__(self, cfg: GovernorCfg, model: ModelCfg):
        self.cfg = cfg
        self.model = model
        self.start = time.time()
        self.tokens = cfg.max_train_updates_per_s
        self.last = time.time()
        self.denied = 0
        self.granted = 0

    def check_params(self, n_params: int) -> None:
        if n_params > self.model.max_params_millions * 1e6:
            raise BudgetError(f"brain has {n_params / 1e6:.1f} M parameters, budget is "
                              f"{self.model.max_params_millions} M")

    def allow_update(self) -> bool:
        """Token bucket on gradient updates per wall-clock second."""
        now = time.time()
        rate = self.cfg.max_train_updates_per_s
        self.tokens = min(rate, self.tokens + (now - self.last) * rate)
        self.last = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            self.granted += 1
            return True
        self.denied += 1
        return False

    def replay_ok(self, nbytes: int) -> bool:
        return nbytes <= self.cfg.max_replay_mb * 1e6

    def out_of_time(self) -> bool:
        h = self.cfg.max_wall_hours
        return h is not None and (time.time() - self.start) / 3600.0 >= h

    @property
    def pressure(self) -> float:
        """Fraction of recent update requests that were denied (0 = idle, 1 = saturated)."""
        tot = self.granted + self.denied
        return self.denied / tot if tot else 0.0

    def stats(self) -> dict[str, float]:
        out = {"governor/granted": float(self.granted), "governor/denied": float(self.denied),
               "governor/pressure": self.pressure,
               "governor/wall_hours": (time.time() - self.start) / 3600.0}
        self.granted = self.denied = 0
        return out
