"""The learning-brain interface the runtime talks to, and a NullAgent (reflexes only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .governor import Governor


@dataclass
class AgentOut:
    cont: np.ndarray  # (B, n_cont) in [-1, 1] (7 for Stage A)
    vocal: np.ndarray  # (B,) int
    sleep: np.ndarray  # (B,) int
    info: dict[str, np.ndarray] = field(default_factory=dict)  # per-body signals (surprise, ...)


@dataclass
class Transition:
    """One step for B bodies, after the action. All arrays batch-first."""

    obs: dict[str, np.ndarray]  # observation the action was chosen from
    action: np.ndarray  # (B, n_cont) executed (blended) action
    vocal: np.ndarray
    sleep: np.ndarray
    reward: np.ndarray  # (B,) homeostatic + social reward (curiosity is added inside the brain)
    terminal: np.ndarray  # (B,) bool: the body died on this step
    drives: np.ndarray  # (B, 10) after the step
    tfeat: np.ndarray  # (B, F) time features before the step
    world_t: np.ndarray
    real_t: float
    reflex_weight: np.ndarray  # (B, n_cont) how much of each action dim came from reflexes
    next_obs: dict[str, np.ndarray] | None = None  # observation after the step (used on death)


class Agent(Protocol):
    def act(self, obs: dict[str, np.ndarray], drives: np.ndarray, tfeat: np.ndarray) -> AgentOut: ...
    def observe(self, tr: Transition) -> None: ...
    def train(self, governor: Governor, asleep: np.ndarray) -> dict[str, float]: ...
    def competence_probe(self, overrides: dict[str, tuple[list[int], np.ndarray | None, int]],
                         active: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None: ...
    def reset_body(self, b: int) -> None: ...
    def n_params(self) -> int: ...
    def save(self, path: Path, store: Path | None = None) -> None: ...
    def load(self, path: Path, store: Path | None = None) -> None: ...
    def snapshot(self) -> dict[str, Any]: ...


class NullAgent:
    """No learning: the policy outputs zeros, so the brainstem drives the body (M4 baseline)."""

    def __init__(self, B: int, n_cont: int = 7):
        self.B, self.n_cont = B, n_cont

    def act(self, obs, drives, tfeat) -> AgentOut:
        z = np.zeros(self.B, np.int64)
        return AgentOut(np.zeros((self.B, self.n_cont), np.float32), z, z.copy(),
                        {"surprise": np.zeros(self.B, np.float32), "progress": np.zeros(self.B, np.float32)})

    def observe(self, tr: Transition) -> None:
        pass

    def train(self, governor: Governor, asleep: np.ndarray) -> dict[str, float]:
        return {}

    def competence_probe(self, overrides, active) -> dict[str, np.ndarray] | None:
        return None

    def reset_body(self, b: int) -> None:
        pass

    def n_params(self) -> int:
        return 0

    def save(self, path: Path, store: Path | None = None) -> None:
        pass

    def load(self, path: Path, store: Path | None = None) -> None:
        pass

    def snapshot(self) -> dict[str, Any]:
        return {}
