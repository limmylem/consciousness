"""Layered self-model (M12). Descriptive statistics about the agent's own body and history.

Layers (brief section 9):
  1. body model         how well the world model's prior predicts the body's own proprioception
                        (measured in the learner, `self_body_err`)
  2. interoceptive      how well it predicts the body's own interoception (`self_intero_err`)
     self-prediction
  3. autobiography      the agent's own past episodes: segments of one body's life cut at birth,
                        death, falling asleep, waking, or a maximum length; each with what
                        happened and how it felt (mean drives). Stored in the `episodes` table.
  4. temperament        slow-moving statistics of behaviour and drive baselines.

None of this is used for control yet; it is measured, logged, and shown on the dashboard.
The names are descriptive labels for statistics, not claims about experience.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import SelfModelCfg
from .drives import IDX

TRAITS = ("activity", "vocal_rate", "exploration", "sociability", "sleepiness", "surprise",
          "hunger_baseline", "stress_baseline", "mood_baseline")
COUNTED = ("ate", "drank", "hurt", "grasped", "vocal", "caregiver_feeds", "caregiver_touch",
           "caregiver_says", "caregiver_names", "caregiver_demonstrates")


class SelfModel:
    def __init__(self, cfg: SelfModelCfg, B: int):
        self.cfg = cfg
        self.B = B
        self.temperament = np.full((B, len(TRAITS)), np.nan, np.float64)
        self.lives = np.ones(B, np.int64)
        self.episodes: list[dict[str, Any] | None] = [None] * B
        self.finished: list[dict[str, Any]] = []
        self.body_err = np.zeros(B)
        self.intero_err = np.zeros(B)

    # ------------------------------------------------------------------ per tick
    def tick(self, step: int, world_t: np.ndarray, action: np.ndarray, vocal: np.ndarray,
             drives: np.ndarray, asleep: np.ndarray, near_caregiver: np.ndarray, surprise: np.ndarray,
             events: list[list[dict[str, Any]]], info: dict[str, np.ndarray]) -> None:
        if not self.cfg.enabled:
            return
        if "self_body_err" in info:
            self.body_err = np.asarray(info["self_body_err"], np.float64)
            self.intero_err = np.asarray(info["self_intero_err"], np.float64)
        obs = np.stack([
            np.abs(action[:, 0]) * (1 - asleep),          # activity: how much it moves
            (vocal > 0).astype(np.float64),               # vocal rate
            np.abs(action[:, 1]) * (1 - asleep),          # exploration: turning / looking around
            near_caregiver.astype(np.float64),            # sociability: time near the caregiver
            asleep.astype(np.float64),                    # sleepiness: fraction of time asleep
            surprise.astype(np.float64),
            drives[:, IDX["hunger"]], drives[:, IDX["stress"]], drives[:, IDX["mood"]],
        ], 1)
        r = self.cfg.temperament_rate
        fresh = np.isnan(self.temperament)
        self.temperament = np.where(fresh, obs, self.temperament + r * (obs - self.temperament))

        for b in range(self.B):
            types = [e["type"] for e in events[b]]
            ep = self.episodes[b]
            if ep is None:
                ep = self._open(b, step, float(world_t[b]), "asleep" if asleep[b] > 0.5 else "awake")
            boundary = None
            if "died" in types:
                boundary = "died"
            elif "fell_asleep" in types and ep["kind"] == "awake":
                boundary = "fell_asleep"
            elif "woke" in types and ep["kind"] == "asleep":
                boundary = "woke"
            elif step - ep["start_step"] >= self.cfg.episode_max_steps:
                boundary = "length"
            ep["n"] += 1
            ep["drive_sum"] += drives[b]
            ep["peak_surprise"] = max(ep["peak_surprise"], float(surprise[b]))
            for t in types:
                if t in COUNTED:
                    ep["counts"][t] = ep["counts"].get(t, 0) + 1
            if boundary is not None:
                self._close(b, step, float(world_t[b]), boundary)
                if boundary == "died":
                    self.lives[b] += 1
                kind = "asleep" if boundary == "fell_asleep" else "awake"
                self._open(b, step, float(world_t[b]), kind)

    def _open(self, b: int, step: int, world_t: float, kind: str) -> dict[str, Any]:
        ep = {"body": b, "life": int(self.lives[b]), "kind": kind, "start_step": step, "start_world_t": world_t,
              "n": 0, "drive_sum": np.zeros(len(IDX)), "peak_surprise": 0.0, "counts": {}}
        self.episodes[b] = ep
        return ep

    def _close(self, b: int, step: int, world_t: float, ended_by: str) -> None:
        ep = self.episodes[b]
        if ep is None or ep["n"] == 0:
            return
        mean = ep["drive_sum"] / ep["n"]
        self.finished.append({
            "body": b, "life": ep["life"], "kind": ep["kind"], "start_step": ep["start_step"], "end_step": step,
            "start_world_t": ep["start_world_t"], "end_world_t": world_t, "ended_by": ended_by,
            "peak_surprise": ep["peak_surprise"],
            "data": {"events": ep["counts"], "mean_drives": {k: float(mean[i]) for k, i in IDX.items()}},
        })
        self.episodes[b] = None

    # ------------------------------------------------------------------ outputs
    def pop_episodes(self) -> list[dict[str, Any]]:
        out, self.finished = self.finished, []
        return out

    def traits(self, b: int | None = None) -> dict[str, float]:
        t = np.nanmean(self.temperament, 0) if b is None else self.temperament[b]
        return {k: (None if np.isnan(v) else float(v)) for k, v in zip(TRAITS, t)}  # type: ignore[misc]

    def summary(self) -> dict[str, Any]:
        return {"temperament": self.traits(), "body_err": float(np.mean(self.body_err)),
                "intero_err": float(np.mean(self.intero_err)), "lives": self.lives.tolist(),
                "current": [None if e is None else {"kind": e["kind"], "since_step": e["start_step"],
                                                   "counts": e["counts"]} for e in self.episodes]}

    def state_dict(self) -> dict[str, Any]:
        return {"temperament": self.temperament.tolist(), "lives": self.lives.tolist()}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.temperament = np.asarray(d["temperament"], np.float64)
        self.lives = np.asarray(d["lives"], np.int64)
