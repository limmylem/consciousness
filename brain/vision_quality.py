"""Vision quality gate: brightness per frame, a reason for every dark frame, and a blank-frame filter.

The first Colab run showed black camera frames, black memory frames and a black world-model
reconstruction. This module makes that visible and keeps broken frames out of learning.

For every frame (batched over bodies):
  brightness  mean pixel value in [0, 255]
  dark        brightness < vision.dark_threshold
  reason      why a frame is dark (or flat):
                sleep        the body is asleep (the world sends a black frame: eyes shut)
                dead         the body died on this step (a dead body senses nothing)
                eyes_closed  eyelids are closed while awake (bodies with eyelids, obs["eyes_closed"])
                night        dark but structured (the scene has contrast); low light
                blank_error  awake, eyes open, and the frame is flat (pixel std below
                             vision.blank_std): a rendering or pipeline failure, not a scene
              A flat frame is a blank_error even if it is not dark.
  ok          1 unless blank_error. Only ok frames train the world model's vision decoder and
              only ok frames can start a replay window.

The labels use only the observation (vision, the asleep flag in interoception, eyelids, the terminal flag), so they
are identical online and in replay. The optional `light` argument (world ground truth from
`debug`) is used only for the "awake daytime" acceptance statistic, never for labels or learning.
"""

from __future__ import annotations

from typing import Any

import numpy as np

REASONS = ("ok", "sleep", "eyes_closed", "night", "blank_error", "dead")
CODE = {r: i for i, r in enumerate(REASONS)}


def brightness(vision: np.ndarray) -> np.ndarray:
    """(B, H, W, 3) uint8 -> (B,) mean pixel value."""
    return vision.reshape(vision.shape[0], -1).mean(1).astype(np.float32)


def label(obs: dict[str, np.ndarray], dark_threshold: float, blank_std: float,
          dead: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (brightness (B,), reason code (B,) int, ok (B,) float32). `dead`: the terminal flag."""
    v = obs["vision"]
    B = v.shape[0]
    flat = v.reshape(B, -1).astype(np.float32)
    br = flat.mean(1)
    std = flat.std(1)
    asleep = obs["intero"][:, 5] > 0.5
    closed = np.asarray(obs.get("eyes_closed", np.zeros(B)), np.float32).reshape(B) > 0.5
    dark = br < dark_threshold
    code = np.zeros(B, np.int64)
    blank = ~asleep & ~closed & (std < blank_std)
    code[dark & ~blank] = CODE["night"]
    code[closed & ~asleep] = CODE["eyes_closed"]
    code[asleep] = CODE["sleep"]
    code[blank] = CODE["blank_error"]
    if dead is not None:
        code[np.asarray(dead, bool)] = CODE["dead"]
    ok = (code != CODE["blank_error"]).astype(np.float32)
    return br.astype(np.float32), code, ok


class VisionMonitor:
    """Running counts for metrics and the dashboard."""

    def __init__(self, dark_threshold: float, day_light: float = 0.5):
        self.dark_threshold = dark_threshold
        self.day_light = day_light
        self.counts = {r: 0 for r in REASONS}
        self.frames = 0
        self.awake_day = 0
        self.awake_day_bright = 0
        self.last_brightness = np.zeros(0, np.float32)
        self.last_code = np.zeros(0, np.int64)

    def update(self, br: np.ndarray, code: np.ndarray, asleep: np.ndarray, closed: np.ndarray | None = None,
               light: np.ndarray | None = None) -> None:
        self.last_brightness, self.last_code = br, code
        self.frames += len(br)
        for c in code:
            self.counts[REASONS[int(c)]] += 1
        if light is not None:
            awake = asleep < 0.5
            if closed is not None:
                awake &= ~(np.asarray(closed).reshape(len(br)) > 0.5)
            day = awake & (light >= self.day_light)
            self.awake_day += int(day.sum())
            self.awake_day_bright += int((day & (br >= self.dark_threshold)).sum())

    def metrics(self) -> dict[str, float]:
        n = max(self.frames, 1)
        out = {"vision/brightness": float(self.last_brightness.mean()) if len(self.last_brightness) else 0.0,
               "vision/blank_error_count": float(self.counts["blank_error"]),
               "vision/blank_error_frac": self.counts["blank_error"] / n}
        for r in REASONS[1:]:
            out[f"vision/dark_frac_{r}"] = self.counts[r] / n
        if self.awake_day:
            out["vision/awake_day_bright_frac"] = self.awake_day_bright / self.awake_day
        return out

    def current(self) -> dict[str, Any]:
        if not len(self.last_code):
            return {}
        return {"brightness": float(self.last_brightness[0]), "reason": REASONS[int(self.last_code[0])],
                "dark": bool(self.last_brightness[0] < self.dark_threshold),
                "threshold": self.dark_threshold}

    def state_dict(self) -> dict[str, Any]:
        return {"counts": self.counts, "frames": self.frames, "awake_day": self.awake_day,
                "awake_day_bright": self.awake_day_bright}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.counts = {r: int(d["counts"].get(r, 0)) for r in REASONS}
        self.frames, self.awake_day, self.awake_day_bright = int(d["frames"]), int(d["awake_day"]), \
            int(d["awake_day_bright"])
