"""Clocks and time features (batched over B bodies).

* Two clocks: real (unix seconds) and world (seconds, from the observation).
* Time-since trackers: food, drink, sleep, caregiver contact (gentle touch), pain.
  They are driven by senses only (taste, interoception, touch), never by world events.
* An internal circadian oscillator that free-runs at the world's day length and is
  entrained by light on the skin (a phase-response pull toward "noon" when it is bright).
* Felt time: dt_felt = dt * (1 + a*arousal - b*boredom), which scales the oscillator.
* Blackout: after a restart, a flag and log(gap) tell the brain how long it was away.
"""

from __future__ import annotations

import math
import time

import numpy as np

TRACKERS = ("food", "drink", "sleep", "contact", "pain")
FEATURES = ("since_food", "since_drink", "since_sleep", "since_contact", "since_pain",
            "circ_sin", "circ_cos", "blackout", "blackout_gap", "felt_rate")
N_TIME_FEATURES = len(FEATURES)


class Clocks:
    def __init__(self, B: int, day_length_s: float, rng: np.random.Generator,
                 felt_arousal_gain: float = 0.5, felt_boredom_gain: float = 0.3,
                 entrain: float = 0.02):
        self.B = B
        self.day = day_length_s
        self.world_t = np.zeros(B, np.float64)
        self.real_t = time.time()
        self.since = np.zeros((B, len(TRACKERS)), np.float64)
        self.phase = rng.uniform(0, 2 * math.pi, B)  # the newborn's rhythm is not yet set
        self.felt_rate = np.ones(B, np.float32)
        self.blackout = np.zeros(B, np.float32)
        self.blackout_gap = np.zeros(B, np.float32)
        self.a, self.b, self.k = felt_arousal_gain, felt_boredom_gain, entrain
        self.prev_damage = np.zeros(B, np.float32)

    def tick(self, obs: dict[str, np.ndarray], dt: float, arousal: np.ndarray,
             boredom: np.ndarray) -> None:
        self.real_t = time.time()
        self.world_t = obs["time"][:, 0].astype(np.float64)
        self.since += dt
        chem, intero, touch = obs["chem"], obs["intero"], obs["touch"]
        reset = np.stack([
            chem[:, 3] > 0.5,  # sweet taste = ate
            chem[:, 5] > 0.5,  # water taste = drank
            intero[:, 5] > 0.5,  # asleep
            touch[:, 6] > 0.5,  # gentle touch = caregiver contact
            intero[:, 3] - self.prev_damage > 0.01,  # fresh pain
        ], axis=1)
        self.since[reset] = 0.0
        self.prev_damage = intero[:, 3].copy()

        self.felt_rate = np.clip(1.0 + self.a * arousal - self.b * boredom, 0.3, 2.0).astype(np.float32)
        omega = 2 * math.pi / self.day
        light = obs["time"][:, 1]
        self.phase += omega * dt * self.felt_rate + self.k * light * np.sin(math.pi - self.phase) * dt
        self.phase %= 2 * math.pi
        self.blackout *= 0.9

    def features(self) -> np.ndarray:
        """(B, N_TIME_FEATURES) float32, all roughly in [-1, 1]."""
        f = np.zeros((self.B, N_TIME_FEATURES), np.float32)
        f[:, :5] = np.log1p(self.since) / 8.0
        f[:, 5] = np.sin(self.phase)
        f[:, 6] = np.cos(self.phase)
        f[:, 7] = self.blackout
        f[:, 8] = self.blackout_gap
        f[:, 9] = self.felt_rate - 1.0
        return f

    def wake_from_blackout(self, gap_s: float) -> None:
        """Called on resume: like waking from deep sleep, with the length of the gap."""
        self.blackout[:] = 1.0
        self.blackout_gap[:] = math.log1p(max(gap_s, 0.0)) / 16.0

    def reset_body(self, b: int) -> None:
        self.since[b] = 0.0
        self.prev_damage[b] = 0.0

    def state_dict(self) -> dict:
        return {"since": self.since.tolist(), "phase": self.phase.tolist(), "real_t": self.real_t,
                "world_t": self.world_t.tolist(), "felt_rate": self.felt_rate.tolist(),
                "blackout": self.blackout.tolist(), "blackout_gap": self.blackout_gap.tolist(),
                "prev_damage": self.prev_damage.tolist()}

    def load_state_dict(self, d: dict) -> None:
        self.since = np.asarray(d["since"], np.float64)
        self.phase = np.asarray(d["phase"], np.float64)
        self.world_t = np.asarray(d["world_t"], np.float64)
        self.real_t = float(d["real_t"])
        for k in ("felt_rate", "blackout", "blackout_gap", "prev_damage"):  # absent in old checkpoints
            if k in d:
                setattr(self, k, np.asarray(d[k], np.float32))
