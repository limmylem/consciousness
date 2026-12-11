"""Drives and hormone-like signals, batched over B bodies (numpy).

Homeostatic drives come from interoception: hunger, thirst, fatigue, temperature, pain,
plus social_need. Hormone-like signals: curiosity (dopamine-like), arousal (adrenaline-like),
stress (cortisol-like, capped), mood (serotonin-like, slow). All values stay in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DrivesCfg

NAMES = ("hunger", "thirst", "fatigue", "temperature", "pain", "social_need",
         "curiosity", "arousal", "stress", "mood")
IDX = {n: i for i, n in enumerate(NAMES)}
HOMEO = ("hunger", "thirst", "fatigue", "temperature", "pain", "social_need")
SET_POINTS = {"hunger": 0.15, "thirst": 0.15, "fatigue": 0.15, "temperature": 0.0, "pain": 0.0,
              "social_need": 0.2}


@dataclass
class DriveInputs:
    """Per-step signals (each shape (B,)) besides interoception."""

    loudness: np.ndarray
    surprise: np.ndarray  # normalised world-model surprise, ~[0, 1]
    progress: np.ndarray  # normalised learning progress, ~[-1, 1]
    caregiver_touch: np.ndarray  # 0/1
    caregiver_voice: np.ndarray  # 0..1 (loudness of a voice-like sound)
    asleep: np.ndarray  # 0/1
    self_vocal: np.ndarray | None = None  # 0/1: the body itself vocalised this step (efference copy)
    # infant body interoception (None for Stage A): muscle fatigue adds to the fatigue drive and
    # stomach fullness damps hunger (satiety before the energy arrives)
    muscle_fatigue: np.ndarray | None = None
    stomach: np.ndarray | None = None


def zero_inputs(B: int) -> DriveInputs:
    z = np.zeros(B, np.float32)
    return DriveInputs(z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy())


class Drives:
    def __init__(self, cfg: DrivesCfg, B: int):
        self.cfg = cfg
        self.B = B
        self.x = np.zeros((B, len(NAMES)), np.float32)
        self.x[:, IDX["curiosity"]] = cfg.curiosity_baseline
        self.x[:, IDX["arousal"]] = 0.2
        self.x[:, IDX["mood"]] = 0.5
        self.x[:, IDX["social_need"]] = 0.2
        self.w = np.array([cfg.w_hunger, cfg.w_thirst, cfg.w_fatigue, cfg.w_temperature, cfg.w_pain,
                           cfg.w_social], np.float32)
        self.sp = np.array([SET_POINTS[n] for n in HOMEO], np.float32)
        self.prev_D: np.ndarray | None = None
        self.reward_ema = np.zeros(B, np.float32)
        # habituation baselines for the phasic arousal inputs (sound, surprise)
        self.hab_loud = np.zeros(B, np.float32)
        self.hab_surprise = np.zeros(B, np.float32)
        self.prev_damage = np.zeros(B, np.float32)

    # ------------------------------------------------------------------
    def __getitem__(self, name: str) -> np.ndarray:
        return self.x[:, IDX[name]]

    def deviation(self, x: np.ndarray | None = None) -> np.ndarray:
        """D = sum_i w_i * (max(d_i - s_i, 0))^2 over homeostatic drives, shape (B,)."""
        x = self.x if x is None else x
        h = x[:, : len(HOMEO)]
        return (self.w * np.maximum(h - self.sp, 0.0) ** 2).sum(-1)

    def max_deviation(self) -> float:
        return float((self.w * (1.0 - self.sp) ** 2).sum())

    def death_reward(self, gamma: float, dt: float) -> float:
        """Terminal reward for death: the level penalty of maximal deviation, forever.

        Without it a negative per-step level term would make ending the life look attractive.
        """
        return -self.cfg.level_weight * self.max_deviation() * dt / max(1.0 - gamma, 1e-3)

    # ------------------------------------------------------------------
    def update(self, intero: np.ndarray, inp: DriveInputs, dt: float) -> np.ndarray:
        """Advance all drives one step. Returns the homeostatic reward, shape (B,)."""
        c = self.cfg
        x = self.x
        energy, hydration, body_temp, damage, sleep_p = (intero[:, i] for i in range(5))
        x[:, IDX["hunger"]] = 1.0 - energy
        if inp.stomach is not None:
            x[:, IDX["hunger"]] *= 1.0 - 0.5 * np.clip(inp.stomach, 0, 1)
        x[:, IDX["thirst"]] = 1.0 - hydration
        x[:, IDX["fatigue"]] = sleep_p if inp.muscle_fatigue is None else np.maximum(sleep_p, inp.muscle_fatigue)
        x[:, IDX["temperature"]] = np.abs(body_temp - 0.5) * 2.0
        x[:, IDX["pain"]] = damage

        # social need rises with time alone, falls with touch and voice
        sn = x[:, IDX["social_need"]] + c.social_rise * dt * (1 - inp.asleep)
        sn -= c.social_fall_touch * inp.caregiver_touch + c.social_fall_voice * inp.caregiver_voice
        x[:, IDX["social_need"]] = sn

        D = self.deviation()
        if not c.enabled:
            reward = np.zeros(self.B, np.float32)
        else:
            prevD = D if self.prev_D is None else np.where(np.isnan(self.prev_D), D, self.prev_D)
            reward = c.reward_scale * (prevD - D) - c.level_weight * D * dt
        self.prev_D = D.copy()
        Dn = D / self.max_deviation()

        # arousal (Phase 1 rework): phasic responses to *change*, decaying toward a tonic baseline.
        # Each input is compared with a habituating baseline, so a sustained sound or a steady level of
        # surprise stops driving arousal; fresh pain drives it, ongoing damage does not. The body's own
        # voice is discounted (efference copy). The tonic baseline rises with homeostatic deviation.
        loud = inp.loudness.astype(np.float32)
        if inp.self_vocal is not None:
            loud = loud * (1.0 - c.self_voice_discount * (inp.self_vocal > 0))
        k_up, k_down = min(1.0, dt / c.arousal_habituation_tau), min(1.0, dt / c.arousal_recovery_tau)
        d_loud = np.maximum(loud - self.hab_loud, 0.0)
        d_surp = np.maximum(inp.surprise - self.hab_surprise, 0.0)
        d_pain = np.maximum(damage - self.prev_damage, 0.0) * 10.0
        for hab, x_in in ((self.hab_loud, loud), (self.hab_surprise, inp.surprise)):
            hab += np.where(x_in > hab, k_up, k_down) * (x_in - hab)
        self.prev_damage = damage.astype(np.float32).copy()
        drive = np.clip(c.arousal_gain_sound * np.maximum(d_loud - c.arousal_sound_onset, 0.0)
                        + c.arousal_gain_pain * d_pain
                        + c.arousal_gain_surprise * d_surp, 0.0, 1.0)
        tonic = np.where(inp.asleep > 0, 0.05, 0.15 + c.arousal_tonic_deviation * np.clip(2.0 * Dn, 0, 1))
        ar = x[:, IDX["arousal"]]
        if c.arousal_mode == "level":  # pre-Phase-1: follows the level of loudness, damage and surprise
            target = np.clip(np.max(np.stack([inp.loudness ** 2, damage, 0.6 * inp.surprise]), 0), 0, 1)
            ar = np.maximum(ar, target)
            ar = ar + (np.where(inp.asleep > 0, 0.05, 0.2) - ar) * min(1.0, dt / c.arousal_tau)
        else:
            ar = ar + (1.0 - ar) * drive  # saturating spike
            ar = ar + (tonic - ar) * min(1.0, dt / c.arousal_tau)
        x[:, IDX["arousal"]] = ar

        # stress: driven by deviation and pain, soft-capped, slow decay
        st = x[:, IDX["stress"]]
        load = np.clip(2.0 * Dn + damage, 0, 1)
        dst = (load * (1 - st / c.stress_cap) - 0.3 * st) * dt / c.stress_tau
        x[:, IDX["stress"]] = np.minimum(st + dst, c.stress_cap)

        # curiosity: baseline + learning progress, suppressed by stress
        cu = x[:, IDX["curiosity"]]
        tgt = c.curiosity_baseline + 0.4 * np.tanh(inp.progress) - 0.5 * x[:, IDX["stress"]]
        x[:, IDX["curiosity"]] = cu + (tgt - cu) * min(1.0, dt / c.curiosity_tau)

        # mood: slow average of recent reward and progress
        self.reward_ema += (reward - self.reward_ema) * min(1.0, dt / 30.0)
        md = x[:, IDX["mood"]]
        tgt = 0.5 + 0.35 * np.tanh(self.reward_ema) + 0.15 * np.tanh(inp.progress) \
            - 0.3 * x[:, IDX["stress"]]
        x[:, IDX["mood"]] = md + (tgt - md) * min(1.0, dt / c.mood_tau)

        np.clip(x, 0.0, 1.0, out=x)
        return reward.astype(np.float32)

    def reset_body(self, b: int) -> None:
        """A newborn body: hormones back to baseline (the brain's learning carries on)."""
        self.x[b] = 0.0
        self.x[b, IDX["curiosity"]] = self.cfg.curiosity_baseline
        self.x[b, IDX["arousal"]] = 0.2
        self.x[b, IDX["mood"]] = 0.5
        self.x[b, IDX["social_need"]] = 0.2
        if self.prev_D is not None:
            self.prev_D[b] = np.nan  # no reward spike on the first step of a new body
        self.reward_ema[b] = 0.0
        self.hab_loud[b] = self.hab_surprise[b] = self.prev_damage[b] = 0.0

    def state_dict(self) -> dict:
        return {"x": self.x.tolist(), "prev_D": None if self.prev_D is None else self.prev_D.tolist(),
                "reward_ema": self.reward_ema.tolist(), "hab_loud": self.hab_loud.tolist(),
                "hab_surprise": self.hab_surprise.tolist(), "prev_damage": self.prev_damage.tolist()}

    def load_state_dict(self, d: dict) -> None:
        self.x = np.asarray(d["x"], np.float32)
        self.prev_D = None if d["prev_D"] is None else np.asarray(d["prev_D"], np.float32)
        self.reward_ema = np.asarray(d["reward_ema"], np.float32)
        for k in ("hab_loud", "hab_surprise", "prev_damage"):
            if k in d:
                setattr(self, k, np.asarray(d[k], np.float32))
