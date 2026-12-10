"""Innate newborn priors: a small hard-coded brainstem controller (batched numpy).

Every reflex is documented here and can be switched off in config (brainstem.reflexes.*).
Each reflex returns a proposal for some action dimensions and an activation in [0, 1].
The proposal is blended with the learned policy:

    w_dim = max_r(activation_r * beta_r)    over reflexes that drive that dimension
    a_dim = (1 - w_dim) * a_policy + w_dim * proposal_dim

beta_r (reflex inhibition) starts at 1 and falls, separately for each reflex, as the learned
policy proves reliable at what that reflex does (see `update_competence`): competence_r is
measured only on steps where reflex r is active, by comparing the imagined return of the learned
action with that of the same action with r's proposal swapped in on r's own dimensions.
beta_r = max(floor_r, 1 - competence_r). Safety reflexes keep a floor (beta_min_safety).
The sleep_need reflex is a hard override, as in infants: sleep pressure wins.

Reflexes
--------
startle         loud sudden sound -> back away and look away, arousal rises (drives.py)
pain_withdrawal fresh damage -> back off and turn away from what was in front
mouth           something sweet in the mouth or food touching the mouth -> bite (eat)
                water taste while thirsty -> keep biting (drink)
grasp           palm touch -> close that hand
orienting       loud or voice-like sound -> turn the head/body toward it
novelty         visual change on one side of the view -> turn toward it, approach a little
babbling        structured random exploration: Ornstein-Uhlenbeck motor noise + syllable babble
cry             strong hunger/thirst/pain/cold/loneliness -> vocalise (extra prior, see DECISIONS D-009)
sleep_need      sleep pressure above sleep_force_at -> sleep (hard override)
"""

from __future__ import annotations

import numpy as np

from .config import BrainstemCfg
from .drives import IDX

REFLEXES = ("startle", "pain_withdrawal", "mouth", "grasp", "orienting", "novelty", "babbling",
            "cry", "sleep_need")
SAFETY = ("startle", "pain_withdrawal")
INHIBITABLE = tuple(r for r in REFLEXES if r != "sleep_need")  # sleep need is a hard override
FWD, TURN, LOOK, GL, GR, REACH, BITE = range(7)
MASKS = {
    "startle": [FWD, TURN, LOOK],
    "pain_withdrawal": [FWD, TURN],
    "mouth": [BITE],
    "grasp": [GL, GR],
    "orienting": [TURN, LOOK],
    "novelty": [FWD, TURN],
    "babbling": list(range(7)),
}


class Brainstem:
    def __init__(self, cfg: BrainstemCfg, B: int, rng: np.random.Generator):
        self.cfg = cfg
        self.B = B
        self.rng = rng
        self.beta = {r: 1.0 for r in REFLEXES}
        self.competence = 0.0  # mean over inhibitable reflexes (kept for logs and old checkpoints)
        self.competence_r = {r: 0.0 for r in INHIBITABLE}
        self.evals_r = {r: 0 for r in INHIBITABLE}
        self.prev_loud = np.zeros(B, np.float32)
        self.prev_damage = np.zeros(B, np.float32)
        self.startle_t = np.zeros(B, np.float32)
        self.ou = np.zeros((B, 7), np.float32)
        self.prev_small: np.ndarray | None = None
        self.last_activation: dict[str, np.ndarray] = {}

    def enabled(self, r: str) -> bool:
        return self.cfg.enabled and bool(getattr(self.cfg.reflexes, r, True))

    # ------------------------------------------------------------------
    def propose(self, obs: dict[str, np.ndarray], drives: np.ndarray, dt: float
                ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Returns (proposals (B,7) per reflex, activations (B,) per reflex, vocal (B,), sleep (B,))."""
        B, c = self.B, self.cfg
        prop: dict[str, np.ndarray] = {}
        act: dict[str, np.ndarray] = {}
        touch, chem, intero, adir = obs["touch"], obs["chem"], obs["intero"], obs["audio_dir"]
        loud = adir[:, 2]
        az = np.arctan2(adir[:, 0], adir[:, 1])  # >0 = sound on the left

        # startle: sudden loud onset
        onset = (loud - self.prev_loud > 0.25) & (loud > c.startle_loudness)
        self.startle_t = np.where(onset, 1.0, np.maximum(self.startle_t - dt / 0.75, 0.0))
        p = np.zeros((B, 7), np.float32)
        p[:, FWD] = -1.0
        p[:, TURN] = -np.sign(az + 1e-6)
        p[:, LOOK] = -0.5
        prop["startle"], act["startle"] = p, self.startle_t.copy()

        # pain withdrawal: rising damage
        dmg = intero[:, 3]
        fresh = np.clip((dmg - self.prev_damage) * 40.0, 0.0, 1.0)
        p = np.zeros((B, 7), np.float32)
        p[:, FWD] = -1.0
        p[:, TURN] = np.where(touch[:, 3] > 0.2, 1.0, 0.3)
        prop["pain_withdrawal"], act["pain_withdrawal"] = p, fresh

        # mouth: sweet taste or food touch -> bite; water taste while thirsty -> keep drinking
        thirst = drives[:, IDX["thirst"]]
        hunger = drives[:, IDX["hunger"]]
        p = np.zeros((B, 7), np.float32)
        p[:, BITE] = 1.0
        food_touch = (touch[:, 0] > 0.3) & (chem[:, 0] > 0.3)
        a_mouth = np.max(np.stack([chem[:, 3], food_touch * np.clip(0.5 + hunger, 0, 1),
                                     chem[:, 5] * (thirst > 0.3)]), 0)
        prop["mouth"], act["mouth"] = p, np.clip(a_mouth, 0, 1)

        # grasp: palm touch closes the hand
        p = np.zeros((B, 7), np.float32)
        p[:, GL] = 1.0
        p[:, GR] = 1.0
        prop["grasp"], act["grasp"] = p, (np.maximum(touch[:, 1], touch[:, 2]) >= 0.4).astype(np.float32)

        # orienting: toward loud sounds
        p = np.zeros((B, 7), np.float32)
        p[:, TURN] = np.clip(az * 1.5, -1, 1)
        p[:, LOOK] = 0.2
        prop["orienting"], act["orienting"] = p, np.clip((loud - 0.25) * 2.0, 0, 1) * (1 - self.startle_t)

        # novelty: visual change on the left vs right half of a downsampled view
        k = obs["vision"].shape[1] // 8
        small = obs["vision"][:, : 8 * k, : 8 * k].reshape(B, 8, k, 8, k, 3).mean(axis=(2, 4, 5)) / 255.0
        p = np.zeros((B, 7), np.float32)
        nov = np.zeros(B, np.float32)
        if self.prev_small is not None:
            diff = np.abs(small - self.prev_small)
            left, right = diff[:, :, :4].mean((1, 2)), diff[:, :, 4:].mean((1, 2))
            p[:, TURN] = np.clip((left - right) * 20.0, -1, 1)
            p[:, FWD] = 0.3
            moving = np.abs(obs["proprio"][:, 6]) + np.abs(obs["proprio"][:, 4])  # self-motion
            nov = np.clip((left + right) * 10.0 - moving, 0, 1) * drives[:, IDX["curiosity"]] * 2
        self.prev_small = small
        prop["novelty"], act["novelty"] = p, np.clip(nov, 0, 1)

        # babbling: OU motor noise, always on (inhibited as competence grows)
        self.ou += c.babble_theta * (-self.ou) + c.babble_sigma * np.sqrt(c.babble_theta) * \
            self.rng.standard_normal((B, 7)).astype(np.float32)
        prop["babbling"], act["babbling"] = np.tanh(self.ou), np.ones(B, np.float32)

        # discrete heads: cry and babble vocalisation, sleep pressure
        distress = np.max(np.stack([hunger, thirst, dmg, drives[:, IDX["temperature"]],
                                      drives[:, IDX["social_need"]]]), 0)
        act["cry"] = np.clip((distress - 0.55) * 3.0, 0, 1)
        act["sleep_need"] = (intero[:, 4] >= c.sleep_force_at).astype(np.float32)
        asleep = intero[:, 5] > 0.5
        act["sleep_need"] = np.where(asleep & (intero[:, 4] > 0.1), 1.0, act["sleep_need"])
        vocal = np.zeros(B, np.int64)
        u = self.rng.random(B)
        if self.enabled("cry"):
            vocal = np.where(u < 0.25 * act["cry"] * self.beta["cry"], 4, vocal)  # "ma"
        if self.enabled("babbling"):
            bab = self.rng.integers(1, 13, B)
            vocal = np.where((vocal == 0) & (self.rng.random(B) < c.babble_vocal_p * self.beta["babbling"]),
                             bab, vocal)
        sleep = (act["sleep_need"] > 0.5).astype(np.int64) if self.enabled("sleep_need") \
            else np.zeros(B, np.int64)

        self.prev_loud = loud.copy()
        self.prev_damage = dmg.copy()
        for r in REFLEXES:
            if not self.enabled(r):
                act[r] = np.zeros(B, np.float32)
        self.last_activation = act
        return prop, act, vocal, sleep

    # ------------------------------------------------------------------
    def blend(self, a_policy: np.ndarray, prop: dict[str, np.ndarray], act: dict[str, np.ndarray]
              ) -> tuple[np.ndarray, np.ndarray]:
        """Blend reflex proposals into policy actions. Returns (actions (B,7), weight (B,7))."""
        B = a_policy.shape[0]
        num = np.zeros((B, 7), np.float32)
        den = np.zeros((B, 7), np.float32)
        wmax = np.zeros((B, 7), np.float32)
        for r, dims in MASKS.items():
            w = (act[r] * self.beta[r])[:, None]
            m = np.zeros(7, np.float32)
            m[dims] = 1.0
            num += w * m * prop[r]
            den += w * m
            wmax = np.maximum(wmax, w * m)
        reflex = num / np.maximum(den, 1e-6)
        out = (1 - wmax) * a_policy + wmax * reflex
        return np.clip(out, -1, 1).astype(np.float32), wmax

    def mean_blend(self) -> float:
        """The headline reflex-integration metric: mean beta over the motor reflexes."""
        return float(np.mean([self.beta[r] for r in MASKS]))

    def reflex_override(self, r: str, prop: dict[str, np.ndarray]) -> tuple[list[int], np.ndarray | None, int]:
        """What reflex r does: (motor dims it sets, their values (B,7) or None, vocal token or -1)."""
        if r == "cry":
            return [], None, 4  # "ma"
        return MASKS[r], prop[r], -1

    def update_competence(self, outcomes: dict[str, np.ndarray] | np.ndarray) -> None:
        """outcomes[r]: per body 1 (learned at least as good as reflex r), 0 (worse), or NaN (r was not
        active, no evidence). A bare array updates every reflex (old interface, used by tests).
        competence_r is an EMA over evaluations where r was active and is held at 0 until
        competence_min_evals evaluations exist. beta_r = max(floor_r, 1 - competence_r)."""
        c = self.cfg
        if not c.inhibition:
            return
        if not isinstance(outcomes, dict):
            outcomes = {r: np.asarray(outcomes, np.float64) for r in INHIBITABLE}
        elif not c.per_reflex:  # ablation: pool all evidence into one competence shared by every reflex
            pooled = np.concatenate([np.asarray(v, np.float64).ravel() for v in outcomes.values()] or [np.zeros(0)])
            outcomes = {r: pooled for r in INHIBITABLE}
        for r in INHIBITABLE:
            o = np.asarray(outcomes.get(r, []), np.float64)
            o = o[np.isfinite(o)]
            for v in o:
                self.evals_r[r] += 1
                self.competence_r[r] += c.competence_ema * (float(v) - self.competence_r[r])
            comp = self.effective_competence(r)
            floor = c.beta_min_safety if r in SAFETY else c.beta_min
            self.beta[r] = max(floor, 1.0 - comp)
        self.competence = float(np.mean([self.effective_competence(r) for r in INHIBITABLE]))

    def effective_competence(self, r: str) -> float:
        """Competence above chance, in [0, 1]; 0 until enough evaluations exist."""
        c = self.cfg
        if self.evals_r[r] < c.competence_min_evals:
            return 0.0
        return float(np.clip((self.competence_r[r] - c.competence_chance) / (1.0 - c.competence_chance), 0, 1))

    def reset_body(self, b: int) -> None:
        self.prev_loud[b] = 0
        self.prev_damage[b] = 0
        self.startle_t[b] = 0
        self.ou[b] = 0

    def state_dict(self) -> dict:
        return {"beta": self.beta, "competence": self.competence, "ou": self.ou.tolist(),
                "competence_r": self.competence_r, "evals_r": self.evals_r,
                "prev_loud": self.prev_loud.tolist(), "prev_damage": self.prev_damage.tolist(),
                "startle_t": self.startle_t.tolist(),
                "prev_small": None if self.prev_small is None else self.prev_small.tolist()}

    def load_state_dict(self, d: dict) -> None:
        self.beta = dict(d["beta"])
        self.competence = float(d["competence"])
        self.ou = np.asarray(d["ou"], np.float32)
        if "competence_r" in d:
            self.competence_r.update({k: float(v) for k, v in d["competence_r"].items()})
            self.evals_r.update({k: int(v) for k, v in d["evals_r"].items()})
        for k in ("prev_loud", "prev_damage", "startle_t"):  # absent in old checkpoints
            if k in d:
                setattr(self, k, np.asarray(d[k], np.float32))
        if d.get("prev_small") is not None:
            self.prev_small = np.asarray(d["prev_small"], np.float64)
