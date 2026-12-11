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

Infant body (Stage B/C, bridge/bodies/infant.json): the same machinery on the infant's action labels.
startle         Moro: a loud sudden sound or a sudden head drop (vestibular, e.g. a fall) -> both arms
                fling out and up with open hands; as the activation fades the arms come back
pain_withdrawal fresh pain (nociceptive skin channel or rising damage) -> pull the arms and legs in
mouth           suck: sweet or milk taste, or something at the mouth while hungry -> suck
rooting         a touch on one cheek -> turn the head toward it and suck
grasp           palmar grasp: a touch on the palm -> power grip with that hand
orienting       loud or voice-like sound -> turn head and eyes toward the earlier/louder ear
novelty         visual change on one side of the wide (peripheral) view -> look toward it
babbling        Ornstein-Uhlenbeck noise on every joint target + syllable babble
cry, sleep_need as above
stepping        stub for Stage D (off): feet on a surface while held upright -> alternating steps.
                Nothing holds the infant upright before Stage D, so it never fires yet.

Two Phase 4 fixes (D-045), each with a switch:
* babbling_mode = additive (default): babbling is Ornstein-Uhlenbeck noise added around the action the
  policy and the other reflexes chose, scaled by beta_babbling. In the old 'replace' mode babbling at
  beta 1 covers every dimension and the policy never acts on the body.
* startle_habituation: repeated startles weaken (activation 1 - h, h decays over ~60 s), as a real
  Moro reflex habituates; a caregiver talking next to the infant no longer keeps its arms flung out.

Innate coupling for metacognition (Phase 5, D-046; switch meta.metacog.call_caregiver):
call_when_unsure  the learned confidence (brain/meta.py) has stayed below call_below for call_after_steps
                  steps and no call was made in the last call_cooldown_s world seconds -> vocalise "ma"
                  (the token the caregiver answers). The confidence is learned; only this link is innate.
"""

from __future__ import annotations

import numpy as np

from bridge.schema import BodySpec, load_body

from .config import BrainstemCfg, MetacogCfg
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
INFANT_REFLEXES = ("startle", "pain_withdrawal", "mouth", "rooting", "grasp", "orienting", "novelty", "babbling",
                   "cry", "sleep_need", "stepping")
INFANT_MASKS = {  # reflex -> continuous action labels it drives
    "startle": ["arm_l_yaw", "arm_l_pitch", "arm_l_elbow", "arm_r_yaw", "arm_r_pitch", "arm_r_elbow",
                "open_l", "open_r", "power_l", "power_r", "pinch_l", "pinch_r"],
    "pain_withdrawal": ["arm_l_elbow", "arm_r_elbow", "arm_l_pitch", "arm_r_pitch", "leg_l", "leg_r"],
    "mouth": ["mouth"],
    "rooting": ["head_yaw", "mouth"],
    "grasp": ["power_l", "power_r", "open_l", "open_r"],
    "orienting": ["head_yaw", "gaze_yaw"],
    "novelty": ["head_yaw", "gaze_yaw"],
    "stepping": ["leg_l", "leg_r"],
}


class Brainstem:
    def __init__(self, cfg: BrainstemCfg, B: int, rng: np.random.Generator, spec: BodySpec | None = None,
                 metacog: MetacogCfg | None = None):
        self.cfg = cfg
        self.metacog = metacog
        self.B = B
        self.rng = rng
        self.spec = spec or load_body("stage_a")
        self.infant = self.spec.name == "infant"
        self.nc = self.spec.n_cont
        if self.infant:
            self.reflexes: tuple[str, ...] = INFANT_REFLEXES
            self.masks = {r: [self.spec.act(lbl) for lbl in dims] for r, dims in INFANT_MASKS.items()}
            self.masks["babbling"] = list(range(self.nc))
        else:
            self.reflexes, self.masks = REFLEXES, MASKS
        self.inhibitable = tuple(r for r in self.reflexes if r != "sleep_need")
        self.beta = {r: 1.0 for r in self.reflexes}
        self.competence = 0.0  # mean over inhibitable reflexes (kept for logs and old checkpoints)
        self.competence_r = {r: 0.0 for r in self.inhibitable}
        self.evals_r = {r: 0 for r in self.inhibitable}
        self.prev_loud = np.zeros(B, np.float32)
        self.prev_damage = np.zeros(B, np.float32)
        self.prev_pain = np.zeros(B, np.float32)
        self.startle_t = np.zeros(B, np.float32)
        self.startle_h = np.zeros(B, np.float32)  # Moro habituation trace
        self.step_ph = np.zeros(B, np.float32)
        self.ou = np.zeros((B, self.nc), np.float32)
        self.prev_small: np.ndarray | None = None
        self.last_activation: dict[str, np.ndarray] = {}
        self.low_conf = np.zeros(B, np.int64)  # steps in a row with low confidence (call_when_unsure)
        self.since_call = np.full(B, 1e9, np.float32)  # world seconds since the last uncertainty call
        self.n_calls = 0

    def _startle(self, trigger: np.ndarray, dt: float) -> np.ndarray:
        """Startle activation: a trigger sets it to 1 - h (h = habituation trace), else it fades over
        0.75 s. With habituation on, each trigger raises h by startle_habituation_step·(1 - h) and h
        decays with startle_habituation_tau_s, so a stream of loud onsets is startled at less and less."""
        c = self.cfg
        fade = np.maximum(self.startle_t - dt / 0.75, 0.0)
        if not c.startle_habituation:
            return np.where(trigger, 1.0, fade).astype(np.float32)
        self.startle_h = (self.startle_h * np.exp(-dt / c.startle_habituation_tau_s)).astype(np.float32)
        out = np.where(trigger, np.maximum(fade, 1.0 - self.startle_h), fade).astype(np.float32)
        self.startle_h = np.where(trigger, self.startle_h + c.startle_habituation_step * (1.0 - self.startle_h),
                                  self.startle_h).astype(np.float32)
        return out

    def enabled(self, r: str) -> bool:
        return self.cfg.enabled and bool(getattr(self.cfg.reflexes, r, True))

    # ------------------------------------------------------------------
    def propose(self, obs: dict[str, np.ndarray], drives: np.ndarray, dt: float
                ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Returns (proposals (B,n_cont) per reflex, activations (B,) per reflex, vocal (B,), sleep (B,))."""
        if self.infant:
            return self._propose_infant(obs, drives, dt)
        B, c = self.B, self.cfg
        prop: dict[str, np.ndarray] = {}
        act: dict[str, np.ndarray] = {}
        touch, chem, intero, adir = obs["touch"], obs["chem"], obs["intero"], obs["audio_dir"]
        loud = adir[:, 2]
        az = np.arctan2(adir[:, 0], adir[:, 1])  # >0 = sound on the left

        # startle: sudden loud onset
        onset = (loud - self.prev_loud > 0.25) & (loud > c.startle_loudness)
        self.startle_t = self._startle(onset, dt)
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
        vocal, sleep = self._discrete(act, drives, intero, hunger, thirst, dmg)

        self.prev_loud = loud.copy()
        self.prev_damage = dmg.copy()
        for r in self.reflexes:
            if not self.enabled(r):
                act[r] = np.zeros(B, np.float32)
        self.last_activation = act
        return prop, act, vocal, sleep

    # ------------------------------------------------------------------
    def _propose_infant(self, obs: dict[str, np.ndarray], drives: np.ndarray, dt: float
                        ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
        B, c, sp, nc = self.B, self.cfg, self.spec, self.nc
        A = sp.act
        T = lambda lbl: obs["touch"][:, sp.idx("touch", lbl)]  # noqa: E731
        prop: dict[str, np.ndarray] = {}
        act: dict[str, np.ndarray] = {}
        touch, chem, intero, adir = obs["touch"], obs["chem"], obs["intero"], obs["audio_dir"]
        loud, itd = adir[:, 2], adir[:, 0]
        head = obs["proprio"][:, sp.idx("proprio", "q_head_yaw")]  # same [-1,1] scale as the head_yaw action

        def blank() -> np.ndarray:
            return np.zeros((B, nc), np.float32)

        # startle (Moro): loud onset or a sudden head drop
        onset = (loud - self.prev_loud > 0.25) & (loud > c.startle_loudness)
        drop = np.abs(obs["vestib"][:, sp.idx("vestib", "omega_pitch")]) > 0.8
        self.startle_t = self._startle(onset | drop, dt)
        p = blank()
        for s in ("l", "r"):
            p[:, A(f"arm_{s}_yaw")] = 1.0
            p[:, A(f"arm_{s}_pitch")] = 0.6
            p[:, A(f"arm_{s}_elbow")] = -1.0
            p[:, A(f"open_{s}")] = 1.0
            p[:, A(f"power_{s}")] = -1.0
            p[:, A(f"pinch_{s}")] = -1.0
        prop["startle"], act["startle"] = p, self.startle_t.copy()

        # pain withdrawal: fresh pain or damage -> limbs in
        dmg, pain = intero[:, 3], T("pain")
        fresh = np.clip(np.maximum((dmg - self.prev_damage) * 40.0, (pain - self.prev_pain) * 3.0), 0.0, 1.0)
        p = blank()
        for s in ("l", "r"):
            p[:, A(f"arm_{s}_elbow")] = 1.0
            p[:, A(f"arm_{s}_pitch")] = -0.3
            p[:, A(f"leg_{s}")] = 1.0
        prop["pain_withdrawal"], act["pain_withdrawal"] = p, fresh.astype(np.float32)

        # suck
        thirst, hunger = drives[:, IDX["thirst"]], drives[:, IDX["hunger"]]
        p = blank()
        p[:, A("mouth")] = 1.0
        at_mouth = (touch[:, 0] > 0.5) & (chem[:, 0] > 0.3)
        a_suck = np.max(np.stack([chem[:, 3], at_mouth * np.clip(0.5 + np.maximum(hunger, thirst), 0, 1),
                                  chem[:, 5] * (thirst > 0.3)]), 0)
        prop["mouth"], act["mouth"] = p, np.clip(a_suck, 0, 1).astype(np.float32)

        # rooting: a touched cheek turns the head toward it
        cl, cr = T("cheek_l"), T("cheek_r")
        p = blank()
        p[:, A("head_yaw")] = np.where(cl >= cr, 0.85, -0.85)  # + = turn left
        p[:, A("mouth")] = 1.0
        prop["rooting"], act["rooting"] = p, (np.maximum(cl, cr) >= 0.5).astype(np.float32) * (touch[:, 0] < 0.5)

        # palmar grasp
        hl, hr = T("hand_l"), T("hand_r")
        p = blank()
        p[:, A("power_l")] = np.where(hl >= 0.4, 1.0, 0.0)
        p[:, A("power_r")] = np.where(hr >= 0.4, 1.0, 0.0)
        p[:, A("open_l")] = np.where(hl >= 0.4, -1.0, 0.0)
        p[:, A("open_r")] = np.where(hr >= 0.4, -1.0, 0.0)
        prop["grasp"], act["grasp"] = p, (np.maximum(hl, hr) >= 0.4).astype(np.float32)

        # orienting: head and eyes toward the ear that hears it first/louder
        p = blank()
        p[:, A("head_yaw")] = np.clip(head + 0.8 * itd, -1, 1)
        p[:, A("gaze_yaw")] = np.clip(1.5 * itd, -1, 1)
        orient = np.clip((loud - 0.25) * 2.0, 0, 1) * (1 - self.startle_t)
        prop["orienting"], act["orienting"] = p, orient.astype(np.float32)

        # novelty: change in the wide view, left vs right half
        wide = sp.wide_view(obs["vision"])
        k = wide.shape[1] // 8
        small = wide[:, : 8 * k, : 8 * k].reshape(B, 8, k, 8, k, 3).mean(axis=(2, 4, 5)) / 255.0
        p = blank()
        nov = np.zeros(B, np.float32)
        if self.prev_small is not None:
            diff = np.abs(small - self.prev_small)
            left, right = diff[:, :, :4].mean((1, 2)), diff[:, :, 4:].mean((1, 2))
            side = np.clip((left - right) * 20.0, -1, 1)
            p[:, A("head_yaw")] = np.clip(head + 0.5 * side, -1, 1)
            p[:, A("gaze_yaw")] = side
            moving = np.abs(obs["proprio"][:, 6]) + np.abs(obs["proprio"][:, 4])
            nov = np.clip((left + right) * 10.0 - moving, 0, 1) * drives[:, IDX["curiosity"]] * 2
        self.prev_small = small
        prop["novelty"], act["novelty"] = p, np.clip(nov, 0, 1).astype(np.float32)

        # stepping (stub for Stage D): only while held upright with the feet on a surface. Nothing holds
        # the infant upright before Stage D, so the activation is zero.
        self.step_ph = (self.step_ph + 2 * np.pi * 1.0 * dt) % (2 * np.pi)
        p = blank()
        p[:, A("leg_l")] = np.sin(self.step_ph)
        p[:, A("leg_r")] = -np.sin(self.step_ph)
        held_upright = np.zeros(B, np.float32)
        prop["stepping"], act["stepping"] = p, held_upright * (T("feet") > 0.5)

        # babbling
        self.ou += c.babble_theta * (-self.ou) + c.babble_sigma * np.sqrt(c.babble_theta) * \
            self.rng.standard_normal((B, nc)).astype(np.float32)
        prop["babbling"], act["babbling"] = np.tanh(self.ou), np.ones(B, np.float32)

        vocal, sleep = self._discrete(act, drives, intero, hunger, thirst, dmg)
        self.prev_loud = loud.copy()
        self.prev_damage = dmg.copy()
        self.prev_pain = pain.copy()
        for r in self.reflexes:
            if not self.enabled(r):
                act[r] = np.zeros(B, np.float32)
        self.last_activation = act
        return prop, act, vocal, sleep

    def _discrete(self, act: dict[str, np.ndarray], drives: np.ndarray, intero: np.ndarray, hunger: np.ndarray,
                  thirst: np.ndarray, dmg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cry, babble vocalisation and sleep pressure (same for every body)."""
        B, c = self.B, self.cfg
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
        return vocal, sleep

    # ------------------------------------------------------------------
    def blend(self, a_policy: np.ndarray, prop: dict[str, np.ndarray], act: dict[str, np.ndarray]
              ) -> tuple[np.ndarray, np.ndarray]:
        """Blend reflex proposals into policy actions. Returns (actions (B,n_cont), weight (B,n_cont))."""
        B, nc = a_policy.shape[0], self.nc
        num = np.zeros((B, nc), np.float32)
        den = np.zeros((B, nc), np.float32)
        wmax = np.zeros((B, nc), np.float32)
        additive = self.cfg.babbling_mode == "additive"
        for r, dims in self.masks.items():
            if additive and r == "babbling":
                continue
            w = (act[r] * self.beta[r])[:, None]
            m = np.zeros(nc, np.float32)
            m[dims] = 1.0
            num += w * m * prop[r]
            den += w * m
            wmax = np.maximum(wmax, w * m)
        reflex = num / np.maximum(den, 1e-6)
        out = (1 - wmax) * a_policy + wmax * reflex
        if additive and "babbling" in act:  # exploration noise around whatever the policy and reflexes chose
            m = np.zeros(nc, np.float32)
            m[self.masks["babbling"]] = 1.0
            g = (act["babbling"] * self.beta["babbling"] * self.cfg.babble_additive_scale)[:, None]
            out = out + g * m * prop["babbling"]
        return np.clip(out, -1, 1).astype(np.float32), wmax

    def call_when_unsure(self, conf: np.ndarray | None, dt: float) -> np.ndarray:
        """(B,) bool: call the caregiver now because confidence has been low for a while (see module doc)."""
        m = self.metacog
        self.since_call += dt
        if conf is None or m is None or not (self.cfg.enabled and m.enabled and m.call_caregiver):
            return np.zeros(self.B, bool)
        self.low_conf = np.where(np.asarray(conf) < m.call_below, self.low_conf + 1, 0)
        call = (self.low_conf >= m.call_after_steps) & (self.since_call >= m.call_cooldown_s)
        self.since_call = np.where(call, 0.0, self.since_call).astype(np.float32)
        self.low_conf = np.where(call, 0, self.low_conf)
        self.n_calls += int(call.sum())
        return call

    def mean_blend(self) -> float:
        """The headline reflex-integration metric: mean beta over the motor reflexes."""
        return float(np.mean([self.beta[r] for r in self.masks]))

    def reflex_override(self, r: str, prop: dict[str, np.ndarray]) -> tuple[list[int], np.ndarray | None, int]:
        """What reflex r does: (motor dims it sets, their values (B,n_cont) or None, vocal token or -1)."""
        if r == "cry":
            return [], None, 4  # "ma"
        return self.masks[r], prop[r], -1

    def update_competence(self, outcomes: dict[str, np.ndarray] | np.ndarray) -> None:
        """outcomes[r]: per body 1 (learned at least as good as reflex r), 0 (worse), or NaN (r was not
        active, no evidence). A bare array updates every reflex (old interface, used by tests).
        competence_r is an EMA over evaluations where r was active and is held at 0 until
        competence_min_evals evaluations exist. beta_r = max(floor_r, 1 - competence_r)."""
        c = self.cfg
        if not c.inhibition:
            return
        if not isinstance(outcomes, dict):
            outcomes = {r: np.asarray(outcomes, np.float64) for r in self.inhibitable}
        elif not c.per_reflex:  # ablation: pool all evidence into one competence shared by every reflex
            pooled = np.concatenate([np.asarray(v, np.float64).ravel() for v in outcomes.values()] or [np.zeros(0)])
            outcomes = {r: pooled for r in self.inhibitable}
        for r in self.inhibitable:
            o = np.asarray(outcomes.get(r, []), np.float64)
            o = o[np.isfinite(o)]
            for v in o:
                self.evals_r[r] += 1
                self.competence_r[r] += c.competence_ema * (float(v) - self.competence_r[r])
            comp = self.effective_competence(r)
            floor = c.beta_min_safety if r in SAFETY else c.beta_min
            self.beta[r] = max(floor, 1.0 - comp)
        self.competence = float(np.mean([self.effective_competence(r) for r in self.inhibitable]))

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
        self.startle_h[b] = 0
        self.prev_pain[b] = 0
        self.ou[b] = 0
        self.low_conf[b] = 0
        self.since_call[b] = 1e9

    def state_dict(self) -> dict:
        return {"beta": self.beta, "competence": self.competence, "ou": self.ou.tolist(),
                "competence_r": self.competence_r, "evals_r": self.evals_r,
                "prev_loud": self.prev_loud.tolist(), "prev_damage": self.prev_damage.tolist(),
                "startle_t": self.startle_t.tolist(), "startle_h": self.startle_h.tolist(),
                "prev_pain": self.prev_pain.tolist(),
                "step_ph": self.step_ph.tolist(), "low_conf": self.low_conf.tolist(),
                "since_call": self.since_call.tolist(), "n_calls": self.n_calls,
                "prev_small": None if self.prev_small is None else self.prev_small.tolist()}

    def load_state_dict(self, d: dict) -> None:
        self.beta = dict(d["beta"])
        self.competence = float(d["competence"])
        self.ou = np.asarray(d["ou"], np.float32)
        if "competence_r" in d:
            self.competence_r.update({k: float(v) for k, v in d["competence_r"].items()})
            self.evals_r.update({k: int(v) for k, v in d["evals_r"].items()})
        # absent in old checkpoints
        for k in ("prev_loud", "prev_damage", "startle_t", "startle_h", "prev_pain", "step_ph"):
            if k in d:
                setattr(self, k, np.asarray(d[k], np.float32))
        if "low_conf" in d:
            self.low_conf = np.asarray(d["low_conf"], np.int64)
            self.since_call = np.asarray(d["since_call"], np.float32)
            self.n_calls = int(d.get("n_calls", 0))
        if d.get("prev_small") is not None:
            self.prev_small = np.asarray(d["prev_small"], np.float64)
