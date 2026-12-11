"""Stage B (and a simple Stage C) body: an infant-proportioned human, seated or lying.

The body is described by bridge/bodies/infant.json (joints and limits, finger synergies, geometry,
observation fields, action labels). This module is its kinematic simulation inside simworld.

Physics (DECISIONS D-038): kinematic chains with first-order, rate-limited joint dynamics and hard
joint limits, integrated exactly (q += (q* - q)(1 - e^{-dt/tau})), so the body is stable at any time
step. Balance is a centre-of-mass test: a sitting infant that leans or reaches too far topples to
lying (supine or prone), feels mild pain scaled by the impact, and takes a small damage that heals.
Falls never cause permanent damage. No rigid-body engine is used; MuJoCo stays an option for
Stages D/E.

Body frame: x forward, y left, z up. The base (hips) sits at `pos` facing `heading`. Trunk pitch:
0 upright (sitting), -pi/2 lying on the back (supine), +pi/2 lying on the front (prone).

Stage C (unlocked by brain/stages.py after the reach-and-grasp benchmark passes): the `roll` action
held for 1.5 s rolls supine <-> prone; while prone, `crawl` sets the amplitude of an innate
rhythmic pattern (a central pattern generator alternating the limbs) and the base moves forward at
a speed set by the amplitude and how fatigued the muscles are; `crawl_turn` steers.
Stages D (standing, walking with a support harness) and E (skills, tools) are TODO.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bridge.schema import Action, load_body

from . import audio
from .caregiver import word_tokens
from .layout import BED, DEEP, HOT, Obj
from .render import Renderer
from .world import World, _move

SKIN = (235, 190, 160)
HIP_H = 0.08  # hip height above the floor
TRUNK = 0.24  # hip to shoulder line
NECK = 0.13  # shoulder line to eye level
POSTURE_PITCH = {"sit": 0.0, "supine": -1.45, "prone": 1.45}
LEAN_MAX = 0.8  # rad of trunk pitch the lean action reaches while sitting
CPG_HZ = 0.8  # crawling rhythm at full drive
TOY_KINDS = {"rattle": (0.035, 0.12, (250, 120, 40), "bobo"), "ring": (0.05, 0.06, (60, 170, 240), "lala")}


def _rot(yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """forward and left unit vectors (2D) for a yaw."""
    f = np.array([np.cos(yaw), np.sin(yaw)])
    return f, np.array([-f[1], f[0]])


class InfantWorld(World):
    """The simworld world with the infant body (bridge/bodies/infant.json) instead of Stage A's."""

    def __init__(self, cfg: Any | None = None, physiology: Any | None = None):
        super().__init__(cfg, physiology)
        self.spec = load_body("infant")
        raw = self.spec.raw
        self.bc = self.cfg.body
        self.geo = raw["geometry"]
        self.jnames: list[str] = list(raw["joints"])
        self.J = {n: i for i, n in enumerate(self.jnames)}
        lim = np.array([raw["joints"][n] for n in self.jnames], np.float64)
        self.lo, self.hi, self.rest = lim[:, 0], lim[:, 1], lim[:, 2]
        self.vel_idx = np.array([self.J[n] for n in raw["vel_joints"]])
        syn = raw["synergies"]
        self.fingers = syn["fingers"]
        self.syn = {k: np.array([syn[k][f] for f in self.fingers], np.float64).reshape(-1)
                    for k in ("power", "pinch", "open")}
        self.finger_idx = [np.array([self.J[f"{h}_{f}_{j}"] for f in self.fingers for j in ("base", "tip")])
                           for h in ("l", "r")]
        self.effort_idx = np.array([i for i, n in enumerate(self.jnames)
                                    if not n.startswith(("eye", "lid", "l_", "r_"))])
        self.A = {n: i for i, n in enumerate(self.spec.cont_labels)}
        S = self.cfg.image_size
        self.r_fovea = Renderer(S, self.bc.fovea_fov_deg)
        self.ds = max(1, int(self.bc.periph_downsample))
        self.r_periph = Renderer(max(4, S // self.ds), self.bc.periph_fov_deg)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int = 0) -> dict[str, Any]:
        self._booting = True  # World.reset ends with an observation; the body does not exist yet
        super().reset(seed)
        self._booting = False
        self._reset_body()
        self.stage = self.bc.stage
        self.feed_timer = self.bc.caregiver_feed_every_s
        self.offer: int | None = None  # milk the caregiver holds at the infant's cheek (or mouth)
        self.offer_t = 0.0
        self._milk_oid: int | None = None  # one milk object, reused for every offer
        self._sit_up_wanted = False
        # a play mat: two small toys within reach
        for _k, (kind, side) in enumerate((("rattle", 1.0), ("ring", -1.0))):
            r, h, c, name = TOY_KINDS[kind]
            self.objs.append(Obj(len(self.objs), kind, self._reach_point(0.2, 0.1 * side), r, h, c,
                                 movable=True, graspable=True, name=name))
        if self.caregiver is not None:
            self.caregiver.give_pos = self._reach_point(0.2, 0.0)
        return self._observe()

    def _reset_body(self) -> None:
        self.posture = self.bc.posture
        self.q = self.rest.copy()
        self.q[self.J["trunk_pitch"]] = POSTURE_PITCH[self.posture]
        self.dq = np.zeros_like(self.q)
        self.push_q = np.zeros_like(self.q)  # pending external joint displacement ("push" command)
        self.closure = np.zeros(2)
        self.pinch = np.zeros(2)
        self.held = [None, None]
        self.arousal, self.heart_ph, self.breath_ph = 0.2, 0.0, 0.0
        self.stomach, self.fatigue, self.breath = 0.3, 0.0, 1.0
        self.pain = 0.0
        self.lying_t, self.roll_t, self.cpg_ph = 0.0, 0.0, 0.0
        self.base_v = np.zeros(2)
        self.base_acc = np.zeros(2)
        self.hr, self.br = 120.0, 35.0
        self.jolt = np.zeros(2)
        self.exertion = 0.0
        self.prev_head = self._head_angles()
        self.omega = np.zeros(3)
        self._touch = np.zeros(16, np.float32)
        self._touch[5] = 0.3
        self.loud_prev = 0.0
        self.hands = [self.hand_pos3(0), self.hand_pos3(1)]

    # ------------------------------------------------------------------ geometry
    def _up_axis(self) -> tuple[float, float]:
        """(forward, up) components of the trunk axis for the current trunk pitch."""
        th = self.q[self.J["trunk_pitch"]]
        return float(np.sin(th)), float(np.cos(th))

    def shoulder_center3(self) -> np.ndarray:
        f, _ = _rot(self.heading)
        a_f, a_u = self._up_axis()
        xy = self.pos + f * TRUNK * a_f
        return np.array([xy[0], xy[1], HIP_H + TRUNK * a_u])

    def head_center3(self) -> np.ndarray:
        f, _ = _rot(self.heading)
        a_f, a_u = self._up_axis()
        xy = self.pos + f * (TRUNK + NECK) * a_f
        return np.array([xy[0], xy[1], max(self.geo["eye_h_lying"], HIP_H + (TRUNK + NECK) * a_u)])

    def _head_angles(self) -> np.ndarray:
        """(yaw, pitch, roll) of the head in the world. Pitch + = looking up."""
        J = self.J
        yaw = self.heading + self.q[J["head_yaw"]]
        pitch = self.q[J["head_pitch"]] - self.q[J["trunk_pitch"]]
        return np.array([yaw, pitch, self.q[J["trunk_roll"]]])

    def hand_pos3(self, i: int) -> np.ndarray:
        """Palm centre of hand i (0 left, 1 right) in world coordinates."""
        J, g = self.J, self.geo
        side = "l" if i == 0 else "r"
        s = 1.0 if i == 0 else -1.0
        f, lft = _rot(self.heading)
        sc = self.shoulder_center3()
        sh = sc + np.array([*(lft * s * g["shoulder_lat"]), 0.0])
        psi, phi = self.q[J[f"shoulder_{side}_yaw"]], self.q[J[f"shoulder_{side}_pitch"]]
        eps = self.q[J[f"elbow_{side}"]]
        l1, l2 = g["upper_arm"], g["forearm"]
        d = float(np.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * np.cos(eps))) + g["hand"]
        delta = float(np.arctan2(l2 * np.sin(eps), l1 + l2 * np.cos(eps)))  # elbow bend lifts the hand
        el = phi + delta - self.q[J["trunk_pitch"]]
        az = self.heading + s * psi
        p = sh + d * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        p[2] = max(p[2], 0.02)  # the floor stops the hand
        return p

    def mouth_pos3(self) -> np.ndarray:
        yaw, pitch, _ = self._head_angles()
        f, _ = _rot(yaw)
        hc = self.head_center3()
        fw = np.array([*(f * np.cos(pitch)), np.sin(pitch)])
        return hc + self.geo["mouth_fwd"] * fw - np.array([0, 0, self.geo["mouth_drop"]])

    def cheek_pos3(self, i: int) -> np.ndarray:
        yaw = self._head_angles()[0]
        _, lft = _rot(yaw)
        return self.head_center3() + np.array([*(lft * (0.05 if i == 0 else -0.05)), -0.03])

    def foot_pos(self, i: int) -> np.ndarray:
        J = self.J
        side = "l" if i == 0 else "r"
        f, lft = _rot(self.heading)
        flex = (self.q[J[f"hip_{side}"]] + self.q[J[f"knee_{side}"]]) / 3.8
        along = (self.geo["thigh"] + self.geo["shin"]) * (1.0 - 0.6 * flex)
        sgn = -1.0 if self.posture == "prone" else 1.0  # legs trail behind a prone body
        return self.pos + f * along * sgn + lft * (0.06 if i == 0 else -0.06)

    def _reach_point(self, dist: float, lat: float) -> np.ndarray:
        f, lft = _rot(self.heading)
        return self.pos + f * dist + lft * lat

    def forward(self) -> np.ndarray:  # used by the Stage A helpers (smell gradients etc.)
        return _rot(self._head_angles()[0])[0]

    def mouth_pos(self) -> np.ndarray:
        return self.mouth_pos3()[:2]

    def hand_pos(self, i: int) -> np.ndarray:
        return self.hand_pos3(i)[:2]

    # ------------------------------------------------------------------ step
    def step(self, action: Action) -> dict[str, Any]:
        a = action.clipped()
        dt = self.cfg.dt
        self.events, self.pending_events = self.pending_events, []
        self._last_sounds = self.sounds_now
        self.sounds_now = []
        self.terminal = False
        if not self.alive:
            self.t += dt
            self.step_i += 1
            return self._observe()
        c = np.asarray(a.cont, np.float64)
        if c.shape[0] != len(self.A):
            raise ValueError(f"infant body expects {len(self.A)} continuous actions, got {c.shape[0]}")
        for lbl in self.spec.locked:
            if self.spec.locked[lbl] > self.stage:
                c[self.A[lbl]] = 0.0  # not unlocked yet: the body cannot do it
        pain_in, damage_in = 0.0, 0.0

        # --- sleep
        if self.asleep:
            self.sleep_t += dt
            loud_wake = any(s.loud >= 2.5 and (s.pos is None or np.hypot(*(s.pos - self.pos)) < 3.0)
                            for s in self._last_sounds)
            if (a.sleep == 0 and self.sleep_t >= self.phys.min_sleep_s) or self.damage > 0.5 or loud_wake \
                    or (self.sleep_pressure <= 0.01 and self.sleep_t >= self.phys.min_sleep_s):
                self.asleep = False
                self.events.append({"type": "woke", "slept_s": self.sleep_t})
        elif a.sleep == 1 and self.sleep_pressure >= self.phys.min_sleep_pressure_to_sleep:
            self.asleep = True
            self.sleep_t = 0.0
            if self.posture == "sit":
                self.posture = "supine"  # lies down to sleep
            self.events.append({"type": "fell_asleep", "on_bed": self.material(self.pos) == BED})
        vocal_tok = a.vocal
        if self.asleep:
            c[:] = 0.0
            c[self.A["lids"]] = 1.0
            for k in ("power_l", "power_r", "pinch_l", "pinch_r", "open_l", "open_r", "mouth", "crawl", "roll"):
                c[self.A[k]] = -1.0 if k.startswith(("power", "pinch", "open")) else 0.0
            vocal_tok = 0

        # --- joint targets from the action
        qt = self._targets(c)
        # --- posture: lean while sitting, rolling (Stage C), crawling pattern (Stage C)
        fell = self._posture(c, qt, dt)
        if fell is not None:
            pain_in = max(pain_in, self.bc.fall_pain * fell)
            damage_in += self.bc.fall_damage * fell
        # --- first-order, rate-limited joint dynamics (exact for any dt)
        q0 = self.q.copy()
        vmax = self.bc.joint_max_speed * (1.0 - 0.6 * self.fatigue)
        step = (qt - self.q) * (1.0 - np.exp(-dt / self.bc.joint_tau))
        step = np.clip(step, -vmax * dt, vmax * dt)
        tp = self.J["trunk_pitch"]
        if fell is not None:
            step[tp] = qt[tp] - self.q[tp]  # a fall is fast
        self.q = np.clip(self.q + step + self.push_q, self.lo, self.hi)  # push_q: external shove (tests)
        self.push_q[:] = 0.0
        self.dq = (self.q - q0) / dt
        self.exertion = float(np.abs(self.q - q0)[self.effort_idx].sum())
        self.fatigue = float(np.clip(self.fatigue + self.bc.fatigue_rate * self.exertion
                                     - self.bc.fatigue_recovery * dt * (2.0 if self.asleep else 1.0)
                                     * (1.0 if self.exertion < 0.05 else 0.3), 0, 1))
        hc = [self.finger_idx[0], self.finger_idx[1]]
        self.closure = np.array([float(self.q[ix].mean() / 1.6) for ix in hc])
        self.pinch = np.array([float(self.q[ix[:4]].mean() / 1.6) for ix in hc])
        # --- base motion (Stage C crawling)
        self._base_motion(c, dt)
        # --- vestibular: head angular velocity
        ang = self._head_angles()
        dang = ang - self.prev_head
        dang[0] = (dang[0] + np.pi) % (2 * np.pi) - np.pi
        self.omega = dang / dt
        self.prev_head = ang

        # --- hands: contact, grasp, release
        self.hands = [self.hand_pos3(0), self.hand_pos3(1)]
        palm, finger = self._hands(dt)
        # --- mouth and face
        mouth_t, cheeks, face = self._mouth(c, dt)

        self._object_physics(dt)

        # --- voice: each syllable costs breath
        if vocal_tok > 0 and self.bc.senses.voice_breath:
            if self.breath >= self.bc.breath_cost:
                self.breath -= self.bc.breath_cost
            else:
                self.events.append({"type": "out_of_breath"})
                vocal_tok = 0
        cried = vocal_tok > 0
        if cried:
            self.last_vocal_t = self.t
            self.sounds_now += audio.syllable_sound([vocal_tok], None, 1.4, "self")
            self.events.append({"type": "vocal", "token": vocal_tok})
        care_touch = self._caregiver(cried, vocal_tok, dt)
        self._weather_and_ambient(dt)

        # --- physiology
        m = self.material(self.pos)
        if m == HOT:
            damage_in += 0.25 * dt
            pain_in = max(pain_in, 0.8)
            if self.rng.random() < 0.3:
                self.events.append({"type": "hurt", "cause": "hot"})
        self._physiology(dt, m, damage_in, cried, care_touch)
        self.pain = max(self.pain * float(np.exp(-dt / 1.0)), pain_in)
        self._regrow(dt)

        # --- touch
        f, _ = _rot(self.heading)
        on_floor = 0.3 if m != DEEP else 0.0
        back = 0.6 if self.posture == "supine" else 0.0
        front = 0.6 if self.posture == "prone" else 0.0
        if fell is not None:
            if self.posture == "supine":
                back = 1.0
            else:
                front = 1.0
                face = max(face, 0.8)
        feet = [on_floor + 0.4 * self._near_obj(self.foot_pos(i), 0.08) for i in (0, 1)]
        t = np.zeros(16, np.float32)
        t[:7] = [mouth_t, palm[0], palm[1], max(front, 0.8 if care_touch else 0.0),
                 max(back, 0.5 if care_touch else 0.0), max(feet), 1.0 if care_touch else 0.0]
        t[7:16] = [finger[0], finger[1], cheeks[0], cheeks[1], face, feet[0], feet[1], self.pain,
                   float(np.clip(0.5 + (self.ambient_temp() - 0.5) * 0.8 + (0.1 if care_touch else 0.0), 0, 1))]
        self._touch = np.clip(t, 0, 1)
        self._check_death(dt)
        self.t += dt
        self.step_i += 1
        return self._observe()

    def _targets(self, c: np.ndarray) -> np.ndarray:
        J, A = self.J, self.A

        def lin(x: float, j: str) -> float:
            k = J[j]
            return float(self.lo[k] + (x + 1.0) * 0.5 * (self.hi[k] - self.lo[k]))

        qt = self.q.copy()
        qt[J["head_yaw"]] = lin(c[A["head_yaw"]], "head_yaw")
        qt[J["head_pitch"]] = lin(c[A["head_pitch"]], "head_pitch")
        gaze, verg = c[A["gaze_yaw"]] * 0.6, (c[A["vergence"]] + 1.0) * 0.5 * 0.3
        qt[J["eye_l_yaw"]], qt[J["eye_r_yaw"]] = gaze - verg, gaze + verg
        qt[J["eye_l_pitch"]] = qt[J["eye_r_pitch"]] = c[A["gaze_pitch"]] * 0.5
        qt[J["lid_l"]] = qt[J["lid_r"]] = max(0.0, float(c[A["lids"]]))
        for side in ("l", "r"):
            qt[J[f"shoulder_{side}_yaw"]] = lin(c[A[f"arm_{side}_yaw"]], f"shoulder_{side}_yaw")
            qt[J[f"shoulder_{side}_pitch"]] = lin(c[A[f"arm_{side}_pitch"]], f"shoulder_{side}_pitch")
            qt[J[f"elbow_{side}"]] = lin(c[A[f"arm_{side}_elbow"]], f"elbow_{side}")
            qt[J[f"wrist_{side}"]] = lin(c[A[f"wrist_{side}"]], f"wrist_{side}")
            syn = 0.5 + 1.1 * (max(0.0, c[A[f"power_{side}"]]) * self.syn["power"]
                               + max(0.0, c[A[f"pinch_{side}"]]) * self.syn["pinch"]
                               + max(0.0, c[A[f"open_{side}"]]) * self.syn["open"])
            qt[self.finger_idx[0 if side == "l" else 1]] = syn
            leg = c[A[f"leg_{side}"]]
            qt[J[f"hip_{side}"]] = lin(leg, f"hip_{side}")
            qt[J[f"knee_{side}"]] = lin(leg, f"knee_{side}")
        return np.clip(qt, self.lo, self.hi)

    def _posture(self, c: np.ndarray, qt: np.ndarray, dt: float) -> float | None:
        """Sets trunk targets; returns the impact (0..1) if the infant fell over this step."""
        J, A = self.J, self.A
        tp, tr = J["trunk_pitch"], J["trunk_roll"]
        qt[tr] = 0.0
        if self.posture == "sit":
            qt[tp] = float(c[A["lean"]]) * LEAN_MAX
            if self.bc.falls and not self.asleep:
                # centre of mass over the base: trunk lean plus the arms' reach
                f, lft = _rot(self.heading)
                arms = [self.hand_pos3(i)[:2] - self.pos for i in (0, 1)]
                fwd = 0.6 * np.sin(self.q[tp]) + 0.15 * np.mean([float(np.dot(v, f)) for v in arms]) / 0.3
                lat = 0.15 * sum(float(np.dot(v, lft)) for v in arms) / 0.3
                tip = float(np.hypot(fwd, lat))
                if tip > self.bc.balance_margin:
                    impact = float(np.clip(0.4 + (tip - self.bc.balance_margin) / 0.3, 0.4, 1.0))
                    self.posture = "prone" if fwd > 0.25 else "supine"
                    qt[tp] = POSTURE_PITCH[self.posture]
                    self.jolt = np.array([1.0 if self.posture == "prone" else -1.0, np.sign(lat)])
                    self.events.append({"type": "fell", "to": self.posture, "impact": impact})
                    self.sounds_now.append(audio.Sound(self.pos.copy(), 0.8, audio.NOISE_SIGS["thump"], "fall"))
                    self.arousal = min(1.0, self.arousal + 0.6 * impact)
                    return impact
        else:
            qt[tp] = POSTURE_PITCH[self.posture] + (0.4 if self.posture == "prone" else 0.0) * max(0.0, c[A["crawl"]])
            r = float(c[A["roll"]])
            self.roll_t = self.roll_t + dt if abs(r) > 0.6 and not self.asleep else 0.0
            qt[tr] = np.sign(r) * min(1.0, self.roll_t / 1.5) * 1.5
            if self.roll_t >= 1.5:  # Stage C: rolled over
                self.posture = "prone" if self.posture == "supine" else "supine"
                self.q[tp] = POSTURE_PITCH[self.posture]
                self.roll_t = 0.0
                self.events.append({"type": "rolled", "to": self.posture})
        self.jolt = self.jolt * 0.0
        return None

    def _base_motion(self, c: np.ndarray, dt: float) -> None:
        A = self.A
        drive = max(0.0, float(c[A["crawl"]])) if (self.posture == "prone" and not self.asleep) else 0.0
        prev = self.base_v.copy()
        if drive > 0.05:
            self.cpg_ph = (self.cpg_ph + 2 * np.pi * CPG_HZ * drive * dt) % (2 * np.pi)
            # the rhythm alternates the limbs; it overrides the arm and leg targets while it runs
            osc = np.sin(self.cpg_ph)
            J = self.J
            for side, sgn in (("l", 1.0), ("r", -1.0)):
                k = J[f"shoulder_{side}_pitch"]
                self.q[k] = np.clip(-0.6 + 0.4 * sgn * osc, self.lo[k], self.hi[k])
                self.q[J[f"hip_{side}"]] = np.clip(0.8 - 0.5 * sgn * osc, 0.0, 1.6)
            speed = self.bc.crawl_speed * drive * (1.0 - 0.7 * self.fatigue)
            turn = 0.6 * float(c[A["crawl_turn"]]) * drive * dt
            self.heading = float((self.heading + turn + np.pi) % (2 * np.pi) - np.pi)
            f, _ = _rot(self.heading)
            v = f * speed
            newp, v, hit = _move(self.pos, v, dt, self.geo["body_r"], self.layout.walls)
            self.pos = np.clip(newp, 0.3, self.layout.size - 0.3)
            self.base_v = v
            self.exertion += 0.5 * drive
            if hit:
                self.pain = max(self.pain, 0.2)
        else:
            self.base_v = np.zeros(2)
        self.base_acc = (self.base_v - prev) / dt
        if self.caregiver is not None:
            self.caregiver.give_pos = self._reach_point(0.2, 0.0)

    def _near_obj(self, p: np.ndarray, r: float) -> float:
        for o in self.objs:
            if not o.hidden and o.held_by is None and o.kind not in ("bush",) and \
                    np.hypot(*(o.pos - p[:2])) < r + o.radius:
                return 1.0
        return 0.0

    def _contact(self, p: np.ndarray, o: Obj, slack: float = 0.04) -> bool:
        return (not o.hidden and o.held_by is None and o.y_base - slack <= p[2] <= o.y_base + o.height + slack
                and float(np.hypot(*(o.pos - p[:2]))) <= o.radius + slack)

    def _hands(self, dt: float) -> tuple[list[float], list[float]]:
        palm, finger = [0.0, 0.0], [0.0, 0.0]
        for i in (0, 1):
            hp = self.hands[i]
            if (hid := self.held[i]) is not None:
                o = self.objs[hid]
                if max(self.closure[i], self.pinch[i]) < 0.35:  # let go
                    o.held_by = None
                    o.pos = hp[:2].copy()
                    o.y_base = 0.0
                    o.vel = self.base_v.copy()
                    self.held[i] = None
                    self.events.append({"type": "released", "oid": o.oid, "kind": o.kind, "speed": 0.0,
                                        "height": float(hp[2])})
                    if hp[2] > 0.25:
                        self.sounds_now.append(audio.Sound(o.pos.copy(), 0.8, audio.NOISE_SIGS["thump"], "drop"))
                else:
                    o.pos = hp[:2].copy()
                    o.y_base = max(0.0, float(hp[2]) - o.height / 2)
                    palm[i], finger[i] = 1.0, float(max(self.closure[i], self.pinch[i]))
                    continue
            cand = [o for o in self.objs if o.graspable and self._contact(hp, o)]
            if not cand:
                # the other hand or the own face: self-touch
                if float(np.linalg.norm(hp - self.hands[1 - i])) < 0.06:
                    palm[i] = 0.3
                continue
            o = min(cand, key=lambda o: float(np.hypot(*(o.pos - hp[:2]))))
            palm[i] = 0.5
            finger[i] = float(max(self.closure[i], self.pinch[i]))
            power = self.closure[i] >= 0.6 and o.radius <= 0.16
            pinch = self.pinch[i] >= 0.6 and o.radius <= 0.06
            if power or pinch:
                o.held_by = "hand_l" if i == 0 else "hand_r"
                o.bush = None
                self.held[i] = o.oid
                palm[i] = 1.0
                self.events.append({"type": "grasped", "oid": o.oid, "kind": o.kind,
                                    "grip": "power" if power else "pinch", "hand": i})
        return palm, finger

    def _mouth(self, c: np.ndarray, dt: float) -> tuple[float, list[float], float]:
        self.taste *= 0.5
        mp = self.mouth_pos3()
        suck = c[self.A["mouth"]] > 0.5 and not self.asleep
        mouth_t = 0.0
        cheeks = [0.0, 0.0]
        face = 0.0
        near = []
        for o in self.objs:
            if o.hidden:
                continue
            d = float(np.hypot(*(o.pos - mp[:2])))
            in_hand = o.held_by in ("hand_l", "hand_r")
            if (o.held_by is None or in_hand or o.held_by == "caregiver_offer") and \
                    d < o.radius + 0.03 and o.y_base - 0.04 <= mp[2] <= o.y_base + o.height + 0.04:
                near.append(o)
        if near:
            mouth_t = 0.6
            o = near[0]
            if suck and o.edible:
                self._consume(o)
                mouth_t = 1.0
            elif suck:
                self.taste[3] = 0.5  # mouthing a toy
                if self.events and self.events[-1].get("type") != "mouthing":
                    self.events.append({"type": "mouthing", "kind": o.kind})
        elif suck:
            self.taste[3] = 0.5
        for i in (0, 1):  # hand to mouth, hands on the face
            if float(np.linalg.norm(self.hands[i] - mp)) < 0.05:
                mouth_t = max(mouth_t, 0.4)
            for k in (0, 1):
                if float(np.linalg.norm(self.hands[i] - self.cheek_pos3(k))) < 0.05:
                    cheeks[k] = max(cheeks[k], 0.4)
        if self.offer is not None:
            o = self.objs[self.offer]
            for k in (0, 1):
                if float(np.linalg.norm(np.array([*o.pos, o.y_base + o.height / 2]) - self.cheek_pos3(k))) < 0.06:
                    cheeks[k] = max(cheeks[k], 0.7)
        return mouth_t, cheeks, face

    def _consume(self, o: Obj) -> None:
        for i in (0, 1):
            if self.held[i] == o.oid:
                self.held[i] = None
        if self.offer == o.oid:
            self.offer = None
        o.hidden = True
        o.held_by = None
        if o.taste == "sweet":
            self.stomach = min(1.0, self.stomach + 0.3)
            self.hydration = min(1.0, self.hydration + (self.bc.milk_hydration if o.kind == "milk" else 0.03))
            self.taste[0] = 1.0
            if o.kind == "milk":
                self.taste[2] = 1.0
            self.events.append({"type": "ate", "kind": o.kind, "oid": o.oid})
        else:
            self.taste[1] = 1.0
            self.damage = min(1.0, self.damage + 0.1)
            self.events.append({"type": "ate_bitter", "kind": o.kind, "oid": o.oid})

    def _caregiver(self, cried: bool, vocal_tok: int, dt: float) -> bool:
        cg = self.caregiver
        if cg is None:
            return False
        hungry = min(self.energy, self.hydration)
        # proactive feeding: a hungry or thirsty infant is offered milk now and then
        self.feed_timer -= dt
        cg.pocket_fruit = max(cg.pocket_fruit, 1)  # milk is the caregiver's own; it never runs out
        if self.feed_timer <= 0 and not self.asleep and hungry < self.bc.caregiver_feed_below \
                and cg.mode == "idle" and not cg.human:
            cg.mode = "approach"
            self.feed_timer = self.bc.caregiver_feed_every_s
        lying = self.posture != "sit" and not self.asleep
        self.lying_t = self.lying_t + dt if lying else 0.0
        if lying and self.lying_t > self.bc.caregiver_sit_up_s and (self.stage == "B" or cried) \
                and cg.mode == "idle" and not cg.human:
            self._sit_up_wanted = True
            cg.mode = "approach"
        ev = cg.step(dt, self.pos, self.t - self.last_vocal_t < 2.0 and cried, hungry,
                     not self.asleep, self.objs, self.rng)
        for e in ev:
            if e["type"] == "caregiver_feeds":
                at_mouth = hungry < self.bc.caregiver_mouth_feed_below
                self._offer_milk(cg.pos, at_mouth)
                e = e | {"how": "holds milk to the mouth" if at_mouth else "offers milk at the cheek"}
            self.events.append(e)
        if cried:
            cg.mirror(vocal_tok, self.rng)
        if cg.holding is not None:
            o = self.objs[cg.holding]
            f = np.array([np.cos(cg.heading), np.sin(cg.heading)])
            o.pos = cg.pos + f * 0.45
            o.y_base = 0.7
        if self.offer is not None:
            self.offer_t -= dt
            if self.offer_t <= 0:
                self.objs[self.offer].hidden = True
                self.offer = None
                self.feed_timer = min(self.feed_timer, self.bc.caregiver_retry_s)  # not taken: try again soon
                self.events.append({"type": "offer_withdrawn"})
        if cg.say_queue:
            tok = cg.say_queue.pop(0)
            self.sounds_now += audio.syllable_sound([tok], cg.pos.copy(), 2.0, "caregiver")
            self.events.append({"type": "caregiver_says", "token": tok})
        if cg.touching and self._sit_up_wanted:
            self._sit_up_wanted = False
            self.posture = "sit"
            self.q[self.J["trunk_pitch"]] = 0.0  # placed upright, not left to topple again
            self.q[self.J["trunk_roll"]] = 0.0
            self.events.append({"type": "caregiver_sits_up"})
        if cg.touching:
            self.events.append({"type": "caregiver_touch"})
        if float(np.hypot(*(cg.pos - self.pos))) > 0.1 and self.rng.random() < 0.1 and cg.mode != "idle":
            self.sounds_now.append(audio.Sound(cg.pos.copy(), 0.6, audio.NOISE_SIGS["steps"], "steps"))
        return bool(cg.touching)

    def _offer_milk(self, cg_pos: np.ndarray, at_mouth: bool = False) -> None:
        """The caregiver holds milk at the infant's cheek on its own side for a few seconds: rooting
        (turn toward the touch) and sucking get it. A very hungry or thirsty infant gets it held to
        the mouth, where the suck reflex alone takes it."""
        if self.offer is not None:
            self.objs[self.offer].hidden = True
        f, lft = _rot(self.heading)
        side = 0 if float(np.dot(cg_pos - self.pos, lft)) >= 0 else 1
        if at_mouth:
            m = self.mouth_pos3()
            p, y = m[:2].copy(), float(m[2]) - 0.03
        else:
            hc = self.head_center3()
            p, y = hc[:2] + f * 0.04 + lft * (0.06 if side == 0 else -0.06), float(hc[2]) - 0.06
        if self._milk_oid is None:
            self._milk_oid = len(self.objs)
            self.objs.append(Obj(self._milk_oid, "milk", p, 0.025, 0.06, (250, 250, 245), y_base=y,
                                 edible=True, taste="sweet", name="mama"))
        o = self.objs[self._milk_oid]
        o.pos, o.y_base, o.hidden, o.held_by = np.asarray(p, np.float64), y, False, "caregiver_offer"
        self.offer, self.offer_t = o.oid, 6.0
        self.say(word_tokens("mama"))

    def say(self, tokens: list[int]) -> None:
        if self.caregiver is not None:
            self.caregiver.say(tokens)

    def _physiology(self, dt: float, m: int, damage_in: float, cried: bool, care_touch: bool) -> None:
        p, bc = self.phys, self.bc
        burn = 0.5 if self.asleep else 0.8 + 0.4 * min(1.0, self.exertion)
        self.energy -= p.energy_decay * burn * dt
        self.hydration -= p.hydration_decay * burn * dt
        digest = min(self.stomach, dt / bc.stomach_empty_s)
        self.stomach -= digest
        self.energy += digest * 0.8
        if self.asleep:
            self.sleep_pressure -= p.sleep_pressure_fall * (p.bed_sleep_bonus if m == BED else 1.0) * dt
        else:
            self.sleep_pressure += p.sleep_pressure_rise * dt
        amb = self.ambient_temp()
        self.body_temp += (amb - self.body_temp) * p.temp_rate * dt * (4.0 if m in (HOT, DEEP) else 1.0)
        if self.body_temp > 0.85 or self.body_temp < 0.15:
            damage_in += 0.02 * dt
        if self.energy <= 0 or self.hydration <= 0:
            damage_in += 0.01 * dt
            self._starve_t += dt
        else:
            self._starve_t = 0.0
        self.damage += damage_in - p.damage_heal * dt * self.damage
        self.energy, self.hydration = float(np.clip(self.energy, 0, 1)), float(np.clip(self.hydration, 0, 1))
        self.body_temp = float(np.clip(self.body_temp, 0, 1))
        self.damage = float(np.clip(self.damage, 0, 1))
        self.sleep_pressure = float(np.clip(self.sleep_pressure, 0, 1))
        # autonomic arousal: pain, sudden loud sounds, crying and effort raise it; gentle touch and
        # sleep calm it. Heartbeat and breathing follow it.
        loud = max([s.loud / (1.0 + (0.0 if s.pos is None else float(np.hypot(*(s.pos - self.pos)))))
                    for s in self.sounds_now if s.source != "self"] + [0.0])
        onset = max(0.0, loud - self.loud_prev - 0.5)
        self.loud_prev = loud
        tau = bc.arousal_tau / (3.0 if care_touch else 1.0) / (2.0 if self.asleep else 1.0)
        rise = 0.8 * max(0.0, self.pain - 0.1) * dt + 0.3 * min(onset, 1.0) + (0.25 * dt if cried else 0.0) \
            + 0.05 * min(1.0, self.exertion) * dt
        self.arousal = float(np.clip(self.arousal - self.arousal / tau * dt + rise, 0.0, 1.0))
        hr = 110.0 + 70.0 * self.arousal + 10.0 * min(1.0, self.exertion) - (15.0 if self.asleep else 0.0)
        br = 30.0 + 30.0 * self.arousal + 10.0 * min(1.0, self.exertion) - (8.0 if self.asleep else 0.0)
        self.hr, self.br = hr, br
        self.heart_ph = (self.heart_ph + 2 * np.pi * hr / 60.0 * dt) % (2 * np.pi)
        self.breath_ph = (self.breath_ph + 2 * np.pi * br / 60.0 * dt) % (2 * np.pi)
        self.breath = float(np.clip(self.breath + bc.breath_refill * (br / 30.0) * dt, 0.0, 1.0))

    # ------------------------------------------------------------------ observation
    def _views(self) -> tuple[np.ndarray, np.ndarray]:
        S, ds = self.cfg.image_size, self.ds
        sn = self.bc.senses
        vis = np.zeros((4, S, S, 3), np.uint8)
        dep = np.ones((4, S, S), np.float16)
        if self.asleep or not self.alive:
            return vis, dep
        yaw, pitch, _ = self._head_angles()
        hc = self.head_center3()
        _, lft = _rot(yaw)
        extra = (self.caregiver.body_parts() if self.caregiver is not None else []) + [
            Obj(-10 - i, "hand", self.hands[i][:2].copy(), 0.025, 0.05, SKIN, y_base=float(self.hands[i][2]) - 0.025)
            for i in (0, 1)]
        light, sky = self.light(), self.sky_rgb()
        for e, (side, lid) in enumerate((("l", "lid_l"), ("r", "lid_r"))):
            if self.q[self.J[lid]] > 0.8 or (e == 1 and not sn.stereo):
                continue  # a shut eye (or the ablated right eye) sees nothing
            pos = hc[:2] + lft * (self.geo["ipd"] / 2 if e == 0 else -self.geo["ipd"] / 2)
            ey = yaw + self.q[self.J[f"eye_{side}_yaw"]]
            ep = float(np.clip(pitch + self.q[self.J[f"eye_{side}_pitch"]], -1.3, 1.3))
            if sn.foveation:
                vis[e], dep[e] = self.r_fovea.render(self.layout, self.objs, pos, ey, ep, light, sky, extra,
                                                     eye_h=float(hc[2]))
            pv, pd = self.r_periph.render(self.layout, self.objs, pos, ey, ep, light, sky, extra, eye_h=float(hc[2]))
            vis[2 + e] = np.repeat(np.repeat(pv, ds, 0), ds, 1)[:S, :S]
            dep[2 + e] = np.repeat(np.repeat(pd, ds, 0), ds, 1)[:S, :S]
        return vis, dep

    def _observe(self) -> dict[str, Any]:
        if getattr(self, "_booting", False):
            return {}
        sn = self.bc.senses
        vis, dep = self._views()
        yaw, pitch, roll = self._head_angles()
        hc = self.head_center3()
        spec, adir = audio.mix_binaural(self.sounds_now, hc[:2], yaw, self.rng, sn.binaural)
        f, lft = _rot(yaw)
        s0 = self._smell(hc[:2])
        gf = self._smell(hc[:2] + f * 0.5) - self._smell(hc[:2] - f * 0.5)
        gl = self._smell(hc[:2] + lft * 0.5) - self._smell(hc[:2] - lft * 0.5)
        chem = np.array([np.tanh(s0), np.tanh(4 * gf), np.tanh(4 * gl), *self.taste], np.float32)
        bf, bl = _rot(self.heading)
        acc = self.base_acc
        sc = self.shoulder_center3()
        ext = [float(np.linalg.norm(self.hands[i] - sc)) for i in (0, 1)]
        prefix = [self.q[self.J["head_pitch"]] / 0.7, self.closure[0] * 2 - 1, self.closure[1] * 2 - 1,
                  (np.mean(ext) - 0.1) / 0.25 * 2 - 1,
                  float(np.dot(self.base_v, bf)) / self.bc.crawl_speed,
                  float(np.dot(self.base_v, bl)) / self.bc.crawl_speed,
                  float(self.omega[0]) / 2.0,
                  np.tanh(float(np.dot(acc, bf)) / 5) + self.jolt[0],
                  np.tanh(float(np.dot(acc, bl)) / 5) + self.jolt[1],
                  0.0, 1.0 if self.held[0] is not None else -1.0, 1.0 if self.held[1] is not None else -1.0]
        qn = 2 * (self.q - self.lo) / (self.hi - self.lo) - 1
        dqn = np.tanh(self.dq[self.vel_idx] / 3.0)
        joints = np.concatenate([qn, dqn]) if sn.joint_sense else np.zeros(len(qn) + len(dqn))
        proprio = np.clip(np.concatenate([prefix, joints]), -1, 1).astype(np.float32)
        g = np.array([np.sin(pitch), -np.sin(roll) * np.cos(pitch), np.cos(pitch) * np.cos(roll)])
        vestib = np.concatenate([np.tanh(self.omega / 4.0), g]).astype(np.float32) if sn.vestibular \
            else np.zeros(6, np.float32)
        intero = np.array([self.energy, self.hydration, self.body_temp, self.damage, self.sleep_pressure,
                           1.0 if self.asleep else 0.0,
                           (self.hr - 80.0) / 120.0, 0.5 + 0.5 * np.sin(self.heart_ph),
                           0.5 + 0.5 * np.cos(self.heart_ph), (self.br - 15.0) / 60.0,
                           0.5 + 0.5 * np.sin(self.breath_ph), 0.5 + 0.5 * np.cos(self.breath_ph),
                           self.stomach, self.fatigue, self.breath], np.float32)
        if not sn.interoception:
            intero[6:] = 0.0
        touch = self._touch.copy()
        if not sn.touch_zones:
            touch[7:14] = 0.0
        if not sn.pain:
            touch[14] = 0.0
        if not sn.temperature:
            touch[15] = 0.5
        closed = float(self.q[self.J["lid_l"]] > 0.8 and self.q[self.J["lid_r"]] > 0.8 and not self.asleep)
        skin_light = 0.0 if self.indoors(self.pos) else self.light()
        obs: dict[str, Any] = {
            "vision": vis,
            "eyes_closed": np.array([closed], np.float32),
            "audio_spec": spec,
            "audio_dir": adir,
            "touch": touch,
            "proprio": proprio,
            "vestib": vestib,
            "chem": chem,
            "intero": np.clip(intero, 0, 1),
            "time": np.array([self.t, skin_light], np.float32),
            "events": list(self.events),
            "terminal": self.terminal,
            "debug": self.debug_state(),
        }
        if self.cfg.depth:
            obs["depth"] = dep
        return obs

    def debug_state(self) -> dict[str, Any]:
        d = super().debug_state()
        hands = getattr(self, "hands", None)
        d |= {"body": "infant", "stage": getattr(self, "stage", self.bc.stage), "posture": self.posture,
              "head_yaw": float(self._head_angles()[0]),
              "hands": [] if hands is None else [h.tolist() for h in hands],
              "mouth": self.mouth_pos3().tolist(), "arousal": self.arousal, "fatigue": self.fatigue,
              "stomach": self.stomach, "breath": self.breath}
        return d

    # ------------------------------------------------------------------ commands, rebirth
    def respawn(self) -> None:
        super().respawn()
        self._reset_body()
        self.pending_events.append({"type": "body_reset", "posture": self.posture})

    def _regenerate(self) -> None:
        super()._regenerate()
        self.held = [None, None]

    def command(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        if name == "set_stage":
            st = str(args["stage"])
            if st not in ("B", "C"):
                return {"error": f"stage {st!r} is not implemented (D and E are TODO)"}
            self.stage = st
            self.pending_events.append({"type": "stage_unlocked", "stage": st})
            return {"stage": self.stage}
        if name == "set_posture":
            self.posture = str(args["posture"])
            self.q[self.J["trunk_pitch"]] = POSTURE_PITCH[self.posture]
            return {"posture": self.posture}
        if name == "set_joints":  # tests and benchmarks: put joints at given angles
            for k, v in args.items():
                self.q[self.J[k]] = float(np.clip(v, self.lo[self.J[k]], self.hi[self.J[k]]))
            self.hands = [self.hand_pos3(0), self.hand_pos3(1)]
            return {}
        if name == "body_state":  # read-only
            return {"q": dict(zip(self.jnames, self.q.tolist())), "posture": self.posture,
                    "hands": [h.tolist() for h in self.hands], "held": list(self.held), "stage": self.stage,
                    "mouth": self.mouth_pos3().tolist(), "shoulder": self.shoulder_center3().tolist(),
                    "heading": self.heading, "pos": self.pos.tolist()}
        if name == "push":  # agency tests: an external shove, applied as joint displacements during the next step
            for k, v in (args.get("joints") or {}).items():
                self.push_q[self.J[k]] += float(v)
            return {"pending": {self.jnames[i]: float(v) for i, v in enumerate(self.push_q) if v}}
        if name == "set_physiology":
            for k in ("stomach", "arousal", "fatigue", "breath"):
                if k in args:
                    setattr(self, k, float(args[k]))
        if name == "caregiver" and args.get("action") == "give":
            o = self.objs[int(args["oid"])]
            o.held_by, o.hidden = None, False
            o.pos = self._reach_point(0.2, 0.0)
            o.y_base = 0.0
            return {"ok": True}
        if name == "caregiver" and args.get("action") == "feed":
            if self.caregiver is not None:
                self._offer_milk(self.caregiver.pos, bool(args.get("at_mouth", False)))
            return {"ok": True}
        out = super().command(name, args)
        if name == "state":
            out |= {"body": "infant", "posture": self.posture, "stage": self.stage,
                    "hands": [h.tolist() for h in self.hands]}
        return out
