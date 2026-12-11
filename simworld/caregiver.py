"""Caregiver NPC: responds to crying, feeds, comforts, names objects, mirrors sounds.

A human can take over through commands (see World.command('caregiver', ...)).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout import Obj

SPEED = 1.2
NAME_TOKENS = {  # syllable name strings -> token ids (1-based, see bridge/schema.json)
    "ba": 1, "da": 2, "ga": 3, "ma": 4, "na": 5, "pa": 6, "ta": 7, "ka": 8,
    "la": 9, "wa": 10, "mi": 11, "bo": 12,
}


def word_tokens(name: str) -> list[int]:
    return [NAME_TOKENS[name[i : i + 2]] for i in range(0, len(name), 2) if name[i : i + 2] in NAME_TOKENS]


@dataclass
class Caregiver:
    pos: np.ndarray
    home: np.ndarray
    heading: float = 0.0
    mode: str = "idle"  # idle | approach | feed | comfort | teach_fetch | teach_show | demo_food | human
    timer: float = 0.0
    target: np.ndarray | None = None
    target_obj: int | None = None
    holding: int | None = None
    pocket_fruit: int = 3
    pocket_timer: float = 0.0
    teach_timer: float = 30.0
    say_queue: list[int] = field(default_factory=list)
    gaze: np.ndarray | None = None
    pointing: np.ndarray | None = None
    touching: bool = False
    human: bool = False
    # scaffolding (set by the curriculum): does the caregiver feed from its pocket,
    # and does it demonstrate where food is when the infant is hungry?
    feeds: bool = True
    demonstrates: bool = False
    demo_timer: float = 20.0
    # infant body: where a shown toy is put down (within the infant's reach); None = toward the agent
    give_pos: np.ndarray | None = None

    # ---------- helpers
    def say(self, tokens: list[int]) -> None:
        self.say_queue.extend(tokens)

    def _walk_to(self, p: np.ndarray, dt: float, stop: float = 0.8) -> bool:
        d = p - self.pos
        dist = float(np.hypot(*d))
        if dist <= stop + 1e-6:  # the last step lands at `stop` up to rounding; without the tolerance a
            return True          # caregiver next to a body that does not move never arrives
        self.heading = float(np.arctan2(d[1], d[0]))
        self.pos = self.pos + d / dist * min(SPEED * dt, dist - stop)
        return False

    # ---------- behaviour
    def step(self, dt: float, agent_pos: np.ndarray, agent_cried: bool, agent_energy: float,
             agent_awake: bool, objs: list[Obj], rng: np.random.Generator) -> list[dict]:
        ev: list[dict] = []
        self.touching = False
        self.pointing = None
        self.gaze = agent_pos.copy()
        self.pocket_timer += dt
        if self.pocket_timer > 120.0 and self.pocket_fruit < 3:
            self.pocket_fruit += 1
            self.pocket_timer = 0.0
        if self.human:
            return self._human_step(dt, agent_pos)

        near = float(np.hypot(*(agent_pos - self.pos)))
        if not agent_awake and self.mode in ("approach", "comfort", "teach_fetch", "teach_show", "demo_food"):
            self._drop_held(objs)  # let a sleeping body sleep
            self.mode, self.say_queue, self.target = "idle", [], None
        if agent_cried and self.mode in ("idle", "teach_fetch", "demo_food"):
            self._drop_held(objs)
            self.mode = "approach"
            ev.append({"type": "caregiver_responds"})

        if self.mode == "idle":
            self.teach_timer -= dt
            self.demo_timer -= dt
            if self.demonstrates and agent_awake and agent_energy < 0.55 and self.demo_timer <= 0:
                self.demo_timer = 60.0
                food = [o for o in objs if o.edible and o.kind == "fruit" and not o.hidden and o.held_by is None
                        and np.hypot(*(o.pos - agent_pos)) < 14.0]
                if food:
                    self.target_obj = min(food, key=lambda o: float(np.hypot(*(o.pos - agent_pos)))).oid
                    self.mode, self.timer = "demo_food", 0.0
                    ev.append({"type": "caregiver_demonstrates", "oid": self.target_obj})
                    return ev
            arrived = self.target is None or self._walk_to(self.target, dt, 0.2)
            if arrived and rng.random() < 0.02:
                self.target = self.home + rng.uniform(-3, 3, 2)
            if self.teach_timer <= 0 and agent_awake:
                toys = [o for o in objs if o.graspable and not o.edible and not o.hidden
                        and o.held_by is None and np.hypot(*(o.pos - agent_pos)) < 8.0]
                if toys:
                    self.target_obj = toys[int(rng.integers(len(toys)))].oid
                    self.mode = "teach_fetch"
                self.teach_timer = float(rng.uniform(40, 80))
        elif self.mode == "approach":
            if self._walk_to(agent_pos, dt, 0.7):
                self.mode = "feed" if (self.feeds and agent_energy < 0.6 and self.pocket_fruit > 0) else "comfort"
                self.timer = 0.0
        elif self.mode == "feed":
            self.timer += dt
            if self.timer >= 0.5 and self.pocket_fruit > 0:
                self.pocket_fruit -= 1
                d = (self.pos - agent_pos)
                d = d / max(np.hypot(*d), 1e-6)
                ev.append({"type": "caregiver_feeds", "pos": (agent_pos + d * 0.3).tolist()})
                self.say(word_tokens("nana"))
                self.mode = "comfort"
                self.timer = 0.0
        elif self.mode == "comfort":
            self.timer += dt
            if near < 1.0:
                self.touching = True
            else:
                self._walk_to(agent_pos, dt, 0.7)
            if self.timer < dt * 1.5:
                self.say(word_tokens("lala"))
            if self.timer > 4.0:
                self.mode = "idle"
                self.target = None
        elif self.mode == "teach_fetch":
            o = objs[self.target_obj] if self.target_obj is not None else None
            if o is None or o.hidden or o.held_by not in (None, "caregiver"):
                self.mode = "idle"
            elif self._walk_to(o.pos, dt, 0.5):
                o.held_by = "caregiver"
                self.holding = o.oid
                self.mode = "teach_show"
                self.timer = 0.0
        elif self.mode == "teach_show":
            o = objs[self.holding] if self.holding is not None else None
            if o is None:
                self.mode = "idle"
            else:
                arrived = self._walk_to(agent_pos, dt, 1.4)
                if arrived:
                    if self.timer == 0.0:
                        w = word_tokens(o.name)
                        self.say(w + w)
                        ev.append({"type": "caregiver_names", "oid": o.oid, "word": o.name})
                    self.timer += dt
                    self.pointing = o.pos.copy()
                    self.gaze = o.pos.copy()
                    if self.timer > 4.0:
                        self._drop_held(objs, toward=agent_pos)
                        self.mode = "idle"
        elif self.mode == "demo_food":
            # walk to the food, then stand beside it pointing and calling until the infant
            # arrives, the food is gone, or 20 s pass. The caregiver never moves the infant.
            o = objs[self.target_obj] if self.target_obj is not None else None
            if o is None or o.hidden or o.held_by is not None or self.timer > 20.0:
                self.mode, self.target = "idle", None
            elif self._walk_to(o.pos, dt, 0.6):
                self.pointing = o.pos.copy()
                self.gaze = agent_pos.copy() if int(self.timer / 1.5) % 2 else o.pos.copy()
                if self.timer % 3.0 < dt:
                    self.say(word_tokens("nana"))
                self.timer += dt
                if np.hypot(*(agent_pos - o.pos)) < 0.8:
                    self.mode, self.target = "idle", None
        return ev

    def _human_step(self, dt: float, agent_pos: np.ndarray) -> list[dict]:
        if self.target is not None:
            self._walk_to(self.target, dt, 0.3)
        if self.mode == "comfort":
            self.timer += dt
            if np.hypot(*(agent_pos - self.pos)) < 1.0:
                self.touching = True
            else:
                self._walk_to(agent_pos, dt, 0.7)
            if self.timer > 4.0:
                self.mode = "human"
        return []

    def _drop_held(self, objs: list[Obj], toward: np.ndarray | None = None) -> None:
        if self.holding is None:
            return
        o = objs[self.holding]
        o.held_by = None
        if toward is not None and self.give_pos is not None:
            o.pos = self.give_pos.copy()
        elif toward is not None:
            d = toward - self.pos
            o.pos = self.pos + d / max(np.hypot(*d), 1e-6) * 0.8
        o.y_base = 0.0
        self.holding = None

    def mirror(self, token: int, rng: np.random.Generator, p: float = 0.5) -> None:
        if token > 0 and not self.say_queue and rng.random() < p:
            self.say([token])

    def body_parts(self) -> list[Obj]:
        """Cylinders used to draw the caregiver: body, head, face marker, pointing hand."""
        parts = [
            Obj(-1, "caregiver", self.pos.copy(), 0.28, 1.25, (60, 90, 170)),
            Obj(-2, "caregiver_head", self.pos.copy(), 0.2, 0.35, (230, 185, 150), y_base=1.25),
        ]
        g = self.gaze if self.gaze is not None else self.pos + np.array(
            [np.cos(self.heading), np.sin(self.heading)])
        d = g - self.pos
        d = d / max(np.hypot(*d), 1e-6)
        parts.append(Obj(-3, "caregiver_face", self.pos + d * 0.19, 0.06, 0.08, (40, 30, 30),
                         y_base=1.42))
        if self.pointing is not None:
            p = self.pointing - self.pos
            p = p / max(np.hypot(*p), 1e-6)
            parts.append(Obj(-4, "caregiver_hand", self.pos + p * 0.6, 0.07, 0.1,
                             (230, 185, 150), y_base=0.95))
        return parts
