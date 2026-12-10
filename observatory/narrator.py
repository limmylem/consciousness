"""Plain-language live captions from the observatory's view of a life.

The rule-based narrator reads published state and events. An optional plugin (for example an LLM)
can be named as "module:function"; it receives only the list of feed events (dicts) and returns a
caption or None. It runs in the observatory process, so there is no path back to the agent.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from typing import Any

from .scene import Scene

NEEDS = (("hunger", "hungry"), ("thirst", "thirsty"), ("fatigue", "tired"), ("pain", "in pain"),
         ("social_need", "lonely"), ("temperature", "too cold or too hot"))
EVENT_WORDS = {"ate": "just ate", "drank": "just drank", "grasped": "grabbed something", "hurt": "got hurt",
               "vocal": "made a sound", "caregiver_says": "hears the caregiver", "caregiver_touch": "is being held"}


def _targets(scene: Scene, b: int, w: dict[str, Any]) -> list[tuple[str, float, float]]:
    out: list[tuple[str, float, float]] = []
    L = scene.layouts.get(b)
    if L is not None:
        out += [("the bushes", float(p[0]), float(p[1])) for p in L.bushes]
        x, z = w["pos"]
        if len(L.water):
            i = int(((L.water - [x, z]) ** 2).sum(1).argmin())
            out.append(("the pond", float(L.water[i, 0]), float(L.water[i, 1])))
        if len(L.beds):
            out.append(("the bed", float(L.beds[:, 0].mean()), float(L.beds[:, 1].mean())))
    if w.get("caregiver"):
        out.append(("the caregiver", float(w["caregiver"]["pos"][0]), float(w["caregiver"]["pos"][1])))
    return out


def rule_caption(scene: Scene, rec: dict[str, Any], b: int) -> str:
    w, body = rec["worlds"][b], rec["bodies"][b]
    who = f"Body {b}" if rec.get("B", len(rec["worlds"])) > 1 else "The agent"
    if not w.get("alive", True):
        return f"{who} has died and is waiting to be reborn."
    dr = body["drives"]
    if w.get("asleep"):
        where = " in bed" if w.get("material") == 5 else ""
        return f"{who} is asleep{where}."
    needs = sorted(((dr.get(k, 0.0), word) for k, word in NEEDS if dr.get(k, 0.0) >= 0.5), reverse=True)
    if needs:
        mood = " and ".join(word for _, word in needs[:2])
    elif dr.get("curiosity", 0.0) >= 0.6:
        mood = "curious"
    else:
        mood = "content"
    tr = scene.tracks.get(b)
    moving, heading_to = False, None
    if tr and len(tr.trail) >= 2:
        (t0, x0, z0, _), (t1, x1, z1, _) = tr.trail[-2], tr.trail[-1]
        speed = math.hypot(x1 - x0, z1 - z0) / max(t1 - t0, 1e-6)
        moving = speed > 0.15
        if moving:
            best: tuple[float, str | None] = (0.6, None)  # within ~35 degrees
            for name, tx, tz in _targets(scene, b, w):
                dist = math.hypot(tx - x1, tz - z1)
                if 0.8 < dist < 15:
                    ang = abs((math.atan2(tz - z1, tx - x1) - math.atan2(z1 - z0, x1 - x0) + math.pi) % (2 * math.pi)
                              - math.pi)
                    if ang < best[0]:
                        best = (ang, name)
            heading_to = best[1]
    if heading_to:
        act = f"heading toward {heading_to}"
    elif moving:
        act = "moving around"
    else:
        act = "staying still"
    recent = [EVENT_WORDS[e["type"]] for e in rec.get("events", [])
              if e.get("body", 0) == b and e["type"] in EVENT_WORDS]
    tail = f"; {recent[-1]}" if recent else ""
    return f"{who} is {mood} and {act}{tail}."


class Narrator:
    def __init__(self, mode: str = "rule", plugin: str | None = None):
        self.mode = mode
        self.plugin: Callable[[list[dict[str, Any]]], str | None] | None = None
        self.plugin_error: str | None = None
        if plugin:
            mod, _, fn = plugin.partition(":")
            try:
                self.plugin = getattr(importlib.import_module(mod), fn)
            except Exception as e:  # a broken plugin must not stop the observatory
                self.plugin_error = f"{type(e).__name__}: {e}"
        self.last: dict[int, str] = {}

    def captions(self, scene: Scene, rec: dict[str, Any]) -> list[tuple[int, str, str]]:
        """New captions (body, text, source); only when the text changes."""
        out = []
        if self.mode == "rule":
            for b in range(len(rec["worlds"])):
                t = rule_caption(scene, rec, b)
                if t != self.last.get(b):
                    self.last[b] = t
                    out.append((b, t, "rule"))
        return out

    def plugin_caption(self, feed_events: list[dict[str, Any]]) -> str | None:
        if self.plugin is None or not feed_events:
            return None
        try:
            return self.plugin([dict(e) for e in feed_events])  # a copy: events only, nothing else
        except Exception as e:
            self.plugin_error = f"{type(e).__name__}: {e}"
            return None
