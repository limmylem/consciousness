"""Event feed for the observatory: firsts (milestones of a life) and concerns.

Rules over published records only. "First" means first in this run, remembered across restarts of
the observatory (kept in the timeline). Concerns re-arm once the condition has cleared.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from brain.config import ObservatoryCfg

GPU_BUDGET_MB = 12 * 1024  # the project's VRAM budget

# world event type -> (first id, text)
FIRSTS = {
    "grasped": ("first_grasp", "first grasp ({kind})"),
    "ate": ("first_food", "first food eaten"),
    "drank": ("first_drink", "first drink of water"),
    "fell_asleep": ("first_sleep", "fell asleep for the first time"),
    "vocal": ("first_vocal", "first vocalisation"),
    "caregiver_touch": ("first_caregiver_touch", "first touch from the caregiver"),
}


class EventDetector:
    def __init__(self, cfg: ObservatoryCfg, seen: list[str] | None = None):
        self.cfg = cfg
        self.seen: set[str] = set(seen or [])
        self.stage = -1
        self.stress_since: dict[int, float | None] = {}
        self.stress_flag: dict[int, bool] = {}
        self.track: dict[int, deque] = {}
        self.stuck_flag: dict[int, bool] = {}
        self.compute_flags: dict[str, bool] = {}

    def _first(self, key: str, text: str, out: list[dict[str, Any]], **kw: Any) -> None:
        if key in self.seen:
            return
        self.seen.add(key)
        out.append(dict(kind="first", type=key, text=text, **kw))

    def process(self, rec: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        c = self.cfg
        base = {"step": rec["step"], "real_t": rec["real_t"]}
        for e in rec.get("events", []):
            b = int(e.get("body", 0))
            wt = rec["world_t"][b] if b < len(rec["world_t"]) else None
            kw = dict(base, body=b, world_t=wt, step=e.get("step", rec["step"]))
            t = e.get("type")
            if t in FIRSTS:
                key, text = FIRSTS[t]
                self._first(key, text.format(kind=e.get("kind", "object")), out, **kw)
            if t == "fell_asleep":
                if e.get("on_bed"):
                    self._first("first_sleep_in_bed", "fell asleep in bed for the first time", out, **kw)
                w = rec["worlds"][b] if b < len(rec["worlds"]) else {}
                ph = float(w.get("day_phase", 0.0))
                lo, hi = c.bedtime_phase
                if lo <= ph < hi:
                    self._first("first_bedtime_anticipation",
                                f"went to sleep at dusk, before dark (day phase {ph:.2f})", out, **kw)
            if t == "died":
                out.append(dict(kind="concern", type="death", text=f"body {b} died ({e.get('cause', '?')})", **kw))
            if t == "born":
                out.append(dict(kind="info", type="rebirth", text=f"body {b} reborn (life {e.get('life', '?')})",
                                **kw))
        inner = (rec.get("agent") or {}).get("inner") or []
        if any(int(x) > 0 for x in inner):
            self._first("first_inner_voice", "the inner voice produced its first token", out, **base, body=0,
                        world_t=rec["world_t"][0])
        stage = int(rec.get("curriculum_stage", 0))
        if self.stage >= 0 and stage > self.stage:
            out.append(dict(kind="first", type=f"gate_stage_{stage}", text=f"benchmark gates passed: curriculum "
                            f"stage {stage}", **base, body=0, world_t=rec["world_t"][0]))
            self.seen.add(f"gate_stage_{stage}")
        self.stage = stage
        for b, (w, body) in enumerate(zip(rec["worlds"], rec["bodies"])):
            wt = float(rec["world_t"][b])
            kw = dict(base, body=b, world_t=wt)
            self._stress(b, wt, float(body["drives"].get("stress", 0.0)), out, kw)
            self._stuck(b, wt, w, out, kw)
        self._compute(rec, out, dict(base, body=0, world_t=rec["world_t"][0]))
        return out

    def _stress(self, b: int, wt: float, stress: float, out: list[dict[str, Any]], kw: dict[str, Any]) -> None:
        c = self.cfg
        if stress >= c.stress_threshold:
            since = self.stress_since.get(b)
            if since is None:
                self.stress_since[b] = wt
            elif wt - since >= c.stress_for_s and not self.stress_flag.get(b):
                self.stress_flag[b] = True
                out.append(dict(kind="concern", type="stress", text=f"body {b}: stress above {c.stress_threshold:.2f} "
                                f"for {wt - since:.0f} world-s", **kw))
        elif stress < c.stress_threshold - 0.1:
            self.stress_since[b] = None
            self.stress_flag[b] = False

    def _stuck(self, b: int, wt: float, w: dict[str, Any], out: list[dict[str, Any]], kw: dict[str, Any]) -> None:
        c = self.cfg
        tr = self.track.setdefault(b, deque())
        if not w.get("alive", True) or w.get("asleep"):
            tr.clear()
            return
        tr.append((wt, float(w["pos"][0]), float(w["pos"][1])))
        while tr and wt - tr[0][0] > c.stuck_window_s:
            tr.popleft()
        if len(tr) < 4 or wt - tr[0][0] < 0.9 * c.stuck_window_s:
            return
        path = sum(math.hypot(q[1] - p[1], q[2] - p[2]) for p, q in zip(list(tr)[:-1], list(tr)[1:]))
        net = math.hypot(tr[-1][1] - tr[0][1], tr[-1][2] - tr[0][2])
        stuck = path >= c.stuck_path_m and net <= c.stuck_net_m
        if stuck and not self.stuck_flag.get(b):
            self.stuck_flag[b] = True
            out.append(dict(kind="concern", type="stuck_loop", text=f"body {b} moved {path:.1f} m in "
                            f"{c.stuck_window_s:.0f} world-s but ended {net:.2f} m from where it started", **kw))
        elif not stuck and net > 2 * c.stuck_net_m:
            self.stuck_flag[b] = False

    def _compute(self, rec: dict[str, Any], out: list[dict[str, Any]], kw: dict[str, Any]) -> None:
        c, cp = self.cfg, rec.get("compute", {})
        checks = {
            "governor": (cp.get("governor/pressure", 0.0) >= c.governor_pressure,
                         f"the update budget denies {100 * cp.get('governor/pressure', 0.0):.0f} % of update requests"),
            "gpu": (cp.get("compute/gpu_reserved_mb", 0.0) >= c.gpu_mem_frac * GPU_BUDGET_MB,
                    f"GPU memory {cp.get('compute/gpu_reserved_mb', 0.0):.0f} MB of the 12 GB budget"),
            "ram": ("compute/ram_total_mb" in cp and cp.get("compute/ram_avail_mb", 1e9)
                    <= c.ram_avail_frac * cp["compute/ram_total_mb"],
                    f"system RAM low: {cp.get('compute/ram_avail_mb', 0.0):.0f} MB available"),
            "mirror": (cp.get("ckpt/mirror_error", 0.0) > 0, "the Drive mirror reported an error"),
        }
        for key, (bad, text) in checks.items():
            if bad and not self.compute_flags.get(key):
                out.append(dict(kind="concern", type=f"compute_{key}", text=text, **kw))
            self.compute_flags[key] = bool(bad)
