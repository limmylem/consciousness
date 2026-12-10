"""The observatory's replica of a world: static layout plus the dynamic state from records.

Everything here is derived from published records; nothing is sent back to the life.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ground materials (simworld/layout.py); colours repeated here so the observatory needs no world import
MATERIAL_COLORS = np.array([[70, 140, 60], [150, 115, 80], [70, 130, 190], [30, 70, 150], [200, 70, 40],
                            [200, 180, 210], [200, 190, 140], [160, 150, 120]], np.uint8)
SHALLOW, BED = 2, 5
HEAT_KINDS = ("time", "food", "pain", "sleep")


def merge_rects(grid: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Greedy merge of a material grid into rectangles (i0, j0, i1, j1 exclusive, material)."""
    n, m = grid.shape
    done = np.zeros_like(grid, bool)
    out = []
    for i in range(n):
        for j in range(m):
            if done[i, j]:
                continue
            mat = grid[i, j]
            j1 = j
            while j1 < m and grid[i, j1] == mat and not done[i, j1]:
                j1 += 1
            i1 = i + 1
            while i1 < n and np.all(grid[i1, j:j1] == mat) and not np.any(done[i1, j:j1]):
                i1 += 1
            done[i:i1, j:j1] = True
            out.append((i, j, i1, j1, int(mat)))
    return out


@dataclass
class LayoutInfo:
    size: float
    cell: float
    ground: np.ndarray
    walls: list[dict[str, Any]]
    bushes: np.ndarray
    house: tuple[float, float, float, float]
    rects: list[tuple[int, int, int, int, int]]
    water: np.ndarray  # (k, 2) centres of shallow-water cells
    beds: np.ndarray

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LayoutInfo:
        g = np.asarray(d["ground"], np.int64)
        c = float(d["cell"])
        idx = np.argwhere(g == SHALLOW)
        bed = np.argwhere(g == BED)
        return cls(float(d["size"]), c, g, list(d["walls"]), np.asarray(d["bushes"], float).reshape(-1, 2),
                   tuple(d["house"]), merge_rects(g), (idx + 0.5) * c, (bed + 0.5) * c)


@dataclass
class BodyTrack:
    trail: deque = field(default_factory=lambda: deque(maxlen=600))  # (world_t, x, z, heading)
    heat: dict[str, np.ndarray] = field(default_factory=dict)
    concept_sum: dict[int, np.ndarray] = field(default_factory=dict)  # concept -> (sum x, sum z, n)
    last_damage: float = 0.0


class Scene:
    """Latest state per body, path trails, heat maps and concept places."""

    def __init__(self, trail_len: int = 600, heat_cell_m: float = 1.0):
        self.trail_len = trail_len
        self.heat_cell = heat_cell_m
        self.layouts: dict[int, LayoutInfo] = {}
        self.tracks: dict[int, BodyTrack] = {}
        self.record: dict[str, Any] | None = None

    def track(self, b: int) -> BodyTrack:
        if b not in self.tracks:
            self.tracks[b] = BodyTrack(trail=deque(maxlen=self.trail_len))
        return self.tracks[b]

    def heat(self, b: int, kind: str) -> np.ndarray:
        L = self.layouts.get(b)
        n = int(np.ceil((L.size if L else 40.0) / self.heat_cell))
        t = self.track(b)
        if kind not in t.heat:
            t.heat[kind] = np.zeros((n, n), np.float32)
        return t.heat[kind]

    def _bump(self, b: int, kind: str, x: float, z: float, w: float = 1.0) -> None:
        h = self.heat(b, kind)
        i = int(np.clip(x / self.heat_cell, 0, h.shape[0] - 1))
        j = int(np.clip(z / self.heat_cell, 0, h.shape[1] - 1))
        h[i, j] += w

    def ingest(self, rec: dict[str, Any]) -> None:
        self.record = rec
        agent = rec.get("agent") or {}
        concepts = agent.get("concept") or []
        for b, w in enumerate(rec["worlds"]):
            if "layout" in w:
                self.layouts[b] = LayoutInfo.from_dict(w["layout"])
            t = self.track(b)
            x, z = w["pos"]
            t.trail.append((rec["world_t"][b], x, z, w["heading"]))
            if w.get("alive", True):
                self._bump(b, "time", x, z)
                if w.get("asleep"):
                    self._bump(b, "sleep", x, z)
            dmg = float(w.get("damage", 0.0))
            if dmg > t.last_damage + 1e-3:
                self._bump(b, "pain", x, z, dmg - t.last_damage)
            t.last_damage = dmg
            if b < len(concepts) and concepts[b] is not None and concepts[b] >= 0:
                cs = t.concept_sum.setdefault(int(concepts[b]), np.zeros(3))
                cs += (x, z, 1.0)
        for e in rec.get("events", []):
            b = int(e.get("body", 0))
            if e.get("type") in ("ate", "drank") and b < len(rec["worlds"]):
                x, z = rec["worlds"][b]["pos"]
                self._bump(b, "food", x, z)

    def position_at(self, b: int, world_t: float) -> tuple[float, float] | None:
        """Where body b was at world time t (nearest trail point), for recall markers."""
        tr = self.tracks.get(b)
        if not tr or not tr.trail:
            return None
        arr = np.asarray(tr.trail)
        i = int(np.argmin(np.abs(arr[:, 0] - world_t)))
        if abs(arr[i, 0] - world_t) > 120.0:  # not in the trail any more
            return None
        return float(arr[i, 1]), float(arr[i, 2])

    def concept_places(self, b: int, top: int = 8) -> list[tuple[int, float, float, int]]:
        tr = self.tracks.get(b)
        if not tr:
            return []
        items = sorted(tr.concept_sum.items(), key=lambda kv: -kv[1][2])[:top]
        return [(c, s[0] / s[2], s[1] / s[2], int(s[2])) for c, s in items if s[2] > 0]

    def state_dict(self) -> dict[str, Any]:
        return {"tracks": {b: {"heat": {k: v.tolist() for k, v in t.heat.items()},
                               "concepts": {c: v.tolist() for c, v in t.concept_sum.items()},
                               "trail": list(t.trail)} for b, t in self.tracks.items()}}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        for b, td in d.get("tracks", {}).items():
            t = self.track(int(b))
            t.heat = {k: np.asarray(v, np.float32) for k, v in td.get("heat", {}).items()}
            t.concept_sum = {int(c): np.asarray(v, float) for c, v in td.get("concepts", {}).items()}
            t.trail.extend(tuple(x) for x in td.get("trail", []))
