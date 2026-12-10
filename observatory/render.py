"""Software renderer for the observatory: views of a world replica, drawn from published state.

simworld's own renderer is a 2.5D ray-caster that can only look out of the body's eyes, so the
observer cameras (god view, follow cam, map) are drawn here from a lightweight replica of the scene
state: ground rectangles, walls, and objects as camera-facing billboards, painted far to near with
near-plane clipping. Approximate by design (D-033): this is for watching, not for the agent.
"""

from __future__ import annotations

import io
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scene import MATERIAL_COLORS, LayoutInfo, Scene

NEAR = 0.1
DRIVE_BARS = (("hunger", (230, 120, 40)), ("thirst", (60, 140, 230)), ("fatigue", (150, 110, 200)),
              ("pain", (220, 50, 50)), ("social_need", (240, 170, 200)), ("stress", (250, 210, 60)),
              ("arousal", (250, 250, 250)), ("mood", (90, 200, 120)))
SLOT_COLORS = ((255, 80, 80), (80, 200, 255), (255, 220, 60), (160, 255, 120), (255, 120, 255), (255, 160, 60),
               (120, 140, 255), (200, 200, 200))
HEAT_COLORS = {"time": (255, 200, 0), "food": (80, 255, 80), "pain": (255, 40, 40), "sleep": (140, 120, 255)}
OVERLAYS = ("drives", "attention", "ghost", "recall", "trail", "heat", "concepts", "caregiver")
AGENT_COLOR = (250, 150, 40)
CAREGIVER_COLOR = (60, 90, 170)


def _font(size: int = 12) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


@dataclass
class Camera:
    pos: np.ndarray  # (x, y, z), y up
    yaw: float  # same convention as the world's heading: forward = (cos, sin) in (x, z)
    pitch: float  # negative looks down
    W: int
    H: int
    fov_deg: float = 60.0

    def __post_init__(self) -> None:
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        self.f = np.array([math.cos(self.yaw) * cp, sp, math.sin(self.yaw) * cp])
        r = np.array([self.f[2], 0.0, -self.f[0]])
        self.r = r / max(np.linalg.norm(r), 1e-9)
        self.u = np.cross(self.f, self.r)
        self.focal = (self.W / 2) / math.tan(math.radians(self.fov_deg) / 2)

    def to_cam(self, P: np.ndarray) -> np.ndarray:
        d = np.asarray(P, float) - self.pos
        return np.stack([d @ self.r, d @ self.u, d @ self.f], -1)

    def project(self, C: np.ndarray) -> np.ndarray:
        z = np.maximum(C[..., 2], 1e-6)
        return np.stack([self.W / 2 + self.focal * C[..., 0] / z, self.H / 2 - self.focal * C[..., 1] / z], -1)

    def point(self, P: tuple[float, float, float]) -> tuple[float, float] | None:
        c = self.to_cam(np.array(P))
        if c[2] < NEAR:
            return None
        s = self.project(c)
        return float(s[0]), float(s[1])


def _clip(C: np.ndarray) -> np.ndarray:
    out = []
    n = len(C)
    for i in range(n):
        a, b = C[i], C[(i + 1) % n]
        ina, inb = a[2] >= NEAR, b[2] >= NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def _shade(c: Any, k: float) -> tuple[int, int, int]:
    return tuple(int(max(0, min(255, v * k))) for v in c[:3])  # type: ignore[return-value]


def follow_camera(w: dict[str, Any], W: int, H: int) -> Camera:
    x, z = w["pos"]
    h = float(w["heading"])
    # high enough to look over the house walls (2.4 m)
    return Camera(np.array([x - 2.6 * math.cos(h), 3.4, z - 2.6 * math.sin(h)]), h, -0.85, W, H, 75.0)


def god_camera(cam: dict[str, Any], L: LayoutInfo | None, W: int, H: int) -> Camera:
    """mode 'orbit' (target, yaw, pitch, dist) or 'free' (x, y, z, yaw, pitch)."""
    size = L.size if L else 40.0
    yaw, pitch = float(cam.get("yaw", -2.3)), float(cam.get("pitch", -0.75))
    pitch = max(-1.55, min(0.3, pitch))
    if cam.get("mode") == "free":
        return Camera(np.array([float(cam.get("x", size / 2)), float(cam.get("y", 6.0)),
                                float(cam.get("z", -4.0))]), yaw, pitch, W, H)
    tx, tz = float(cam.get("tx", size / 2)), float(cam.get("tz", size / 2))
    dist = max(2.0, float(cam.get("dist", size * 1.1)))
    f = np.array([math.cos(yaw) * math.cos(pitch), math.sin(pitch), math.sin(yaw) * math.cos(pitch)])
    return Camera(np.array([tx, 0.0, tz]) - dist * f, yaw, pitch, W, H)


class Renderer:
    def __init__(self, scene: Scene, quality: int = 75):
        self.scene = scene
        self.quality = quality
        self._ground_img: dict[int, tuple[int, Image.Image]] = {}
        self._layout: LayoutInfo | None = None  # replay: the layout at the replayed moment
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ entry
    def render(self, rec: dict[str, Any], view: str, body: int, W: int, H: int, cam: dict[str, Any] | None = None,
               overlays: set[str] | None = None, heat: str = "time",
               trail: list[tuple[float, float]] | None = None,
               locate: Callable[[int, float], tuple[float, float] | None] | None = None,
               eye: np.ndarray | None = None, ghost: np.ndarray | None = None,
               layout: LayoutInfo | None = None) -> Image.Image:
        with self._lock:
            self._layout = layout
            try:
                return self._render(rec, view, body, W, H, cam, overlays, heat, trail, locate, eye, ghost)
            finally:
                self._layout = None

    def _L(self, b: int) -> LayoutInfo | None:
        return self._layout if self._layout is not None else self.scene.layouts.get(b)

    def _render(self, rec: dict[str, Any], view: str, body: int, W: int, H: int, cam: dict[str, Any] | None,
                overlays: set[str] | None, heat: str, trail: list[tuple[float, float]] | None,
                locate: Callable[[int, float], tuple[float, float] | None] | None, eye: np.ndarray | None,
                ghost: np.ndarray | None) -> Image.Image:
        ov = overlays if overlays is not None else set(OVERLAYS)
        body = max(0, min(body, len(rec["worlds"]) - 1))
        locate = locate or self.scene.position_at
        if trail is None:
            tr = self.scene.tracks.get(body)
            trail = [(p[1], p[2]) for p in tr.trail] if tr else []
        if view == "eyes":
            img = self._eyes(rec, body, W, H, ov, eye, ghost)
        elif view == "map":
            img = self._map(rec, body, W, H, ov, heat, trail, locate)
        else:
            L = self._L(body)
            w = rec["worlds"][body]
            c = follow_camera(w, W, H) if view == "follow" else god_camera(cam or {}, L, W, H)
            img = self._view3d(rec, body, c, ov, trail, locate, ghost, wall_alpha=140 if view == "follow" else 235)
        self._hud(img, rec, body, view)
        return img

    def jpeg(self, img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=self.quality)
        return buf.getvalue()

    # ------------------------------------------------------------------ 3D
    def _view3d(self, rec: dict[str, Any], b: int, cam: Camera, ov: set[str], trail: list[tuple[float, float]],
                locate: Callable[[int, float], tuple[float, float] | None], ghost: np.ndarray | None,
                wall_alpha: int = 235) -> Image.Image:
        w = rec["worlds"][b]
        light = float(w.get("light", 1.0))
        k = 0.35 + 0.65 * light
        sky = np.array([10, 12, 30]) + (np.array([130, 180, 235]) - np.array([10, 12, 30])) * light
        if w.get("rain"):
            sky = sky * 0.6 + np.array([120, 125, 135]) * 0.4
        img = Image.new("RGB", (cam.W, cam.H), _shade(sky, 1.0))
        d = ImageDraw.Draw(img, "RGBA")
        # ground: below the horizon
        L = self._L(b)
        horizon = cam.H / 2 + cam.focal * math.tan(cam.pitch)  # looking down raises the horizon
        if horizon < cam.H:
            d.rectangle([0, max(0.0, horizon), cam.W, cam.H], fill=_shade((60, 110, 50), k))
        polys: list[tuple[float, np.ndarray, tuple[int, ...], tuple[int, int, int] | None]] = []
        if L is not None:
            c = L.cell
            for i0, j0, i1, j1, m in L.rects:
                q = np.array([[i0 * c, 0, j0 * c], [i1 * c, 0, j0 * c], [i1 * c, 0, j1 * c], [i0 * c, 0, j1 * c]])
                self._poly(d, cam, q, _shade(MATERIAL_COLORS[m], k), None)
            for wl in L.walls:
                a, bb, h = wl["a"], wl["b"], float(wl["height"])
                q = np.array([[a[0], 0, a[1]], [bb[0], 0, bb[1]], [bb[0], h, bb[1]], [a[0], h, a[1]]])
                polys.append((float(cam.to_cam(q.mean(0))[2]), q, (*_shade(wl["color"], k * 0.9), wall_alpha),
                              _shade(wl["color"], k * 0.6)))
        for o in w.get("objects", []):
            if o.get("hidden") or o.get("held_by") in ("hand_l", "hand_r", "caregiver"):
                continue
            polys.append(self._billboard(cam, o["pos"], float(o["radius"]), float(o.get("y_base", 0.0)),
                                         float(o["height"]), _shade(o["color"], k)))
        x, z = w["pos"]
        if w.get("alive", True):
            polys.append(self._billboard(cam, (x, z), 0.25, 0.0, 0.35 if w.get("asleep") else 0.6,
                                         _shade(AGENT_COLOR, k)))
        cg = w.get("caregiver")
        if cg:
            polys.append(self._billboard(cam, cg["pos"], 0.28, 0.0, 1.6, _shade(CAREGIVER_COLOR, k)))
        for _, q, fill, line in sorted(polys, key=lambda p: -p[0]):
            self._poly(d, cam, q, fill, line)
        # heading arrow on the ground
        h = float(w["heading"])
        self._line3(d, cam, (x, 0.02, z), (x + 0.8 * math.cos(h), 0.02, z + 0.8 * math.sin(h)), (255, 255, 255), 2)
        self._overlays3d(d, img, rec, b, cam, ov, trail, locate, ghost)
        return img

    def _billboard(self, cam: Camera, pos: Any, r: float, y0: float, h: float, color: tuple[int, int, int]
                   ) -> tuple[float, np.ndarray, tuple[int, int, int], tuple[int, int, int] | None]:
        rh = np.array([cam.r[0], 0.0, cam.r[2]])
        rh = rh / max(np.linalg.norm(rh), 1e-9) * r
        c = np.array([pos[0], y0, pos[1]])
        q = np.array([c - rh, c + rh, c + rh + [0, h, 0], c - rh + [0, h, 0]])
        return float(cam.to_cam(c)[2]), q, color, _shade(color, 0.6)

    def _poly(self, d: ImageDraw.ImageDraw, cam: Camera, q: np.ndarray, fill: Any, line: Any) -> None:
        C = _clip(cam.to_cam(q))
        if len(C) < 3:
            return
        s = cam.project(C)
        if s[:, 0].max() < 0 or s[:, 0].min() > cam.W or s[:, 1].max() < 0 or s[:, 1].min() > cam.H:
            return
        pts = [(float(a), float(bb)) for a, bb in np.clip(s, -4 * cam.W, 4 * cam.W)]
        d.polygon(pts, fill=fill, outline=line)

    def _line3(self, d: ImageDraw.ImageDraw, cam: Camera, a: Any, b: Any, color: Any, width: int = 1) -> None:
        C = cam.to_cam(np.array([a, b], float))
        if C[0, 2] < NEAR and C[1, 2] < NEAR:
            return
        if C[0, 2] < NEAR or C[1, 2] < NEAR:
            i, j = (0, 1) if C[0, 2] < NEAR else (1, 0)
            t = (NEAR - C[i, 2]) / (C[j, 2] - C[i, 2])
            C[i] = C[i] + t * (C[j] - C[i])
        s = np.clip(cam.project(C), -4 * cam.W, 4 * cam.W)
        d.line([tuple(s[0]), tuple(s[1])], fill=color, width=width)

    def _overlays3d(self, d: ImageDraw.ImageDraw, img: Image.Image, rec: dict[str, Any], b: int, cam: Camera,
                    ov: set[str], trail: list[tuple[float, float]],
                    locate: Callable[[int, float], tuple[float, float] | None], ghost: np.ndarray | None) -> None:
        w = rec["worlds"][b]
        x, z = w["pos"]
        font = _font(12)
        if "trail" in ov and len(trail) > 1:
            pts = [(p[0], 0.03, p[1]) for p in trail[-300:]]
            for a, bb in zip(pts[:-1], pts[1:]):
                self._line3(d, cam, a, bb, (255, 230, 120), 2)
        if "caregiver" in ov and w.get("caregiver"):
            cx, cz = w["caregiver"]["pos"]
            dist = math.hypot(cx - x, cz - z)
            col = (90, 230, 110) if dist < 1.5 else (230, 200, 90) if dist < 5 else (200, 200, 200)
            self._line3(d, cam, (x, 0.3, z), (cx, 0.3, cz), col, 2)
            p = cam.point(((x + cx) / 2, 0.5, (z + cz) / 2))
            if p:
                d.text(p, f"{dist:.1f} m", fill=col, font=font)
        if "concepts" in ov:
            for c, cx, cz, _n in self.scene.concept_places(b):
                p = cam.point((cx, 0.2, cz))
                if p:
                    d.text(p, f"c{c}", fill=(255, 255, 255), font=font, stroke_width=1, stroke_fill=(0, 0, 0))
        rpos = self._recall_pos(rec, b, locate)
        if "recall" in ov and rpos is not None:
            rx, rz, sim = rpos
            self._line3(d, cam, (rx, 0.0, rz), (rx, 1.2, rz), (120, 255, 255), 3)
            p = cam.point((rx, 1.3, rz))
            if p:
                d.text(p, f"recalled here (sim {sim:.2f})", fill=(120, 255, 255), font=font)
        if "attention" in ov:
            head = (x, 0.45, z)
            for s, (tgt, wgt) in enumerate(self._attention_targets(rec, b, rpos)):
                if wgt < 0.2:
                    continue
                self._line3(d, cam, head, tgt, SLOT_COLORS[s % len(SLOT_COLORS)], max(1, int(1 + 4 * wgt)))
        if "drives" in ov:
            p = cam.point((x, 1.0, z))
            if p:
                self._drive_bars(d, rec, b, p[0] - 4 * len(DRIVE_BARS), p[1] - 40, 8, 36)
        if "ghost" in ov and ghost is not None:
            g = Image.fromarray(np.asarray(ghost)).resize((96, 96), Image.Resampling.NEAREST)
            img.paste(g, (cam.W - 104, cam.H - 116))
            d.text((cam.W - 104, cam.H - 18), "predicted view", fill=(255, 255, 255), font=font)

    # ------------------------------------------------------------------ shared overlay helpers
    def _recall_pos(self, rec: dict[str, Any], b: int,
                    locate: Callable[[int, float], tuple[float, float] | None]) -> tuple[float, float, float] | None:
        rc = (rec.get("agent") or {}).get("recall") or []
        if b >= len(rc) or not rc[b] or rc[b]["sim"] < 0.3 or int(rc[b]["body"]) != b:
            return None
        p = locate(b, float(rc[b]["world_t"]))
        return None if p is None else (p[0], p[1], float(rc[b]["sim"]))

    def _attention_targets(self, rec: dict[str, Any], b: int, rpos: tuple[float, float, float] | None
                           ) -> list[tuple[tuple[float, float, float], float]]:
        """For each workspace slot: a 3D point standing for its most-attended token, and the weight.

        Tokens are senses, not places, so the points are conventions: vision = straight ahead,
        audio = toward the loudest sound, memory = the recalled place, body senses = the body."""
        agent = rec.get("agent") or {}
        att = agent.get("attention")
        if not att or b >= len(att):
            return []
        tokens = agent.get("tokens", [])
        w = rec["worlds"][b]
        x, z = w["pos"]
        h = float(w["heading"])
        f = (math.cos(h), math.sin(h))
        adir = rec["bodies"][b].get("audio_dir", [0, 0, 0])
        out = []
        for slot in att[b]:
            t = int(np.argmax(slot))
            name = tokens[t] if t < len(tokens) else ""
            if name == "vision":
                p = (x + 4 * f[0], 0.45, z + 4 * f[1])
            elif name == "audio" and adir[2] > 0:
                a = h + math.atan2(adir[0], adir[1])
                p = (x + 3 * math.cos(a), 0.6, z + 3 * math.sin(a))
            elif name == "memory" and rpos is not None:
                p = (rpos[0], 0.3, rpos[1])
            elif name in ("touch", "chem"):
                p = (x + 0.4 * f[0], 0.15, z + 0.4 * f[1])
            elif name in ("proprio", "intero"):
                p = (x, 0.05, z)
            else:  # time, state, inner, memory without a place: above the head
                p = (x, 1.3, z)
            out.append((p, float(max(slot))))
        return out

    def _drive_bars(self, d: ImageDraw.ImageDraw, rec: dict[str, Any], b: int, x0: float, y0: float, bw: int,
                    bh: int) -> None:
        dr = rec["bodies"][b]["drives"]
        d.rectangle([x0 - 2, y0 - 2, x0 + bw * len(DRIVE_BARS) + 2, y0 + bh + 2], fill=(0, 0, 0, 90),
                    outline=(255, 255, 255, 120))
        for i, (n, col) in enumerate(DRIVE_BARS):
            v = float(np.clip(dr.get(n, 0.0), 0, 1))
            xa = x0 + i * bw
            d.rectangle([xa + 1, y0 + bh * (1 - v), xa + bw - 1, y0 + bh], fill=col)
            d.line([xa + 1, y0 + bh, xa + bw - 1, y0 + bh], fill=col)  # a stub even at 0

    # ------------------------------------------------------------------ map
    def _ground_image(self, b: int, L: LayoutInfo) -> Image.Image:
        key = id(L)
        if b not in self._ground_img or self._ground_img[b][0] != key:
            rgb = MATERIAL_COLORS[L.ground].transpose(1, 0, 2)  # (z, x, 3): rows = z
            self._ground_img[b] = (key, Image.fromarray(np.ascontiguousarray(rgb)))
        return self._ground_img[b][1]

    def _map(self, rec: dict[str, Any], b: int, W: int, H: int, ov: set[str], heat: str,
             trail: list[tuple[float, float]], locate: Callable[[int, float], tuple[float, float] | None]
             ) -> Image.Image:
        w = rec["worlds"][b]
        L = self._L(b)
        size = L.size if L else 40.0
        s = min(W, H) / size
        ox, oy = (W - size * s) / 2, (H - size * s) / 2

        def px(x: float, z: float) -> tuple[float, float]:
            return ox + x * s, oy + z * s

        img = Image.new("RGB", (W, H), (20, 20, 24))
        if L is not None:
            g = self._ground_image(b, L).resize((int(size * s), int(size * s)), Image.Resampling.NEAREST)
            img.paste(g, (int(ox), int(oy)))
        d = ImageDraw.Draw(img, "RGBA")
        light = float(w.get("light", 1.0))
        if light < 0.95:
            d.rectangle([ox, oy, ox + size * s, oy + size * s], fill=(0, 0, 40, int(150 * (1 - light))))
        if "heat" in ov:
            hm = self.scene.heat(b, heat)
            if hm.max() > 0:
                col = HEAT_COLORS.get(heat, (255, 200, 0))
                norm = np.sqrt(hm / hm.max())
                cs = self.scene.heat_cell * s
                for i, j in np.argwhere(norm > 0.02):
                    x0, y0 = px(i * self.scene.heat_cell, j * self.scene.heat_cell)
                    d.rectangle([x0, y0, x0 + cs, y0 + cs], fill=(*col, int(40 + 170 * norm[i, j])))
        if L is not None:
            for wl in L.walls:
                d.line([px(*wl["a"]), px(*wl["b"])], fill=tuple(wl["color"]), width=max(2, int(s * 0.2)))
        for o in w.get("objects", []):
            if o.get("hidden") or o.get("held_by"):
                continue
            cx, cy = px(*o["pos"])
            r = max(2.0, float(o["radius"]) * s)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(o["color"]), outline=(0, 0, 0))
        if "trail" in ov and len(trail) > 1:
            d.line([px(*p) for p in trail[-600:]], fill=(255, 230, 120, 200), width=2)
        font = _font(12)
        if "concepts" in ov:
            for c, cx, cz, _n in self.scene.concept_places(b):
                d.text(px(cx, cz), f"c{c}", fill=(255, 255, 255), font=font, stroke_width=1, stroke_fill=(0, 0, 0))
        x, z = w["pos"]
        ax, ay = px(x, z)
        rpos = self._recall_pos(rec, b, locate)
        if "recall" in ov and rpos is not None:
            rx, ry = px(rpos[0], rpos[1])
            d.line([rx - 6, ry - 6, rx + 6, ry + 6], fill=(120, 255, 255), width=3)
            d.line([rx - 6, ry + 6, rx + 6, ry - 6], fill=(120, 255, 255), width=3)
            d.line([ax, ay, rx, ry], fill=(120, 255, 255, 120), width=1)
        if "attention" in ov:
            for slot, (tgt, wgt) in enumerate(self._attention_targets(rec, b, rpos)):
                if wgt >= 0.2:
                    d.line([ax, ay, *px(tgt[0], tgt[2])], fill=SLOT_COLORS[slot % len(SLOT_COLORS)],
                           width=max(1, int(1 + 3 * wgt)))
        cg = w.get("caregiver")
        if cg:
            cx, cy = px(*cg["pos"])
            d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=CAREGIVER_COLOR, outline=(255, 255, 255))
            if "caregiver" in ov:
                dist = math.hypot(cg["pos"][0] - x, cg["pos"][1] - z)
                d.line([ax, ay, cx, cy], fill=(255, 255, 255, 110), width=1)
                d.text(((ax + cx) / 2, (ay + cy) / 2), f"{dist:.1f} m", fill=(255, 255, 255), font=font)
        h = float(w["heading"])
        tip = (ax + 12 * math.cos(h), ay + 12 * math.sin(h))
        left = (ax + 7 * math.cos(h + 2.5), ay + 7 * math.sin(h + 2.5))
        right = (ax + 7 * math.cos(h - 2.5), ay + 7 * math.sin(h - 2.5))
        d.polygon([tip, left, right], fill=AGENT_COLOR if w.get("alive", True) else (90, 90, 90),
                  outline=(0, 0, 0))
        if "drives" in ov:
            self._drive_bars(d, rec, b, ax + 14, ay - 18, 6, 26)
        return img

    # ------------------------------------------------------------------ eyes
    def _eyes(self, rec: dict[str, Any], b: int, W: int, H: int, ov: set[str], eye: np.ndarray | None,
              ghost: np.ndarray | None) -> Image.Image:
        img = Image.new("RGB", (W, H), (15, 15, 18))
        d = ImageDraw.Draw(img)
        font = _font(13)
        eye = eye if eye is not None else np.asarray(rec["worlds"][b].get("vision"), np.uint8)
        show_ghost = "ghost" in ov and ghost is not None
        n = 2 if show_ghost else 1
        side = int(min((W - 10 * (n + 1)) / n, H - 40))
        x0 = (W - n * side - 10 * (n - 1)) // 2
        img.paste(Image.fromarray(eye).resize((side, side), Image.Resampling.NEAREST), (x0, 24))
        d.text((x0, 6), f"what the body sees ({eye.shape[1]}x{eye.shape[0]} px)", fill=(230, 230, 230), font=font)
        if show_ghost:
            g = Image.fromarray(np.asarray(ghost)).resize((side, side), Image.Resampling.NEAREST)
            img.paste(g, (x0 + side + 10, 24))
            d.text((x0 + side + 10, 6), "world model's prediction before seeing it", fill=(230, 230, 230), font=font)
        return img

    def _hud(self, img: Image.Image, rec: dict[str, Any], b: int, view: str) -> None:
        w = rec["worlds"][b]
        d = ImageDraw.Draw(img)
        dp = float(w.get("day_phase", 0.0))
        hh, mm = int(dp * 24), int((dp * 24 % 1) * 60)
        state = "dead" if not w.get("alive", True) else "asleep" if w.get("asleep") else "awake"
        txt = (f"{view} · body {b} · step {rec['step']} · day {hh:02d}:{mm:02d} · light {float(w.get('light', 0)):.2f}"
               f"{' · rain' if w.get('rain') else ''} · {state}")
        d.text((6, img.height - 16), txt, fill=(255, 255, 255), font=_font(11), stroke_width=1, stroke_fill=(0, 0, 0))
