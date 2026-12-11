"""Vectorised numpy ray-caster: egocentric RGB (and depth) from the head camera.

A 2.5D renderer: ground is floor-cast from a material grid, walls are vertical
segments, everything else is an upright cylinder. Head pitch is a vertical
shear of the horizon. See docs/DECISIONS.md (D-004) for why this is enough.
"""

from __future__ import annotations

import numpy as np

from .layout import CELL, MATERIAL_COLORS, Layout, Obj

EYE_H = 0.45
MAX_D = 20.0


class Renderer:
    def __init__(self, size: int = 64, fov_deg: float = 90.0):
        self.S = size
        self.focal = (size / 2) / np.tan(np.radians(fov_deg) / 2)
        cols = (np.arange(size) - size / 2 + 0.5)
        self.col_off = np.arctan(cols / self.focal)  # angle offset per column (left = negative)
        self.cos_off = np.cos(self.col_off)
        self.rows = np.arange(size, dtype=np.float32)

    def render(self, layout: Layout, objs: list[Obj], pos: np.ndarray, heading: float,
               pitch: float, light: float, sky_rgb: np.ndarray, extra: list[Obj] | None = None,
               eye_h: float = EYE_H) -> tuple[np.ndarray, np.ndarray]:
        S, f = self.S, self.focal
        EYE_H = eye_h  # noqa: N806 (camera height; the infant's eyes move with its posture)
        # Columns sweep left->right; heading rotates counterclockwise, so screen-right is -angle.
        ang = heading - self.col_off
        dx, dz = np.cos(ang), np.sin(ang)
        horizon = S / 2 + np.tan(pitch) * f
        img = np.empty((S, S, 3), np.float32)
        depth = np.full((S, S), MAX_D, np.float32)
        r = self.rows[:, None]

        # ---- sky
        sky_mask = r < horizon
        img[:] = sky_rgb[None, None, :]

        # ---- floor
        below = (r - horizon) > 0.5
        perp = np.where(below, EYE_H * f / np.maximum(r - horizon, 0.5), MAX_D)
        dist = perp / self.cos_off[None, :]
        gx = pos[0] + dx[None, :] * dist
        gz = pos[1] + dz[None, :] * dist
        n = layout.ground.shape[0]
        gi = np.clip((gx / CELL).astype(np.int32), 0, n - 1)
        gj = np.clip((gz / CELL).astype(np.int32), 0, n - 1)
        floor_rgb = MATERIAL_COLORS[layout.ground[gi, gj]]
        # cheap texture: checker modulation so motion is visible
        checker = (((gx * 2).astype(np.int32) + (gz * 2).astype(np.int32)) & 1) * 0.08 + 0.92
        floor_rgb = floor_rgb * checker[..., None]
        fm = below & (dist < MAX_D)
        img[fm] = floor_rgb[fm]
        depth[fm] = dist[fm]

        # ---- walls (per column nearest hit)
        if layout.walls:
            A = np.stack([w.a for w in layout.walls])  # (W,2)
            B = np.stack([w.b for w in layout.walls])
            E = B - A
            # Solve pos + t*d = A + u*E for each column x wall
            den = dx[:, None] * E[None, :, 1] - dz[:, None] * E[None, :, 0]
            ax = A[None, :, 0] - pos[0]
            az = A[None, :, 1] - pos[1]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (ax * E[None, :, 1] - az * E[None, :, 0]) / den
                u = (ax * dz[:, None] - az * dx[:, None]) / den
            ok = (np.abs(den) > 1e-9) & (t > 0.05) & (u >= 0) & (u <= 1)
            t = np.where(ok, t, np.inf)
            wi = np.argmin(t, axis=1)
            tw = t[np.arange(S), wi]
            hit = np.isfinite(tw)
            heights = np.array([w.height for w in layout.walls])
            colors = np.array([w.color for w in layout.walls], np.float32)
            for c in np.nonzero(hit)[0]:
                d = tw[c]
                pd = d * self.cos_off[c]
                top = horizon - (heights[wi[c]] - EYE_H) * f / pd
                bot = horizon + EYE_H * f / pd
                r0, r1 = max(int(np.floor(top)), 0), min(int(np.ceil(bot)), S)
                if r1 <= r0:
                    continue
                col = depth[r0:r1, c]
                m = d < col
                shade = 0.85 if abs(E[wi[c], 0]) > abs(E[wi[c], 1]) else 1.0
                img[r0:r1, c][m] = colors[wi[c]] * shade
                col[m] = d

        # ---- cylinders (far to near)
        allobjs = [o for o in objs if not o.hidden] + (extra or [])
        if allobjs:
            P = np.stack([o.pos for o in allobjs])
            order = np.argsort(-np.hypot(P[:, 0] - pos[0], P[:, 1] - pos[1]))
            for k in order:
                o = allobjs[k]
                ox, oz = o.pos[0] - pos[0], o.pos[1] - pos[1]
                tc = ox * dx + oz * dz  # projection of centre on each ray
                d2 = ox * ox + oz * oz - tc * tc
                hitc = (tc > 0.05) & (d2 < o.radius**2)
                if not hitc.any():
                    continue
                th = tc - np.sqrt(np.maximum(o.radius**2 - d2, 0.0))
                th = np.maximum(th, 0.05)
                cs = np.nonzero(hitc)[0]
                pd = th[cs] * self.cos_off[cs]
                top = horizon - (o.y_base + o.height - EYE_H) * f / pd
                bot = horizon - (o.y_base - EYE_H) * f / pd
                rr = self.rows[:, None]
                span = (rr >= top[None, :]) & (rr < bot[None, :])
                dd = np.broadcast_to(th[cs][None, :], (S, len(cs)))
                vis = span & (dd < depth[:, cs])
                if not vis.any():
                    continue
                # simple shading across the cylinder (edge darker)
                edge = 1.0 - 0.35 * (d2[cs] / max(o.radius**2, 1e-6))
                rgb = np.array(o.color, np.float32)[None, :] * edge[:, None]
                sub = img[:, cs]
                sub[vis] = np.broadcast_to(rgb[None, :, :], (S, len(cs), 3))[vis]
                img[:, cs] = sub
                dsub = depth[:, cs]
                dsub[vis] = dd[vis]
                depth[:, cs] = dsub

        # ---- lighting and distance fog
        lit = 0.25 + 0.75 * light
        fog = np.clip(depth / MAX_D, 0, 1)[..., None] ** 1.5
        out = img * lit
        out = out * (1 - fog) + sky_rgb[None, None, :] * fog
        out[sky_mask & (depth >= MAX_D)] = sky_rgb
        return np.clip(out, 0, 255).astype(np.uint8), (depth / MAX_D).astype(np.float16)
