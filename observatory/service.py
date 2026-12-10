"""The observatory process: receives records from the life, stores the timeline, detects events,
narrates, and serves views over HTTP (127.0.0.1 by default).

Started by the launcher (brain/cli.py) in its own process. It only reads what the life publishes;
there is no channel back. Endpoints that write (bookmarks, forks) touch only the observatory's own
files and new run directories, never the running life.
"""

from __future__ import annotations

import contextlib
import io
import json
import multiprocessing as mp
import os
import queue
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from brain import checkpoint
from brain.config import Config

from .events import EventDetector
from .narrator import Narrator
from .notify import Notifier
from .render import OVERLAYS, Renderer
from .scene import LayoutInfo, Scene
from .timeline import Timeline

STATIC = Path(__file__).parent / "static"
VIEWS = ("god", "follow", "map", "eyes")
RUN_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


def _jpeg(a: np.ndarray | None, q: int) -> bytes | None:
    if a is None:
        return None
    buf = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def _unjpeg(b: bytes | None) -> np.ndarray | None:
    return None if b is None else np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


class Observatory:
    def __init__(self, cfg: Config, run_dir: Path):
        self.cfg, self.oc = cfg, cfg.observatory
        self.run_dir = run_dir
        self.timeline = Timeline(run_dir / "observatory" / "timeline.sqlite")
        self.scene = Scene(self.oc.trail_records, self.oc.heat_cell_m)
        saved = self.timeline.kv_get("scene")
        if saved:
            self.scene.load_state_dict(saved)
        self.events = EventDetector(self.oc, self.timeline.kv_get("firsts", []))
        self.narrator = Narrator(self.oc.narrator, self.oc.narrator_plugin)
        self.notifier = Notifier(self.oc.notify_desktop, self.oc.discord_webhook)
        self.renderer = Renderer(self.scene, quality=80)
        self.lock = threading.Lock()
        self.live: dict[str, Any] | None = None
        self.live_eyes: list[np.ndarray | None] = []
        self.live_ghost: np.ndarray | None = None
        self.live_idx: int | None = None
        self.received = 0
        self.ingest_seconds = 0.0
        self.render_seconds = 0.0
        self.frames_rendered = 0
        self._layout_cache: dict[tuple[int, int], LayoutInfo] = {}
        self._frame_cache: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._budget_lock = threading.Lock()
        self._next_render = 0.0
        self.cache_hits = 0
        self.budget_wait_s = 0.0

    # ------------------------------------------------------------------ ingest
    def ingest(self, rec: dict[str, Any]) -> int:
        t0 = time.perf_counter()
        eyes = [w.pop("vision", None) for w in rec["worlds"]]
        agent = rec.get("agent") or {}
        ghost = agent.pop("ghost", None)
        q = self.oc.thumb_quality
        eye_j = [_jpeg(e, q) for e in eyes]
        ghost_j = [_jpeg(ghost[b], q) if ghost is not None else None for b in range(len(rec["worlds"]))]
        with self.lock:
            self.scene.ingest(rec)
            idx = self.timeline.append(rec, eye_j, ghost_j)
            self.live, self.live_eyes, self.live_ghost, self.live_idx = rec, eyes, ghost, idx
        feed = self.events.process(rec)
        for ev in feed:
            ev["idx"] = idx
            self.timeline.add_event(idx, ev)
            self.notifier.notify(ev)
        if feed:
            self.timeline.kv_set("firsts", sorted(self.events.seen))
        for b, text, src in self.narrator.captions(self.scene, rec):
            self.timeline.add_caption(idx, b, text, src)
        pc = self.narrator.plugin_caption(feed)
        if pc:
            self.timeline.add_caption(idx, 0, pc, "plugin")
        self.received += 1
        if self.received % 100 == 0:
            self.timeline.kv_set("scene", self.scene.state_dict())
            self.timeline.enforce_cap(self.oc.storage_mb * 1e6)
        self.ingest_seconds += time.perf_counter() - t0
        return idx

    def close(self) -> None:
        self.timeline.kv_set("scene", self.scene.state_dict())
        self.timeline.close()

    # ------------------------------------------------------------------ queries
    def _layout(self, idx: int, b: int) -> LayoutInfo | None:
        d = self.timeline.layout_at(idx, b)
        if d is None:
            return None
        key = (b, hash(json.dumps(d["walls"])) ^ int(d.get("level", 0)))
        if key not in self._layout_cache:
            self._layout_cache[key] = LayoutInfo.from_dict(d)
        return self._layout_cache[key]

    def frame(self, view: str, body: int, idx: int | None, W: int, H: int, cam: dict[str, Any],
              overlays: set[str], heat: str, max_idx: int | None = None) -> bytes | None:
        """JPEG of one view. idx None = live; max_idx limits replay (spectator delay)."""
        W = int(min(max(W, 64), self.oc.max_view_px))
        H = int(min(max(H, 64), self.oc.max_view_px))
        live = idx is None and max_idx is None
        if live:
            with self.lock:
                rec, eyes, ghost, at = self.live, self.live_eyes, self.live_ghost, self.live_idx
        else:
            if idx is None or (max_idx is not None and idx > max_idx):
                idx = max_idx
            at = self.timeline.nearest(int(idx)) if idx is not None else None
        if at is None:
            return None
        key = (view, body, at, W, H, json.dumps(cam, sort_keys=True), tuple(sorted(overlays)), heat)
        if key in self._frame_cache:  # the same view of the same record: nothing to render
            self.cache_hits += 1
            self._frame_cache.move_to_end(key)
            return self._frame_cache[key]
        with self._budget_lock:  # keep rendering under render_budget of one core: viewers wait, the life doesn't
            wait = self._next_render - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, 2.0))
                self.budget_wait_s += min(wait, 2.0)
            t0, c0 = time.perf_counter(), time.thread_time()
            out = self._render_jpeg(live, rec if live else None, eyes if live else None, ghost if live else None,
                                    at, view, body, W, H, cam, overlays, heat)
            # the budget counts CPU time actually used, not time spent waiting for a busy CPU
            d, cpu = time.perf_counter() - t0, time.thread_time() - c0
            b = max(self.oc.render_budget, 1e-3)
            self._next_render = time.monotonic() + cpu / b - d
        self.render_seconds += cpu
        self.frames_rendered += 1
        if out is not None:
            self._frame_cache[key] = out
            while len(self._frame_cache) > 64:
                self._frame_cache.popitem(last=False)
        return out

    def _render_jpeg(self, live: bool, rec: dict[str, Any] | None, eyes: list[np.ndarray | None] | None,
                     ghost: np.ndarray | None, at: int, view: str, body: int, W: int, H: int, cam: dict[str, Any],
                     overlays: set[str], heat: str) -> bytes | None:
        if live:
            if rec is None or eyes is None:
                return None
            body = max(0, min(body, len(rec["worlds"]) - 1))
            img = self.renderer.render(rec, view, body, W, H, cam, overlays, heat,
                                       eye=eyes[body] if body < len(eyes) else None,
                                       ghost=ghost[body] if ghost is not None else None)
        else:
            near = at
            rec = self.timeline.record(near)
            if rec is None:
                return None
            body = max(0, min(body, len(rec["worlds"]) - 1))
            eye, gh = self.timeline.thumbs(near, body)
            img = self.renderer.render(rec, view, body, W, H, cam, overlays, heat,
                                       trail=self.timeline.trail(near, body, self.oc.trail_records),
                                       locate=self.timeline.locate, eye=_unjpeg(eye), ghost=_unjpeg(gh),
                                       layout=self._layout(near, body))
        return self.renderer.jpeg(img)

    def summary(self, rec: dict[str, Any] | None, idx: int | None) -> dict[str, Any]:
        if rec is None:
            return {"waiting": True}
        bodies = []
        for b, (w, bd) in enumerate(zip(rec["worlds"], rec["bodies"])):
            bodies.append({"pos": w["pos"], "heading": w["heading"], "asleep": w.get("asleep"),
                           "alive": w.get("alive", True), "day_phase": w.get("day_phase"), "light": w.get("light"),
                           "drives": bd["drives"], "caption": self.timeline.caption_at(idx, b) if idx is not None
                           else None, "caregiver": w.get("caregiver")})
        lo, hi, n = self.timeline.bounds()
        return {"run_id": rec.get("run_id"), "step": rec["step"], "idx": idx, "real_t": rec["real_t"],
                "world_t": rec["world_t"], "B": rec.get("B", len(bodies)), "mode": rec.get("mode"),
                "bodies": bodies, "compute": rec.get("compute", {}), "stage": rec.get("curriculum_stage"),
                "deaths": rec.get("deaths"), "first_idx": lo, "last_idx": hi, "frames": n}

    def stats(self) -> dict[str, Any]:
        return {"received": self.received, "ingest_ms": 1000 * self.ingest_seconds / max(self.received, 1),
                "frames_rendered": self.frames_rendered, "frame_cache_hits": self.cache_hits,
                "render_budget_wait_s": round(self.budget_wait_s, 1),
                "render_cpu_ms": 1000 * self.render_seconds / max(self.frames_rendered, 1),
                "timeline_mb": self.timeline.size_bytes() / 1e6, "storage_cap_mb": self.oc.storage_mb,
                "frames_deleted_by_cap": self.timeline.deleted_frames,
                "notifier": {"active": self.notifier.active, "sent": self.notifier.sent,
                             "errors": self.notifier.errors},
                "narrator_plugin_error": self.narrator.plugin_error}


# ---------------------------------------------------------------------- HTTP
def _parse_view(params: dict[str, str]) -> tuple[str, int, int, int, dict[str, Any], set[str], str]:
    view = params.get("view", "god")
    view = view if view in VIEWS else "god"
    try:
        cam = json.loads(params.get("cam", "{}") or "{}")
        if not isinstance(cam, dict):
            cam = {}
    except json.JSONDecodeError:
        cam = {}
    ov = {o for o in params.get("ov", ",".join(OVERLAYS)).split(",") if o in OVERLAYS}
    return (view, int(params.get("body", 0)), int(params.get("w", 640)), int(params.get("h", 400)), cam, ov,
            params.get("heat", "time"))


def create_app(obs: Observatory, spectator_only: bool = False) -> FastAPI:
    app = FastAPI(title="MIND observatory (read-only)")
    delay = obs.oc.spectator_delay_s

    def delayed_idx() -> int | None:
        return obs.timeline.idx_at_real_t(time.time() - delay)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / ("spectator.html" if spectator_only else "observatory.html"))

    @app.get("/spectator")
    def spectator() -> FileResponse:
        return FileResponse(STATIC / "spectator.html")

    @app.get("/static/{name}")
    def static(name: str) -> FileResponse:
        p = STATIC / name
        if p.parent != STATIC or not p.is_file():
            raise HTTPException(404)
        if spectator_only and name not in ("spectator.html", "observatory.js", "observatory.css"):
            raise HTTPException(404)
        return FileResponse(p)

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {"spectator_delay_s": delay, "record_every_s": obs.oc.record_every_s, "views": VIEWS,
                "overlays": OVERLAYS, "heat": ["time", "food", "pain", "sleep"], "spectator_only": spectator_only}

    @app.get("/api/spectator")
    def spectator_state() -> dict[str, Any]:
        idx = delayed_idx()
        rec = obs.timeline.record(idx) if idx is not None else None
        out = obs.summary(rec, idx)
        out["delay_s"] = delay
        out["events"] = obs.timeline.events(30, before_real_t=time.time() - delay)
        return out

    @app.get("/api/frame")
    def frame(request: Request) -> Response:
        p = dict(request.query_params)
        view, body, w, h, cam, ov, heat = _parse_view(p)
        idx = int(p["idx"]) if p.get("idx") not in (None, "", "-1", "live") else None
        max_idx = None
        if spectator_only or p.get("spectator"):
            max_idx = delayed_idx()
            if max_idx is None:
                raise HTTPException(404, "nothing old enough to show yet")
        jpg = obs.frame(view, body, idx, w, h, cam, ov, heat, max_idx=max_idx)
        if jpg is None:
            raise HTTPException(404, "no frame yet")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    if spectator_only:
        return app

    @app.get("/api/live")
    def live() -> dict[str, Any]:
        with obs.lock:
            rec, idx = obs.live, obs.live_idx
        out = obs.summary(rec, idx)
        out["events"] = obs.timeline.events(40)
        out["observatory"] = obs.stats()
        return out

    @app.get("/api/state")
    def state(idx: int) -> dict[str, Any]:
        near = obs.timeline.nearest(idx)
        return obs.summary(obs.timeline.record(near) if near is not None else None, near)

    @app.get("/api/timeline")
    def timeline() -> dict[str, Any]:
        lo, hi, n = obs.timeline.bounds()
        return {"first_idx": lo, "last_idx": hi, "frames": n, "bookmarks": obs.timeline.bookmarks(),
                "events": obs.timeline.events(300), "record_every_s": obs.oc.record_every_s}

    @app.post("/api/bookmark")
    def bookmark(body: dict[str, Any]) -> dict[str, Any]:
        a, b = int(body["idx_from"]), int(body.get("idx_to", body["idx_from"]))
        return {"id": obs.timeline.add_bookmark(a, b, str(body.get("label", ""))[:200])}

    @app.get("/api/checkpoints")
    def checkpoints() -> list[dict[str, Any]]:
        return checkpoint.list_checkpoints(obs.run_dir)

    @app.post("/api/fork")
    def fork(body: dict[str, Any]) -> JSONResponse:
        name, to = str(body.get("checkpoint", "")), str(body.get("to", ""))
        if not RUN_NAME.match(to) or not name.isdigit():
            raise HTTPException(400, "bad checkpoint or run name")
        dst = obs.run_dir.parent / to
        if dst.exists():
            raise HTTPException(409, f"run {to} already exists")
        try:
            checkpoint.fork(obs.run_dir, dst, name)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        return JSONResponse({"run": to, "from": name, "start": f"python -m brain.cli life --run {to} --resume"})

    return app


def _serve(app: Any, host: str, port: int) -> Any:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, name=f"observatory-http-{port}", daemon=True).start()
    return server


def run_process(q: Any, cfg_json: str, run_dir: str) -> None:
    """Entry point of the observatory process."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = Config.model_validate_json(cfg_json)
    if cfg.observatory.nice > 0 and hasattr(os, "nice"):
        with contextlib.suppress(OSError):
            os.nice(cfg.observatory.nice)  # yield the CPU to the life when both want it
    obs = Observatory(cfg, Path(run_dir))
    oc = cfg.observatory
    servers = [_serve(create_app(obs), oc.host, oc.port)]
    if oc.spectator_port:
        servers.append(_serve(create_app(obs, spectator_only=True), oc.host, oc.spectator_port))
    parent = os.getppid()
    try:
        while True:
            try:
                rec = q.get(timeout=1.0)
            except queue.Empty:
                if os.getppid() != parent:  # the life was killed without closing us: stop too
                    break
                continue
            if rec is None:
                break
            obs.ingest(rec)
    finally:
        for s in servers:
            s.should_exit = True
        obs.close()


class ObservatoryHandle:
    """Owned by the launcher: the queue the life publishes into, and the observatory process."""

    def __init__(self, cfg: Config, run_dir: Path):
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue(maxsize=cfg.observatory.queue_size)
        self.proc = ctx.Process(target=run_process, args=(self.queue, cfg.model_dump_json(), str(run_dir)),
                                name="mind-observatory", daemon=True)
        self.proc.start()
        self.url = f"http://{cfg.observatory.host}:{cfg.observatory.port}"

    def close(self, timeout: float = 15.0) -> None:
        with contextlib.suppress(queue.Full, ValueError, OSError):
            self.queue.put(None, timeout=2.0)
        self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.terminate()
