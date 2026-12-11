"""Dashboard: FastAPI on 127.0.0.1, reading the live Life and its SQLite log.

Everything shown is an engineered signal (drives, attention weights, prediction error, ...).
UI text must not describe MIND as conscious or sentient.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response

from brain.png import encode_png, upscale
from bridge.schema import load_schema

from .adapter import WARNING, Adapter

STATIC = Path(__file__).with_name("static")


def _jsonable(x: Any) -> Any:
    """Plain JSON types; NaN and infinities become null (strict JSON has no NaN)."""
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    return x


def create_app(life: Any) -> FastAPI:
    app = FastAPI(title="MIND dashboard")
    adapter = Adapter(life.cfg.adapter.lexicon) if life.cfg.adapter.enabled else None

    def snap() -> dict[str, Any]:
        with life.lock:
            return dict(life.snapshot)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/app.js")
    def appjs() -> FileResponse:
        return FileResponse(STATIC / "app.js", media_type="application/javascript")

    @app.get("/api/state")
    def state() -> JSONResponse:
        s = {k: v for k, v in snap().items() if k != "vision"}
        return JSONResponse(_jsonable(s))

    @app.get("/api/camera.png")
    def camera(scale: int = 4) -> Response:
        v = snap().get("vision")
        if v is None:
            raise HTTPException(404, "no frame yet")
        return Response(encode_png(upscale(v, max(1, min(scale, 8)))), media_type="image/png")

    @app.get("/api/prediction.png")
    def prediction(scale: int = 4) -> Response:
        """The world model's reconstruction of the current view from its latent state."""
        agent = life.agent
        if not hasattr(agent, "dec"):
            raise HTTPException(404, "no world model")
        import torch

        with torch.no_grad():
            f = torch.cat([agent.h[:1], agent.z[:1]], -1)
            img = agent.dec.vision(f)[0]  # (3V, S, S)
            img = img.unflatten(0, (-1, 3)).movedim(1, -1).add(0.5).clamp(0, 1).mul(255).byte().cpu().numpy()
            img = life.spec.mosaic(img) if life.spec.views else img[0]  # several eyes: one mosaic
        return Response(encode_png(upscale(img, max(1, min(scale, 8)))), media_type="image/png")

    @app.get("/api/metrics")
    def metrics(names: str, last: int = 600) -> JSONResponse:
        out = {}
        for n in names.split(","):
            rows = life.log.query("SELECT step, world_t, value FROM metrics WHERE name=? ORDER BY step DESC LIMIT ?",
                                  (n, last))
            out[n] = rows[::-1]
        return JSONResponse(out)

    @app.get("/api/metric_names")
    def metric_names() -> list[str]:
        return [r[0] for r in life.log.query("SELECT DISTINCT name FROM metrics ORDER BY name")]

    @app.get("/api/table/{name}")
    def table(name: str, limit: int = 50) -> JSONResponse:
        allowed = {"sleeps": "end_step", "daydreams": "step", "benchmarks": "real_t", "lifelog": "step",
                   "inner_voice": "step", "episodes": "end_step"}
        if name not in allowed:
            raise HTTPException(404)
        life.log.flush()
        with life.log.lock:
            cur = life.log.db.execute(f"SELECT * FROM {name} ORDER BY {allowed[name]} DESC LIMIT ?", (limit,))
            cols = [c[0] for c in cur.description]
            rows = cur.fetchall()
        return JSONResponse([dict(zip(cols, r)) for r in rows])

    @app.get("/api/self")
    def self_model(limit: int = 12) -> JSONResponse:
        """Self-model layers, curriculum stage, inner voice vs outward speech (logged separately)."""
        life.log.flush()
        with life.log.lock:
            inner = life.log.db.execute("SELECT step, body, token, syllable FROM inner_voice ORDER BY step DESC "
                                        "LIMIT ?", (limit,)).fetchall()
            outward = life.log.db.execute("SELECT step, body, data FROM events WHERE type='vocal' ORDER BY step "
                                          "DESC LIMIT ?", (limit,)).fetchall()
        syl = load_schema()["syllables"]
        out = [{"step": r[0], "body": r[1], "token": json.loads(r[2])["token"]} for r in outward]
        for o in out:
            o["syllable"] = syl[o["token"] - 1] if 0 < o["token"] <= len(syl) else "?"
        inn = [{"step": r[0], "body": r[1], "token": r[2], "syllable": r[3]} for r in inner]
        if adapter is not None:
            for rows in (out, inn):
                for r in rows:
                    r["gloss"] = adapter.translate([r["token"]])
        st = life.curriculum
        return JSONResponse(_jsonable({
            **life.selfmodel.summary(), "inner": inn, "outward": out,
            "curriculum": {"enabled": st.cfg.enabled, "stage": st.current.name, "index": st.stage,
                           "last_check": st.history[-1] if st.history else None},
            "adapter": WARNING if adapter is not None else None}))

    @app.get("/api/events")
    def events(type: str | None = None, limit: int = 100) -> JSONResponse:
        if type:
            rows = life.log.query("SELECT step, world_t, body, type, data FROM events WHERE type=? "
                                  "ORDER BY step DESC LIMIT ?", (type, limit))
        else:
            rows = life.log.query("SELECT step, world_t, body, type, data FROM events ORDER BY step DESC LIMIT ?",
                                  (limit,))
        return JSONResponse([{"step": r[0], "world_t": r[1], "body": r[2], "type": r[3], "data": json.loads(r[4])}
                             for r in rows])

    @app.get("/api/memories")
    def memories(body: int = 0, limit: int = 40, order: str = "priority", min_world_t: float | None = None,
                 max_world_t: float | None = None, drive: str | None = None) -> JSONResponse:
        """Memory browser over episodic replay: by priority, recency, time window or a drive's level."""
        rep = getattr(life.agent, "replay", None)
        if rep is None:
            return JSONResponse([])
        n = int(rep.size[body])
        d = rep.data
        idx = np.arange(n)
        wt = d["world_t"][body, :n]
        m = np.ones(n, bool)
        if min_world_t is not None:
            m &= wt >= min_world_t
        if max_world_t is not None:
            m &= wt <= max_world_t
        idx = idx[m]
        from brain.drives import IDX

        if order == "recent":
            idx = idx[np.argsort(-wt[idx])]
        elif drive in IDX:
            idx = idx[np.argsort(-d["drives"][body, idx, IDX[drive]])]
        else:
            idx = idx[np.argsort(-d["priority"][body, idx])]
        out = []
        for i in idx[:limit]:
            out.append({"t": int(i), "world_t": float(wt[i]), "real_t": float(d["real_t"][body, i]),
                        "reward": float(d["reward"][body, i]), "priority": float(d["priority"][body, i]),
                        "surprise": float(d["surprise"][body, i]), "terminal": bool(d["terminal"][body, i]),
                        "drives": d["drives"][body, i].round(3).tolist()})
        return JSONResponse(out)

    @app.get("/api/memory/{body}/{t}.png")
    def memory_png(body: int, t: int) -> Response:
        rep = getattr(life.agent, "replay", None)
        if rep is None or t >= rep.size[body]:
            raise HTTPException(404)
        return Response(encode_png(upscale(life.spec.mosaic(rep.data["vision"][body, t]), 2)), media_type="image/png")

    @app.get("/api/indicators")
    def indicators() -> JSONResponse:
        """Phase 5 indicator checklist for this life, scored now from its log (evals/indicators.py)."""
        from evals.indicators import assess

        life.log.flush()
        return JSONResponse(_jsonable(assess(life.cfg, Path(life.run_dir))))

    @app.get("/api/concepts")
    def concepts() -> JSONResponse:
        c = getattr(life.agent, "concepts", None)
        if c is None or not c.ready:
            return JSONResponse({"ready": False})
        X = c.centroids - c.centroids.mean(0)
        u, s, vt = np.linalg.svd(X, full_matrices=False)
        xy = X @ vt[:2].T
        return JSONResponse({"ready": True, "xy": xy.tolist(), "counts": c.counts.tolist()})

    @app.post("/api/control")
    def control(body: dict[str, Any]) -> dict[str, Any]:
        act = body.get("action")
        if act == "pause":
            life.paused.set()
        elif act == "resume":
            life.paused.clear()
        elif act == "speed":
            v = float(body.get("value", 1.0))
            run = life.cfg.run.model_copy(update={"time_multiplier": v})
            life.cfg = life.cfg.model_copy(update={"run": run})
            life.log.note("control", f"time multiplier set to {v}")
        elif act == "kill":
            life.log.note("control", "kill switch pressed on the dashboard")
            life.kill()
        elif act == "checkpoint":
            life.request_checkpoint()  # saved by the life loop between steps
        else:
            raise HTTPException(400, f"unknown action {act!r}")
        return {"ok": True}

    @app.post("/api/caregiver")
    def caregiver(body: dict[str, Any]) -> dict[str, Any]:
        act = body.get("action")
        if act not in ("take_over", "release", "goto", "come", "say", "feed", "comfort", "give"):
            raise HTTPException(400, f"unknown caregiver action {act!r}")
        life.caregiver(int(body.get("body", 0)), act, body.get("args", {}))
        return {"ok": True}

    return app


def start_dashboard(life: Any, host: str = "127.0.0.1", port: int = 8765) -> Any:
    """Run uvicorn in a daemon thread. Returns the server (set .should_exit to stop)."""
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the dashboard binds to localhost only (no network access at runtime)")
    server = uvicorn.Server(uvicorn.Config(create_app(life), host=host, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    return server
