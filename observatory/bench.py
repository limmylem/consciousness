"""Phase 3 acceptance (b): steps per second of the life with the observatory off, on, and on with a
viewer pulling frames. Runs are the same seed, so every run does exactly the same work (the
determinism test guarantees that), and the modes are interleaved so drift in the machine's speed
affects them alike.

    python -m observatory.bench --config configs/cpu.yaml --bodies 4 --steps 400 --repeats 3
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import socket
import statistics
import tempfile
import time
import urllib.request
from typing import Any

from brain.config import Config, config_with, load_config

MODES = ("off", "on", "on+viewer")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _viewer(base: str, stop: Any, frames: Any, fps: float, views: tuple[str, ...]) -> None:
    """A separate process acting as a browser: each view refreshed at `fps`."""
    period = 1.0 / fps
    while not stop.is_set():
        t0 = time.time()
        for v in views:
            try:
                with urllib.request.urlopen(f"{base}/api/frame?view={v}&w=640&h=400", timeout=5) as r:
                    r.read()
                with frames.get_lock():
                    frames.value += 1
            except OSError:
                pass  # not up yet, or no record yet
        time.sleep(max(0.0, period - (time.time() - t0)))


def _wait_up(base: str, timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(base + "/api/config", timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("observatory did not start")


def run_once(cfg: Config, mode: str, bodies: int, warmup: int, steps: int, fps: float) -> dict[str, Any]:
    from brain.publish import Publisher
    from brain.runtime import Life

    from .service import ObservatoryHandle

    port = _free_port()
    c = config_with(cfg, **{"run.runs_dir": tempfile.mkdtemp(prefix="mind-obsbench-"), "run.n_worlds": bodies,
                            "run.mode": "childhood", "run.time_multiplier": 0.0, "run.dashboard": False,
                            "run.checkpoint_every_min": 1e9, "run.milestone_every_steps": None,
                            "governor.max_train_updates_per_s": 1e9, "observatory.port": port})
    life = Life(c, run_id="bench")
    handle = viewer = None
    ctx = mp.get_context("spawn")
    stop, frames = ctx.Event(), ctx.Value("i", 0)
    if mode != "off":
        handle = ObservatoryHandle(c, life.run_dir)
        life.publisher = Publisher(c.observatory, handle.queue)
        _wait_up(f"http://127.0.0.1:{port}")
    for _ in range(warmup):
        life.tick()
    if mode == "on+viewer":
        viewer = ctx.Process(target=_viewer, args=(f"http://127.0.0.1:{port}", stop, frames, fps,
                                                   ("god", "follow", "map", "eyes")), daemon=True)
        viewer.start()
        time.sleep(2.0)
    f0, t0 = frames.value, time.perf_counter()
    for _ in range(steps):
        life.tick()
    wall = time.perf_counter() - t0
    row = {"mode": mode, "steps": steps, "seconds": round(wall, 2), "steps_per_s": steps / wall,
           "frames_served": frames.value - f0, "records": life.publisher.sent if life.publisher else 0,
           "dropped": life.publisher.dropped if life.publisher else 0,
           "publish_ms_per_record": (1000 * life.publisher.seconds
                                     / max(life.publisher.sent + life.publisher.dropped, 1)
                                     if life.publisher else 0.0)}
    stop.set()
    if viewer is not None:
        viewer.join(10)
    if handle is not None:
        life.publisher = None
        handle.close()
    life.close()
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--bodies", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--fps", type=float, default=2.0, help="viewer refresh rate per view (4 views)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg = config_with(cfg, **{k: json.loads(v) if v[:1] in "0123456789-[{tfn\"" else v})
    rows: list[dict[str, Any]] = []
    for r in range(a.repeats):
        order = MODES[r % 3:] + MODES[:r % 3]  # rotate so no mode always runs first
        for mode in order:
            row = run_once(cfg, mode, a.bodies, a.warmup, a.steps, a.fps)
            row["repeat"] = r
            rows.append(row)
            print(f"repeat {r} {mode:10s} {row['steps_per_s']:.2f} steps/s  frames {row['frames_served']}"
                  f"  records {row['records']}  publish {row['publish_ms_per_record']:.1f} ms", flush=True)
    off = statistics.median(x["steps_per_s"] for x in rows if x["mode"] == "off")
    summary = {}
    for mode in MODES:
        m = statistics.median(x["steps_per_s"] for x in rows if x["mode"] == mode)
        summary[mode] = {"median_steps_per_s": round(m, 3), "vs_off_pct": round(100 * (m / off - 1), 2)}
        print(f"{mode:10s} median {m:.2f} steps/s ({summary[mode]['vs_off_pct']:+.1f}% vs off)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"config": a.config, "bodies": a.bodies, "steps": a.steps, "rows": rows, "summary": summary},
                      f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
