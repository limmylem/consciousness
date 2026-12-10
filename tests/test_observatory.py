"""Phase 3: the observatory is read-only (determinism), cheap, and its parts work."""

import json
import math
import queue
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from test_phase2 import _assert_same, _cfg, _fingerprint

from brain.config import config_with
from brain.publish import Publisher
from brain.runtime import Life
from observatory.events import EventDetector
from observatory.narrator import Narrator, rule_caption
from observatory.notify import Notifier
from observatory.render import OVERLAYS, Renderer
from observatory.scene import Scene
from observatory.timeline import Timeline


def _life_with_publisher(c, run_id, every_s=0.0, maxsize=10_000):
    life = Life(c, run_id=run_id)
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    life.publisher = Publisher(config_with(c, **{"observatory.record_every_s": every_s}).observatory, q)
    return life, q


def test_observatory_does_not_change_the_life(cfg, tmp_path):
    """Same seed with and without the observatory: identical trajectories, weights and world."""
    for par in ("serial", "process"):
        c = _cfg(cfg, tmp_path / par, **{"world.parallel": par})
        a = Life(c, run_id="without")
        a.run(120)
        ref = _fingerprint(a)
        a.close()
        b, q = _life_with_publisher(c, "with")  # a record on every step, ghost decoded every time
        b.run(120)
        assert q.qsize() >= 100 and b.publisher.dropped == 0
        _assert_same(ref, _fingerprint(b))
        b.close()
        rec = q.get()
        assert "layout" in rec["worlds"][0] and rec["agent"]["ghost"].shape == (2, 64, 64, 3)


def test_full_queue_drops_instead_of_blocking(cfg, tmp_path):
    c = _cfg(cfg, tmp_path, **{"train.warmup_steps": 10**9})
    life, q = _life_with_publisher(c, "drop", maxsize=3)
    life.run(20)
    assert q.qsize() == 3 and life.publisher.dropped >= 15
    life.close()


# ---------------------------------------------------------------------- the observatory's parts


def _rec(step, pos=(10.0, 10.0), stress=0.0, events=(), stage=0, asleep=False, compute=None, B=1, phase=0.4,
         hunger=0.2):
    w = {"pos": list(pos), "heading": 0.0, "asleep": asleep, "alive": True, "day_phase": phase, "light": 1.0,
         "objects": [], "caregiver": {"pos": [20.0, 20.0]}}
    drives = {"hunger": hunger, "thirst": 0.1, "fatigue": 0.1, "temperature": 0.0, "pain": 0.0,
              "social_need": 0.0, "curiosity": 0.5, "arousal": 0.3, "stress": stress, "mood": 0.5}
    return {"step": step, "real_t": 1000.0 + step, "world_t": [step * 1.0] * B, "worlds": [dict(w) for _ in range(B)],
            "bodies": [{"drives": dict(drives)} for _ in range(B)], "events": list(events),
            "curriculum_stage": stage, "compute": compute or {}, "agent": {}}


def test_event_detector_firsts_once_and_concerns_rearm(cfg):
    oc = config_with(cfg, **{"observatory.stress_for_s": 10.0, "observatory.stuck_window_s": 20.0}).observatory
    det = EventDetector(oc)
    got = det.process(_rec(1, events=[{"type": "grasped", "kind": "cup", "body": 0}]))
    assert [e["type"] for e in got] == ["first_grasp"] and "cup" in got[0]["text"]
    assert det.process(_rec(2, events=[{"type": "grasped", "kind": "ball", "body": 0}])) == []  # only the first
    # falling asleep at dusk counts as bedtime anticipation; in bed as well
    got = det.process(_rec(3, phase=0.75, events=[{"type": "fell_asleep", "on_bed": True, "body": 0}]))
    assert {e["type"] for e in got} == {"first_sleep", "first_sleep_in_bed", "first_bedtime_anticipation"}
    # curriculum gate
    assert [e["type"] for e in det.process(_rec(4, stage=1))] == ["gate_stage_1"]
    # stress above threshold for long enough, once, then re-armed after it clears
    kinds = [e["type"] for t in range(10, 30) for e in det.process(_rec(t, stress=0.95, stage=1))]
    assert kinds == ["stress"]
    det.process(_rec(31, stress=0.1, stage=1))
    kinds = [e["type"] for t in range(40, 60) for e in det.process(_rec(t, stress=0.95, stage=1))]
    assert kinds == ["stress"]
    # a stuck loop: walking in a small circle
    kinds = [e["type"] for t in range(100, 160) for e in
             det.process(_rec(t, pos=(10 + 0.5 * math.cos(t), 10 + 0.5 * math.sin(t)), stage=1))]
    assert "stuck_loop" in kinds
    # compute concerns
    got = det.process(_rec(200, stage=1, compute={"governor/pressure": 0.9}))
    assert [e["type"] for e in got] == ["compute_governor"]
    # firsts survive a restart of the observatory
    det2 = EventDetector(oc, sorted(det.seen))
    assert det2.process(_rec(300, events=[{"type": "grasped", "kind": "cup", "body": 0}])) == []


def test_timeline_cap_keeps_bookmarks_and_reopens(tmp_path):
    tl = Timeline(tmp_path / "t.sqlite")
    blob = np.random.default_rng(0).integers(0, 255, 20_000, dtype=np.uint8).tobytes()  # incompressible
    for s in range(200):
        r = _rec(s)
        if s == 0:
            r["worlds"][0]["layout"] = {"size": 40.0, "walls": []}
        tl.append(r, [blob], [None])
    tl.add_bookmark(20, 29, "keep")
    tl.add_event(25, {"kind": "first", "type": "x", "text": "x", "step": 25})
    big = tl.size_bytes()
    removed = tl.enforce_cap(big / 3)
    assert removed > 100 and big / 4 < tl.size_bytes() <= big / 3  # under the cap, without overshooting
    assert (tmp_path / "t.sqlite").stat().st_size < big / 2  # the file shrinks too
    lo, hi, n = tl.bounds()
    assert hi == 199 and all(tl.record(i) is not None for i in range(20, 30))  # bookmarked frames survive
    assert tl.record(0) is None and lo == 20 and 40 < n < 100
    assert tl.layout_at(199, 0) == {"size": 40.0, "walls": []}  # layouts and positions outlive frames
    assert len(tl.trail(199, 0, 1000)) == 200
    assert tl.events(10)[0]["idx"] == 25
    tl.close()
    tl2 = Timeline(tmp_path / "t.sqlite")
    assert tl2.append(_rec(200), [None], [None]) == 200  # continues numbering
    tl2.close()


def test_narrator_rule_captions_and_plugin_gets_copies():
    sc = Scene()
    rec = _rec(1, hunger=0.9)
    sc.ingest(rec)
    text = rule_caption(sc, rec, 0)
    assert text.startswith("The agent is") and "hungry" in text  # one body: "the agent"
    two = _rec(1, hunger=0.9, B=2)
    assert rule_caption(sc, two, 1).startswith("Body 1 is")
    assert "asleep" in rule_caption(sc, _rec(2, asleep=True), 0)
    n = Narrator("rule")
    assert len(n.captions(sc, rec)) == 1 and n.captions(sc, rec) == []  # only on change
    got = []

    def plugin(events):
        got.extend(events)
        events[0]["text"] = "changed"
        return "a caption"

    n.plugin = plugin
    ev = [{"kind": "first", "text": "orig"}]
    assert n.plugin_caption(ev) == "a caption" and ev[0]["text"] == "orig"
    assert Narrator("off").captions(sc, rec) == []


def test_notifier_only_firsts_and_concerns_rate_limited(monkeypatch):
    sent = []
    nt = Notifier(discord_webhook="http://127.0.0.1:9/never", min_interval_s=60)
    monkeypatch.setattr(nt, "_send", lambda text: sent.append(text))
    assert not nt.notify({"kind": "info", "text": "x"})
    assert nt.notify({"kind": "first", "text": "first grasp", "step": 3})
    assert not nt.notify({"kind": "concern", "text": "stress"})  # rate limit
    time.sleep(0.05)
    assert len(sent) == 1 and "first grasp" in sent[0]
    assert not Notifier().active  # off by default: no outbound traffic


def test_brain_never_imports_the_observatory():
    code = ("import sys, brain.runtime, brain.publish, brain.learner, brain.env; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('observatory', 'PIL', 'dashboard')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    imports = re.compile(r"^\s*(from|import)\s+(observatory|dashboard\.adapter)\b", re.M)
    for f in Path("brain").glob("*.py"):
        if f.name != "cli.py":  # the launcher starts the observatory process; nothing else may touch it
            assert not imports.search(f.read_text()), f


def _service(cfg, tmp_path, steps=60, **kw):
    from observatory.service import Observatory

    c = _cfg(cfg, tmp_path, **{"observatory.record_every_s": 0.0, "run.checkpoint_every_min": 1e9, **kw})
    life, q = _life_with_publisher(c, "svc")
    life.run(steps)
    life.save_checkpoint()
    obs = Observatory(c, life.run_dir)
    while not q.empty():
        obs.ingest(q.get())
    return life, obs


def test_service_ingests_and_serves_every_view(cfg, tmp_path):
    from fastapi.testclient import TestClient

    from observatory.service import create_app

    life, obs = _service(cfg, tmp_path)
    cl = TestClient(create_app(obs))
    live = cl.get("/api/live").json()
    assert live["step"] == life.step and live["frames"] >= 55 and live["B"] == 2
    assert live["observatory"]["received"] == live["frames"]
    for view in ("god", "follow", "map", "eyes"):
        for params in ({}, {"idx": 5, "body": 1}):
            r = cl.get("/api/frame", params={"view": view, "w": 320, "h": 200, **params})
            assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and len(r.content) > 2000
    cam = json.dumps({"mode": "free", "x": 5, "y": 8, "z": 5, "yaw": 0.7, "pitch": -0.5})
    assert cl.get("/api/frame", params={"view": "god", "cam": cam, "ov": "", "w": 99999}).status_code == 200
    st = cl.get("/api/state", params={"idx": 3}).json()
    assert st["idx"] == 3 and st["step"] < life.step
    assert cl.post("/api/bookmark", json={"idx_from": 2, "idx_to": 6, "label": "b"}).json()["id"] == 1
    assert cl.get("/api/timeline").json()["bookmarks"][0]["label"] == "b"
    # fork from a checkpoint: a new run directory; the running life is not touched
    cks = cl.get("/api/checkpoints").json()
    assert cks and cks[-1]["step"] == life.step
    r = cl.post("/api/fork", json={"checkpoint": cks[-1]["name"], "to": "child"})
    assert r.status_code == 200 and (life.run_dir.parent / "child").is_dir()
    assert cl.post("/api/fork", json={"checkpoint": cks[-1]["name"], "to": "child"}).status_code == 409
    assert cl.post("/api/fork", json={"checkpoint": "../x", "to": "c2"}).status_code == 400
    assert cl.post("/api/fork", json={"checkpoint": cks[-1]["name"], "to": "../evil"}).status_code == 400
    assert cl.post("/api/fork", json={"checkpoint": "999999", "to": "c3"}).status_code == 404
    assert cl.get("/static/../service.py").status_code == 404
    life.close()
    obs.close()


def test_spectator_is_delayed_and_has_no_controls(cfg, tmp_path):
    from fastapi.testclient import TestClient

    from observatory.service import create_app

    life, obs = _service(cfg, tmp_path, steps=20, **{"observatory.spectator_delay_s": 3600.0})
    sp = TestClient(create_app(obs, spectator_only=True))
    assert sp.get("/api/spectator").json().get("waiting")  # nothing is an hour old yet
    assert sp.get("/api/frame", params={"view": "god"}).status_code == 404
    for path in ("/api/live", "/api/timeline", "/api/checkpoints", "/api/state?idx=1"):
        assert sp.get(path).status_code == 404
    assert sp.post("/api/fork", json={}).status_code in (404, 405)
    assert sp.post("/api/bookmark", json={}).status_code in (404, 405)
    assert "<button" not in sp.get("/").text and "<select" not in sp.get("/").text
    obs.oc.spectator_delay_s = 0.0
    sp = TestClient(create_app(obs, spectator_only=True))
    j = sp.get("/api/spectator").json()
    assert j["step"] == life.step and sp.get("/api/frame", params={"view": "map", "idx": 0}).status_code == 200
    life.close()
    obs.close()


def test_scene_state_survives_restart(cfg, tmp_path):
    life, obs = _service(cfg, tmp_path, steps=30)
    heat = obs.scene.heat(0, "time").sum()
    assert heat > 0
    obs.close()
    from observatory.service import Observatory
    again = Observatory(obs.cfg, life.run_dir)
    assert again.scene.heat(0, "time").sum() == pytest.approx(heat)
    assert again.events.seen == obs.events.seen
    again.close()
    life.close()


def test_renderer_draws_all_views_with_and_without_overlays(cfg, tmp_path):
    life, obs = _service(cfg, tmp_path, steps=10)
    rec = obs.live
    r = Renderer(obs.scene)
    for view in ("god", "follow", "map", "eyes"):
        for ov in (set(OVERLAYS), set()):
            img = r.render(rec, view, 1, 300, 180, {}, ov, "time", eye=obs.live_eyes[1], ghost=obs.live_ghost[1])
            assert img.size == (300, 180)
            a = np.asarray(img)
            assert a.std() > 5  # not a blank image
    life.close()
    obs.close()


@pytest.mark.slow
def test_observatory_process_end_to_end(cfg, tmp_path):
    """The real thing: a spawned observatory process fed by a running life, over HTTP."""
    import urllib.request

    from observatory.bench import _free_port, _wait_up
    from observatory.service import ObservatoryHandle

    port = _free_port()
    c = _cfg(cfg, tmp_path, **{"observatory.port": port, "observatory.record_every_s": 0.05})
    life = Life(c, run_id="proc")
    h = ObservatoryHandle(c, life.run_dir)
    life.publisher = Publisher(c.observatory, h.queue)
    _wait_up(f"http://127.0.0.1:{port}")
    life.run(80)
    deadline = time.time() + 30
    while time.time() < deadline:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/live") as r:
            j = json.loads(r.read())
        if j.get("step") == life.step:
            break
        time.sleep(0.2)
    assert j["step"] == life.step
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/frame?view=god&w=200&h=120") as r:
        assert r.headers["content-type"] == "image/jpeg"
    life.publisher = None
    h.close()
    assert not h.proc.is_alive()
    assert (life.run_dir / "observatory" / "timeline.sqlite").exists()
    life.close()
