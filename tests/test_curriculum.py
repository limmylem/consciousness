import numpy as np

import brain.curriculum as cur
from brain.config import config_with
from brain.curriculum import gates_pass
from brain.runtime import Life
from bridge.schema import Action
from simworld.world import World


def _cfg(cfg, tmp_path, **kw):
    return config_with(cfg, **{"run.runs_dir": str(tmp_path), "train.enabled": False, **kw})


def test_gate_logic(cfg):
    st = cfg.curriculum.stages[0]
    ok, _ = gates_pass(st, [{"name": "stability", "passed": True}, {"name": "foraging", "score": 0.5}])
    assert ok
    ok, d = gates_pass(st, [{"name": "stability", "passed": True}, {"name": "foraging", "score": 0.1}])
    assert not ok and d["foraging.score"]["value"] == 0.1
    ok, _ = gates_pass(st, [{"name": "stability", "passed": None}, {"name": "foraging", "score": 0.9}])
    assert not ok  # an unmeasured gate never passes
    assert not gates_pass(cfg.curriculum.stages[-1], [])[0]  # the last stage has no gates


def test_regenerate_keeps_house_and_body(cfg):
    w = World(cfg.world, cfg.physiology)
    w.reset(0)
    for _ in range(5):
        w.step(Action.zero())
    t, energy, pos = w.t, w.energy, w.pos.copy()
    bushes0 = [b.copy() for b in w.layout.bushes]
    w.command("set_level", {"level": 2, "regenerate": True})
    assert w.t == t and w.energy == energy and np.allclose(w.pos, pos)
    assert any(not np.allclose(a, b) for a, b in zip(bushes0, w.layout.bushes))
    assert any(e["type"] == "world_changed" for e in w.step(Action.zero())["events"])


def test_caregiver_demonstrates_food_when_scaffolded(cfg):
    w = World(cfg.world, cfg.physiology)
    w.reset(0)
    w.command("scaffold", {"feeds": False, "demonstrates": True})
    w.caregiver.demo_timer = 0.0
    w.energy = 0.4
    seen = set()
    for _ in range(200):
        o = w.step(Action.zero())
        seen |= {e["type"] for e in o["events"]}
    assert "caregiver_demonstrates" in seen
    assert "caregiver_feeds" not in seen


def test_curriculum_advances_only_on_passing_gates(cfg, tmp_path, monkeypatch):
    c = _cfg(cfg, tmp_path, **{"run.mode": "childhood", "curriculum.check_every_steps": 10})
    life = Life(c, run_id="cur")
    world = life.envs[0].world  # type: ignore[attr-defined]
    assert life.curriculum.current.name == "nursery" and world.caregiver.feeds

    results = {"value": [{"name": "stability", "passed": False}, {"name": "foraging", "score": 0.0}]}
    monkeypatch.setattr("evals.benchmarks.run_suite", lambda *a, **k: results["value"])
    life.run(10)
    assert life.curriculum.stage == 0  # failing gates: no advance however long it runs

    results["value"] = [{"name": "stability", "passed": True}, {"name": "foraging", "score": 0.3}]
    life.run(10)
    assert life.curriculum.current.name == "weaning"
    assert not world.caregiver.feeds and world.caregiver.demonstrates
    types = {r[0] for r in life.log.query("SELECT type FROM events")}
    assert {"curriculum_check", "curriculum_advance"} <= types

    life.save_checkpoint()
    life.close()
    again = Life(c, run_id="cur", resume=True)
    assert again.curriculum.current.name == "weaning"
    again.close()
    assert cur.BENCH_FILE.exists()
