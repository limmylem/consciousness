"""Phase 2: exact resume, checkpoint retention and mirror, SIGTERM, parallel worlds, compute meter."""

import numpy as np
import torch

from brain import checkpoint
from brain.config import config_with
from brain.runtime import Life


def _cfg(cfg, tmp_path, **kw):
    base = {"run.runs_dir": str(tmp_path), "run.n_worlds": 2, "run.mode": "childhood",
            "run.time_multiplier": 0.0, "run.milestone_every_steps": None,
            "governor.max_train_updates_per_s": 1e9}  # no wall-clock throttling: updates are deterministic
    return config_with(cfg, **{**base, **kw})


def _fingerprint(life: Life) -> dict:
    a = life.agent
    out = {"step": life.step, "drives": life.drives.x.copy(), "clocks": life.clocks.features().copy(),
           "beta": dict(life.brainstem.beta), "vision": np.stack([o["vision"] for o in life.obs]),
           "pos": np.stack([e.world.pos for e in life.envs]), "updates": a.updates,
           "replay_vision": a.replay.data["vision"].copy(), "priority": a.replay.data["priority"].copy(),
           "index_n": a.index.n, "rng": a.rng.bit_generator.state["state"]["state"]}
    for name, mod in zip(a.MODULE_NAMES, a.modules()):
        for k, v in mod.state_dict().items():
            out[f"{name}.{k}"] = v.detach().cpu().clone()
    return out


def _assert_same(x: dict, y: dict) -> None:
    assert x.keys() == y.keys()
    for k in x:
        a, b = x[k], y[k]
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), k
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b, err_msg=k)
        else:
            assert a == b, k


def test_resume_is_exact(cfg, tmp_path):
    """Run 160 steps straight, or 70 + checkpoint + a new process-like Life + 90: same brain, same world."""
    c = _cfg(cfg, tmp_path, **{"run.blackout_signal": False})
    a = Life(c, run_id="straight")
    a.run(160)
    ref = _fingerprint(a)
    a.close()
    assert ref["updates"] > 10  # learning really happened across the resume point

    b = Life(c, run_id="split")
    b.run(70)
    b.close()
    b2 = Life(c, run_id="split", resume=True)
    assert b2.step == 70
    b2.run(90)
    _assert_same(ref, _fingerprint(b2))
    b2.close()


def test_blackout_signal_carries_gap(cfg, tmp_path):
    c = _cfg(cfg, tmp_path)
    life = Life(c, run_id="bo")
    life.run(20)
    life.close()
    d = checkpoint.latest(tmp_path / "bo")
    st = checkpoint.load_state(d)
    st["saved_real_t"] -= 3600.0  # pretend the machine was off for an hour
    (d / "state.json").write_text(__import__("json").dumps(st))
    life2 = Life(c, run_id="bo", resume=True)
    f = life2.clocks.features()
    assert np.allclose(f[:, 7], 1.0)  # blackout flag
    assert np.allclose(f[:, 8], np.log1p(life2.blackout_gap_s) / 16.0)
    assert life2.blackout_gap_s > 3600
    life2.close()
    off = Life(config_with(c, **{"run.blackout_signal": False}), run_id="bo", resume=True)
    assert np.all(off.clocks.features()[:, 7] < 1.0)
    off.close()


def test_replay_store_writes_only_changed_chunks(tmp_path):
    from brain.memory import Replay

    r = Replay(2, 400, 8, 3, 2, np.random.default_rng(0), chunk=50)
    row = {"vision": np.full((8, 8, 3), 7, np.uint8), "reward": 1.0}
    for _ in range(120):
        for b in range(2):
            r.add(b, row)
    d1, store = tmp_path / "c1", tmp_path / "store"
    d1.mkdir()
    s1 = r.save_incremental(d1, store)
    assert s1["chunks_written"] == 6  # 120 rows per body = 3 chunks of 50 (last one partial), 2 bodies
    r.add(0, row)  # one more row in body 0's third chunk
    d2 = tmp_path / "c2"
    d2.mkdir()
    assert r.save_incremental(d2, store)["chunks_written"] == 1
    r2 = Replay(2, 400, 8, 3, 2, np.random.default_rng(0), chunk=50)
    r2.load_incremental(d2, store)
    for k in r.data:
        np.testing.assert_array_equal(r.data[k], r2.data[k], err_msg=k)
    assert r2.total_added == r.total_added and (r2.ptr == r.ptr).all()


def test_retention_milestones_and_store_gc(cfg, tmp_path):
    c = _cfg(cfg, tmp_path, **{"run.keep_checkpoints": 2, "memory.persist_chunk": 16})
    life = Life(c, run_id="ret")
    life.run(10)
    life.save_checkpoint(milestone="test milestone")
    for _ in range(4):
        life.run(10)
    life.close()
    root = checkpoint.ckpt_root(tmp_path / "ret")
    names = sorted(p.name for p in root.iterdir() if p.name.isdigit())
    ms = [p.name for p in checkpoint.milestones(tmp_path / "ret")]
    assert ms == [f"{10:012d}"]
    assert names == sorted([ms[0], f"{40:012d}", f"{50:012d}"])  # 2 newest + the milestone
    store = {f.name for f in (root / checkpoint.STORE).iterdir()}
    assert store == checkpoint.referenced_chunks(root)  # nothing orphaned, nothing missing
    st = checkpoint.load_state(root / ms[0])
    assert st["meta"]["run_id"] == "ret" and st["meta"]["seed"] == c.run.seed and st["meta"]["git_commit"]
    # the milestone still restores (its replay chunks were kept)
    life2 = Life(c, run_id="ret2")
    life2.agent.load(root / ms[0], store=root / checkpoint.STORE)
    assert len(life2.agent.replay) == 2 * 10
    life2.close()


def test_mirror_restores_after_local_loss(cfg, tmp_path):
    import shutil

    mirror = tmp_path / "drive"
    c = _cfg(cfg, tmp_path / "local", **{"run.mirror_dir": str(mirror)})
    life = Life(c, run_id="m")
    life.run(40)
    w = life.agent.actor.mean.weight.detach().clone()
    life.close()
    assert life.mirror is not None and life.mirror.last_error is None
    assert checkpoint.latest(mirror / "m").name == f"{40:012d}"
    assert (mirror / "m" / "life.sqlite").exists()
    shutil.rmtree(tmp_path / "local")  # e.g. a fresh Colab VM: only Drive survives
    life2 = Life(c, run_id="m", resume=True)
    assert life2.step == 40 and life2.resumed_from == f"{40:012d}"
    assert torch.equal(life2.agent.actor.mean.weight, w)
    assert len(life2.agent.replay) == 2 * 40
    life2.close()
    assert checkpoint.latest_run(tmp_path / "local", mirror) == "m"


def _spawn(tmp_path, run_id, *sets):
    import os
    import subprocess
    import sys

    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    args = [sys.executable, "-m", "brain.cli", "childhood", "--config", "configs/tiny.yaml", "--no-adopted",
            "--run", run_id, "--set", f"run.runs_dir={tmp_path}", "--set", "run.n_worlds=2",
            "--set", "run.milestone_every_steps=null", *[x for s in sets for x in ("--set", s)]]
    return subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _wait_for(pred, timeout: float) -> None:
    import time

    t0 = time.time()
    while not pred():
        if time.time() - t0 > timeout:
            raise TimeoutError
        time.sleep(0.2)


def test_sigterm_checkpoints_then_exits(tmp_path):
    import signal

    p = _spawn(tmp_path, "term")
    lines: list[str] = []
    _wait_for(lambda: (lines.append(p.stdout.readline()) or "running" in lines[-1]), 120)
    import time

    time.sleep(4.0)
    p.send_signal(signal.SIGTERM)
    out = p.communicate(timeout=120)[0]
    assert p.returncode == 0, out
    assert "stopped: sigterm" in out
    d = checkpoint.latest(tmp_path / "term")
    assert d is not None and int(d.name) > 0  # nothing lost: the checkpoint is the last step
    from brain.logdb import LifeLog

    log = LifeLog(tmp_path / "term" / "life.sqlite")
    notes = [r[0] for r in log.query("SELECT message FROM lifelog WHERE kind='stop'")]
    log.close()
    assert any("reason=sigterm" in n and f"steps={int(d.name)}" in n for n in notes), notes


def test_sigkill_loses_at_most_one_interval(cfg, tmp_path):
    """A hard kill (no chance to save) loses at most the checkpoint interval; the life resumes."""
    import signal
    import time

    interval_s = 3.0
    p = _spawn(tmp_path, "hard", f"run.checkpoint_every_min={interval_s / 60}")
    _wait_for(lambda: len(list((tmp_path / "hard" / "ckpt").glob("0*"))) >= 2, 180)
    time.sleep(1.5)
    killed_at = time.time()
    p.send_signal(signal.SIGKILL)
    p.communicate(timeout=60)
    d = checkpoint.latest(tmp_path / "hard")
    lost_s = killed_at - checkpoint.load_state(d)["saved_real_t"]
    assert 0 <= lost_s <= interval_s + 5.0, lost_s  # interval plus one step and the save itself
    c = config_with(cfg, **{"run.runs_dir": str(tmp_path), "run.n_worlds": 2, "run.mode": "childhood"})
    life = Life(c, run_id="hard", resume=True)
    assert life.step == int(d.name) and life.resumed_from == d.name
    life.run(5)
    life.close()


def test_process_worlds_match_serial_worlds(cfg, tmp_path):
    """Worlds in worker processes give exactly the observations of in-process worlds, and checkpoint."""
    from brain.env import WorkerEnv

    runs = {}
    for par in ("serial", "process"):
        c = _cfg(cfg, tmp_path / par, **{"run.n_worlds": 3, "world.parallel": par, "world.workers": 2,
                                          "train.warmup_steps": 10**9})
        life = Life(c, run_id="p")
        assert isinstance(life.envs[0], WorkerEnv) == (par == "process")
        life.run(30)
        runs[par] = (np.stack([o["vision"] for o in life.obs]), life.drives.x.copy())
        pos = np.stack([e.world.pos for e in life.envs])
        life.close()
        if par == "process":
            life2 = Life(c, run_id="p", resume=True)  # worlds come back into the workers
            assert life2.step == 30
            np.testing.assert_array_equal(np.stack([e.world.pos for e in life2.envs]), pos)
            life2.run(3)
            life2.close()
    np.testing.assert_array_equal(runs["serial"][0], runs["process"][0])
    np.testing.assert_array_equal(runs["serial"][1], runs["process"][1])


def test_compute_meter_and_eta(cfg, tmp_path):
    from brain.compute import RateMeter

    m = RateMeter(window_s=10)
    for i in range(11):
        m.mark(i * 5, now=100.0 + i)  # 5 steps per second
    assert abs(m.rate - 5.0) < 1e-9 and abs(m.eta_s(50, 100) - 10.0) < 1e-9
    c = _cfg(cfg, tmp_path, **{"run.target_steps": 1000, "train.warmup_steps": 10**9})
    life = Life(c, run_id="cm")
    life.run(40)
    st = life.compute_stats()
    assert st["compute/steps_per_s"] > 0 and st["compute/body_steps_per_s"] == 2 * st["compute/steps_per_s"]
    assert 0 < st["compute/eta_s"] < 1e6 and st["compute/target_steps"] == 1000
    assert st["compute/ram_rss_mb"] > 10 and st["compute/ram_total_mb"] >= st["compute/ram_avail_mb"] > 0
    names = {r[0] for r in life.log.query("SELECT DISTINCT name FROM metrics")}
    assert "compute/steps_per_s" in names and "compute/ram_rss_mb" in names
    assert life.snapshot["compute"]["target_steps"] == 1000
    life.close()


def test_time_multiplier_in_childhood(cfg, tmp_path):
    import time

    c = _cfg(cfg, tmp_path, **{"run.time_multiplier": 20.0, "train.warmup_steps": 10**9})
    life = Life(c, run_id="tm")
    assert life.time_multiplier == 20.0
    t = time.time()
    life.run(40)  # 40 * 0.25 world-s / 20 = 0.5 s
    assert time.time() - t >= 0.45
    assert 14.0 < life.achieved_multiplier < 21.0
    life.close()
    assert Life(config_with(c, **{"run.time_multiplier": None}), run_id="tm2").time_multiplier == 0.0
