import time

import numpy as np

from brain.agent import NullAgent
from brain.clocks import N_TIME_FEATURES
from brain.config import config_with
from brain.runtime import Life


def _cfg(cfg, tmp_path, **kw):
    return config_with(cfg, **{"run.runs_dir": str(tmp_path), "train.enabled": False, **kw})


def test_life_runs_and_logs(cfg, tmp_path):
    life = Life(_cfg(cfg, tmp_path, **{"run.mode": "childhood", "run.n_worlds": 2}), run_id="a")
    assert isinstance(life.agent, NullAgent)
    assert life.run(120) == "max_steps"
    names = {r[0] for r in life.log.query("SELECT DISTINCT name FROM metrics")}
    assert {"drives/hunger", "brainstem/blend", "time/felt_rate"} <= names
    f = life.clocks.features()
    assert f.shape == (2, N_TIME_FEATURES) and np.all(np.abs(f) <= 1.5)
    assert life.snapshot["vision"].shape == (64, 64, 3)
    life.close()


def test_checkpoint_resume_blackout(cfg, tmp_path):
    c = _cfg(cfg, tmp_path)
    life = Life(c, run_id="r")
    life.run(30)
    pos = list(life.envs[0].world.pos)
    t_world = life.obs[0]["time"][0]
    life.close()
    time.sleep(0.2)
    life2 = Life(c, run_id="r", resume=True)
    assert life2.step == 30
    assert list(life2.envs[0].world.pos) == pos and life2.obs[0]["time"][0] == t_world
    assert life2.clocks.blackout[0] == 1.0 and life2.clocks.blackout_gap[0] > 0
    assert life2.log.query("SELECT COUNT(*) FROM events WHERE type='blackout'")[0][0] == 1
    life2.run(10)
    assert life2.step == 40
    life2.close()


def test_death_rebirth_and_stop(cfg, tmp_path):
    life = Life(_cfg(cfg, tmp_path), run_id="d")
    life.run(5)
    life.envs[0].world.damage, life.envs[0].world._dying_t = 1.0, 100.0  # dies on the next step
    life.run(3)
    assert len(life.deaths) == 1 and life.envs[0].world.alive and life.envs[0].world.lives >= 2
    life.close()

    life = Life(_cfg(cfg, tmp_path, **{"run.on_death": "stop"}), run_id="s")
    life.envs[0].world.damage, life.envs[0].world._dying_t = 1.0, 100.0
    assert life.run(10) == "death_stop"
    life.close()


def test_kill_switch_file(cfg, tmp_path):
    life = Life(_cfg(cfg, tmp_path), run_id="k")
    (life.run_dir / "KILL").write_text("x")
    assert life.run(1000) == "killed"
    assert life.step < 20 and not (life.run_dir / "KILL").exists()
    life.close()


def test_life_mode_paces_to_wall_clock(cfg, tmp_path):
    life = Life(_cfg(cfg, tmp_path, **{"run.mode": "life", "run.time_multiplier": 10.0}), run_id="p")
    t = time.time()
    life.run(20)  # 20 * 0.25 world-s / 10 = 0.5 s
    assert time.time() - t >= 0.45
    assert 7.0 < life.achieved_multiplier < 11.0
    life.close()
