import numpy as np
import torch

from brain.config import config_with
from brain.learner import LearningAgent
from brain.runtime import Life


def _cfg(cfg, tmp_path, **kw):
    return config_with(cfg, **{"run.runs_dir": str(tmp_path), **kw})


def test_learning_life_trains_end_to_end(cfg, tmp_path):
    life = Life(_cfg(cfg, tmp_path, **{"run.n_worlds": 2, "run.mode": "childhood",
                                         "governor.max_train_updates_per_s": 1000}), run_id="L")
    assert isinstance(life.agent, LearningAgent)
    assert life.agent.n_params() < 50e6
    life.run(150)
    a = life.agent
    assert a.updates > 5
    m = a.last_metrics
    for k in ("wm/loss", "wm/kl", "ac/actor_loss", "ac/critic_loss", "curiosity/ensemble_loss"):
        assert np.isfinite(m[k]), k
    names = {r[0] for r in life.log.query("SELECT DISTINCT name FROM metrics")}
    assert "agent/surprise" in names and "wm/loss" in names
    life.close()


def test_world_model_learns_on_fixed_data(cfg, tmp_path):
    """On a fixed replay, repeated updates lower the world-model loss (the model can learn)."""
    life = Life(_cfg(cfg, tmp_path, **{"train.warmup_steps": 10**9}), run_id="W")
    life.run(120)  # fill replay without training
    a = life.agent
    torch.manual_seed(0)
    a.rng = np.random.default_rng(0)
    a.replay.rng = np.random.default_rng(0)
    first = [a.world_model_loss(a._sample())[1]["wm/loss"] for _ in range(3)]
    for _ in range(60):
        a.update()
    last = [a.world_model_loss(a._sample())[1]["wm/loss"] for _ in range(3)]
    assert np.mean(last) < 0.7 * np.mean(first)
    life.close()


def test_checkpoint_roundtrip_learning_agent(cfg, tmp_path):
    c = _cfg(cfg, tmp_path, **{"governor.max_train_updates_per_s": 1000})
    life = Life(c, run_id="C")
    life.run(60)
    w = life.agent.actor.mean.weight.detach().clone()
    n = len(life.agent.replay)
    life.close()
    life2 = Life(c, run_id="C", resume=True)
    assert torch.equal(life2.agent.actor.mean.weight, w)
    assert len(life2.agent.replay) == n
    life2.run(5)
    life2.close()


def test_death_is_stored_as_terminal(cfg, tmp_path):
    life = Life(_cfg(cfg, tmp_path), run_id="D")
    life.run(3)
    life.envs[0].world.damage, life.envs[0].world._dying_t = 1.0, 100.0
    life.run(3)
    r = life.agent.replay
    term = np.nonzero(r.data["terminal"][0, : r.size[0]])[0]
    assert len(term) == 1
    i = term[0]
    assert r.data["reward"][0, i] < -10  # death value (D-010)
    assert r.data["is_first"][0, i + 2]  # dead row, then the new body's first row
    life.close()
