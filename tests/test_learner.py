import numpy as np
import torch

from brain.config import config_with
from brain.learner import LearningAgent
from brain.runtime import Life
from brain.workspace import TOKEN_NAMES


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
    # Evaluate on one fixed batch. (Before Phase 1 this compared random batches and passed easily
    # because most stored frames were black sleep frames; with real images batch noise is large.)
    fixed = a._sample()
    first = a.eval_world_model(fixed)
    for _ in range(100):
        a.update()
    last = a.eval_world_model(fixed)
    assert last < 0.8 * first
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


def test_workspace_ablation_and_memory(cfg, tmp_path):
    for enabled in (True, False):
        c = _cfg(cfg, tmp_path, **{"workspace.enabled": enabled, "governor.max_train_updates_per_s": 1000,
                                   "memory.index_every": 2})
        life = Life(c, run_id=f"ws{enabled}")
        life.run(90)
        a = life.agent
        assert (a.ws is not None) == enabled and a.updates > 0
        assert a.index.n > 20
        snap = a.snapshot()
        if enabled:
            att = np.array(snap["attention"])
            assert att.shape == (cfg.workspace.n_slots, len(a.token_names)) and np.allclose(att.sum(-1), 1, atol=1e-4)
            assert set(TOKEN_NAMES) <= set(a.token_names)  # plus "self" when meta.selfrep is on
        life.close()


def test_sleep_consolidation_record_and_dreams(cfg, tmp_path):
    c = _cfg(cfg, tmp_path, **{"governor.max_train_updates_per_s": 1000, "memory.index_every": 2,
                               "physiology.min_sleep_s": 5.0})
    life = Life(c, run_id="sl")
    life.run(60)
    w = life.envs[0].world
    w.sleep_pressure = 0.97  # the sleep reflex takes over
    life.run(40)
    w.sleep_pressure = 0.0
    w.damage = 0.6  # pain wakes the body
    life.run(10)
    # (a nap that began before training started has nothing to compare against, so skip those)
    rows = life.log.query("SELECT updates, wm_loss_before, wm_loss_after, dreams FROM sleeps "
                          "WHERE wm_loss_before IS NOT NULL ORDER BY end_step - start_step DESC")
    assert rows, "a sleep should be logged"
    updates, before, after, dreams = rows[0]
    assert updates > 0 and before is not None and after is not None and dreams > 0
    assert life.log.query("SELECT COUNT(*) FROM daydreams")[0][0] > 0
    life.close()


def test_retrieval_index_similarity():
    from brain.retrieval import Concepts, LatentIndex

    rng = np.random.default_rng(0)
    idx = LatentIndex(100, 4, rng)
    for i in range(50):
        idx.add(np.array([1, 0, 0, 0], np.float32) * (i % 2) + np.array([0, 1, 0, 0]) * (1 - i % 2),
                0, i, float(i), 0.0, 0.0, 0.0, np.zeros(10))
    rec, sim, _ = idx.similar(np.array([[0.9, 0.1, 0, 0]], np.float32), 3, 0, 100)
    assert sim[0] > 0.9 and rec[0, 0] > 0.9
    c = Concepts(2, 4, rng)
    c.recluster(idx.keys[: idx.n])
    assert len(set(c.assign(idx.keys[:4]).tolist())) == 2
