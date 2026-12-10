"""Phase 1 fixes: vision quality gate, sleep gating, arousal dynamics, slot diversity, per-reflex inhibition."""

import tempfile

import numpy as np
import pytest
import torch

from brain.brainstem import INHIBITABLE, Brainstem
from brain.config import config_with, load_config
from brain.drives import IDX, NAMES, DriveInputs, Drives
from brain.memory import Replay
from brain.runtime import Life
from brain.vision_quality import CODE, label
from brain.workspace import slot_similarity
from bridge.schema import Action
from simworld.world import World


def _walk(w: World, n: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.3, 0.3), 0, 0, 0, 0], np.float32)
        out.append(w.step(Action(a, 0, 0)))
    return out


# ---------------------------------------------------------------- 1.1 vision
def test_daylight_camera_is_not_black(cfg):
    """Awake, eyes open, daytime: every frame is above the dark threshold and has structure."""
    w = World(cfg.world, cfg.physiology)
    w.reset(0)
    w.command("set_time", {"t": 0.5 * cfg.world.day_length_s})  # noon
    for o in _walk(w, 120):
        assert o["intero"][5] == 0.0
        br = o["vision"].mean()
        assert br > cfg.vision.dark_threshold, br
        assert o["vision"].std() > 10 * cfg.vision.blank_std


def test_dark_frame_labels(cfg):
    v = cfg.vision
    w = World(cfg.world, cfg.physiology)
    w.reset(0)
    w.command("set_time", {"t": 0.0})  # midnight
    night = _walk(w, 3)[-1]
    intero_awake = np.zeros((1, 6), np.float32)
    intero_asleep = intero_awake.copy()
    intero_asleep[0, 5] = 1.0

    def lab(vision, intero, **extra):
        return label({"vision": vision[None], "intero": intero, **extra}, v.dark_threshold, v.blank_std)

    _, code, ok = lab(night["vision"], intero_awake)
    assert code[0] == CODE["night"] and ok[0] == 1
    black = np.zeros_like(night["vision"])
    assert lab(black, intero_asleep)[1][0] == CODE["sleep"]
    assert lab(black, intero_awake)[1][0] == CODE["blank_error"]
    assert lab(np.full_like(black, 200), intero_awake)[2][0] == 0  # flat bright frame is a failure too
    assert lab(black, intero_awake, eyes_closed=np.ones(1))[1][0] == CODE["eyes_closed"]
    _, code, ok = label({"vision": black[None], "intero": intero_awake}, v.dark_threshold, v.blank_std,
                        dead=np.ones(1, bool))
    assert code[0] == CODE["dead"] and ok[0] == 1


def test_blank_frames_never_start_replay_windows():
    rng = np.random.default_rng(0)
    rep = Replay(1, 200, 8, 10, 10, rng, extra={"vis_blank": ()})
    rep.exclude_key = "vis_blank"
    for t in range(200):
        rep.add(0, {"vis_blank": float(t % 2 == 0), "priority": 1.0})
    b = rep.sample(256, 4)
    assert (b["vis_blank"][:, 0] == 0).all()


def test_blank_frames_are_masked_from_vision_loss(cfg, tmp_path):
    life = Life(config_with(cfg, **{"run.runs_dir": str(tmp_path), "train.warmup_steps": 10**9}), run_id="V")
    life.run(40)
    a = life.agent
    batch = a._sample()
    batch["vis_blank"] = torch.ones_like(batch["vis_blank"])
    loss, m, _ = a.world_model_loss(batch)
    a.opt_model.zero_grad()
    loss.backward()
    g = sum(float(p.grad.abs().sum()) for p in a.dec.vision.parameters() if p.grad is not None)
    assert g == 0.0 and m["vision/blank_in_batch"] == 1.0
    life.close()


def test_body_cannot_sleep_when_not_tired(cfg):
    w = World(cfg.world, cfg.physiology)
    w.reset(0)
    w.command("set_physiology", {"sleep_pressure": 0.1})
    o = w.step(Action(np.zeros(7, np.float32), 0, 1))
    assert o["intero"][5] == 0.0
    w.command("set_physiology", {"sleep_pressure": 0.8})
    o = w.step(Action(np.zeros(7, np.float32), 0, 1))
    assert o["intero"][5] == 1.0
    o = w.step(Action(np.zeros(7, np.float32), 3, 1))  # asleep: no deliberate sound
    assert not any(e["type"] == "vocal" for e in o["events"])


def test_vision_metrics_in_a_life(cfg, tmp_path):
    life = Life(config_with(cfg, **{"run.runs_dir": str(tmp_path)}), run_id="M")
    life.run(30)
    m = life.vision.metrics()
    assert m["vision/brightness"] > cfg.vision.dark_threshold
    assert m["vision/awake_day_bright_frac"] >= 0.95 and m["vision/blank_error_count"] == 0
    life.log.flush()
    names = {r[0] for r in life.log.query("SELECT DISTINCT name FROM metrics")}
    assert {"vision/brightness", "vision/blank_error_frac", "ws/slot_sim"} <= names
    life.close()


# ---------------------------------------------------------------- 1.2 arousal
def _inp(B=1, loud=0.0, vocal=0.0, surprise=0.0):
    z = np.zeros(B, np.float32)
    return DriveInputs(np.full(B, loud, np.float32), np.full(B, surprise, np.float32), z, z, z, z,
                       np.full(B, vocal, np.float32))


def _intero(dmg=0.0):
    return np.array([[0.85, 0.85, 0.5, dmg, 0.2, 0.0]], np.float32)


def test_arousal_spikes_and_decays(cfg):
    d = Drives(cfg.drives, 1)
    for _ in range(40):
        d.update(_intero(), _inp(), 0.25)
    base = d["arousal"][0]
    d.update(_intero(), _inp(loud=1.0), 0.25)
    peak = d["arousal"][0]
    assert peak > base + 0.4
    for _ in range(120):  # 30 world-seconds of quiet
        d.update(_intero(), _inp(), 0.25)
    assert d["arousal"][0] < base + 0.05
    d.update(_intero(dmg=0.15), _inp(), 0.25)  # fresh injury
    assert d["arousal"][0] > base + 0.4


def test_arousal_habituates_and_ignores_own_voice(cfg):
    d = Drives(cfg.drives, 1)
    for _ in range(40):
        d.update(_intero(), _inp(), 0.25)
    xs = []
    for i in range(240):  # a loud voice every other step for a minute
        d.update(_intero(), _inp(loud=1.0 if i % 2 == 0 else 0.0), 0.25)
        xs.append(d["arousal"][0])
    assert np.mean(xs[-40:]) < np.mean(xs[:8]) - 0.2  # habituated
    own = Drives(cfg.drives, 1)
    for _ in range(40):
        own.update(_intero(), _inp(), 0.25)
    b = own["arousal"][0]
    own.update(_intero(), _inp(loud=1.0, vocal=1.0), 0.25)
    assert own["arousal"][0] < b + 0.05


def _long_life(steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cfg = config_with(load_config("configs/tiny.yaml"), **{
        "run.runs_dir": tempfile.mkdtemp(), "run.mode": "childhood", "train.enabled": False,
        "curriculum.enabled": False, "run.metrics_every": 10**9, "run.snapshot_every": 10**9})
    life = Life(cfg, run_id="long")
    X, intero, since_touch, reborn = [], [], [], []
    awake_since_touch = 0.0  # social need only rises while awake
    deaths = 0
    for i in range(steps):
        life.tick()
        o = life.obs[0]
        died, deaths = len(life.deaths) > deaths, len(life.deaths)
        awake_since_touch = 0.0 if o["touch"][6] > 0.5 else awake_since_touch + cfg.world.dt * (o["intero"][5] < 0.5)
        if i % 10 == 0:
            X.append(life.drives.x[0].copy())
            intero.append(o["intero"].copy())
            since_touch.append(awake_since_touch)
            reborn.append(died)
    life.close()
    return np.array(X), np.array(intero), np.array(since_touch), np.array(reborn)


def _check_no_unjustified_pinning(X: np.ndarray, intero: np.ndarray, since_touch: np.ndarray,
                                  reborn: np.ndarray) -> None:
    lo, hi = X < 0.02, X > 0.98
    # homeostatic drives are read straight from physiology: an extreme is justified when the body is there
    phys = {"hunger": 1 - intero[:, 0], "thirst": 1 - intero[:, 1], "fatigue": intero[:, 4],
            "temperature": np.abs(intero[:, 2] - 0.5) * 2, "pain": intero[:, 3]}
    live = ~reborn  # on a death step the drives already belong to the newborn body
    for n, v in phys.items():
        assert np.allclose(X[live, IDX[n]], np.clip(v[live], 0, 1), atol=1e-5), n
    # social need may sit at 0 only soon after contact, and at 1 only after long without it (awake time)
    sn = IDX["social_need"]
    assert (since_touch[lo[:, sn]] <= 60).all()
    assert (since_touch[hi[:, sn]] >= 300).all()
    # hormone-like signals must move and must not sit at an extreme
    # stress may rest at 0 only while nothing is wrong (small homeostatic deviation, no pain)
    calm = (X[:, :5].max(1) < 0.5) & (X[:, IDX["pain"]] < 0.05)
    st = IDX["stress"]
    assert (lo[:, st] & ~calm).mean() < 0.05
    for n in ("curiosity", "arousal", "mood"):
        j = IDX[n]
        assert (lo[:, j] | hi[:, j]).mean() < 0.05, n
    ar = X[:, IDX["arousal"]]
    assert ar.std() > 0.05 and (ar > 0.9).mean() < 0.05 and ar.mean() < 0.6
    assert (X[:, IDX["stress"]] > 0.84).mean() < 0.5


def test_drives_not_pinned_short():
    X, intero, st, reborn = _long_life(4000)
    assert X.shape[1] == len(NAMES)
    _check_no_unjustified_pinning(X, intero, st, reborn)


@pytest.mark.slow
def test_drives_not_pinned_100k():
    """About 100k steps (7 world-hours) in the fallback world with reflexes only."""
    _check_no_unjustified_pinning(*_long_life(100_000))


# ---------------------------------------------------------------- 1.3 workspace
def test_slot_similarity_metric():
    same = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])
    diff = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert float(slot_similarity(same)) == pytest.approx(1.0)
    assert float(slot_similarity(diff)) == pytest.approx(0.0)


def test_diversity_loss_separates_slots(cfg, tmp_path):
    def run(weight: float) -> float:
        torch.manual_seed(0)
        c = config_with(cfg, **{"run.runs_dir": str(tmp_path), "train.warmup_steps": 10**9,
                                "workspace.diversity_weight": weight, "workspace.ortho_init": True})
        life = Life(c, run_id=f"D{weight}")
        life.run(60)
        a = life.agent
        a.replay.rng = np.random.default_rng(0)
        for _ in range(60):
            loss, _, _ = a.world_model_loss(a._sample())
            a.opt_model.zero_grad()
            loss.backward()
            a.opt_model.step()
        a.replay.rng = np.random.default_rng(1)
        sim = a.world_model_loss(a._sample())[1]["ws/slot_sim_train"]
        life.close()
        return sim

    assert run(1.0) < run(0.0) - 0.2


# ---------------------------------------------------------------- 1.4 reflex inhibition
def test_inhibition_is_per_reflex(cfg):
    bs = Brainstem(cfg.brainstem, 2, np.random.default_rng(0))
    n = cfg.brainstem.competence_min_evals
    for _ in range(n - 1):  # not enough evidence yet (one evaluation per call): nothing fades
        bs.update_competence({"mouth": np.array([1.0, np.nan])})
    assert bs.beta["mouth"] == 1.0
    for _ in range(300):
        bs.update_competence({"mouth": np.ones(2), "grasp": np.array([np.nan, np.nan]),
                              "novelty": np.zeros(2)})
    assert bs.beta["mouth"] < 0.1
    assert bs.beta["grasp"] == 1.0 and bs.beta["novelty"] == 1.0  # no evidence / never competent
    assert bs.evals_r["grasp"] == 0
    # competence at chance level does not count
    ch = Brainstem(cfg.brainstem, 1, np.random.default_rng(0))
    for _ in range(500):
        ch.update_competence({"grasp": np.array([float(np.random.rand() < cfg.brainstem.competence_chance)])})
    assert ch.beta["grasp"] > 0.85
    st = bs.state_dict()
    bs2 = Brainstem(cfg.brainstem, 2, np.random.default_rng(0))
    bs2.load_state_dict(st)
    assert bs2.competence_r == bs.competence_r and set(bs2.competence_r) == set(INHIBITABLE)


def test_untrained_brain_keeps_reflexes(cfg, tmp_path):
    """An uninformed world model must not make reflexes fade (the first run showed beta 0.79 everywhere)."""
    c = config_with(cfg, **{"run.runs_dir": str(tmp_path), "run.n_worlds": 2, "run.mode": "childhood",
                            "governor.max_train_updates_per_s": 1000, "brainstem.competence_min_evals": 2})
    life = Life(c, run_id="R")
    life.run(300)
    assert sum(life.brainstem.evals_r.values()) > 0
    assert min(life.brainstem.beta.values()) > 0.8
    life.close()


def test_ablation_switches(cfg):
    """arousal_mode=level restores the old pinning under sustained sound; per_reflex=False pools competence."""
    lvl = Drives(config_with(cfg, **{"drives.arousal_mode": "level"}).drives, 1)
    new = Drives(cfg.drives, 1)
    for _ in range(400):
        for d in (lvl, new):
            d.update(_intero(), _inp(loud=1.0), 0.25)
    assert lvl["arousal"][0] > 0.9 and new["arousal"][0] < 0.5
    pooled = Brainstem(config_with(cfg, **{"brainstem.per_reflex": False}).brainstem, 1, np.random.default_rng(0))
    for _ in range(300):
        pooled.update_competence({"mouth": np.ones(1), "grasp": np.array([np.nan])})
    assert pooled.beta["mouth"] == pooled.beta["grasp"] < 0.5
