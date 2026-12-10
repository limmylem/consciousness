import numpy as np

from brain.brainstem import MASKS, Brainstem
from brain.config import config_with
from brain.drives import IDX, DriveInputs, Drives, zero_inputs
from bridge.schema import Action
from simworld.world import World


def _intero(energy=0.8, hyd=0.8, temp=0.5, dmg=0.0, sp=0.2, asleep=0.0, B=1):
    return np.tile(np.array([[energy, hyd, temp, dmg, sp, asleep]], np.float32), (B, 1))


def test_eating_is_rewarded_and_hunger_is_not(cfg):
    d = Drives(cfg.drives, 1)
    d.update(_intero(energy=0.3), zero_inputs(1), 0.25)
    r_eat = d.update(_intero(energy=0.55), zero_inputs(1), 0.25)
    r_starve = d.update(_intero(energy=0.5), zero_inputs(1), 0.25)
    assert r_eat[0] > 1.0 and r_starve[0] < 0


def test_death_is_worse_than_a_bad_life(cfg):
    d = Drives(cfg.drives, 1)
    gamma, dt = cfg.neuromod.gamma_max, cfg.world.dt
    d.update(_intero(energy=0.0, hyd=0.1, dmg=0.6), zero_inputs(1), dt)
    bad_life_value = -cfg.drives.level_weight * d.deviation()[0] * dt / (1 - gamma)
    assert d.death_reward(gamma, dt) < bad_life_value


def test_drives_bounded_and_stress_capped(cfg):
    d = Drives(cfg.drives, 3)
    rng = np.random.default_rng(0)
    for _ in range(5000):
        inp = DriveInputs(rng.random(3), rng.random(3), rng.normal(size=3), rng.random(3) < 0.01,
                          rng.random(3) * 0.2, np.zeros(3))
        d.update(_intero(energy=0.0, hyd=0.0, dmg=1.0, B=3), inp, 0.25)
        assert np.all((d.x >= 0) & (d.x <= 1))
    assert d["stress"].max() <= cfg.drives.stress_cap + 1e-6


def _obs(B=1, **kw):
    o = {"touch": np.zeros((B, 7), np.float32), "chem": np.zeros((B, 7), np.float32),
         "intero": _intero(B=B), "audio_dir": np.zeros((B, 3), np.float32),
         "proprio": np.zeros((B, 12), np.float32), "vision": np.zeros((B, 64, 64, 3), np.uint8)}
    o.update(kw)
    return o


def test_reflexes_fire(cfg):
    bs = Brainstem(cfg.brainstem, 1, np.random.default_rng(0))
    d = Drives(cfg.drives, 1).x
    chem = np.zeros((1, 7), np.float32)
    chem[0, 3] = 1.0  # sweet
    touch = np.zeros((1, 7), np.float32)
    touch[0, 1] = 0.5  # palm
    _, act, _, _ = bs.propose(_obs(chem=chem, touch=touch), d, 0.25)
    assert act["mouth"][0] == 1.0 and act["grasp"][0] == 1.0
    # loud sound on the left: orient left, then a sudden loud onset -> startle back away
    _, act, _, _ = bs.propose(_obs(audio_dir=np.array([[1.0, 0.0, 0.45]], np.float32)), d, 0.25)
    assert act["orienting"][0] > 0
    prop, act, _, _ = bs.propose(_obs(audio_dir=np.array([[1.0, 0.0, 0.95]], np.float32)), d, 0.25)
    assert act["startle"][0] == 1.0 and prop["startle"][0, 0] == -1.0
    # sleep pressure forces sleep
    _, _, _, sleep = bs.propose(_obs(intero=_intero(sp=0.97)), d, 0.25)
    assert sleep[0] == 1


def test_blend_and_inhibition(cfg):
    bs = Brainstem(cfg.brainstem, 2, np.random.default_rng(0))
    prop = {r: np.ones((2, 7), np.float32) for r in MASKS}
    act = {r: np.zeros(2, np.float32) for r in MASKS}
    act["mouth"][0] = 1.0
    out, w = bs.blend(np.full((2, 7), -1.0, np.float32), prop, act)
    assert out[0, 6] == 1.0 and out[1, 6] == -1.0 and w[0, :6].sum() == 0
    for _ in range(2000):
        bs.update_competence(np.ones(1))
    assert bs.beta["mouth"] < 0.05 and bs.beta["pain_withdrawal"] == cfg.brainstem.beta_min_safety
    assert bs.beta["sleep_need"] == 1.0
    off = Brainstem(config_with(cfg, **{"brainstem.inhibition": False}).brainstem, 1,
                    np.random.default_rng(0))
    off.update_competence(np.ones(1))
    assert off.mean_blend() == 1.0


def test_toggle_disables_reflex(cfg):
    c = config_with(cfg, **{"brainstem.reflexes.mouth": False})
    bs = Brainstem(c.brainstem, 1, np.random.default_rng(0))
    chem = np.zeros((1, 7), np.float32)
    chem[0, 3] = 1.0
    _, act, _, _ = bs.propose(_obs(chem=chem), Drives(c.drives, 1).x, 0.25)
    assert act["mouth"][0] == 0.0


def test_brainstem_only_body_lives(cfg):
    """Reflexes alone keep the loop running with drives in range (no learning yet)."""
    w = World(cfg.world, cfg.physiology)
    o = w.reset(0)
    bs = Brainstem(cfg.brainstem, 1, np.random.default_rng(0))
    dr = Drives(cfg.drives, 1)
    keys = ("touch", "chem", "intero", "audio_dir", "proprio", "vision")
    for _ in range(800):
        ob = {k: o[k][None] for k in keys}
        dr.update(ob["intero"], zero_inputs(1), cfg.world.dt)
        prop, act, vocal, sleep = bs.propose(ob, dr.x, cfg.world.dt)
        a, _ = bs.blend(np.zeros((1, 7), np.float32), prop, act)
        o = w.step(Action(a[0], int(vocal[0]), int(sleep[0])))
        assert np.all((dr.x >= 0) & (dr.x <= 1))
    assert IDX["mood"] == 9
