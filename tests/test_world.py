import numpy as np

from bridge.schema import Action, validate_obs
from simworld.world import World


def _w(cfg):
    w = World(cfg.world, cfg.physiology)
    return w, w.reset(0)


def test_reproducible(cfg):
    w1, o1 = _w(cfg)
    w2, o2 = _w(cfg)
    rng = np.random.default_rng(1)
    for _ in range(30):
        a = Action(rng.uniform(-1, 1, 7).astype(np.float32), 0, 0)
        o1, o2 = w1.step(a), w2.step(a)
    np.testing.assert_array_equal(o1["vision"], o2["vision"])
    np.testing.assert_array_equal(o1["intero"], o2["intero"])


def test_long_random_run_stays_valid(cfg):
    w, o = _w(cfg)
    rng = np.random.default_rng(2)
    for i in range(600):
        a = Action(rng.uniform(-1, 1, 7).astype(np.float32), int(rng.random() < 0.05), 0)
        o = w.step(a)
        if i % 50 == 0:
            validate_obs(o, 64)
        assert 0.3 <= w.pos[0] <= 39.7 and 0.3 <= w.pos[1] <= 39.7
    assert np.all((o["intero"] >= 0) & (o["intero"] <= 1))


def test_eating_fruit_restores_energy(cfg):
    w, _ = _w(cfg)
    w.energy = 0.3
    fruit = next(o for o in w.objs if o.kind == "fruit")
    w.pos = fruit.pos - w.forward() * 0.3
    o = w.step(Action(np.array([0, 0, 0, 0, 0, 0, 1], np.float32)))
    assert any(e["type"] == "ate" for e in o["events"])
    assert o["chem"][3] > 0.5  # sweet taste
    assert w.energy > 0.5


def test_grasp_and_release(cfg):
    w, _ = _w(cfg)
    oid = w.command("spawn", {"kind": "ball", "pos": (w.hand_pos(0)).tolist()})["oid"]
    o = w.step(Action(np.array([0, 0, 0, 1, -1, 0, 0], np.float32)))
    o = w.step(Action(np.array([0, 0, 0, 1, -1, 0, 0], np.float32)))
    assert w.held[0] == oid and o["touch"][1] == 1.0
    for _ in range(3):
        o = w.step(Action(np.array([0, 0, 0, -1, -1, 0, 0], np.float32)))
    assert w.held[0] is None


def test_hot_zone_hurts_and_sleep_reduces_pressure(cfg):
    w, _ = _w(cfg)
    w.command("teleport", {"pos": [13.0, 5.0]})
    for _ in range(20):
        w.step(Action.zero())
    assert w.damage > 0.1 and w.body_temp > 0.5
    w2, _ = _w(cfg)
    w2.sleep_pressure = 0.8
    for _ in range(100):
        o = w2.step(Action(np.zeros(7, np.float32), 0, 1))
    assert o["intero"][5] == 1.0 and w2.sleep_pressure < 0.8
    assert o["vision"].max() == 0  # eyes closed


def test_day_night_and_caregiver_responds(cfg):
    w, _ = _w(cfg)
    day = w.light()
    w.t += cfg.world.day_length_s * 0.5
    assert w.light() < day
    w.t -= cfg.world.day_length_s * 0.5
    responded = False
    for i in range(200):
        o = w.step(Action(np.zeros(7, np.float32), vocal=4 if i < 3 else 0))
        responded |= any(e["type"] in ("caregiver_responds", "caregiver_touch") for e in o["events"])
    assert responded


def test_death_by_injury_and_respawn(cfg):
    w, _ = _w(cfg)
    w.command("teleport", {"pos": [13.0, 5.0]})  # stand on the hot stove
    died = None
    for _ in range(400):
        o = w.step(Action.zero())
        if o["terminal"]:
            died = next(e for e in o["events"] if e["type"] == "died")
            break
    assert died is not None and died["cause"] == "injury"
    o = w.step(Action(np.ones(7, np.float32)))
    assert not w.alive and o["vision"].max() == 0 and not o["terminal"]
    w.command("respawn")
    o = w.step(Action.zero())
    assert w.alive and w.lives == 2 and o["intero"][3] < 0.1


def test_death_by_starvation(cfg):
    w, _ = _w(cfg)
    w.command("set_physiology", {"energy": 0.0})
    w.energy = 0.0
    steps = int(cfg.physiology.starve_s / cfg.world.dt) + 5
    causes = []
    for _ in range(steps):
        w.energy = 0.0
        causes += [e["cause"] for e in w.step(Action.zero())["events"] if e["type"] == "died"]
    assert causes == ["starvation"]


def test_immortal_flag(cfg):
    from brain.config import config_with

    c = config_with(cfg, **{"physiology.mortal": False})
    w = World(c.world, c.physiology)
    w.reset(0)
    w.command("teleport", {"pos": [13.0, 5.0]})
    for _ in range(400):
        assert not w.step(Action.zero())["terminal"]
    assert w.alive


def test_no_tunnelling_through_walls(cfg):
    w, _ = _w(cfg)
    rng = np.random.default_rng(5)
    x0, z0, x1, z1 = w.layout.house
    for _ in range(2000):
        inside_before = w.indoors(w.pos)
        a = Action(np.array([1.0, rng.uniform(-0.3, 0.3), 0, 0, 0, 0, 0], np.float32))
        w.step(a)
        if inside_before != w.indoors(w.pos):  # only possible through the door gap (x 8..10, z=12)
            assert 7.7 < w.pos[0] < 10.3 and 11.0 < w.pos[1] < 13.0, w.pos
