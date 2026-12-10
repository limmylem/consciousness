"""M2: each sense responds to the thing it is meant to sense."""

import numpy as np

from brain.config import config_with
from bridge.schema import Action, validate_obs
from simworld.world import World


def _w(cfg, **kw):
    c = config_with(cfg, **kw) if kw else cfg
    w = World(c.world, c.physiology)
    w.reset(0)
    return w


def test_hearing_direction_and_syllables(cfg):
    w = _w(cfg, **{"world.caregiver": True, "world.weather": False})
    w.heading = 0.0
    w.caregiver.pos = w.pos + np.array([0.0, 2.0])  # on the agent's left (+z is left of +x heading)
    w.caregiver.say([3])
    o = w.step(Action.zero())
    s, c, loud = o["audio_dir"]
    assert loud > 0.2 and s > 0.8  # positive sin = left
    w.caregiver.say([3])
    a = w.step(Action.zero())["audio_spec"]
    w.caregiver.say([8])
    b = w.step(Action.zero())["audio_spec"]
    assert np.abs(a - b).sum() > 1.0  # different syllables sound different


def test_smell_gradient_points_to_food(cfg):
    w = _w(cfg)
    fruit = next(o for o in w.objs if o.kind == "fruit")
    w.pos = fruit.pos + np.array([-3.0, 0.0])
    w.heading = 0.0  # facing the fruit
    o = w.step(Action.zero())
    assert o["chem"][0] > 0.1 and o["chem"][1] > 0.0
    w.heading = np.pi
    o = w.step(Action.zero())
    assert o["chem"][1] < 0.0


def test_touch_front_on_wall_and_proprio(cfg):
    w = _w(cfg)
    w.command("teleport", {"pos": [4.6, 8.0], "heading": np.pi})  # facing the west house wall
    o = None
    for _ in range(6):
        o = w.step(Action(np.array([1, 0, 0, 0, 0, 0, 0], np.float32)))
    assert o["touch"][3] > 0.3
    o = w.step(Action(np.array([0, 0, 1, 0, 0, 0, 0], np.float32)))
    assert o["proprio"][0] > 0  # head pitched up


def test_depth_and_light(cfg):
    w = _w(cfg, **{"world.depth": True})
    o = w.step(Action.zero())
    validate_obs(o, 64, depth=True)
    day = o["vision"].mean()
    w.t += cfg.world.day_length_s / 2
    night = w.step(Action.zero())["vision"].mean()
    assert night < day * 0.8


def test_occluder_hides_object(cfg):
    """An object behind a wall is not visible; in the open it is (basis for object permanence)."""
    w = _w(cfg, **{"world.caregiver": False})
    w.command("teleport", {"pos": [7.0, 6.0], "heading": 0.0, "pitch": 0.0})
    before = w.step(Action.zero())["vision"].copy()
    oid = w.command("spawn", {"kind": "ball", "pos": [11.0, 6.0], "radius": 0.3, "height": 0.6,
                              "color": [255, 0, 255]})["oid"]  # behind the partition at x=9
    hidden = w.step(Action.zero())["vision"]
    w.command("move_object", {"oid": oid, "pos": [8.0, 6.0]})
    shown = w.step(Action.zero())["vision"]
    changed = lambda a: int((np.abs(a.astype(int) - before).max(axis=2) > 20).sum())  # noqa: E731
    assert changed(hidden) == 0
    assert changed(shown) > 20
