import pathlib
import re

import numpy as np

from brain.config import config_with
from brain.runtime import Life
from brain.selfmodel import TRAITS, SelfModel
from dashboard.adapter import Adapter


def _cfg(cfg, tmp_path, **kw):
    return config_with(cfg, **{"run.runs_dir": str(tmp_path), "governor.max_train_updates_per_s": 1000, **kw})


def test_inner_voice_word_contrast_and_self_prediction(cfg, tmp_path):
    life = Life(_cfg(cfg, tmp_path, **{"run.mode": "childhood", "language.inner_after_vocal": 0,
                                         "language.loud_threshold": 0.0}), run_id="lang")
    life.run(150)
    a = life.agent
    assert a.inner_active
    m = a.last_metrics
    # lang/contrast is only computed on a batch with >= 4 heard moments; last_metrics keeps the latest value
    assert np.isfinite(m["lang/contrast"]) and "lang/pairs" in m
    rows = life.log.query("SELECT token, syllable FROM inner_voice")
    assert rows and all(1 <= t <= 12 for t, _ in rows)
    # the inner voice is perceived (stored with the step) but outward speech is only what reached the world
    assert a.replay.data["inner"].max() > 0
    assert np.isfinite(life.selfmodel.body_err).all() and life.selfmodel.body_err.max() > 0
    names = {r[0] for r in life.log.query("SELECT DISTINCT name FROM metrics")}
    assert {"self/body_err", "self/intero_err", "self/temperament/activity"} <= names
    life.close()


def test_inner_voice_waits_for_outward_vocalisation(cfg, tmp_path):
    life = Life(_cfg(cfg, tmp_path, **{"language.inner_after_vocal": 10**9}), run_id="quiet")
    life.run(30)
    assert not life.agent.inner_active
    assert life.log.query("SELECT COUNT(*) FROM inner_voice")[0][0] == 0
    life.close()


def test_autobiography_and_temperament(cfg):
    sm = SelfModel(cfg.selfmodel, 1)
    z = np.zeros(1)
    drives = np.full((1, 10), 0.2)
    act = np.array([[0.5, 0.1, 0, 0, 0, 0, 0]])
    for step in range(20):
        ev = [[{"type": "ate"}]] if step == 3 else [[]]
        if step == 10:
            ev = [[{"type": "fell_asleep"}]]
        if step == 15:
            ev = [[{"type": "died", "cause": "injury"}]]
        sm.tick(step, np.array([step * 0.25]), act, z, drives, np.array([float(10 <= step < 15)]), z, z, ev, {})
    eps = sm.pop_episodes()
    assert [e["ended_by"] for e in eps] == ["fell_asleep", "died"]
    assert eps[0]["data"]["events"] == {"ate": 1} and eps[1]["kind"] == "asleep"
    assert sm.lives[0] == 2
    t = sm.traits()
    assert set(t) == set(TRAITS) and 0 < t["activity"] <= 0.5


def test_adapter_is_display_only():
    ad = Adapter()
    assert ad.translate([1, 1]) == "ball"
    assert ad.translate([5, 5, 7]) == "food ta"
    for f in pathlib.Path("brain").glob("*.py"):
        assert not re.search(r"\badapter\b.*import|import.*\badapter\b", f.read_text()), f
