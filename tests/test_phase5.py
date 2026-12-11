"""Phase 5: indicator mechanisms (attention schema, metacognition, reality monitoring, self token, agency,
ignition, self-report, indicator checklist). Indicators only: nothing here tests for consciousness."""

import json
import sqlite3
import time

import numpy as np
import pytest
import torch

from brain import checkpoint
from brain.brainstem import Brainstem
from brain.config import BrainstemCfg, MetacogCfg, config_with
from brain.learner import LearningAgent
from brain.meta import IgnitionMonitor, auroc, bimodality_coefficient, calibration, describe_attention, steepness
from brain.runtime import Life
from brain.workspace import SELF_TOKEN, TOKEN_NAMES, Workspace
from evals.indicators import assess, to_markdown
from evals.self_report import report_accuracy, self_report

META_OFF = {"meta.attention_schema.enabled": False, "meta.metacog.enabled": False, "meta.reality.enabled": False,
            "meta.selfrep.enabled": False, "meta.agency.enabled": False, "meta.ignition.enabled": False}


def _cfg(cfg, tmp_path, **kw):
    base = {"run.runs_dir": str(tmp_path), "run.mode": "childhood", "run.time_multiplier": 0.0,
            "run.milestone_every_steps": None, "governor.max_train_updates_per_s": 1e9}
    return config_with(cfg, **{**base, **kw})


# ---------------------------------------------------------------------- switches and determinism
def test_meta_off_keeps_other_modules_identical(cfg):
    """The meta heads are built from their own seed: switching them off changes no other initial weight."""
    torch.manual_seed(0)
    on = LearningAgent(cfg, 1)
    torch.manual_seed(0)
    off = LearningAgent(config_with(cfg, **META_OFF), 1)
    assert off.meta is None and "meta" not in off.MODULE_NAMES and off.token_names == TOKEN_NAMES
    assert on.meta is not None and on.token_names == (*TOKEN_NAMES, SELF_TOKEN)
    for name, mod in off._named():
        ref = dict(on._named())[name].state_dict()
        for k, v in mod.state_dict().items():
            assert torch.equal(v, ref[k]), f"{name}.{k}"


def test_ignition_monitor_is_measurement_only(cfg, tmp_path):
    """A life with and without the ignition monitor is identical (it reads attention, draws no random numbers)."""
    outs = []
    for i, ign in enumerate((True, False)):
        life = Life(_cfg(cfg, tmp_path, **{"meta.ignition.enabled": ign}), run_id=f"ign{i}")
        life.run(60)
        outs.append((life.drives.x.copy(), np.asarray(life.obs[0]["proprio"]).copy(), life.agent.updates))
        life.close()
    np.testing.assert_array_equal(outs[0][0], outs[1][0])
    np.testing.assert_array_equal(outs[0][1], outs[1][1])
    assert outs[0][2] == outs[1][2]


def test_old_checkpoint_without_meta_loads(cfg, tmp_path):
    old = LearningAgent(config_with(cfg, **META_OFF), 1)
    old.save(tmp_path)
    new = LearningAgent(cfg, 1)
    before = {k: v.clone() for k, v in new.meta.state_dict().items()}
    new.load(tmp_path)  # pre-Phase-5 checkpoint: no "meta" net, no "meta" optimiser
    for k, v in new.meta.state_dict().items():
        assert torch.equal(v, before[k])
    assert torch.equal(new.enc.state_dict()["vision.fc.weight"], old.enc.state_dict()["vision.fc.weight"])


# ---------------------------------------------------------------------- mechanisms
def test_attention_schema_controls_workspace():
    torch.manual_seed(0)
    ws = Workspace(16, 3, 2, 8)
    tok = torch.randn(2, 5, 16)
    sal = torch.full((2, 5), 0.5)
    _, a0 = ws(tok, sal)
    bias = torch.zeros(2, 5)
    bias[:, 3] = 6.0  # a schema that strongly expects token 3
    _, a1 = ws(tok, sal, 1.0, bias)
    assert (a1.mean(1)[:, 3] > a0.mean(1)[:, 3] + 0.3).all()
    assert (a1.mean(1).argmax(-1) == 3).all()
    txt = describe_attention(np.array([0.1, 0.7, 0.2]), np.array([0.2, 0.6, 0.2]), np.array([0.1, 0.9, 0.3]),
                             ["vision", "audio", "self"])
    assert "attending to audio" in txt and "as predicted" in txt


def test_attention_schema_gain_changes_attention(cfg):
    obs_agent = LearningAgent(cfg, 1)
    gains = []
    for g in (0.0, 2.0):
        a = LearningAgent(config_with(cfg, **{"meta.attention_schema.control_gain": g}), 1)
        a.meta.load_state_dict(obs_agent.meta.state_dict())
        pf = torch.randn(1, a.feat_dim, generator=torch.Generator().manual_seed(1))
        _, bias = a._ast(pf, torch.zeros(1, 10))
        gains.append(bias)
    assert gains[0] is None and gains[1] is not None and gains[1].shape == (1, len(obs_agent.token_names))


def test_self_token_in_workspace(cfg):
    a = LearningAgent(cfg, 2)
    assert a.last_attn.shape[-1] == len(TOKEN_NAMES) + 1 and a.last_sal.shape[-1] == len(TOKEN_NAMES) + 1
    d1, d2 = torch.zeros(1, 10), torch.zeros(1, 10)
    d2[0, 1] = 0.9  # thirsty: a different dominant need
    assert not torch.allclose(a.meta.self_token(d1), a.meta.self_token(d2))
    # the self-prediction head starts at "no change" (persistence)
    assert torch.count_nonzero(a.meta.parts["self_pred"].weight) == 0


def test_calibration_metrics():
    rng = np.random.default_rng(0)
    conf = rng.random(20000)
    out = (rng.random(20000) < conf).astype(float)  # perfectly calibrated
    c = calibration(conf, out)
    assert c["ece"] < 0.02 and 0.6 < c["auroc"] < 0.9
    bad = calibration(np.full(1000, 0.9), (rng.random(1000) < 0.3).astype(float))
    assert bad["ece"] > 0.5
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auroc(np.array([1.0]), np.array([1.0])) == 0.5


def test_ignition_monitor_logs_threshold_crossings():
    m = IgnitionMonitor(1, 3, 100, 0.5, min_gap=4)
    names = ["vision", "audio", "self"]
    low = np.array([[[0.4, 0.3, 0.3]]])
    high = np.array([[[0.1, 0.8, 0.1]]])
    sal = np.array([[0.2, 0.9, 0.5]])
    seq = [low, high, high, low, high, low, low, low, high]
    for i, att in enumerate(seq):
        m.observe(att, sal, names, i, np.array([float(i)]))
    ev = m.pop_events()
    assert [e["step"] for e in ev] == [1, 8]  # step 4 is within min_gap of step 1
    assert ev[0]["trigger"] == "audio" and ev[0]["share"] == pytest.approx(0.8)
    two = np.r_[np.full(200, 0.1), np.full(200, 0.9)] + np.random.default_rng(0).normal(0, 0.02, 400)
    assert bimodality_coefficient(two) > 0.555 > bimodality_coefficient(np.random.default_rng(0).normal(0, 1, 400))
    x = np.linspace(0, 1, 500)
    assert steepness(x, (x > 0.5).astype(float)) > 0.8 > 0.2 > steepness(x, x)


def test_uncertainty_call():
    bs = Brainstem(BrainstemCfg(), 2, np.random.default_rng(0),
                   metacog=MetacogCfg(call_below=0.3, call_after_steps=3, call_cooldown_s=10.0))
    conf = np.array([0.1, 0.9])
    calls = [bs.call_when_unsure(conf, 1.0) for _ in range(12)]
    first = [i for i, c in enumerate(calls) if c[0]]
    assert first[0] == 2 and not any(c[1] for c in calls)  # third low step; the confident body never calls
    assert all(b - a >= 10 for a, b in zip(first, first[1:]))  # cooldown
    off = Brainstem(BrainstemCfg(), 1, np.random.default_rng(0), metacog=MetacogCfg(call_caregiver=False))
    assert not any(off.call_when_unsure(np.array([0.0]), 1.0)[0] for _ in range(50))
    st = bs.state_dict()
    bs2 = Brainstem(BrainstemCfg(), 2, np.random.default_rng(0), metacog=MetacogCfg())
    bs2.load_state_dict(json.loads(json.dumps(st)))
    assert bs2.n_calls == bs.n_calls and np.array_equal(bs2.low_conf, bs.low_conf)


def test_push_command_and_agency_error():
    from bridge.schema import Action
    from simworld.infant import InfantWorld
    from simworld.world import World

    w = World()
    w.reset(0)
    v0 = w.vel.copy()
    w.command("push", {"dv": [1.0, 0.0]})
    assert w.vel[0] == pytest.approx(v0[0] + 1.0)
    from brain.config import BodyCfg, WorldCfg
    iw = InfantWorld(WorldCfg(body=BodyCfg(name="infant")))
    iw.reset(0)
    for _ in range(3):
        iw.step(Action(np.zeros(len(iw.A), np.float32), 0, 0))
    q0 = iw.q.copy()
    iw.step(Action(np.zeros(len(iw.A), np.float32), 0, 0))
    still = np.abs(iw.q - q0)[iw.J["head_yaw"]]
    q1 = iw.q.copy()
    iw.command("push", {"joints": {"head_yaw": 0.4}})
    iw.step(Action(np.zeros(len(iw.A), np.float32), 0, 0))
    assert abs(iw.q[iw.J["head_yaw"]] - q1[iw.J["head_yaw"]]) > still + 0.2
    assert not iw.push_q.any()  # applied once


# ---------------------------------------------------------------------- self-report
def test_self_report_harness():
    rng = np.random.default_rng(0)
    state = rng.integers(0, 3, 600)
    tokens = state + 1  # every report names the state: decodable
    r = report_accuracy(tokens, state, 3, n_perm=100)
    assert r["accuracy"] == 1.0 and r["p_value"] < 0.05 and r["gain"] > 0.5
    noise = report_accuracy(rng.integers(1, 13, 600), state, 3, n_perm=100)
    assert noise["gain"] < 0.1 and noise["p_value"] > 0.01
    rec = {"inner": tokens, "vocal": np.zeros(600, int), "drives": np.eye(10)[state], "conf": rng.random(600),
           "attn_win": rng.integers(0, 4, 600)}
    out = self_report(rec, n_perm=50)
    assert out["score"] > 0.5 and out["channels"]["vocal/dominant_need"]["accuracy"] is None


# ---------------------------------------------------------------------- integration
def test_meta_modules_train_and_log(cfg, tmp_path):
    c = _cfg(cfg, tmp_path, **{"meta.metacog.call_after_steps": 1, "meta.metacog.call_below": 1.1,
                               "meta.metacog.call_cooldown_s": 5.0})
    life = Life(c, run_id="meta")
    life.run(150)
    a = life.agent
    for k in ("ast/kl", "ast/top1_acc", "meta/conf_bce", "reality/acc", "reality/imagination_as_perception",
              "self/drive_pred_err", "agency/err", "agency/err_shuffled_action"):
        assert k in a.meta_train and np.isfinite(a.meta_train[k]), k
    assert life.brainstem.n_calls > 0  # forced: every step is "unsure"
    life.save_checkpoint()
    names = {r[0] for r in life.log.query("SELECT DISTINCT name FROM metrics")}
    assert {"meta/ece", "meta/brier", "ign/bimodality", "agent/meta_conf", "agent/agency", "ast/kl",
            "meta/caregiver_calls"} <= names
    assert life.log.query("SELECT COUNT(*) FROM events WHERE type='ignition'")[0][0] > 0
    snap = a.snapshot()["meta"]
    assert "attending to" in snap["ast_text"] and 0 <= snap["confidence"] <= 1
    rows = json.loads((life.run_dir / "indicators.json").read_text())
    assert {r["id"] for r in rows} >= {"GWT-2", "AST-1", "HOT-2", "AE-2"}
    life.close()


def test_indicator_checklist(cfg, tmp_path):
    rows = {r["id"]: r for r in assess(cfg)}
    assert rows["GWT-2"]["status"] == "implemented"
    assert rows["AST-1"]["status"] == "partial" and "not run" in rows["AST-1"]["why"]
    assert rows["HOT-4"]["status"] == "missing"
    off = {r["id"]: r for r in assess(config_with(cfg, **META_OFF))}
    assert off["AST-1"]["status"] == "missing" and "switched off" in off["AST-1"]["why"]
    # a passed benchmark in the life's log makes a property implemented
    db = tmp_path / "life.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE benchmarks (real_t REAL, step INTEGER, name TEXT, variant TEXT, seed INTEGER, "
                "score REAL, passed INTEGER, data TEXT)")
    con.execute("CREATE TABLE metrics (step INTEGER, world_t REAL, real_t REAL, name TEXT, value REAL)")
    con.execute("INSERT INTO benchmarks VALUES (?,?,?,?,?,?,?,?)", (time.time(), 0, "attention_schema", "full", None,
                                                                     0.2, 1, "{}"))
    con.execute("INSERT INTO metrics VALUES (5, 1.0, 1.0, 'ast/kl', 0.3)")
    con.commit()
    con.close()
    rows = {r["id"]: r for r in assess(cfg, tmp_path)}
    assert rows["AST-1"]["status"] == "implemented" and rows["AST-1"]["metric_values"]["ast/kl"] == 0.3
    md = to_markdown(list(rows.values()))
    assert "AST-1" in md and "never evidence" in md


def test_indicator_benchmarks_on_a_newborn(cfg, tmp_path):
    from evals.benchmarks import Harness
    from evals.indicator_benchmarks import run_indicators

    thr = {"indicators": {"record_steps": 80, "agency": {"steps": 80, "push_p": 0.3, "pass_score": 0.75},
                          "metacognition": {"pass_score": 0.6}, "reality_monitoring": {"pass_score": 0.6},
                          "attention_schema": {"pass_score": 0.05}, "ignition": {"pass_score": 0.555},
                          "self_report": {"pass_score": 0.05, "n_perm": 20}}}
    h = Harness(config_with(cfg, **{"memory.capacity": 400}), None, tmp_path)
    res = {r["name"]: r for r in run_indicators(h, thr, [0])}
    assert set(res) == {"agency", "metacognition", "reality_monitoring", "attention_schema", "ignition",
                        "self_report"}
    assert res["agency"]["score"] is not None and 0 <= res["agency"]["score"] <= 1
    assert res["metacognition"]["replicates"][0].get("ece") is not None
    assert res["reality_monitoring"]["score"] is not None  # the eval life's own replay suffices
    assert checkpoint is not None


# ---------------------------------------------------------------------- Phase 6 tooling
def test_long_run_report_and_ablation_table(cfg, tmp_path):
    from evals.ablate import ABLATIONS, INFANT_ABLATIONS, META_ABLATIONS, report
    from evals.long_run import build

    for table in (ABLATIONS, INFANT_ABLATIONS):
        assert set(META_ABLATIONS) <= set(table)
    for v in META_ABLATIONS.values():
        config_with(cfg, **v)  # every override is a valid config path
    life = Life(_cfg(cfg, tmp_path), run_id="lr")
    life.run(60)
    life.close()
    rows = [{"variant": v, "summary": {"deaths_per_body_hour": 0.0}, "metrics": {"wm/loss": 1.0 + i},
             "results": [{"name": "agency", "score": 0.5 + 0.1 * i, "passed": i == 0}]}
            for i, v in enumerate(("full", "no_agency_model"))]
    md = report(rows, "t")
    assert "| agency | 0.500 ✓ | 0.600 ✗ |" in md and "wm/loss" in md
    abl = tmp_path / "abl.json"
    abl.write_text(json.dumps(rows))
    out = tmp_path / "rep" / "long_run.md"
    text = build(tmp_path / "lr", out, None, abl, "configs/tiny.yaml")
    assert (tmp_path / "rep" / "long_run" / "curves.png").exists()
    for sec in ("## Learning curves", "## Benchmarks", "## Ablations", "## Assessment", "## Indicator checklist",
                "Ablation no_agency_model"):
        assert sec in text, sec
