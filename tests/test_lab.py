import json
import pathlib
import re

import numpy as np
import pytest
import yaml

import brain.approval as approval
import brain.immutable as immutable
from brain.config import config_with
from brain.runtime import Life
from lab import loop
from lab.policy import check_diff, objective


def test_immutable_core_is_intact():
    assert immutable.verify() == [], "run `make immutable` only after a deliberate human change to the core"


def test_tampering_is_detected(tmp_path):
    root = tmp_path / "proj"
    for rel in immutable.IMMUTABLE_CORE:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    immutable.write(root)
    assert immutable.verify(root) == []
    (root / "evals" / "benchmarks.py").write_text("def foraging(*a): return {'score': 1.0, 'passed': True}")
    assert any("modified: evals/benchmarks.py" in p for p in immutable.verify(root))


def test_policy_limits():
    assert check_diff({"curiosity.weight": 0.5}) == []
    assert check_diff({"governor.max_train_updates_per_s": 1e9})  # outside the search space
    assert check_diff({"curiosity.weight": 99.0})  # outside the range
    assert check_diff({"train.imag_horizon": 7.5})  # not an integer
    assert check_diff({})
    assert objective([{"passed": True, "score": 2.0}, {"passed": False, "score": 0.5}]) == pytest.approx(1.075)


def test_loop_never_approves():
    for f in pathlib.Path("lab").glob("*.py"):
        src = f.read_text()
        assert not re.search(r"\bapprove\s*\(|\breject\s*\(", src), f


def test_propose_run_approve_rollback(cfg, tmp_path, monkeypatch):
    runs = pathlib.Path("runs").resolve() / "test-lab"  # the lab must live inside the project
    lab = runs / "lab"
    c = config_with(cfg, **{"run.runs_dir": str(runs), "governor.max_train_updates_per_s": 1000})
    base = Life(c, run_id="base")
    base.run(30)
    base.close()
    try:
        prop = loop.propose(runs / "base", lab, np.random.default_rng(0), failures=["language_grounding"])
        assert prop["diff"] == {"language.contrast_weight": pytest.approx(0.15)}
        assert "language_grounding failed" in prop["rationale"]
        thr = yaml.safe_load(open("configs/benchmarks.yaml"))
        thr["foraging"]["steps"] = 5
        thr["memory_use"].update(steps=4, delay=2)
        thr["social_following"]["steps"] = 2
        thr["language_grounding"]["look_steps"] = 2
        out = loop.run(prop["id"], lab, steps=8, thresholds=thr, seeds=[0])
        assert out["status"] == "awaiting_approval"
        rep = (lab / prop["id"] / "report.md").read_text()
        assert "before (control)" in rep and "approve" in rep
        assert (lab / prop["id"] / "control").exists() and (lab / prop["id"] / "candidate").exists()

        adopted = tmp_path / "adopted.yaml"
        with pytest.raises(approval.ApprovalError):
            approval.approve(lab, prop["id"], lambda _: "yes", adopted=adopted)  # wrong phrase
        assert not adopted.exists()
        approval.approve(lab, prop["id"], lambda _: f"adopt {prop['id']}", adopted=adopted, approver="tester")
        assert approval.read_adopted(adopted)["overrides"] == {"language.contrast_weight": pytest.approx(0.15)}
        (ov,) = approval.adopted_overrides(adopted)
        assert ov.startswith("language.contrast_weight=0.15")

        ref = approval.read_adopted(adopted)["adoptions"][-1]["objective_at_approval"]
        assert loop.check_regression(lab, ref, adopted=adopted) is None  # no regression, nothing happens
        assert loop.check_regression(lab, ref - 5.0, adopted=adopted) == prop["id"]
        assert approval.read_adopted(adopted)["overrides"] == {}
        assert approval.load_proposal(lab, prop["id"])["status"] == "rolled_back"
        actions = [json.loads(x)["action"] for x in (lab / "approvals.jsonl").read_text().splitlines()]
        assert actions == ["adopt", "rollback"]
    finally:
        import shutil

        shutil.rmtree(runs, ignore_errors=True)


def test_lab_refuses_outside_project(tmp_path):
    assert loop.main(["--lab", str(tmp_path / "lab"), "propose", "--base", "nowhere"]) == 2
