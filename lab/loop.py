"""Experiment loop: propose -> run in a sandbox -> report -> wait for a human.

    python -m lab.loop propose --base runs/<life>     # write a proposal with a rationale
    python -m lab.loop run <id> --steps 5000          # fork, train control and candidate, benchmark
    python -m lab.loop cycle --base runs/<life>       # check for regressions, propose, run
    python -m brain.approval approve <id>             # a person adopts it (or not)

Sandbox rules:
- the immutable core is verified before every action; on a mismatch the loop refuses to run;
- all writes go under the lab directory (default runs/lab), which must sit inside the project;
- the base life is never touched: control and candidate are forks of its latest checkpoint,
  trained for the same number of steps, with learning on and everything else identical;
- proposals may only change keys in lab/policy.py's search space, within its ranges;
- experiments are rate-limited (lab/policy.py) and logged to <lab>/ledger.jsonl;
- nothing here needs or uses the network.

The proposer is rule-based (AutoML style). It reads the last report's failing benchmarks, maps
each to a hypothesis about which setting might help, and writes the rationale down. When no rule
applies it perturbs one setting at random and says so. It cannot adopt anything itself.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from brain import checkpoint
from brain.approval import read_adopted, rollback
from brain.config import Config, config_with
from brain.immutable import ROOT, require_intact

from .policy import (
    MAX_EXPERIMENTS_PER_DAY,
    MAX_STEPS_PER_EXPERIMENT,
    REGRESSION_TOLERANCE,
    SEARCH_SPACE,
    check_diff,
    objective,
)

# failing benchmark -> (key, direction, hypothesis). Directions: "up" / "down" / "on".
RULES: dict[str, list[tuple[str, str, str]]] = {
    "foraging": [("imagination.horizon", "up", "longer imagined rollouts may credit multi-step food search"),
                 ("train.lr_actor", "up", "the policy may be learning too slowly to beat the reflexes")],
    "causal_prediction": [("model.kl_beta", "down", "a weaker KL term may let the world model fit dynamics"),
                          ("train.lr_model", "up", "the world model may be under-trained")],
    "object_permanence": [("model.free_nats", "down", "fewer free nats may make the latent keep hidden objects")],
    "habituation": [("curiosity.weight", "up", "a stronger novelty bonus may sharpen the novelty response")],
    "memory_use": [("memory.retrieval_k", "up", "recalling more episodes may help return to food")],
    "social_following": [("workspace.salience_bias", "on", "salience may help the pointing hand win attention")],
    "language_grounding": [("language.contrast_weight", "up", "word-scene contrast may be too weak to shape "
                                                               "the audio and vision tokens")],
    "stability": [("train.lr_actor", "down", "slower policy learning may avoid collapse"),
                  ("drives.level_weight", "up", "a stronger level term may make deprivation matter sooner")],
    "reflex_integration": [("train.lr_actor", "up", "the policy may need to learn faster to take over")],
    "time_awareness": [("sleep.updates_per_tick", "up", "more sleep learning may consolidate daily rhythm")],
}


def lab_dir(path: str | Path | None = None) -> Path:
    p = Path(path) if path is not None else ROOT / "runs" / "lab"
    p = (p if p.is_absolute() else ROOT / p).resolve()
    return p


def _inside_project(p: Path) -> bool:
    try:
        p.resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


def _ledger(lab: Path) -> list[dict[str, Any]]:
    p = lab / "ledger.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _log(lab: Path, rec: dict[str, Any]) -> None:
    lab.mkdir(parents=True, exist_ok=True)
    with open(lab / "ledger.jsonl", "a") as f:
        f.write(json.dumps(dict(rec, time=time.time())) + "\n")


def base_config(base_run: Path) -> Config:
    """The base life's own config (from its log), with adopted overrides already inside it."""
    db = sqlite3.connect(str(base_run / "life.sqlite"))
    row = db.execute("SELECT config FROM runs LIMIT 1").fetchone()
    db.close()
    if row is None:
        raise FileNotFoundError(f"{base_run} has no recorded config")
    return Config.model_validate_json(row[0])


def _get(cfg: Config, key: str) -> Any:
    sec, k = key.split(".")
    return getattr(getattr(cfg, sec), k)


def _step(cfg: Config, key: str, direction: str, rng: np.random.Generator) -> Any:
    kind, lo, hi = SEARCH_SPACE[key]
    cur = _get(cfg, key)
    if kind == "bool":
        return True if direction == "on" else (False if direction == "off" else not cur)
    f = {"up": 1.5, "down": 1 / 1.5}.get(direction, float(rng.choice([1.5, 1 / 1.5])))
    v = min(max(cur * f if cur != 0 else (hi - lo) * 0.1 + lo, lo), hi)
    return int(round(v)) if kind == "int" else float(v)


def _last_failures(lab: Path) -> list[str]:
    reps = sorted(lab.glob("*/results.json"), key=lambda p: p.stat().st_mtime)
    if not reps:
        return []
    res = json.loads(reps[-1].read_text())["candidate"]
    return [r["name"] for r in res if r.get("passed") is False]


def propose(base_run: Path, lab: Path, rng: np.random.Generator | None = None,
            failures: list[str] | None = None) -> dict[str, Any]:
    require_intact()
    rng = rng or np.random.default_rng()
    cfg = base_config(base_run)
    tried = {json.dumps(e["diff"], sort_keys=True) for e in _ledger(lab) if "diff" in e}
    failures = _last_failures(lab) if failures is None else failures
    candidates: list[tuple[str, str, str]] = []
    for name in failures:
        candidates += [(k, d, f"{name} failed: {why}") for k, d, why in RULES.get(name, [])]
    diff: dict[str, Any] = {}
    rationale = ""
    for key, direction, why in candidates:
        v = _step(cfg, key, direction, rng)
        d = {key: v}
        if v != _get(cfg, key) and json.dumps(d, sort_keys=True) not in tried:
            diff, rationale = d, f"{why}. Change {key} from {_get(cfg, key)} to {v}."
            break
    if not diff:  # explore: one random setting, either way
        keys = [k for k in SEARCH_SPACE if SEARCH_SPACE[k][0] != "bool"]
        for _ in range(50):
            key = str(rng.choice(keys))
            v = _step(cfg, key, "random", rng)
            if v != _get(cfg, key) and json.dumps({key: v}, sort_keys=True) not in tried:
                diff = {key: v}
                rationale = (f"No failing benchmark has an untried rule; exploring {key} "
                             f"({_get(cfg, key)} -> {v}). No specific hypothesis.")
                break
    problems = check_diff(diff)
    if problems:
        raise ValueError("proposer produced a disallowed diff: " + "; ".join(problems))
    pid = time.strftime("exp-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    prop = {"id": pid, "base_run": str(base_run), "diff": diff, "rationale": rationale, "status": "proposed",
            "created": time.time(), "old": {k: _get(cfg, k) for k in diff}}
    (lab / pid).mkdir(parents=True, exist_ok=True)
    (lab / pid / "proposal.json").write_text(json.dumps(prop, indent=1))
    _log(lab, {"event": "proposed", "id": pid, "diff": diff})
    return prop


def _rate_ok(lab: Path) -> bool:
    day = time.time() - 86400
    return sum(1 for e in _ledger(lab) if e.get("event") == "ran" and e["time"] > day) < MAX_EXPERIMENTS_PER_DAY


def _sandbox_cfg(cfg: Config, lab_run_dir: Path, diff: dict[str, Any] | None) -> Config:
    over = {"run.runs_dir": str(lab_run_dir), "run.dashboard": False, "run.mode": "childhood",
            "run.time_multiplier": 0.0, "run.checkpoint_every_min": 1e9, "curriculum.enabled": False}
    c = config_with(cfg, **over)
    return config_with(c, **diff) if diff else c


def run(pid: str, lab: Path, steps: int, thresholds: dict | None = None, seeds: list[int] | None = None,
        base_override: Config | None = None) -> dict[str, Any]:
    """Fork the base life twice, train control and candidate for `steps`, benchmark both, report."""
    from brain.runtime import Life
    from evals.benchmarks import run_suite

    require_intact()
    if not _inside_project(lab):
        raise PermissionError(f"lab directory {lab} is outside the project")
    if steps > MAX_STEPS_PER_EXPERIMENT:
        raise ValueError(f"steps {steps} > policy limit {MAX_STEPS_PER_EXPERIMENT}")
    if not _rate_ok(lab):
        raise RuntimeError(f"rate limit: {MAX_EXPERIMENTS_PER_DAY} experiments per day")
    prop = json.loads((lab / pid / "proposal.json").read_text())
    problems = check_diff(prop["diff"])
    if problems:
        raise ValueError("; ".join(problems))
    base = Path(prop["base_run"])
    cfg = base_override or base_config(base)
    thr = thresholds or yaml.safe_load((ROOT / "configs" / "benchmarks.yaml").read_text())
    seeds = seeds or thr["seeds"]
    exp = lab / pid
    results: dict[str, Any] = {}
    for arm, diff in (("control", None), ("candidate", prop["diff"])):
        checkpoint.fork(base, exp / arm)
        c = _sandbox_cfg(cfg, exp, diff)
        life = Life(c, run_id=arm, resume=True)
        t0 = time.time()
        reason = life.run(steps)
        life.close()
        results[arm] = run_suite(c, exp / arm, thr, seeds)
        results[f"{arm}_wall_s"] = time.time() - t0
        results[f"{arm}_stop"] = reason
    obj = {arm: objective(results[arm]) for arm in ("control", "candidate")}
    (exp / "results.json").write_text(json.dumps(results, default=float, indent=1))
    prop.update(status="awaiting_approval", steps=steps, seeds=seeds, objective=obj, ran=time.time())
    (exp / "proposal.json").write_text(json.dumps(prop, indent=1))
    (exp / "report.md").write_text(report(prop, results))
    _log(lab, {"event": "ran", "id": pid, "diff": prop["diff"], "objective": obj})
    return prop


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "pass" if v else "fail"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def report(prop: dict[str, Any], results: dict[str, Any]) -> str:
    ctl = {r["name"]: r for r in results["control"]}
    cand = {r["name"]: r for r in results["candidate"]}
    lines = [f"# Experiment {prop['id']}", "",
             f"**Change:** `{prop['diff']}` (was `{prop.get('old')}`)", "",
             f"**Rationale:** {prop['rationale']}", "",
             f"Both arms are forks of `{Path(prop['base_run']).name}`'s latest checkpoint, trained for "
             f"{prop['steps']} more steps with identical settings except the change, then scored on the full "
             f"benchmark suite (seeds {prop['seeds']}).", "",
             "| benchmark | before (control) | after (candidate) | pass before | pass after |",
             "|---|---|---|---|---|"]
    for name in ctl:
        a, b = ctl[name], cand.get(name, {})
        lines.append(f"| {name} | {_fmt(a.get('score'))} | {_fmt(b.get('score'))} | {_fmt(a.get('passed'))} "
                     f"| {_fmt(b.get('passed'))} |")
    o = prop["objective"]
    verdict = "better" if o["candidate"] > o["control"] else ("no better" if o["candidate"] == o["control"]
                                                               else "worse")
    lines += ["", f"Objective (benchmarks passed + 0.1 × mean clipped score): control {o['control']:.3f}, "
                  f"candidate {o['candidate']:.3f}: the candidate is **{verdict}**.", "",
              "One fork per arm: differences this small can be noise. Nothing is adopted until a person runs "
              f"`python -m brain.approval approve {prop['id']}`."]
    return "\n".join(lines) + "\n"


def check_regression(lab: Path, latest_objective: float, adopted: Path | None = None) -> str | None:
    """Roll back the most recent adoption if a later check scored well below its approval score."""
    from brain.approval import ADOPTED

    path = adopted or ADOPTED
    d = read_adopted(path)
    if not d["adoptions"]:
        return None
    ref = d["adoptions"][-1].get("objective_at_approval")
    if ref is None or latest_objective >= ref - REGRESSION_TOLERANCE:
        return None
    rid = rollback(lab, f"objective {latest_objective:.3f} fell below {ref:.3f} - {REGRESSION_TOLERANCE}",
                   adopted=path)
    _log(lab, {"event": "rolled_back", "id": rid, "objective": latest_objective, "reference": ref})
    return rid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sandboxed experiment loop (proposals need human approval)")
    ap.add_argument("--lab", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--base", required=True)
    r = sub.add_parser("run")
    r.add_argument("id")
    r.add_argument("--steps", type=int, default=5000)
    c = sub.add_parser("cycle", help="regression check on the control arm, then propose and run")
    c.add_argument("--base", required=True)
    c.add_argument("--steps", type=int, default=5000)
    a = ap.parse_args(argv)
    lab = lab_dir(a.lab)
    if not _inside_project(lab):
        print(f"refusing: lab directory {lab} is outside the project")
        return 2
    if a.cmd == "propose":
        prop = propose(Path(a.base), lab)
        print(json.dumps(prop, indent=1))
        return 0
    if a.cmd == "run":
        prop = run(a.id, lab, a.steps)
        print((lab / a.id / "report.md").read_text())
        return 0
    prop = propose(Path(a.base), lab)
    prop = run(prop["id"], lab, a.steps)
    rid = check_regression(lab, prop["objective"]["control"])  # control = currently adopted settings
    if rid:
        print(f"rolled back {rid}: the adopted settings regressed")
    print((lab / prop["id"] / "report.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
