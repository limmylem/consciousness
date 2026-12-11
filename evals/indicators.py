"""Indicator checklist (Phase 5): theory-derived indicator properties, scored for this build and this life.

The list follows Butlin et al. (2023), "Consciousness in Artificial Intelligence: Insights from the Science
of Consciousness" (arXiv:2308.08708): recurrent processing (RPT), global workspace (GWT), higher-order
theories (HOT), attention schema (AST), predictive processing (PP), agency and embodiment (AE).

Each property gets a status:
  implemented  the mechanism exists, is switched on, and (where a benchmark measures it) the latest result passed
  partial      the mechanism is only an approximation of the property, or its benchmark has not passed or not run
  missing      not built, or switched off in this config

Scoring a property says what the code does. It is not evidence that MIND is conscious: the paper itself
argues that meeting indicators raises a question, and no checklist answers it.

Usage: `python -m evals.indicators --run <id>` writes runs/<id>/indicators.{json,md};
`python -m evals.indicators --doc` regenerates the table in docs/indicators.md (no run: build only).
The life also regenerates its own copy at every checkpoint (meta.indicators_every_checkpoint).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from brain.checkpoint import resolve_run
from brain.config import Config, load_config

STATUS = ("implemented", "partial", "missing")
SOURCE = "Butlin et al. 2023, arXiv:2308.08708"

# mechanism: the best status the code can reach. requires: config switches that must be on (else missing).
# benchmarks: all must have passed for 'implemented' (if none ran: capped at partial).
INDICATORS: list[dict[str, Any]] = [
    {"id": "RPT-1", "theory": "Recurrent processing", "property": "Input modules using algorithmic recurrence",
     "mechanism": "partial", "requires": [],
     "how": "The world model (RSSM) is recurrent over time and the posterior of each step depends on the "
            "previous state; the sense encoders themselves are feed-forward within a step.",
     "modules": ["brain/nets.py (RSSM)", "brain/learner.py (observe_seq)"], "tests": ["tests/test_learner.py"],
     "metrics": ["wm/kl", "wm/loss"], "benchmarks": []},
    {"id": "RPT-2", "theory": "Recurrent processing",
     "property": "Input modules generating organised, integrated perceptual representations",
     "mechanism": "partial", "requires": [],
     "how": "All senses are fused into one latent state that is trained to reconstruct every sense and predict "
            "the next. Whether that state is organised (objects, places) is only probed indirectly.",
     "modules": ["brain/nets.py", "brain/workspace.py"], "tests": ["tests/test_learner.py"],
     "metrics": ["wm/recon", "wm/err_vision_lit"], "benchmarks": ["object_permanence", "causal_prediction"]},
    {"id": "GWT-1", "theory": "Global workspace", "property": "Multiple specialised systems operating in parallel",
     "mechanism": "implemented", "requires": ["workspace.enabled"],
     "how": "Separate encoders per sense, a recalled-memory token, the inner voice and the self token run in "
            "parallel and compete for the workspace.",
     "modules": ["brain/nets.py (Encoder)", "brain/workspace.py"], "tests": ["tests/test_phase1.py"],
     "metrics": ["ws/slot_sim"], "benchmarks": []},
    {"id": "GWT-2", "theory": "Global workspace",
     "property": "Limited-capacity workspace with a bottleneck and selective attention",
     "mechanism": "implemented", "requires": ["workspace.enabled"],
     "how": "A few slots cross-attend over all tokens with a salience bias; only the slot contents reach the "
            "posterior.", "modules": ["brain/workspace.py"], "tests": ["tests/test_phase1.py"],
     "metrics": ["ws/slot_sim", "ws/slot_sim_train"], "benchmarks": []},
    {"id": "GWT-3", "theory": "Global workspace", "property": "Global broadcast to all modules",
     "mechanism": "implemented", "requires": ["workspace.enabled"],
     "how": "The workspace output sets the posterior state that every downstream system reads (policy, value, "
            "decoders, memory, curiosity, meta-modules). Ignition is measured, not assumed.",
     "modules": ["brain/learner.py (perceive)", "brain/meta.py (IgnitionMonitor)"],
     "tests": ["tests/test_phase5.py::test_ignition_monitor_logs_threshold_crossings"],
     "metrics": ["ign/bimodality", "ign/steepness", "ign/events_per_1k"], "benchmarks": ["ignition"]},
    {"id": "GWT-4", "theory": "Global workspace",
     "property": "State-dependent attention, used to query modules in succession for complex tasks",
     "mechanism": "partial", "requires": ["workspace.enabled"],
     "how": "Attention depends on state (arousal gain, drive-weighted salience, the attention schema's "
            "top-down bias), but there is no sequential querying of modules for multi-step tasks.",
     "modules": ["brain/workspace.py", "brain/meta.py"], "tests": ["tests/test_phase5.py"],
     "metrics": ["ast/top1_acc"], "benchmarks": []},
    {"id": "HOT-1", "theory": "Higher-order theories", "property": "Generative, top-down or noisy perception modules",
     "mechanism": "implemented", "requires": [],
     "how": "The world model is generative: it predicts the next observation (the ghost overlay), imagines "
            "rollouts while idle and dreams while asleep.", "modules": ["brain/learner.py (imagine, dream)"],
     "tests": ["tests/test_learner.py"], "metrics": ["dream/return", "daydream/return"], "benchmarks": []},
    {"id": "HOT-2", "theory": "Higher-order theories",
     "property": "Metacognitive monitoring distinguishing reliable perceptual representations from noise",
     "mechanism": "implemented", "requires": ["meta.metacog.enabled", "meta.reality.enabled"],
     "how": "A confidence head predicts whether the coming observation will be predicted well (calibration "
            "measured); a reality monitor tags states as perceived, recalled or imagined.",
     "modules": ["brain/meta.py"], "tests": ["tests/test_phase5.py::test_calibration_metrics",
                                             "tests/test_phase5.py::test_meta_modules_train_and_log"],
     "metrics": ["meta/ece", "meta/auroc", "reality/acc", "reality/imagination_as_perception"],
     "benchmarks": ["metacognition", "reality_monitoring"]},
    {"id": "HOT-3", "theory": "Higher-order theories",
     "property": "Agency guided by a general belief-formation and action-selection system that updates on "
                 "metacognitive monitoring", "mechanism": "partial",
     "requires": ["meta.metacog.enabled", "meta.metacog.act_on_uncertainty"],
     "how": "Low confidence raises exploration, and a long low-confidence spell calls the caregiver (innate "
            "coupling). There is no general belief-formation system beyond the world model.",
     "modules": ["brain/learner.py (act)", "brain/brainstem.py (call_when_unsure)"],
     "tests": ["tests/test_phase5.py::test_uncertainty_call"], "metrics": ["meta/caregiver_calls"],
     "benchmarks": []},
    {"id": "HOT-4", "theory": "Higher-order theories",
     "property": "Sparse and smooth coding generating a quality space",
     "mechanism": "missing", "requires": [],
     "how": "Not built and not measured.", "modules": [], "tests": [], "metrics": [], "benchmarks": []},
    {"id": "HOT-self", "theory": "Higher-order theories (MIND addition)",
     "property": "A representation of its own internal state available to the workspace and used in decisions",
     "mechanism": "implemented", "requires": ["meta.selfrep.enabled", "workspace.enabled"],
     "how": "A self token built from drives, mood and the dominant need competes in the workspace (so it reaches "
            "the policy through the posterior) and is trained to predict how the drives change next.",
     "modules": ["brain/meta.py (self_tok)"], "tests": ["tests/test_phase5.py::test_self_token_in_workspace"],
     "metrics": ["self/drive_pred_err", "self/drive_persist_err"], "benchmarks": ["self_report"]},
    {"id": "AST-1", "theory": "Attention schema",
     "property": "A predictive model representing and enabling control over the current state of attention",
     "mechanism": "implemented", "requires": ["meta.attention_schema.enabled", "workspace.enabled"],
     "how": "The schema predicts the workspace's attention from the pre-perception state; log(prediction) x "
            "control_gain biases the workspace, so the model also steers attention (0 = describe only).",
     "modules": ["brain/meta.py (ast)", "brain/workspace.py (tok_bias)"],
     "tests": ["tests/test_phase5.py::test_attention_schema_controls_workspace"],
     "metrics": ["ast/kl", "ast/kl_constant", "ast/top1_acc"], "benchmarks": ["attention_schema"]},
    {"id": "PP-1", "theory": "Predictive processing", "property": "Input modules using predictive coding",
     "mechanism": "partial", "requires": [],
     "how": "The world model learns from prediction error (KL between prior and posterior, reconstruction); "
            "surprise drives salience and curiosity. It is not hierarchical predictive coding inside the "
            "input modules.", "modules": ["brain/learner.py", "brain/workspace.py (salience)"],
     "tests": ["tests/test_learner.py"], "metrics": ["wm/kl", "agent/surprise"], "benchmarks": ["causal_prediction"]},
    {"id": "AE-1", "theory": "Agency and embodiment",
     "property": "Learning from feedback and selecting outputs to pursue goals, with competing goals",
     "mechanism": "implemented", "requires": ["train.enabled"],
     "how": "Actor-critic on imagined rollouts maximises homeostatic and social reward from several competing "
            "drives, plus curiosity.", "modules": ["brain/learner.py (_ac_update)", "brain/drives.py"],
     "tests": ["tests/test_learner.py"], "metrics": ["ac/return", "reward/total"],
     "benchmarks": ["foraging", "reach_and_grasp"], "any_benchmark": True},
    {"id": "AE-2", "theory": "Agency and embodiment",
     "property": "Modelling output-input contingencies and using the model in perception or control",
     "mechanism": "implemented", "requires": ["meta.agency.enabled"],
     "how": "The action-conditioned world model is used for control (imagination); an efference-copy model "
            "predicts the body's own sensory change, so being pushed is told apart from moving.",
     "modules": ["brain/meta.py (agency)", "simworld push command"],
     "tests": ["tests/test_phase5.py::test_push_command_and_agency_error"],
     "metrics": ["agency/err", "agency/err_shuffled_action", "agent/agency"], "benchmarks": ["agency"]},
]


def _switch(cfg: Config, path: str) -> bool:
    x: Any = cfg
    for k in path.split("."):
        x = getattr(x, k)
    return bool(x)


def _latest_benchmarks(db: Path) -> dict[str, dict[str, Any]]:
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute("SELECT name, score, passed, real_t FROM benchmarks ORDER BY real_t").fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        con.close()
    return {n: {"score": s, "passed": None if p is None else bool(p), "real_t": t} for n, s, p, t in rows}


def _latest_metrics(db: Path, names: list[str]) -> dict[str, float]:
    if not db.exists() or not names:
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
    out: dict[str, float] = {}
    try:
        for n in names:
            r = con.execute("SELECT value FROM metrics WHERE name=? ORDER BY step DESC LIMIT 1", (n,)).fetchone()
            if r is not None and r[0] is not None:
                out[n] = float(r[0])
    except sqlite3.Error:
        pass
    finally:
        con.close()
    return out


def assess(cfg: Config, run_dir: Path | None = None) -> list[dict[str, Any]]:
    """Score every indicator for this config, with evidence from the life's log when run_dir is given."""
    db = run_dir / "life.sqlite" if run_dir is not None else Path("/nonexistent")
    bench = _latest_benchmarks(db)
    rows = []
    for ind in INDICATORS:
        off = [p for p in ind["requires"] if not _switch(cfg, p)]
        status = "missing" if off else ind["mechanism"]
        ev = {b: bench[b] for b in ind["benchmarks"] if b in bench}
        why = ""
        if off:
            why = "switched off: " + ", ".join(off)
        elif status == "implemented" and ind["benchmarks"]:
            results = [e["passed"] for e in ev.values() if e["passed"] is not None]
            ok = any(results) if ind.get("any_benchmark") else (len(results) == len(ind["benchmarks"]) and all(results))
            if not ok:
                status = "partial"
                why = "benchmark not run yet" if not results else "benchmark did not pass"
        rows.append({**{k: ind[k] for k in ("id", "theory", "property", "how", "modules", "tests", "metrics",
                                             "benchmarks")},
                     "status": status, "why": why, "benchmark_results": ev,
                     "metric_values": _latest_metrics(db, ind["metrics"])})
    return rows


def to_markdown(rows: list[dict[str, Any]], title: str = "Indicator checklist") -> str:
    n = {s: sum(r["status"] == s for r in rows) for s in STATUS}
    lines = [f"# {title}", "",
             f"Properties from {SOURCE}. Scored: {n['implemented']} implemented, {n['partial']} partial, "
             f"{n['missing']} missing. A score describes the mechanism in the code; it is never evidence that "
             "the agent is conscious.", "",
             "| id | property | status | why | evidence |", "|---|---|---|---|---|"]
    for r in rows:
        ev = []
        for b, e in r["benchmark_results"].items():
            s = "–" if e["score"] is None else f"{e['score']:.3f}"
            ev.append(f"{b} {s} ({'pass' if e['passed'] else 'no pass' if e['passed'] is False else 'n/a'})")
        ev += [f"{k}={v:.3g}" for k, v in r["metric_values"].items()]
        if not ev:
            ev = [", ".join(r["benchmarks"] + r["metrics"]) or "–"]
        lines.append(f"| {r['id']} | {r['property']} | **{r['status']}** | {r['why'] or '–'} | {'; '.join(ev)} |")
    lines += ["", "## How each property is met", ""]
    for r in rows:
        tests = ", ".join(f"`{t}`" for t in r["tests"]) or "none"
        lines.append(f"- **{r['id']}** ({r['theory']}): {r['how']} Modules: {', '.join(r['modules']) or 'none'}. "
                     f"Tests: {tests}.")
    return "\n".join(lines) + "\n"


def write(cfg: Config, run_dir: Path) -> list[dict[str, Any]]:
    rows = assess(cfg, run_dir)
    (run_dir / "indicators.json").write_text(json.dumps(rows, indent=1, default=float))
    (run_dir / "indicators.md").write_text(to_markdown(rows, f"Indicator checklist: {run_dir.name}"))
    return rows


DOC_HEAD = "<!-- generated table below: python -m evals.indicators --doc -->"


def write_doc(cfg: Config, path: Path = Path("docs/indicators.md")) -> None:
    """Replace everything after DOC_HEAD in docs/indicators.md with the build-only checklist."""
    text = path.read_text() if path.exists() else DOC_HEAD + "\n"
    head = text.split(DOC_HEAD)[0]
    table = to_markdown(assess(cfg, None), "Checklist for the default build (no life)")
    path.write_text(head + DOC_HEAD + "\n\n" + table.replace("# Checklist", "## Checklist", 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--run", default=None)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--doc", action="store_true", help="regenerate the table in docs/indicators.md")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.doc:
        write_doc(cfg)
        print("docs/indicators.md updated")
        return
    if a.run:
        rows = write(cfg, Path(a.runs_dir) / str(resolve_run(a.run, a.runs_dir)))
    else:
        rows = assess(cfg, None)
    print(to_markdown(rows))


if __name__ == "__main__":
    main()
