"""Ablation runner: train the full agent and each ablation for the same budget, then benchmark all.

    python -m evals.ablate --config configs/cpu.yaml --steps 20000 --worlds 4
    python -m evals.ablate --config configs/infant.yaml --steps 50000 --prefix abl --variants full,no_meta

Every variant runs the benchmarks that apply to its body (evals.run.evaluate) and, unless
--no-indicators, the Phase 5 indicator benchmarks. Writes runs/<prefix>-report.md and .json.
Interrupted? Run the same command again: finished variants are skipped (their result is kept in
runs/<prefix>-<variant>/ablation_result.json) and an unfinished one resumes from its last checkpoint.
With run.mirror_dir set (Colab: Drive), results and checkpoints are also restored from the mirror.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from brain import checkpoint
from brain.config import config_with, load_config
from brain.runtime import Life
from evals.summary import summarise

from .indicators import _latest_metrics
from .run import evaluate

ABLATIONS: dict[str, dict[str, object]] = {
    "full": {},
    "no_sleep": {"sleep.enabled": False},
    "no_curiosity": {"curiosity.enabled": False},
    "no_workspace": {"workspace.enabled": False},
    "no_drives": {"drives.enabled": False, "neuromod.enabled": False},
    "no_priors": {"brainstem.enabled": False},
    "no_learning": {"train.enabled": False},
    "no_curriculum": {"curriculum.enabled": False},
    "no_language": {"language.enabled": False, "language.inner_voice": False},
    # Phase 1 modules
    "no_vision_gate": {"vision.enabled": False},
    "level_arousal": {"drives.arousal_mode": "level"},
    "no_slot_diversity": {"workspace.diversity_weight": 0.0, "workspace.ortho_init": False},
    "pooled_reflex_competence": {"brainstem.per_reflex": False},
    "no_reflex_inhibition": {"brainstem.inhibition": False},
    # Phase 4 fixes (D-045)
    "babbling_replace": {"brainstem.babbling_mode": "replace"},
    "no_startle_habituation": {"brainstem.startle_habituation": False},
}

# Phase 5 modules (brain/meta.py), for either body
META_ABLATIONS: dict[str, dict[str, object]] = {
    "no_attention_schema": {"meta.attention_schema.enabled": False},
    "ast_no_control": {"meta.attention_schema.control_gain": 0.0},  # schema describes attention, does not steer
    "no_metacog": {"meta.metacog.enabled": False},
    "no_uncertainty_action": {"meta.metacog.act_on_uncertainty": False, "meta.metacog.call_caregiver": False},
    "no_reality_monitor": {"meta.reality.enabled": False},
    "no_self_token": {"meta.selfrep.enabled": False},
    "no_agency_model": {"meta.agency.enabled": False},
    "no_meta": {f"meta.{m}.enabled": False for m in ("attention_schema", "metacog", "reality", "selfrep", "agency")},
}
ABLATIONS.update(META_ABLATIONS)

# metrics reported for every variant (last logged value)
REPORT_METRICS = ("wm/loss", "wm/kl", "ac/return", "reward/total", "brainstem/blend", "ws/slot_sim", "ast/top1_acc",
                  "meta/ece", "meta/auroc", "reality/acc", "self/drive_pred_err", "agency/err", "ign/bimodality",
                  "meta/caregiver_calls")

# Infant body (Phase 4): every new sense and prior. A switched-off sense keeps its shape and reads
# zeros (mono for binaural), so the brain has the same size in every variant.
INFANT_ABLATIONS: dict[str, dict[str, object]] = {
    "full": {},
    "no_stereo": {"world.body.senses.stereo": False},
    "no_foveation": {"world.body.senses.foveation": False},
    "no_binaural": {"world.body.senses.binaural": False},
    "no_touch_zones": {"world.body.senses.touch_zones": False},
    "no_pain": {"world.body.senses.pain": False},
    "no_temperature": {"world.body.senses.temperature": False},
    "no_vestibular": {"world.body.senses.vestibular": False},
    "no_joint_sense": {"world.body.senses.joint_sense": False},
    "no_interoception": {"world.body.senses.interoception": False},
    "no_voice_breath": {"world.body.senses.voice_breath": False},
    "no_rooting": {"brainstem.reflexes.rooting": False},
    "no_grasp_reflex": {"brainstem.reflexes.grasp": False},
    "no_moro": {"brainstem.reflexes.startle": False},
    "no_orienting": {"brainstem.reflexes.orienting": False},
    "no_suck": {"brainstem.reflexes.mouth": False},
    "no_priors": {"brainstem.enabled": False},
    "no_falls": {"world.body.falls": False},
    "babbling_replace": {"brainstem.babbling_mode": "replace"},
    "no_startle_habituation": {"brainstem.startle_habituation": False},
    **META_ABLATIONS,
}


def run_variant(base: Any, v: str, overrides: dict[str, object], steps: int, worlds: int, prefix: str,
                only: list[str] | None, indicators: bool, seeds: list[int] | None) -> dict[str, Any]:
    """Train one variant for `steps` ticks (resuming if it was interrupted), then benchmark it."""
    cfg = config_with(base, **{"run.mode": "childhood", "run.time_multiplier": 0.0, "run.dashboard": False,
                               "run.n_worlds": worlds, **overrides})
    rid = f"{prefix}-{v}"
    run_dir = Path(cfg.run.runs_dir) / rid
    done = run_dir / "ablation_result.json"
    mirror = Path(cfg.run.mirror_dir) / rid if cfg.run.mirror_dir else None
    if mirror is not None and (mirror / done.name).exists() and not done.exists():  # finished on an earlier VM
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mirror / done.name, done)
    if done.exists():
        print(f"{v}: already done, kept")
        return json.loads(done.read_text())
    t = time.time()
    if mirror is not None:
        checkpoint.restore_from_mirror(run_dir, mirror)  # a fresh VM: continue from the Drive copy
    resume = checkpoint.latest(run_dir) is not None
    life = Life(cfg, run_id=rid, resume=resume)
    if life.step < steps:
        life.run(steps - life.step)
    life.close()
    res = evaluate(cfg, run_dir, only=only, indicators=indicators, seeds=seeds)
    row = {"variant": v, "wall_s": time.time() - t, "summary": summarise(run_dir), "results": res,
           "metrics": _latest_metrics(run_dir / "life.sqlite", list(REPORT_METRICS))}
    done.write_text(json.dumps(row, default=float, indent=1))
    if mirror is not None:
        mirror.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(done, mirror / done.name)
    print(f"{v}: done in {time.time() - t:.0f}s")
    return row


def report(rows: list[dict[str, Any]], title: str) -> str:
    names: list[str] = []
    for r in rows:
        names += [b["name"] for b in r["results"] if b["name"] not in names]
    lines = [f"# {title}", "", "| benchmark | " + " | ".join(r["variant"] for r in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for n in names:
        cells = []
        for r in rows:
            x: dict[str, Any] = next((b for b in r["results"] if b["name"] == n), {})
            s = "–" if x.get("score") is None else f"{x['score']:.3f}"
            cells.append(s + {True: " ✓", False: " ✗", None: ""}[x.get("passed")])
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "| life summary | " + " | ".join(r["variant"] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for k in ("deaths_per_body_hour", "ate_per_hour", "drank_per_hour", "hurt_per_hour"):
        lines.append(f"| {k} | " + " | ".join(str(r["summary"].get(k, "–")) for r in rows) + " |")
    lines += ["", "| last metric value | " + " | ".join(r["variant"] for r in rows) + " |",
              "|---|" + "---|" * len(rows)]
    for k in REPORT_METRICS:
        vals = [r.get("metrics", {}).get(k) for r in rows]
        lines.append(f"| {k} | " + " | ".join("–" if x is None else f"{x:.4g}" for x in vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cpu.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--variants", default=None, help="comma list (default: all for the configured body)")
    ap.add_argument("--prefix", default=time.strftime("ablate-%Y%m%d-%H%M%S"))
    ap.add_argument("--only", default=None, help="comma list of benchmarks")
    ap.add_argument("--no-indicators", action="store_true")
    ap.add_argument("--seeds", default=None, help="benchmark seeds (default: configs/benchmarks.yaml)")
    a = ap.parse_args()
    base = load_config(a.config, a.set)
    table = INFANT_ABLATIONS if base.world.body.name == "infant" else ABLATIONS
    variants = (a.variants or ",".join(table)).split(",")
    unknown = [v for v in variants if v not in table]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; choose from {list(table)}")
    rows = [run_variant(base, v, table[v], a.steps, a.worlds, a.prefix, a.only.split(",") if a.only else None,
                        not a.no_indicators, [int(x) for x in a.seeds.split(",")] if a.seeds else None)
            for v in variants]
    out = Path(base.run.runs_dir) / f"{a.prefix}-report.md"
    out.write_text(report(rows, f"Ablations ({a.steps} ticks x {a.worlds} bodies, config {a.config})"))
    out.with_suffix(".json").write_text(json.dumps(rows, default=float, indent=1))
    print(out.read_text())


if __name__ == "__main__":
    main()
