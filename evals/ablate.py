"""Ablation runner: train the full agent and each ablation for the same budget, then benchmark all.

    python -m evals.ablate --config configs/cpu.yaml --steps 20000 --worlds 4

Writes runs/<prefix>-report.md with one row per (benchmark, variant).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from brain.config import config_with, load_config
from brain.runtime import Life
from evals.summary import summarise

from .benchmarks import run_suite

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
}


def _body_suite(cfg: object, run_dir: Path, thr: dict) -> list[dict]:
    from .body_benchmarks import reach_and_grasp

    r = reach_and_grasp(cfg, run_dir, thr["reach_and_grasp"], seed=0)  # type: ignore[arg-type]
    return [{"name": "reach_and_grasp", **r}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cpu.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--variants", default=None, help="comma list (default: all for the configured body)")
    ap.add_argument("--prefix", default=time.strftime("ablate-%Y%m%d-%H%M%S"))
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    base = load_config(a.config, a.set)
    thr = yaml.safe_load(open("configs/benchmarks.yaml"))
    infant = base.world.body.name == "infant"
    table = INFANT_ABLATIONS if infant else ABLATIONS
    rows: list[dict[str, Any]] = []
    for v in (a.variants or ",".join(table)).split(","):
        cfg = config_with(base, **{"run.mode": "childhood", "run.time_multiplier": 0.0, "run.dashboard": False,
                                   "run.n_worlds": a.worlds, **table[v]})
        rid = f"{a.prefix}-{v}"
        life = Life(cfg, run_id=rid)
        t = time.time()
        life.run(a.steps)
        life.close()
        run_dir = Path(cfg.run.runs_dir) / rid
        summ = summarise(run_dir)
        res = _body_suite(cfg, run_dir, thr) if infant else \
            run_suite(cfg, run_dir, thr, thr["seeds"], a.only.split(",") if a.only else None)
        rows.append({"variant": v, "wall_s": time.time() - t, "summary": summ, "results": res})
        print(f"{v}: done in {time.time() - t:.0f}s")
    names = [r["name"] for r in rows[0]["results"]]
    lines = [f"# Ablations ({a.steps} ticks x {a.worlds} bodies, config {a.config})", "",
             "| benchmark | " + " | ".join(r["variant"] for r in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for n in names:
        cells = []
        for r in rows:
            x = next(b for b in r["results"] if b["name"] == n)
            s = "–" if x.get("score") is None else f"{x['score']:.3f}"
            cells.append(s + {True: " ✓", False: " ✗", None: ""}[x.get("passed")])
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "| life summary | " + " | ".join(r["variant"] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for k in ("deaths_per_body_hour", "ate_per_hour", "drank_per_hour", "hurt_per_hour"):
        lines.append(f"| {k} | " + " | ".join(str(r["summary"][k]) for r in rows) + " |")
    out = Path(base.run.runs_dir) / f"{a.prefix}-report.md"
    out.write_text("\n".join(lines) + "\n")
    (out.with_suffix(".json")).write_text(json.dumps(rows, default=float, indent=1))
    print(out.read_text())


if __name__ == "__main__":
    main()
