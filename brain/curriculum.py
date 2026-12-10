"""Automatic curriculum: stages advance only when benchmark gates pass.

A stage fixes the world's difficulty (layout level) and how much the caregiver
helps (pocket feeding, food demonstrations). Every `check_every_steps` the life
saves a checkpoint and runs the gate benchmarks on frozen copies of its brain
(the same code as `make bench`). If every gate passes, the next stage is
applied to all bodies. Stages never go backwards and never advance on a timer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .config import CurriculumCfg, StageCfg
from .env import Env

BENCH_FILE = Path(__file__).resolve().parent.parent / "configs" / "benchmarks.yaml"


def gate_value(results: list[dict[str, Any]], key: str) -> float | None:
    """Look up "benchmark.field" in suite results; None if missing or not measured."""
    name, _, field = key.partition(".")
    for r in results:
        if r.get("name") == name:
            v = r.get(field)
            if v is None:
                return None
            return float(v)
    return None


def gates_pass(stage: StageCfg, results: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    detail: dict[str, Any] = {}
    ok = bool(stage.gates)
    for key, need in stage.gates.items():
        v = gate_value(results, key)
        detail[key] = {"value": v, "need": need}
        if v is None or v < need:
            ok = False
    return ok, detail


class Curriculum:
    def __init__(self, cfg: CurriculumCfg):
        self.cfg = cfg
        self.stage = 0
        self.history: list[dict[str, Any]] = []

    @property
    def current(self) -> StageCfg:
        return self.cfg.stages[self.stage]

    @property
    def final(self) -> bool:
        return self.stage >= len(self.cfg.stages) - 1

    def apply(self, envs: list[Env], regenerate: bool) -> None:
        st = self.current
        for e in envs:
            e.command("set_level", {"level": st.level, "regenerate": regenerate})
            e.command("scaffold", {"feeds": st.feeds, "demonstrates": st.demonstrates})

    def benchmarks(self) -> list[str]:
        return sorted({k.partition(".")[0] for k in self.current.gates})

    def check(self, life: Any) -> dict[str, Any] | None:
        """Run the gate benchmarks for the current stage; advance if all pass."""
        if not self.cfg.enabled or self.final:
            return None
        from evals.benchmarks import run_suite  # evals depends on brain, not the other way round

        thresholds = yaml.safe_load(BENCH_FILE.read_text())
        life.save_checkpoint()
        results = run_suite(life.cfg, life.run_dir, thresholds, self.cfg.gate_seeds, only=self.benchmarks())
        ok, detail = gates_pass(self.current, results)
        rec = {"step": life.step, "stage": self.current.name, "passed": ok, "gates": detail}
        self.history.append(rec)
        life.log.event("curriculum_check", rec)
        if ok:
            prev = self.current.name
            self.stage += 1
            self.apply(life.envs, regenerate=True)
            life.log.event("curriculum_advance", {"from": prev, "to": self.current.name, "step": life.step})
            life.log.note("curriculum", f"stage {prev} -> {self.current.name} at step {life.step}")
        return rec

    def state_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "history": self.history}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.stage = int(d.get("stage", 0))
        self.history = list(d.get("history", []))
