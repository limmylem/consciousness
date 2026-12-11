"""Stage gating for the embodiment ladder (Phase 4).

A = the simple Stage A body; B = the infant seated or lying (base fixed); C = rolling and crawling
from innate rhythmic patterns; D (standing and walking with a gradually removed support harness)
and E (full-body skill and tool use) are TODO.

A later stage unlocks only when the body benchmarks pass: every `stages.eval_every_steps` the
life checkpoints, then evals/body_benchmarks.reach_and_grasp runs on that checkpoint (agent vs
uniform random actions, thresholds in configs/benchmarks.yaml, both immutable core). A pass
sends `set_stage C` to every world: the roll, crawl and crawl_turn actions start to act. Every
evaluation is logged (event `stage_gate`), and the unlock is a checkpoint milestone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .config import Config, StagesCfg

NEXT = {"B": "C"}  # C -> D waits for Stage D (TODO)
THRESHOLDS = Path(__file__).resolve().parent.parent / "configs" / "benchmarks.yaml"


class StageGate:
    def __init__(self, cfg: StagesCfg, body: str, stage: str):
        self.cfg = cfg
        self.body = body
        self.stage = stage
        self.last_eval_step = 0
        self.history: list[dict[str, Any]] = []

    def due(self, step: int) -> bool:
        return (self.cfg.enabled and self.body == "infant" and self.stage in NEXT
                and step - self.last_eval_step >= self.cfg.eval_every_steps)

    def evaluate(self, cfg: Config, run_dir: Path, step: int) -> dict[str, Any]:
        """Run the gate benchmark on the newest checkpoint of `run_dir`. Returns the result."""
        from evals.body_benchmarks import reach_and_grasp

        self.last_eval_step = step
        thr = yaml.safe_load(THRESHOLDS.read_text())["reach_and_grasp"]
        thr = dict(thr, episodes=self.cfg.episodes or thr["episodes"])
        res = reach_and_grasp(cfg, run_dir, thr, seed=self.cfg.seed + len(self.history),
                              controllers=("agent", "reflexes_only", "random"))
        rec = {"step": step, "stage": self.stage, "passed": bool(res.get("passed")),
               "agent": res.get("agent", {}).get("success"), "random": res.get("random", {}).get("success"),
               "reflexes_only": res.get("reflexes_only", {}).get("success"), "p_value": res.get("p_value")}
        self.history.append(rec)
        if rec["passed"]:
            self.stage = NEXT[self.stage]
            rec["unlocked"] = self.stage
        return rec

    def state_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "last_eval_step": self.last_eval_step, "history": self.history}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.stage = str(d["stage"])
        self.last_eval_step = int(d["last_eval_step"])
        self.history = list(d["history"])
