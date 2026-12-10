"""Experiment-loop policy (immutable core): what the loop may change, by how much, how often.

The loop may only propose changes to the keys below, within the given ranges: hyperparameters,
module switches and loss weights. Never the governor, run/world settings, evaluators, curriculum
gates, the adapter or anything about I/O. Changing this file changes the checksums in
configs/immutable.sha256, which stops the loop until a human re-records them.
"""

from __future__ import annotations

from typing import Any

# key -> (kind, low, high). kind "float"/"int" are clipped to [low, high]; "bool" is a module switch.
SEARCH_SPACE: dict[str, tuple[str, float, float]] = {
    "train.lr_model": ("float", 3e-5, 3e-3),
    "train.lr_actor": ("float", 1e-5, 1e-3),
    "train.lr_critic": ("float", 3e-5, 3e-3),
    "train.imag_horizon": ("int", 5, 30),
    "train.lam": ("float", 0.8, 0.99),
    "curiosity.weight": ("float", 0.0, 2.0),
    "model.kl_beta": ("float", 0.1, 3.0),
    "model.free_nats": ("float", 0.0, 3.0),
    "imagination.horizon": ("int", 5, 30),
    "imagination.salience_threshold": ("float", 0.05, 0.6),
    "memory.retrieval_k": ("int", 1, 16),
    "memory.priority_alpha": ("float", 0.0, 1.0),
    "sleep.updates_per_tick": ("int", 1, 16),
    "sleep.dream_rollouts": ("int", 0, 32),
    "neuromod.k_dopamine": ("float", 0.0, 4.0),
    "neuromod.entropy_base": ("float", 1e-4, 3e-2),
    "language.contrast_weight": ("float", 0.0, 1.0),
    "drives.level_weight": ("float", 0.0, 2.0),
    "curiosity.enabled": ("bool", 0, 1),
    "imagination.enabled": ("bool", 0, 1),
    "sleep.enabled": ("bool", 0, 1),
    "workspace.salience_bias": ("bool", 0, 1),
}

MAX_KEYS_PER_PROPOSAL = 3
MAX_EXPERIMENTS_PER_DAY = 12
MAX_STEPS_PER_EXPERIMENT = 50_000
# Roll an adoption back automatically if the objective of a later check falls this far below
# the objective the candidate scored when it was approved.
REGRESSION_TOLERANCE = 1.0


def check_diff(diff: dict[str, Any]) -> list[str]:
    """Problems with a proposed diff (empty = allowed)."""
    probs = []
    if not diff:
        probs.append("empty diff")
    if len(diff) > MAX_KEYS_PER_PROPOSAL:
        probs.append(f"too many keys ({len(diff)} > {MAX_KEYS_PER_PROPOSAL})")
    for k, v in diff.items():
        if k not in SEARCH_SPACE:
            probs.append(f"key not in the search space: {k}")
            continue
        kind, lo, hi = SEARCH_SPACE[k]
        if kind == "bool":
            if not isinstance(v, bool):
                probs.append(f"{k} must be a bool")
        elif not isinstance(v, int | float) or isinstance(v, bool) or not (lo <= v <= hi):
            probs.append(f"{k}={v!r} outside [{lo}, {hi}]")
        elif kind == "int" and int(v) != v:
            probs.append(f"{k} must be an integer")
    return probs


def objective(results: list[dict[str, Any]]) -> float:
    """One number per suite run: benchmarks passed, plus a small tie-break from mean clipped score."""
    passed = sum(1 for r in results if r.get("passed") is True)
    scores = [min(max(float(r["score"]), 0.0), 1.0) for r in results if r.get("score") is not None]
    return passed + (0.1 * sum(scores) / len(scores) if scores else 0.0)
