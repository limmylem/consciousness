"""Self-report harness (Phase 5): do the agent's tokens carry information about its logged internal state?

MIND has no language beyond 12 babbled syllables, so a "report" here is a token: the inner-voice token
(never emitted, perceived next step) or the policy's own outward vocal token. Nothing is taken at face
value: every report is checked against the internal state logged at the same step.

Method. A decoder is fitted on the first half of a run (for each token, the most common state when it
was produced) and every report in the second half is scored against the logged state. Accuracy is
compared with the majority-class baseline of the second half and with a permutation test (the checked
reports shuffled against the logged states). A positive result shows only that tokens covary with internal
state. The policy sees its drives directly, so such covariation is expected and is not evidence of
introspection.
"""

from __future__ import annotations

from typing import Any

import numpy as np

STATES = ("dominant_need", "confidence", "attention")


def fit_decoder(tokens: np.ndarray, state: np.ndarray, n_states: int) -> tuple[dict[int, int], int]:
    """Token -> most common state while it was produced; and the overall majority state (fallback)."""
    maj = int(np.argmax(np.bincount(state, minlength=n_states))) if len(state) else 0
    dec: dict[int, int] = {}
    for t in np.unique(tokens):
        dec[int(t)] = int(np.argmax(np.bincount(state[tokens == t], minlength=n_states)))
    return dec, maj


def check_reports(tokens: np.ndarray, state: np.ndarray, decoder: dict[int, int], fallback: int) -> np.ndarray:
    """(n,) bool: was each report's decoded meaning the logged state at that step?"""
    pred = np.array([decoder.get(int(t), fallback) for t in tokens], np.int64)
    return pred == state


def report_accuracy(tokens: np.ndarray, state: np.ndarray, n_states: int, n_perm: int = 200,
                    seed: int = 0) -> dict[str, Any]:
    """Fit on the first half of the reports, check every report of the second half. tokens > 0 only."""
    keep = tokens > 0
    tokens, state = np.asarray(tokens)[keep].astype(np.int64), np.asarray(state)[keep].astype(np.int64)
    n = len(tokens)
    if n < 20:
        return {"n_reports": int(n), "accuracy": None, "note": "too few reports"}
    half = n // 2
    dec, maj = fit_decoder(tokens[:half], state[:half], n_states)
    ok = check_reports(tokens[half:], state[half:], dec, maj)
    acc = float(ok.mean())
    test_maj = float(np.max(np.bincount(state[half:], minlength=n_states)) / (n - half))
    rng = np.random.default_rng(seed)
    perm = []
    for _ in range(n_perm):
        # null: the checked reports are unrelated to the logged state (reports shuffled against it)
        perm.append(float(check_reports(rng.permutation(tokens[half:]), state[half:], dec, maj).mean()))
    p = (1 + sum(x >= acc for x in perm)) / (1 + n_perm)
    return {"n_reports": int(n), "n_checked": int(n - half), "accuracy": acc, "majority": test_maj,
            "gain": acc - test_maj, "perm_mean": float(np.mean(perm)), "p_value": float(p),
            "n_tokens": int(len(np.unique(tokens)))}


def state_classes(drives: np.ndarray, conf: np.ndarray | None, attn_win: np.ndarray | None
                  ) -> dict[str, tuple[np.ndarray, int]]:
    """Logged internal state per step as classes: dominant homeostatic need (6), confidence below/above its
    median (2), workspace winner token (M)."""
    out: dict[str, tuple[np.ndarray, int]] = {"dominant_need": (drives[:, :6].argmax(1), 6)}
    if conf is not None:
        out["confidence"] = ((conf >= np.median(conf)).astype(np.int64), 2)
    if attn_win is not None:
        out["attention"] = (attn_win.astype(np.int64), int(attn_win.max()) + 1 if len(attn_win) else 1)
    return out


def self_report(rec: dict[str, np.ndarray], alpha: float = 0.05, n_perm: int = 200, seed: int = 0) -> dict[str, Any]:
    """rec: per-step arrays 'inner', 'vocal', 'drives' and optionally 'conf', 'attn_win'. Scores each
    channel against each state. score = best accuracy gain over the majority baseline among results with
    p < alpha (0 if none)."""
    classes = state_classes(rec["drives"], rec.get("conf"), rec.get("attn_win"))
    res: dict[str, Any] = {}
    best = 0.0
    for ch in ("inner", "vocal"):
        toks = rec.get(ch)
        if toks is None:
            continue
        for name, (st, k) in classes.items():
            r = report_accuracy(toks, st, k, n_perm, seed)
            res[f"{ch}/{name}"] = r
            if r.get("accuracy") is not None and r["p_value"] < alpha:
                best = max(best, r["gain"])
    return {"score": best, "channels": res}
