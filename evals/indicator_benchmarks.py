"""Phase 5 indicator benchmarks (immutable core; thresholds in configs/benchmarks.yaml under `indicators`).

Each benchmark measures one mechanism of brain/meta.py on evaluation lives that share a trained life's
weights (evals.benchmarks.Harness, learning off). A pass means the mechanism does what it was built to do;
it is an indicator in the sense of Butlin et al. (2023), never evidence that the agent is conscious.

agency              the efference-copy model's error after an external push vs after the agent's own
                    largest movements (AUROC; 0.5 = cannot tell them apart). The raw size of the body
                    change is scored the same way as a baseline that knows nothing about the action.
metacognition       does confidence predict whether the next observation is predicted well (surprise below
                    the run's median)? AUROC, with expected calibration error and Brier score.
reality_monitoring  accuracy of the perceived / recalled / imagined source tag on the evaluation life's
                    own replay, and how often imagination or memory is mistaken for perception.
attention_schema    top-1 accuracy of the predicted attention winner, minus a constant predictor that
                    always names the most common winner.
ignition            Sarle's bimodality coefficient of the winning token's broadcast share (> 0.555 suggests
                    all-or-nothing) and the step-likeness of share as a function of salience.
self_report         evals/self_report.py: do tokens carry information about logged internal state?
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from brain.meta import auroc, calibration

from .benchmarks import Harness, Result, aggregate
from .self_report import self_report as _self_report


def _off(name: str) -> Result:
    return {"score": None, "note": f"{name} is switched off in this config"}


def collect(h: Harness, seed: int, steps: int) -> dict[str, Any]:
    """Run one evaluation life and record per-step readouts of body 0."""
    life = h.life(seed)
    a: Any = life.agent
    rec: dict[str, list] = {k: [] for k in ("conf", "kl", "ast_win", "attn_win", "share", "sal_win", "inner",
                                            "vocal", "drives", "first")}
    try:
        for _ in range(steps):
            life.tick()
            rec["first"].append(bool(getattr(a, "first", np.zeros(1, bool))[0]))
            rec["drives"].append(life.drives.x[0].copy())
            if not hasattr(a, "last_conf"):
                continue
            rec["conf"].append(float(a.last_conf[0]))
            rec["kl"].append(float(a.last_kl[0]))
            att = a.last_attn[0].mean(0)
            rec["attn_win"].append(int(att.argmax()))
            rec["ast_win"].append(int(a.last_ast[0].argmax()))
            rec["share"].append(float(att.max()))
            rec["sal_win"].append(float(a.last_sal[0][int(att.argmax())]))
            rec["inner"].append(int(a.inner_tok[0]))
            rec["vocal"].append(int(a.last_vocal[0]))
        out: dict[str, Any] = {k: np.asarray(v) for k, v in rec.items()}
        out["reality"] = _reality(a) if getattr(a, "meta", None) is not None and a.meta.has("reality") else None
        out["has"] = {"conf": a.meta is not None and a.meta.has("conf") if hasattr(a, "meta") else False,
                      "ast": bool(getattr(a, "use_ast", False)), "ign": getattr(a, "ign", None) is not None}
    finally:
        life.close()
    return out


@torch.no_grad()
def _reality(a: Any, reps: int = 4) -> dict[str, float] | None:
    t = a.cfg.train
    if not a.replay.can_sample(t.seq_len):
        return None
    ms: list[dict[str, float]] = []
    for r in range(reps):
        batch = a._sample(np.random.default_rng(1000 + r))
        seq = a.observe_seq(batch)
        ms.append(a._reality_loss(seq, batch)[1])
    return {k: float(np.mean([m[k] for m in ms if k in m])) for k in ms[0]}


# ---------------------------------------------------------------------------- benchmarks
def agency(h: Harness, seed: int, thr: dict) -> Result:
    if not h.cfg.meta.agency.enabled:
        return _off("meta.agency")
    life = h.life(seed)
    a: Any = life.agent
    rng = np.random.default_rng(seed + 77)
    world = life.envs[0].world  # type: ignore[attr-defined]
    infant = life.spec.name == "infant"
    pushed_prev = False
    err, size, lab = [], [], []
    prev_body: np.ndarray | None = None
    try:
        for _ in range(thr.get("steps", 400)):
            push = rng.random() < thr.get("push_p", 0.1)
            if push:
                if infant:
                    js = ("head_yaw", "shoulder_l_pitch", "shoulder_r_pitch", "trunk_roll")
                    world.command("push", {"joints": {j: float(rng.uniform(-1, 1) * thr.get("push_rad", 0.3))
                                                      for j in js}})
                else:
                    ang = rng.uniform(-np.pi, np.pi)
                    world.command("push", {"dv": [thr.get("push_mps", 1.0) * np.cos(ang),
                                                  thr.get("push_mps", 1.0) * np.sin(ang)]})
            life.tick()
            body = None if a.body_prev is None else a.body_prev[0].copy()
            if prev_body is not None and body is not None and not a.first[0]:
                err.append(float(a.last_agency_err[0]))
                size.append(float(((body - prev_body) ** 2).mean()))
                lab.append(pushed_prev)
            prev_body, pushed_prev = body, push
    finally:
        life.close()
    e, s, y = np.asarray(err), np.asarray(size), np.asarray(lab, bool)
    if y.sum() < 5 or (~y).sum() < 5:
        return {"score": None, "note": "too few pushed or unpushed steps"}
    own = ~y
    big = own & (s >= np.quantile(s[own], 0.75))  # the agent's own largest movements
    res = {"auc_all": auroc(e[y], e[own]), "auc_size_baseline": auroc(s[y], s[own]),
           "auc_vs_big_own": auroc(e[y], e[big]), "auc_size_vs_big_own": auroc(s[y], s[big]),
           "err_pushed": float(e[y].mean()), "err_own": float(e[own].mean()), "n_pushed": int(y.sum())}
    return {"score": res["auc_vs_big_own"], **res}


def metacognition(rec: dict[str, Any], thr: dict) -> Result:
    if not rec["has"]["conf"]:
        return {"score": None, "note": "meta.metacog is switched off"}
    ok = ~rec["first"]
    conf, kl = rec["conf"][ok], rec["kl"][ok]
    out = (kl < np.median(kl)).astype(np.float64)
    c = calibration(conf, out, 10)
    return {"score": c.get("auroc"), **c}


def reality_monitoring(rec: dict[str, Any], thr: dict) -> Result:
    r = rec["reality"]
    if r is None:
        return {"score": None, "note": "meta.reality off, or too little replay"}
    conf = 0.5 * (r.get("reality/imagination_as_perception", 0.0) + r.get("reality/memory_as_perception", 0.0))
    return {"score": r["reality/acc"], "confusion_as_perception": conf, **r}


def attention_schema(rec: dict[str, Any], thr: dict) -> Result:
    if not rec["has"]["ast"] or len(rec["attn_win"]) == 0:
        return {"score": None, "note": "meta.attention_schema (or the workspace) is switched off"}
    acc = float((rec["ast_win"] == rec["attn_win"]).mean())
    const = float(np.max(np.bincount(rec["attn_win"])) / len(rec["attn_win"]))
    return {"score": acc - const, "top1_acc": acc, "constant_baseline": const}


def ignition(rec: dict[str, Any], thr: dict) -> Result:
    from brain.meta import bimodality_coefficient, steepness

    if not rec["has"]["ign"] or len(rec["share"]) < 50:
        return {"score": None, "note": "meta.ignition (or the workspace) is switched off"}
    bc = bimodality_coefficient(rec["share"])
    st = steepness(rec["sal_win"], rec["share"])
    return {"score": bc, "bimodality": bc, "steepness": st, "share_mean": float(rec["share"].mean()),
            "steep_enough": bool(np.isfinite(st) and st >= thr.get("min_steepness", 0.3))}


def self_report(rec: dict[str, Any], thr: dict) -> Result:
    if len(rec["inner"]) == 0:
        return {"score": None, "note": "no readouts"}
    r = _self_report({k: rec[k] for k in ("inner", "vocal", "drives")} | {"conf": rec["conf"] if rec["has"]["conf"]
                     else None, "attn_win": rec["attn_win"]}, thr.get("alpha", 0.05), thr.get("n_perm", 200))
    return r


RECORD_BENCHMARKS: dict[str, Callable[[dict[str, Any], dict], Result]] = {
    "metacognition": metacognition, "reality_monitoring": reality_monitoring,
    "attention_schema": attention_schema, "ignition": ignition, "self_report": self_report}
NAMES = ("agency", *RECORD_BENCHMARKS)


def run_indicators(h: Harness, thresholds: dict, seeds: list[int], only: list[str] | None = None) -> list[Result]:
    """All Phase 5 benchmarks; one recorded evaluation life per seed is shared by the record benchmarks."""
    thr_all = thresholds.get("indicators", {})
    want = lambda n: only is None or n in only  # noqa: E731
    out: list[Result] = []
    if want("agency"):
        t = thr_all.get("agency", {"pass_score": 0.75})
        out.append(aggregate("agency", [agency(h, s, t) for s in seeds], t))
    names = [n for n in RECORD_BENCHMARKS if want(n)]
    if names:
        recs = [collect(h, s, thr_all.get("record_steps", 600)) for s in seeds]
        for n in names:
            t = thr_all.get(n, {"pass_score": 0.0})
            res = aggregate(n, [RECORD_BENCHMARKS[n](r, t) for r in recs], t)
            if n == "ignition" and res.get("passed"):  # needs a step-like response as well as bimodality
                res["passed"] = bool(np.mean([r.get("steep_enough", False) for r in res["replicates"]]) >= 0.5)
            out.append(res)
    return out
