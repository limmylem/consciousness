"""Phase 5 meta-modules: mechanisms that scientific theories of consciousness discuss, built so they
can be measured. They are indicators (docs/indicators.md), never evidence that MIND is conscious.

All start from random weights and learn from the same replay as the world model, with their own
optimiser (`LearningAgent.opt_meta`). Each has a switch in `configs/default.yaml` (meta.*).

attention schema   predicts the workspace's own attention distribution over tokens from the state
                   before perception (prior + drives); log(prediction) x control_gain is added to the
                   workspace's attention bias, so the model of attention also steers it (AST-1).
                   `describe_attention` turns the prediction into a short text the dashboard shows.
metacognition      confidence that this step's observation will be predicted well (surprise below its
                   running median), from the prior state only. Calibration: ECE and Brier score on the
                   last calib_window steps. Low confidence raises exploration noise (learner.py) and,
                   through an innate coupling in brainstem.py, a long low-confidence spell calls "ma".
reality monitoring classifies a (state, current senses) pair as perceived now, recalled from memory, or
                   imagined (the world model rolled forward without senses). Its confusion matrix is the
                   test of whether imagination or memory is mistaken for perception.
self token         higher-order self-representation: a workspace token built from the agent's own drives,
                   mood and dominant need; trained to predict the next drives, so the representation is
                   about how its internal state is changing, and it competes for the workspace like a sense.
agency             efference-copy forward model: predicts the change of proprioception (and vestibular
                   sense) from the body's previous state and the action sent. Being pushed by the world
                   makes this error large; moving oneself does not (evals/agency.py scores the difference).
ignition           measurement only (no learning): does workspace broadcast behave all-or-nothing?
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import MetaCfg
from .drives import HOMEO

SOURCES = ("perception", "memory", "imagination")
N_GOALS = len(HOMEO)


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def self_input(drives: torch.Tensor) -> torch.Tensor:
    """Drives (..., D) -> drives plus a one-hot of the dominant homeostatic need (the current 'goal')."""
    goal = F.one_hot(drives[..., :N_GOALS].argmax(-1), N_GOALS).to(drives.dtype)
    return torch.cat([drives, goal], -1)


class MetaNets(nn.Module):
    """The learned Phase 5 heads. Only enabled heads exist (an ablation has no parameters for them)."""

    def __init__(self, cfg: MetaCfg, feat: int, n_drives: int, d_token: int, n_tokens: int, n_act: int,
                 body_dim: int, embed: int):
        super().__init__()
        self.cfg = cfg
        self.parts = nn.ModuleDict()
        if cfg.selfrep.enabled:
            self.parts["self_tok"] = mlp(n_drives + N_GOALS, cfg.selfrep.hidden, d_token)
            head = nn.Linear(d_token, n_drives)
            nn.init.zeros_(head.weight)  # starts as "my state will not change" (persistence)
            nn.init.zeros_(head.bias)
            self.parts["self_pred"] = head
        if cfg.attention_schema.enabled:
            self.parts["ast"] = mlp(feat + n_drives, cfg.attention_schema.hidden, n_tokens)
        if cfg.metacog.enabled:
            self.parts["conf"] = mlp(feat, cfg.metacog.hidden, 1)
        if cfg.reality.enabled:
            self.parts["reality"] = mlp(feat + embed, cfg.reality.hidden, len(SOURCES))
        if cfg.agency.enabled and body_dim > 0:
            self.parts["agency"] = mlp(body_dim + n_act, cfg.agency.hidden, body_dim)

    def has(self, name: str) -> bool:
        return name in self.parts

    def self_token(self, drives: torch.Tensor) -> torch.Tensor:
        return self.parts["self_tok"](self_input(drives))

    def ast_logits(self, prior_feat: torch.Tensor, drives: torch.Tensor) -> torch.Tensor:
        return self.parts["ast"](torch.cat([prior_feat, drives], -1))

    def confidence_logit(self, prior_feat: torch.Tensor) -> torch.Tensor:
        return self.parts["conf"](prior_feat).squeeze(-1)

    def reality_logits(self, feat: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        return self.parts["reality"](torch.cat([feat, embed], -1))

    def agency_delta(self, body: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.parts["agency"](torch.cat([body, action], -1))


# ---------------------------------------------------------------------- calibration
def calibration(conf: np.ndarray, outcome: np.ndarray, bins: int = 10) -> dict[str, float]:
    """Expected calibration error (equal-width bins), Brier score, and how well confidence ranks
    outcomes (AUROC; 0.5 = no better than chance). conf, outcome: (n,) in [0, 1] / {0, 1}."""
    n = len(conf)
    if n == 0:
        return {}
    conf = np.asarray(conf, np.float64)
    out = np.asarray(outcome, np.float64)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - out[m].mean())
    res = {"ece": float(ece), "brier": float(np.mean((conf - out) ** 2)), "conf_mean": float(conf.mean()),
           "hit_rate": float(out.mean()), "n": float(n)}
    pos, neg = conf[out > 0.5], conf[out <= 0.5]
    if len(pos) and len(neg):
        res["auroc"] = auroc(pos, neg)
    return res


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random positive > score of a random negative), ties count half (Mann-Whitney)."""
    s = np.concatenate([pos, neg])
    ranks = _ranks(s)
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), np.float64)
    r[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return sums[inv] / cnt[inv]


class Ring:
    """Fixed-size ring buffer of rows (numpy), picklable for exact resume."""

    def __init__(self, n: int, width: int):
        self.buf = np.zeros((n, width), np.float32)
        self.n = 0
        self.ptr = 0

    def add(self, rows: np.ndarray) -> None:
        for r in np.atleast_2d(rows):
            self.buf[self.ptr] = r
            self.ptr = (self.ptr + 1) % len(self.buf)
            self.n = min(self.n + 1, len(self.buf))

    def data(self) -> np.ndarray:
        return self.buf[: self.n]


# ---------------------------------------------------------------------- attention schema text
def describe_attention(pred: np.ndarray, actual: np.ndarray, sal: np.ndarray, names: tuple[str, ...] | list[str]
                       ) -> str:
    """One body's attention schema as text: what it expects to attend to, what it did, and why.

    The 'why' is the salience component that made the winning token stand out. This is a readout of
    the schema's prediction, not a report by the agent."""
    names = list(names)
    p, a = int(np.argmax(pred)), int(np.argmax(actual))
    why = f"salience {sal[a]:.2f}" if a < len(sal) else ""
    if a < len(names) and names[a] == "self":
        why = "own state (self token)"
    hit = "as predicted" if p == a else f"predicted {names[p]} ({pred[p]:.2f})"
    return f"attending to {names[a]} ({actual[a]:.2f}, {why}); {hit}"


# ---------------------------------------------------------------------- ignition
def bimodality_coefficient(x: np.ndarray) -> float:
    """Sarle's bimodality coefficient; > 5/9 (0.555) suggests a bimodal (all-or-nothing) distribution."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < 4 or x.std() < 1e-9:
        return float("nan")
    m = x - x.mean()
    s2 = (m ** 2).mean()
    g = (m ** 3).mean() / s2 ** 1.5
    k = (m ** 4).mean() / s2 ** 2 - 3.0
    return float((g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def steepness(drive: np.ndarray, share: np.ndarray, bins: int = 10) -> float:
    """How step-like broadcast share is as a function of input strength: the largest jump between
    adjacent quantile bins of `drive` as a fraction of the whole range of mean share. A linear response
    gives about 1/(bins-1); a threshold (ignition) gives values near 1. NaN if there is no spread."""
    if len(drive) < bins * 5:
        return float("nan")
    q = np.quantile(drive, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q[1:-1], drive, side="right"), 0, bins - 1)
    means = np.array([share[idx == k].mean() for k in range(bins) if (idx == k).any()])
    if len(means) < 3:
        return float("nan")
    rng = means.max() - means.min()
    if rng < 1e-6:
        return float("nan")
    return float(np.abs(np.diff(means)).max() / rng)


class IgnitionMonitor:
    """Watches the workspace broadcast: per step, the share of all slot attention that goes to the
    winning token. Logs an ignition event (with its trigger token and salience) when that share crosses
    `threshold` from below, at most once per `min_gap` steps per body."""

    def __init__(self, B: int, n_tokens: int, window: int, threshold: float, min_gap: int = 20):
        self.B, self.threshold, self.min_gap = B, threshold, min_gap
        self.hist = Ring(window, 3)  # (winner salience, winner share, winner index)
        self.above = np.zeros(B, bool)
        self.last_event = np.full(B, -10**9)
        self.count = np.zeros(n_tokens, np.int64)
        self.n_events = 0
        self.steps = 0
        self.events: list[dict[str, Any]] = []

    def observe(self, attn: np.ndarray, sal: np.ndarray, names: tuple[str, ...] | list[str], step: int,
                world_t: np.ndarray) -> np.ndarray:
        """attn (B, S, M), sal (B, M) -> winner share (B,)."""
        share = attn.mean(1)  # (B, M): fraction of all slot attention on each token
        win = share.argmax(1)
        top = share[np.arange(self.B), win]
        ws = sal[np.arange(self.B), win] if sal.shape[1] == share.shape[1] else np.zeros(self.B)
        self.hist.add(np.stack([ws, top, win.astype(np.float32)], 1))
        up = (top >= self.threshold) & ~self.above
        for b in np.nonzero(up & (step - self.last_event >= self.min_gap))[0]:
            self.events.append({"body": int(b), "step": int(step), "world_t": float(world_t[b]),
                                "trigger": names[int(win[b])], "share": float(top[b]), "salience": float(ws[b])})
            self.count[int(win[b])] += 1
            self.last_event[b] = step
            self.n_events += 1
        self.above = top >= self.threshold
        self.steps += 1
        return top

    def stats(self) -> dict[str, float]:
        d = self.hist.data()
        if len(d) < 50:
            return {}
        return {"ign/share_mean": float(d[:, 1].mean()), "ign/bimodality": bimodality_coefficient(d[:, 1]),
                "ign/steepness": steepness(d[:, 0], d[:, 1]),
                "ign/frac_ignited": float((d[:, 1] >= self.threshold).mean()),
                "ign/events_per_1k": 1000.0 * self.n_events / max(self.steps * self.B, 1)}

    def pop_events(self) -> list[dict[str, Any]]:
        out, self.events = self.events, []
        return out
