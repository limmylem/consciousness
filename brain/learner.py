"""LearningAgent: workspace + world model + curiosity + memory + actor-critic, trained from replay.

Everything starts from random weights. Self-supervised losses only (reconstruction and
prediction); the only reward is the homeostatic/social reward from drives.py plus intrinsic
curiosity. Neuromodulation (config.neuromod) ties drives to learning:
  dopamine-like  learning progress scales the world-model loss weight
  arousal        raises exploration noise when acting, the entropy bonus, and attention gain
  stress         lowers the curiosity weight
  mood           sets the discount factor (patience)

Perception: sense tokens + world-model state token + recalled-memory token -> workspace
(salience-biased slot attention) -> posterior of the world model. With workspace disabled the
posterior reads a plain concatenation of the sense tokens.

Memory: prioritised episodic replay (memory.py), a latent retrieval index and concept
prototypes (retrieval.py). Idle thought: when nothing is salient, imagined rollouts start from
recalled memories and also train the policy. Sleep: extra replay updates, concept re-clustering,
pruning, and dreams that splice two memories; world-model loss on a held-out batch is measured
before and after every sleep.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal

from bridge.schema import load_body

from .agent import AgentOut, Transition
from .clocks import N_TIME_FEATURES
from .config import Config
from .drives import IDX
from .drives import NAMES as DRIVE_NAMES
from .governor import Governor
from .memory import VEC_FIELDS, Replay, encode_action
from .meta import SOURCES, IgnitionMonitor, MetaNets, Ring, calibration, describe_attention
from .nets import N_CTX, RSSM, Actor, Critic, Decoders, Encoder, Ensemble, kl_loss, preprocess, symexp, symlog
from .retrieval import Concepts, LatentIndex
from .vision_quality import CODE as VIS_CODE
from .vision_quality import label as vision_label
from .workspace import SELF_TOKEN, TOKEN_NAMES, Workspace, salience, slot_similarity

OBS_FIELDS = ("vision", *VEC_FIELDS)
MEM_MIN_AGE = 200  # steps: recall only memories that are not the immediate past


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class EMA:
    def __init__(self, rate: float, init: float | None = None):
        self.rate, self.value = rate, init

    def update(self, x: float) -> float:
        self.value = x if self.value is None else self.value + self.rate * (x - self.value)
        return self.value


class LearningAgent:
    def __init__(self, cfg: Config, B: int):
        self.cfg = cfg
        self.B = B
        m, t = cfg.model, cfg.train
        self.device = _device(t.device)
        S = cfg.world.image_size
        self.spec = spec = load_body(cfg.world.body.name)
        self.obs_fields = ("vision", *spec.vec_fields())
        self.n_act, self.nc, self.nv = spec.n_act, spec.n_cont, spec.n_vocal
        self.vis_dims = 4 if spec.views else 3  # trailing dims of one vision observation
        self.enc = Encoder(m, S, spec)
        self.rssm = RSSM(m, n_act=spec.n_act)
        feat = self.rssm.feat_dim
        self.feat_dim = feat
        lang = cfg.language
        self.perc = nn.ModuleDict({"state": nn.Linear(m.deter, m.d_token), "mem": nn.Linear(feat, m.d_token),
                                   "inner": nn.Embedding(13, m.d_token),  # inner-voice token (0 = silent)
                                   "lang_a": nn.Linear(m.d_token, lang.proj_dim),  # heard-sound projection
                                   "lang_v": nn.Linear(m.d_token, lang.proj_dim)})  # seen-scene projection
        w = cfg.workspace
        self.ws = Workspace(m.d_token, w.n_slots, w.heads, m.embed, w.salience_bias, w.ortho_init, w.query_scale) \
            if w.enabled else None
        self.dec = Decoders(m, feat, S, spec)
        self.ens = Ensemble(cfg.curiosity.ensemble, feat, m.embed, m.hidden, spec.n_act)
        self.actor = Actor(feat + N_CTX, m.hidden, spec.n_cont, spec.n_vocal)
        self.critic = Critic(feat + N_CTX, m.hidden)
        self.critic_slow = copy.deepcopy(self.critic).requires_grad_(False)
        # Phase 5 meta-modules (brain/meta.py). Built from their own seed, so switching them off leaves every
        # other module's initial weights unchanged; the self token and attention schema need the workspace.
        mc = cfg.meta.model_copy(deep=True)
        if self.ws is None:
            mc.selfrep.enabled = mc.attention_schema.enabled = False
        self.use_self, self.use_ast = mc.selfrep.enabled, mc.attention_schema.enabled
        self.token_names: tuple[str, ...] = TOKEN_NAMES + ((SELF_TOKEN,) if self.use_self else ())
        self.body_dim = spec.token_dims().get("proprio", 0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.run.seed + 11)
            meta = MetaNets(mc, feat, len(DRIVE_NAMES), m.d_token, len(self.token_names), spec.n_act,
                            self.body_dim, m.embed)
        self.meta: MetaNets | None = meta if len(meta.parts) else None
        for mod in self.modules():
            mod.to(self.device)
        self.model_params = [p for mod in (self.enc, self.rssm, self.dec, self.perc, self.ws) if mod is not None
                             for p in mod.parameters()]
        self.opt_model = torch.optim.Adam(self.model_params, lr=t.lr_model, eps=1e-6)
        self.opt_ens = torch.optim.Adam(self.ens.parameters(), lr=t.lr_model)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=t.lr_actor, eps=1e-6)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=t.lr_critic, eps=1e-6)
        self.opt_meta = torch.optim.Adam(self.meta.parameters(), lr=mc.lr) if self.meta is not None else None

        self.rng = np.random.default_rng(cfg.run.seed + 7)
        self.replay = Replay(B, cfg.memory.capacity, S, len(DRIVE_NAMES), N_TIME_FEATURES, self.rng,
                             cfg.memory.priority_alpha, cfg.memory.prioritised,
                             extra={"mem": (feat,), "mem_sim": (), "inner": (), "bright": (), "vis_blank": ()},
                             chunk=cfg.memory.persist_chunk, spec=spec)
        if cfg.vision.enabled and cfg.vision.exclude_blank:
            self.replay.exclude_key = "vis_blank"  # blank_error frames never start a replay window
        self.index = LatentIndex(cfg.memory.index_capacity, feat, self.rng)
        self.concepts = Concepts(cfg.memory.concepts, feat, self.rng)
        self.h, self.z = self.rssm.initial(B, self.device)
        self.prev_action = torch.zeros(B, self.n_act, device=self.device)
        self.prev_vision: torch.Tensor | None = None
        self.first = np.ones(B, bool)
        self.ticks = 0
        self.last_drives = np.zeros((B, len(DRIVE_NAMES)), np.float32)
        self.last_tfeat = np.zeros((B, N_TIME_FEATURES), np.float32)
        self.last_surprise = np.zeros(B, np.float32)
        self.last_kl = np.zeros(B, np.float32)  # raw surprise (KL) of the last step
        self.last_vocal = np.zeros(B, np.int64)  # the policy's own vocal token (before the brainstem)
        self.last_reward = np.zeros(B, np.float32)
        self.mem_now = np.zeros((B, feat), np.float32)
        self.sim_now = np.zeros(B, np.float32)
        self.concept_now = np.full(B, -1)
        M = len(self.token_names)
        self.last_sal = np.zeros((B, M), np.float32)
        self.last_attn = np.zeros((B, w.n_slots, M), np.float32)
        # Phase 5 per-step state (all in TRANSIENT, so a resumed life continues exactly)
        self.meta_med: float | None = None  # running median of surprise (KL): the metacognition target
        self.calib = Ring(mc.metacog.calib_window, 2)  # (confidence, outcome) pairs
        ic = mc.ignition
        self.ign = IgnitionMonitor(B, M, ic.window, ic.threshold, ic.min_gap_steps) \
            if ic.enabled and self.ws is not None else None
        self.last_conf = np.full(B, 0.5, np.float32)
        self.last_ast = np.full((B, M), 1.0 / M, np.float32)  # attention schema's predicted attention
        self.last_reality = np.full((B, 2), np.nan, np.float32)  # P(perception | now), P(memory | recall)
        self.body_prev: np.ndarray | None = None
        self.last_agency = np.ones(B, np.float32)
        self.last_agency_err = np.zeros(B, np.float32)
        self.last_share = np.zeros(B, np.float32)
        self.meta_train: dict[str, float] = {}
        self.idle = np.zeros(B, bool)
        self.inner_prev = np.zeros(B, np.int64)
        self.inner_tok = np.zeros(B, np.int64)  # what the inner voice "said" last step (never emitted)
        self.n_vocal = 0  # outward vocalisations so far (the inner voice starts after enough of them)
        self.inner_log: list[dict[str, Any]] = []
        self.self_pred = {"body_err": np.zeros(B, np.float32), "intero_err": np.zeros(B, np.float32)}
        self.surprise_mean = EMA(0.01)
        self.loss_fast = EMA(cfg.curiosity.progress_fast)
        self.loss_slow = EMA(cfg.curiosity.progress_slow)
        self.intr_scale = EMA(0.01, 1.0)
        self.ret_scale = EMA(0.01, 1.0)
        self.updates = 0
        self.env_steps = 0
        self.since_train = 0
        self.last_metrics: dict[str, float] = {}
        self.sleep_rec: dict[int, dict[str, Any]] = {}
        self.was_asleep = np.zeros(B, bool)
        self.holdout: dict[str, torch.Tensor] | None = None
        self.daydreams: list[dict[str, Any]] = []
        self.n_daydreams = 0
        self.persist_stats: dict[str, int] = {}
        # display-only references for the observatory (never read by learning)
        self._prior_src: tuple[torch.Tensor, torch.Tensor] | None = None
        self._recall_idx: np.ndarray | None = None
        self._recall_q: np.ndarray | None = None

    # ------------------------------------------------------------------ helpers
    def _named(self) -> list[tuple[str, nn.Module]]:
        out: list[tuple[str, nn.Module]] = [
            ("enc", self.enc), ("rssm", self.rssm), ("perc", self.perc), ("dec", self.dec), ("ens", self.ens),
            ("actor", self.actor), ("critic", self.critic), ("critic_slow", self.critic_slow)]
        if self.ws is not None:
            out.append(("ws", self.ws))
        if getattr(self, "meta", None) is not None:
            out.append(("meta", self.meta))  # type: ignore[arg-type]
        return out

    def modules(self) -> list[nn.Module]:
        return [mod for _, mod in self._named()]

    @property
    def MODULE_NAMES(self) -> tuple[str, ...]:  # noqa: N802 (kept for evals.benchmarks.load_weights)
        """Names of modules(), in the same order (only the modules this brain has)."""
        return tuple(k for k, _ in self._named())

    def n_params(self) -> int:
        return sum(p.numel() for mod in self.modules() if mod is not self.critic_slow for p in mod.parameters())

    def _t(self, x: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        t = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        return t.to(dtype) if dtype is not None else t

    def _obs_t(self, obs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: self._t(obs[k]) if k == "vision" else self._t(obs[k], torch.float32) for k in self.obs_fields}

    @property
    def progress(self) -> float:
        f, s = self.loss_fast.value, self.loss_slow.value
        if f is None or s is None or s <= 0:
            return 0.0
        return float(np.tanh(10.0 * (s - f) / s))

    def _neuromod(self) -> dict[str, float]:
        n = self.cfg.neuromod
        d = self.last_drives.mean(0)
        if not n.enabled:
            return {"gamma": n.gamma_max, "ent": n.entropy_base, "cur_w": self.cfg.curiosity.weight,
                    "da": 1.0}
        return {
            "gamma": n.gamma_min + (n.gamma_max - n.gamma_min) * float(d[IDX["mood"]]),
            "ent": n.entropy_base * (1 + n.entropy_arousal_gain * float(d[IDX["arousal"]])),
            "cur_w": self.cfg.curiosity.weight * 2 * float(d[IDX["curiosity"]])
            * (1 - n.stress_curiosity_cut * float(d[IDX["stress"]])),
            "da": 1.0 + n.k_dopamine * max(self.progress, 0.0),
        }

    def _gain(self, drives: torch.Tensor) -> torch.Tensor | float:
        return 1.0 + drives[..., IDX["arousal"]] if self.cfg.neuromod.enabled else 1.0

    @property
    def inner_active(self) -> bool:
        lc = self.cfg.language
        return lc.inner_voice and self.n_vocal >= lc.inner_after_vocal

    def _inner_sal(self, inner: torch.Tensor) -> torch.Tensor:
        return (inner > 0).float() * self.cfg.language.inner_salience

    def _salience(self, obs: dict[str, torch.Tensor], prev_v: torch.Tensor | None, drives: torch.Tensor,
                  sim: torch.Tensor, tf: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
        s = salience(obs, prev_v, drives, sim, tf, self._inner_sal(inner), self.vis_dims)
        if self.use_self:
            s = torch.cat([s, torch.full_like(s[..., :1], self.cfg.meta.selfrep.salience)], -1)
        return s

    def _ast(self, prior_feat: torch.Tensor, drives: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Attention schema: (predicted attention logits, top-down bias for the workspace or None)."""
        if not self.use_ast or self.meta is None:
            return None, None
        logits = self.meta.ast_logits(prior_feat.detach(), drives)
        g = self.cfg.meta.attention_schema.control_gain
        return logits, (g * F.log_softmax(logits, -1).detach() if g > 0 else None)

    def perceive(self, tokens: torch.Tensor, e_cat: torch.Tensor, h: torch.Tensor, mem: torch.Tensor,
                 sal: torch.Tensor, gain: torch.Tensor | float, inner: torch.Tensor,
                 drives: torch.Tensor | None = None, tok_bias: torch.Tensor | None = None
                 ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Embedding for the posterior: through the workspace, or a plain concatenation (ablation)."""
        if self.ws is None:
            return e_cat, None
        toks = [tokens, self.perc["state"](h)[:, None], self.perc["mem"](mem)[:, None],
                self.perc["inner"](inner)[:, None]]
        if self.use_self and self.meta is not None and drives is not None:
            toks.append(self.meta.self_token(drives)[:, None])
        return self.ws(torch.cat(toks, 1), sal, gain, tok_bias)

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray], drives: np.ndarray, tfeat: np.ndarray) -> AgentOut:
        cfg = self.cfg
        self.last_drives, self.last_tfeat = drives.copy(), tfeat.copy()
        ot = self._obs_t(obs)
        dr, tf = self._t(drives, torch.float32), self._t(tfeat, torch.float32)
        x = preprocess(ot, tf, self.spec)
        tokens, e_cat = self.enc(x)
        self.h, prior = self.rssm.img_step(self.h, self.z, self.prev_action)
        prior_feat = torch.cat([self.h, prior.mean], -1)
        ast_logits, tok_bias = self._ast(prior_feat, dr)
        self._prior_src = (self.h, prior.mean)  # references only: decoded by observatory_view on request

        # recall: what does this moment resemble?
        if cfg.memory.retrieval:
            q = torch.cat([self.h, prior.mean], -1).cpu().numpy()
            self.mem_now, self.sim_now, self._recall_idx = self.index.similar(
                q, cfg.memory.retrieval_k, MEM_MIN_AGE * self.B, self.env_steps)
            self._recall_q = q
        mem, sim = self._t(self.mem_now, torch.float32), self._t(self.sim_now, torch.float32)
        inner = self._t(self.inner_tok)
        sal = self._salience(ot, self.prev_vision, dr, sim, tf, inner)
        e, attn = self.perceive(tokens, e_cat, self.h, mem, sal, self._gain(dr), inner, dr, tok_bias)
        if cfg.selfmodel.enabled and self.ticks % cfg.selfmodel.every == 0:
            self._self_predict(prior_feat, x)
        post = self.rssm.post(self.h, e)
        self.z = post.sample()
        self.prev_vision = ot["vision"]
        self.last_sal = sal.cpu().numpy()
        if attn is not None:
            self.last_attn = attn.cpu().numpy()

        kl = torch.distributions.kl_divergence(post, prior).sum(-1).cpu().numpy()
        kl[self.first] = 0.0  # no expectation yet on a newborn's first step
        mean = self.surprise_mean.update(float(kl.mean()))
        sn = np.clip(kl / (3 * mean + 1e-6), 0, 1).astype(np.float32)
        self.last_surprise = sn
        self.last_kl = kl.astype(np.float32)

        feat = torch.cat([self.h, self.z], -1)
        fnp = feat.cpu().numpy()
        if self.ticks % cfg.memory.index_every == 0:
            phase = np.arctan2(tfeat[:, 5], tfeat[:, 6])
            for b in range(self.B):
                self.index.add(fnp[b], b, self.env_steps, float(obs["time"][b, 0]), time.time(), float(phase[b]),
                               float(self.last_reward[b]), drives[b])
        self.concept_now = self.concepts.observe(fnp)
        # idle: nothing in the senses competes for attention (memory/state tokens excluded)
        self.idle = (self.last_sal[:, :7].max(1) < cfg.imagination.salience_threshold) & (obs["intero"][:, 5] < 0.5)

        ctx = torch.cat([dr, tf], -1)
        explore: torch.Tensor | float = 1.0 + 0.5 * dr[:, IDX["arousal"], None] if cfg.neuromod.enabled else 1.0
        if self.meta is not None:
            self._meta_act(prior_feat, kl, ast_logits, attn, feat, e_cat, x, mem, obs)
            mcg = cfg.meta.metacog
            if self.meta.has("conf") and mcg.act_on_uncertainty:  # information seeking: explore more when unsure
                explore = explore * (1.0 + mcg.explore_gain * (1.0 - self._t(self.last_conf)))[:, None]
        if self.ign is not None and attn is not None:
            self.last_share = self.ign.observe(self.last_attn, self.last_sal, self.token_names, self.ticks,
                                               obs["time"][:, 0])
        _, parts = self.actor.sample(torch.cat([feat, ctx], -1), explore)
        self.last_vocal = parts["vocal"].cpu().numpy().astype(np.int64)
        value = self.critic(torch.cat([feat, ctx], -1))
        self._inner_step(torch.cat([feat, ctx], -1), obs)
        self.ticks += 1
        info = {"surprise": sn, "surprise_kl": kl.astype(np.float32),
                "progress": np.full(self.B, self.progress, np.float32), "value": value.cpu().numpy(),
                "recall_sim": self.sim_now.copy(), "idle": self.idle.astype(np.float32),
                "concept": self.concept_now.astype(np.float32),
                "inner": self.inner_tok.astype(np.float32),
                "self_body_err": self.self_pred["body_err"], "self_intero_err": self.self_pred["intero_err"]}
        info.update(self._meta_info())
        return AgentOut(parts["cont"].cpu().numpy(), parts["vocal"].cpu().numpy(),
                        parts["sleep"].long().cpu().numpy(), info)

    @torch.no_grad()
    def observatory_view(self, ghost: bool = True) -> dict[str, Any]:
        """Read-only view of the brain's current state for the observatory.

        Uses no random numbers and changes nothing (tested: a life with the observatory is
        bit-identical to one without). The ghost is the world model's prediction of this step's
        frame before seeing it: the vision decoder applied to the prior mean."""
        out: dict[str, Any] = {
            "tokens": list(self.token_names), "salience": self.last_sal.tolist(),
            "attention": self.last_attn.tolist() if self.ws is not None else None,
            "recall_sim": self.sim_now.tolist(), "concept": self.concept_now.tolist(),
            "inner": self.inner_tok.tolist(), "idle": self.idle.tolist(), "surprise": self.last_surprise.tolist(),
            "updates": self.updates, "progress": self.progress,
        }
        recall: list[dict[str, float] | None] = [None] * self.B
        idx, q = self._recall_idx, self._recall_q
        if idx is not None and q is not None and idx.shape[1] > 0:
            qu = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-6)
            for b in range(self.B):
                sims = self.index.unit[idx[b]] @ qu[b]
                j = int(idx[b][int(np.argmax(sims))])
                m = self.index.meta[j]
                recall[b] = {"body": int(m[0]), "step": int(m[1]), "world_t": float(m[2]), "sim": float(sims.max())}
        out["recall"] = recall
        if ghost and self._prior_src is not None:
            h, zm = self._prior_src
            img = self.dec.vision(torch.cat([h, zm], -1))  # (B, 3V, S, S), centred on 0
            if self.spec.views:
                img = img.unflatten(1, (self.spec.n_views, 3))
            g = ((img + 0.5).clamp(0, 1) * 255).round().byte().movedim(-3, -1).cpu().numpy()
            out["ghost"] = np.stack([self.spec.mosaic(x) for x in g]) if self.spec.views else g
        return out

    def slot_similarity(self) -> float | None:
        """Mean pairwise cosine similarity of the slots' attention maps on the last step (body mean)."""
        if self.ws is None:
            return None
        return float(slot_similarity(torch.as_tensor(self.last_attn)).mean())

    # ------------------------------------------------------------------ Phase 5 meta-modules
    @torch.no_grad()
    def _meta_act(self, prior_feat: torch.Tensor, kl: np.ndarray, ast_logits: torch.Tensor | None,
                  attn: torch.Tensor | None, feat: torch.Tensor, e_cat: torch.Tensor, x: dict[str, torch.Tensor],
                  mem: torch.Tensor, obs: dict[str, np.ndarray]) -> None:
        """Per-step readouts of the meta-modules while acting (no learning here)."""
        meta, mc = self.meta, self.cfg.meta
        assert meta is not None
        valid = ~self.first
        if meta.has("conf"):
            conf = torch.sigmoid(meta.confidence_logit(prior_feat)).cpu().numpy().astype(np.float32)
            if self.meta_med is not None and valid.any():
                outcome = (kl < self.meta_med).astype(np.float32)
                self.calib.add(np.stack([conf[valid], outcome[valid]], 1))
            if valid.any():  # running median of surprise (quantile tracking)
                kv = kl[valid]
                if self.meta_med is None:
                    self.meta_med = float(np.median(kv))
                else:
                    step = mc.metacog.median_rate * max(self.surprise_mean.value or 1.0, 1e-3)
                    self.meta_med = float(max(self.meta_med + step * float(np.mean(np.sign(kv - self.meta_med))),
                                              1e-6))
            self.last_conf = conf
        if ast_logits is not None:
            self.last_ast = torch.softmax(ast_logits, -1).cpu().numpy().astype(np.float32)
        if meta.has("reality"):
            p_now = torch.softmax(meta.reality_logits(feat, e_cat), -1)[:, 0]
            p_mem = torch.softmax(meta.reality_logits(mem, e_cat), -1)[:, 1]
            has_mem = self.sim_now > 0
            self.last_reality = np.stack([p_now.cpu().numpy(), np.where(has_mem, p_mem.cpu().numpy(), np.nan)],
                                         1).astype(np.float32)
        if meta.has("agency"):
            body = x["proprio"]
            if self.body_prev is not None:
                bp = self._t(self.body_prev, torch.float32)
                err = (body - bp - meta.agency_delta(bp, self.prev_action)).pow(2).mean(-1).cpu().numpy()
                err[self.first] = 0.0
                self.last_agency_err = err.astype(np.float32)
                self.last_agency = np.exp(-err / mc.agency.err_scale).astype(np.float32)
            self.body_prev = body.cpu().numpy()

    def _meta_info(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self.meta is not None and self.meta.has("conf"):
            out["meta_conf"] = self.last_conf.copy()
        if self.use_ast:
            out["ast_hit"] = (self.last_ast.argmax(1) == self.last_attn.mean(1).argmax(1)).astype(np.float32)
        if self.meta is not None and self.meta.has("reality"):
            out["reality_now_percept"] = self.last_reality[:, 0].copy()
        if self.meta is not None and self.meta.has("agency"):
            out["agency"] = self.last_agency.copy()
            out["agency_err"] = self.last_agency_err.copy()
        if self.ign is not None:
            out["ign_share"] = self.last_share.astype(np.float32)
        return out

    def meta_metrics(self) -> dict[str, float]:
        """Rolling Phase 5 statistics for the logger (calibration, ignition, last training metrics)."""
        out: dict[str, float] = {}
        d = self.calib.data()
        if len(d) >= 50:
            mc = self.cfg.meta.metacog
            out.update({f"meta/{k}": v for k, v in calibration(d[:, 0], d[:, 1], mc.calib_bins).items()})
        if self.meta_med is not None:
            out["meta/kl_median"] = self.meta_med
        if self.ign is not None:
            out.update(self.ign.stats())
        return out

    def pop_ignitions(self) -> list[dict[str, Any]]:
        return self.ign.pop_events() if self.ign is not None else []

    def attention_description(self, b: int = 0) -> str | None:
        if not self.use_ast:
            return None
        return describe_attention(self.last_ast[b], self.last_attn[b].mean(0), self.last_sal[b], self.token_names)

    def _meta_loss(self, seq: dict[str, Any], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """Losses of the learned meta-modules on one replay batch. Metrics are measured on the batch before
        the update step (so each is a fresh-sample estimate, not a fit to data already trained on)."""
        meta, mc = self.meta, self.cfg.meta
        zero = torch.zeros((), device=self.device)
        if meta is None:
            return zero, {}
        loss, out = zero, {}
        first = batch["is_first"]
        nf = (~first[:, 1:]).float()  # (N, L-1): step t -> t+1 is within one life
        if seq.get("ast") is not None and seq["attn"] is not None:  # attention schema
            actual = seq["attn"].mean(2).detach()  # (N, L, M)
            logp = F.log_softmax(seq["ast"], -1)
            ent = (actual * torch.log(actual + 1e-8)).sum(-1)
            kl = (ent - (actual * logp).sum(-1)).mean()
            mean_a = actual.mean((0, 1), keepdim=True)
            kl_const = (ent - (actual * torch.log(mean_a + 1e-8)).sum(-1)).mean()
            loss = loss + kl
            out.update({"ast/kl": float(kl.detach()), "ast/kl_constant": float(kl_const),
                        "ast/top1_acc": float((seq["ast"].argmax(-1) == actual.argmax(-1)).float().mean())})
        if meta.has("conf") and self.meta_med is not None:  # metacognition
            pf = torch.cat([seq["h"], seq["prior"].mean], -1).detach()
            logit = meta.confidence_logit(pf)
            klt = torch.distributions.kl_divergence(seq["post"], seq["prior"]).sum(-1).detach()
            tgt = (klt < self.meta_med).float()
            msk = (~first).float()
            bce = ((F.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * msk).sum()
                   / msk.sum().clamp(min=1))
            loss = loss + bce
            acc = ((((logit > 0).float() == tgt).float() * msk).sum() / msk.sum().clamp(min=1))
            out.update({"meta/conf_bce": float(bce.detach()), "meta/conf_train_acc": float(acc)})
        if meta.has("reality"):
            rl, rm = self._reality_loss(seq, batch)
            loss = loss + rl
            out.update(rm)
        if meta.has("self_tok"):  # higher-order self-representation: predict how the drives change next
            dr = batch["drives"]
            pred = dr[:, :-1] + meta.parts["self_pred"](meta.self_token(dr[:, :-1]))
            err = ((pred - dr[:, 1:]) ** 2).mean(-1)
            base = ((dr[:, :-1] - dr[:, 1:]) ** 2).mean(-1)  # persistence: "my state will not change"
            e = (err * nf).sum() / nf.sum().clamp(min=1)
            loss = loss + mc.selfrep.predict_weight * e
            out.update({"self/drive_pred_err": float(e.detach()),
                        "self/drive_persist_err": float((base * nf).sum() / nf.sum().clamp(min=1))})
        if meta.has("agency"):  # efference copy: own action -> change of body sense
            body = seq["x"]["proprio"].detach()
            act = batch["action"]
            d = body[:, 1:] - body[:, :-1]
            pred = meta.agency_delta(body[:, :-1], act[:, :-1])
            err = ((pred - d) ** 2).mean(-1)
            e = (err * nf).sum() / nf.sum().clamp(min=1)
            loss = loss + e
            with torch.no_grad():  # does the action matter? the same prediction with actions shuffled across the batch
                perm = torch.roll(torch.arange(act.shape[0], device=self.device), 1)
                e_sh = ((((meta.agency_delta(body[:, :-1], act[perm, :-1]) - d) ** 2).mean(-1) * nf).sum()
                        / nf.sum().clamp(min=1))
            out.update({"agency/err": float(e.detach()), "agency/err_zero": float(((d ** 2).mean(-1) * nf).sum()
                                                                               / nf.sum().clamp(min=1)),
                        "agency/err_shuffled_action": float(e_sh)})
        return loss, out

    def _reality_loss(self, seq: dict[str, Any], batch: dict[str, torch.Tensor]
                      ) -> tuple[torch.Tensor, dict[str, float]]:
        """Reality monitoring: classify (state, current senses) as perceived (posterior state at t), recalled
        (a memory from the latent index, or another moment of the batch before the index fills) or imagined
        (the world model rolled k steps forward from t-k with the actions taken, without the senses)."""
        assert self.meta is not None
        rc = self.cfg.meta.reality
        feat, emb, first = seq["feat"].detach(), seq["embed"].detach(), batch["is_first"]
        N, L = feat.shape[:2]
        k, n = rc.imagine_steps, rc.samples
        zero = torch.zeros((), device=self.device)
        if k >= L:
            return zero, {}
        rng = np.random.default_rng([self.cfg.run.seed, 31, self.updates])  # no draw from the life's own streams
        bi, ti = rng.integers(0, N, n), rng.integers(k, L, n)
        fnp = first.cpu().numpy()
        ok = np.array([not fnp[b, t - k + 1: t + 1].any() for b, t in zip(bi, ti)])
        bi_t, ti_t = torch.as_tensor(bi, device=self.device), torch.as_tensor(ti, device=self.device)
        perc, e_now = feat[bi_t, ti_t], emb[bi_t, ti_t]
        g = torch.Generator(device=self.device).manual_seed(int(rng.integers(2**31)))
        with torch.no_grad():
            h, z = seq["h"][bi_t, ti_t - k].detach(), seq["z"][bi_t, ti_t - k].detach()
            for j in range(k):
                h, pr = self.rssm.img_step(h, z, batch["action"][bi_t, ti_t - k + j])
                z = pr.mean + pr.stddev * torch.randn(pr.mean.shape, generator=g, device=self.device)
            imag = torch.cat([h, z], -1)
        if self.index.n >= n:
            mem = self._t(self.index.keys[rng.integers(0, self.index.n, n)], torch.float32)
        else:
            mem = feat[(bi_t + 1) % N, torch.as_tensor(rng.integers(0, L, n), device=self.device)]
        okt = torch.as_tensor(ok, device=self.device)
        X = torch.cat([perc, mem, imag[okt]])
        E = torch.cat([e_now, e_now, e_now[okt]])
        y = torch.cat([torch.zeros(n), torch.ones(n), torch.full((int(ok.sum()),), 2.0)]).long().to(self.device)
        logits = self.meta.reality_logits(X, E)
        loss = F.cross_entropy(logits, y)
        pred = logits.argmax(-1)
        out = {"reality/ce": float(loss.detach()), "reality/acc": float((pred == y).float().mean())}
        for i, a in enumerate(SOURCES):
            m = y == i
            if m.any():
                for j, b in enumerate(SOURCES):
                    out[f"reality/{a}_as_{b}"] = float((pred[m] == j).float().mean())
        return loss, out

    def _inner_step(self, x: torch.Tensor, obs: dict[str, np.ndarray]) -> None:
        """Inner voice: sample a token from the same vocal head, but never emit it.

        The token is perceived next step as a workspace token, so the agent can "hear" its own
        unspoken words. Before the agent has vocalised enough, the inner voice is silent.
        """
        self.inner_prev = self.inner_tok.copy()  # the token that was perceived this step
        if not self.inner_active:
            self.inner_tok = np.zeros(self.B, np.int64)
            return
        _, voc, _ = self.actor.dists(x)
        tok = voc.sample().cpu().numpy().astype(np.int64)
        tok[obs["intero"][:, 5] > 0.5] = 0  # quiet while asleep
        for b in np.nonzero((tok > 0) & (tok != self.inner_tok))[0]:
            self.inner_log.append({"step": self.env_steps // self.B, "body": int(b),
                                   "world_t": float(obs["time"][b, 0]), "token": int(tok[b])})
        self.inner_tok = tok

    @torch.no_grad()
    def _self_predict(self, prior_feat: torch.Tensor, x: dict[str, torch.Tensor]) -> None:
        """Body model and interoceptive self-prediction: how well did the world model's prior
        (before seeing this step) predict the body's own proprioception and interoception?"""
        self.self_pred["body_err"] = (self.dec.vec["proprio"](prior_feat) - x["proprio"]).pow(2).mean(-1).cpu().numpy()
        self.self_pred["intero_err"] = (self.dec.vec["intero"](prior_feat) - x["intero"]).pow(2).mean(-1).cpu().numpy()

    def pop_inner_voice(self) -> list[dict[str, Any]]:
        out, self.inner_log = self.inner_log, []
        return out

    def observe(self, tr: Transition) -> None:
        act = encode_action(tr.action, tr.vocal, tr.sleep)
        vc = self.cfg.vision
        br, code, _ = vision_label(tr.obs, vc.dark_threshold, vc.blank_std)
        blank = (code == VIS_CODE["blank_error"]) if vc.enabled else np.zeros(self.B, bool)
        self.prev_action = self._t(act)
        self.last_reward = tr.reward.copy()
        for b in range(self.B):
            pain = float(tr.drives[b, IDX["pain"]])
            arousal = float(tr.drives[b, IDX["arousal"]])
            prio = abs(float(tr.reward[b])) / 5.0 + pain + 0.5 * arousal + float(self.last_surprise[b])
            row: dict[str, Any] = {k: tr.obs[k][b] for k in self.obs_fields}
            row.update(action=act[b], reward=tr.reward[b], terminal=bool(tr.terminal[b]),
                       is_first=bool(self.first[b]), drives=tr.drives[b], tfeat=tr.tfeat[b],
                       world_t=tr.world_t[b], real_t=tr.real_t, surprise=self.last_surprise[b],
                       priority=prio, mem=self.mem_now[b], mem_sim=self.sim_now[b],
                       inner=float(self.inner_prev[b]), bright=float(br[b]), vis_blank=float(blank[b]))
            self.replay.add(b, row)
            self.first[b] = False
            if tr.terminal[b] and tr.next_obs is not None:  # remember what death looked like
                dead: dict[str, Any] = {k: tr.next_obs[k][b] for k in self.obs_fields}
                dead.update(action=np.zeros(self.n_act, np.float32), reward=0.0, terminal=False, is_first=False,
                            drives=tr.drives[b], tfeat=tr.tfeat[b], world_t=tr.world_t[b],
                            real_t=tr.real_t, surprise=0.0, priority=prio + 1.0,
                            mem=self.mem_now[b], mem_sim=0.0, inner=0.0, bright=0.0, vis_blank=0.0)
                self.replay.add(b, dead)
        self.n_vocal += int((np.asarray(tr.vocal) > 0).sum())
        self.env_steps += self.B
        self.since_train += self.B

    def reset_body(self, b: int) -> None:
        self.h[b] = 0
        self.z[b] = 0
        self.inner_tok[b] = 0
        self.prev_action[b] = 0
        self.first[b] = True

    # ------------------------------------------------------------------ learning schedule
    def train(self, governor: Governor, asleep: np.ndarray) -> dict[str, float]:
        t, sl = self.cfg.train, self.cfg.sleep
        ready = self.env_steps >= t.warmup_steps and self.replay.can_sample(t.seq_len)
        out: dict[str, list[float]] = {}
        if ready:
            self._sleep_transitions(asleep)
        if not ready:
            self.was_asleep = asleep.copy()
            return {}
        n = self.since_train // t.train_every
        self.since_train -= n * t.train_every
        frac_asleep = float(np.mean(asleep))
        if sl.enabled and frac_asleep > 0:
            n += int(round(sl.updates_per_tick * frac_asleep))
        done = 0
        for _ in range(n):
            if not governor.allow_update():
                break
            for k, v in self.update().items():
                out.setdefault(k, []).append(v)
            done += 1
        # dreams while asleep, daydreams while idle and awake
        if sl.enabled and asleep.any() and self.index.n > 1 and governor.allow_update():
            for k, v in self.dream(splice=True).items():
                out.setdefault(k, []).append(v)
            for b in np.nonzero(asleep)[0]:
                self.sleep_rec.setdefault(int(b), {"updates": 0}).setdefault("dreams", 0)
                self.sleep_rec[int(b)]["dreams"] += 1
        elif (self.cfg.imagination.enabled and self.idle.any() and self.ticks % self.cfg.imagination.every == 0
              and self.index.n > 1 and governor.allow_update()):
            for k, v in self.dream(splice=False).items():
                out.setdefault(k, []).append(v)
        for b in np.nonzero(asleep)[0]:
            rec = self.sleep_rec.setdefault(int(b), {"updates": 0})
            rec["updates"] = rec.get("updates", 0) + done
        self.was_asleep = asleep.copy()
        if not out:
            return {}
        new = {k: float(np.mean(v)) for k, v in out.items()}
        self.last_metrics = {**self.last_metrics, **new}  # a dream-only tick keeps the last update's metrics
        return new

    # ------------------------------------------------------------------ sleep consolidation
    def _sleep_transitions(self, asleep: np.ndarray) -> None:
        sl = self.cfg.sleep
        for b in np.nonzero(asleep & ~self.was_asleep)[0]:  # fell asleep
            if self.holdout is None:
                self.holdout = self._sample(np.random.default_rng(12345))
            rec = {"updates": 0, "dreams": 0, "wm_loss_before": self.eval_world_model(self.holdout)}
            if sl.enabled:
                rec["pruned"] = self.replay.prune(sl.prune_fraction)
                if self.index.n >= self.concepts.k:
                    rec["concept_inertia"] = self.concepts.recluster(self.index.keys[: self.index.n])
            self.sleep_rec[int(b)] = rec
        for b in np.nonzero(~asleep & self.was_asleep)[0]:  # woke up
            rec = self.sleep_rec.setdefault(int(b), {"updates": 0})
            if self.holdout is not None:
                rec["wm_loss_after"] = self.eval_world_model(self.holdout)

    @torch.no_grad()
    def eval_world_model(self, batch: dict[str, torch.Tensor]) -> float:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            return self.world_model_loss(batch)[1]["wm/loss"]

    def pop_sleep_record(self, b: int) -> dict[str, Any]:
        return self.sleep_rec.pop(b, {})

    def pop_daydreams(self) -> list[dict[str, Any]]:
        out, self.daydreams = self.daydreams, []
        return out

    def dream(self, splice: bool) -> dict[str, float]:
        """Imagined rollouts from recalled memories (daydream), or from two spliced memories (dream).

        They also train the policy: practice on remembered situations, without the body."""
        n = min(32, self.index.n)
        ia = self.index.sample(n)
        keys = self._t(self.index.keys[ia], torch.float32)
        D = self.rssm.deter
        h, z = keys[:, :D], keys[:, D:]
        if splice:  # recombine: context of one memory, content of another
            ib = self.index.sample(n)
            z = self._t(self.index.keys[ib], torch.float32)[:, D:]
        ctx = torch.cat([self._t(self.index.drives[ia], torch.float32),
                         torch.zeros(n, N_TIME_FEATURES, device=self.device)], -1)
        m = self._ac_update(h, z, ctx, self._neuromod())
        kind = "dream" if splice else "daydream"
        self.n_daydreams += 1
        self.daydreams.append({"step": self.env_steps, "world_t": float(self.index.meta[ia[0], 2]),
                               "real_t": time.time(), "seed_index": int(ia[0]),
                               "horizon": self.cfg.imagination.horizon,
                               "predicted_return": m["ac/return"], "data": {"kind": kind, "n": n}})
        return {f"{kind}/{k.split('/')[1]}": v for k, v in m.items() if k in ("ac/return", "ac/imag_reward")}

    # ------------------------------------------------------------------ updates
    def _sample(self, rng: np.random.Generator | None = None) -> dict[str, torch.Tensor]:
        t = self.cfg.train
        if rng is not None:
            saved, self.replay.rng = self.replay.rng, rng
        b = self.replay.sample(t.batch, t.seq_len)
        if rng is not None:
            self.replay.rng = saved
        out = {k: self._t(v) for k, v in b.items() if not k.startswith("_")}
        for k in out:
            if out[k].dtype == torch.float64:
                out[k] = out[k].float()
        return out

    def observe_seq(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Run the RSSM (with the workspace) over a batch of sequences. Returns posterior states."""
        obs = {k: batch[k] for k in self.obs_fields}
        x = preprocess(obs, batch["tfeat"], self.spec)
        tokens, e_cat = self.enc(x)
        N, L = e_cat.shape[:2]
        prev_v = torch.cat([obs["vision"][:, :1], obs["vision"][:, :-1]], 1)
        first_v = batch["is_first"].reshape(*batch["is_first"].shape, *([1] * self.vis_dims))
        prev_v = torch.where(first_v, obs["vision"], prev_v)
        inner = batch["inner"].long()
        sal = self._salience(obs, prev_v, batch["drives"], batch["mem_sim"], batch["tfeat"], inner)
        gain = self._gain(batch["drives"])
        h, z = self.rssm.initial(N, self.device)
        a_prev = torch.zeros(N, self.n_act, device=self.device)
        hs, zs, pm, ps, qm, qs, ws, asts = [], [], [], [], [], [], [], []
        for i in range(L):
            keep = (~batch["is_first"][:, i]).float()[:, None]
            h, z, a_prev = h * keep, z * keep, a_prev * keep
            h, prior = self.rssm.img_step(h, z, a_prev)
            g = gain[:, i] if isinstance(gain, torch.Tensor) else gain
            al, tb = self._ast(torch.cat([h, prior.mean], -1), batch["drives"][:, i])
            e, w = self.perceive(tokens[:, i], e_cat[:, i], h, batch["mem"][:, i], sal[:, i], g, inner[:, i],
                                 batch["drives"][:, i], tb)
            if al is not None:
                asts.append(al)
            if w is not None:
                ws.append(w)
            post = self.rssm.post(h, e)
            z = post.rsample()
            hs.append(h)
            zs.append(z)
            pm.append(post.mean)
            ps.append(post.stddev)
            qm.append(prior.mean)
            qs.append(prior.stddev)
            a_prev = batch["action"][:, i]
        st = lambda xs: torch.stack(xs, 1)  # noqa: E731
        return {"h": st(hs), "z": st(zs), "feat": torch.cat([st(hs), st(zs)], -1), "embed": e_cat, "x": x,
                "tokens": tokens, "post": Normal(st(pm), st(ps)), "prior": Normal(st(qm), st(qs)),
                "attn": st(ws) if ws else None, "ast": st(asts) if asts else None}

    def world_model_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float], dict]:
        m = self.cfg.model
        seq = self.observe_seq(batch)
        feat = seq["feat"]
        kl, raw_kl = kl_loss(seq["post"], seq["prior"], m.free_nats)
        errs = self.dec.recon_errors(feat, seq["x"])
        vc = self.cfg.vision
        good = 1.0 - batch["vis_blank"] if (vc.enabled and vc.exclude_blank) else torch.ones_like(batch["vis_blank"])
        vis_err = errs["vision"]
        errs["vision"] = (vis_err * good).sum() / good.sum().clamp(min=1) * torch.ones_like(vis_err)
        recon = torch.stack([v.mean() for v in errs.values()]).sum()
        mask = (~batch["is_first"][:, 1:]).float()
        r_pred = self.dec.reward(feat[:, 1:]).squeeze(-1)
        r_loss = ((r_pred - symlog(batch["reward"][:, :-1])) ** 2 * mask).sum() / mask.sum().clamp(min=1)
        c_logit = self.dec.cont(feat[:, 1:]).squeeze(-1)
        c_tgt = 1.0 - batch["terminal"][:, :-1].float()
        c_loss = (F.binary_cross_entropy_with_logits(c_logit, c_tgt, reduction="none") * mask).sum() \
            / mask.sum().clamp(min=1)
        loss = recon + m.kl_beta * kl + r_loss + c_loss
        lang_loss, lang_m = self.word_contrast(seq["tokens"], batch)
        loss = loss + self.cfg.language.contrast_weight * lang_loss
        if seq["attn"] is not None:  # workspace slot diversity (Phase 1): penalise identical attention maps
            sim = slot_similarity(seq["attn"]).mean()
            lang_m["ws/slot_sim_train"] = float(sim.detach())
            if self.cfg.workspace.diversity_weight > 0:
                loss = loss + self.cfg.workspace.diversity_weight * sim
        metrics = {**lang_m,"wm/loss": float(loss.detach()), "wm/kl": float(raw_kl.detach().mean()),
                   "wm/recon": float(recon.detach()), "wm/reward_loss": float(r_loss.detach()),
                   "wm/cont_loss": float(c_loss.detach())}
        metrics.update({f"wm/err_{k}": float(v.detach().mean()) for k, v in errs.items()})
        # vision error on frames that are neither blank nor dark (what the camera panel shows by day)
        lit = good * (batch["bright"] >= vc.dark_threshold).float()
        ve = vis_err.detach()
        metrics["vision/blank_in_batch"] = float((1 - good).mean())
        metrics["wm/err_vision_lit"] = float((ve * lit).sum() / lit.sum()) if lit.sum() > 0 else float("nan")
        dark = good * (1 - lit)
        if dark.sum() > 0:
            metrics["wm/err_vision_dark"] = float((ve * dark).sum() / dark.sum())
        return loss, metrics, seq

    def word_contrast(self, tokens: torch.Tensor, batch: dict[str, torch.Tensor]
                      ) -> tuple[torch.Tensor, dict[str, float]]:
        """Cross-modal contrast: when something is heard, the heard sound should pick out the
        scene seen at the same moment from the other heard moments in the batch (InfoNCE).
        This is how syllables can come to stand for things; nothing tells it which word is which."""
        lc = self.cfg.language
        zero = torch.zeros((), device=self.device)
        if not lc.enabled:
            return zero, {}
        loud = (batch["audio_dir"][..., 2] > lc.loud_threshold).flatten()
        idx = torch.nonzero(loud).squeeze(-1)
        if idx.numel() < 4:
            return zero, {"lang/pairs": float(idx.numel())}
        if idx.numel() > lc.max_pairs:
            idx = idx[torch.randperm(idx.numel(), device=self.device)[:lc.max_pairs]]
        tk = tokens.flatten(0, 1)[idx]
        a = F.normalize(self.perc["lang_a"](tk[:, 1]), dim=-1)  # audio token
        v = F.normalize(self.perc["lang_v"](tk[:, 0]), dim=-1)  # vision token
        logits = a @ v.T / lc.temperature
        tgt = torch.arange(len(idx), device=self.device)
        loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
        acc = float((logits.argmax(1) == tgt).float().mean())
        return loss, {"lang/contrast": float(loss.detach()), "lang/match_acc": acc, "lang/pairs": float(len(idx))}

    @torch.no_grad()
    def word_embedding(self, obs: dict[str, np.ndarray], tfeat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(heard-sound embedding, seen-scene embedding) for a batch of observations (for probes)."""
        tokens, _ = self.enc(preprocess(self._obs_t(obs), self._t(tfeat, torch.float32), self.spec))
        a = F.normalize(self.perc["lang_a"](tokens[:, 1]), dim=-1)
        v = F.normalize(self.perc["lang_v"](tokens[:, 0]), dim=-1)
        return a.cpu().numpy(), v.cpu().numpy()

    def update(self) -> dict[str, float]:
        cfg = self.cfg
        nm = self._neuromod()
        batch = self._sample()
        loss, metrics, seq = self.world_model_loss(batch)
        m_loss, m_metrics = self._meta_loss(seq, batch)
        metrics.update(m_metrics)
        self.opt_model.zero_grad(set_to_none=True)
        if self.opt_meta is not None:
            self.opt_meta.zero_grad(set_to_none=True)
        (loss * nm["da"] + m_loss).backward()
        torch.nn.utils.clip_grad_norm_(self.model_params, cfg.train.grad_clip)
        self.opt_model.step()
        if self.opt_meta is not None and self.meta is not None:
            torch.nn.utils.clip_grad_norm_(self.meta.parameters(), cfg.train.grad_clip)
            self.opt_meta.step()
            self.meta_train = m_metrics
        self.loss_fast.update(metrics["wm/loss"])
        self.loss_slow.update(metrics["wm/loss"])

        feat = seq["feat"].detach()
        if cfg.curiosity.enabled:
            pred = self.ens(feat[:, :-1], batch["action"][:, :-1])
            tgt = seq["embed"][:, 1:].detach()
            mask = (~batch["is_first"][:, 1:]).float()[None, ..., None]
            e_loss = (((pred - tgt) ** 2) * mask).mean()
            self.opt_ens.zero_grad(set_to_none=True)
            e_loss.backward()
            self.opt_ens.step()
            metrics["curiosity/ensemble_loss"] = float(e_loss.detach())

        h = seq["h"].detach().flatten(0, 1)
        z = seq["z"].detach().flatten(0, 1)
        ctx = torch.cat([batch["drives"], batch["tfeat"]], -1).flatten(0, 1)
        if h.shape[0] > 512:
            idx = torch.randperm(h.shape[0], device=self.device)[:512]
            h, z, ctx = h[idx], z[idx], ctx[idx]
        metrics.update(self._ac_update(h, z, ctx, nm))
        self.updates += 1
        metrics.update({"train/updates": float(self.updates), "neuromod/gamma": nm["gamma"],
                        "neuromod/dopamine": nm["da"], "neuromod/curiosity_w": nm["cur_w"],
                        "neuromod/entropy": nm["ent"], "wm/progress": self.progress})
        return metrics

    def imagine(self, h: torch.Tensor, z: torch.Tensor, ctx: torch.Tensor, H: int,
                first_action: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        feats = [torch.cat([h, z], -1)]
        acts, logps, ents = [], [], []
        for i in range(H):
            a, parts = self.actor.sample(torch.cat([feats[-1].detach(), ctx], -1))
            if i == 0 and first_action is not None:
                a = first_action
            h, prior = self.rssm.img_step(h, z, a)
            z = prior.rsample()
            feats.append(torch.cat([h, z], -1))
            acts.append(a)
            logps.append(parts["logp_disc"])
            ents.append(parts["entropy"])
        return {"feat": torch.stack(feats), "action": torch.stack(acts), "logp": torch.stack(logps),
                "entropy": torch.stack(ents)}

    def _rewards(self, feat: torch.Tensor, action: torch.Tensor, cur_w: float
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = symexp(self.dec.reward(feat[1:]).squeeze(-1))
        intr = torch.zeros_like(r)
        if self.cfg.curiosity.enabled and cur_w > 0:
            with torch.no_grad():
                d = self.ens.disagreement(feat[:-1].detach(), action.detach())
            scale = self.intr_scale.update(float(d.std()) + 1e-6)
            intr = d / scale
            r = r + cur_w * intr
        cont = torch.sigmoid(self.dec.cont(feat[1:]).squeeze(-1))
        return r, cont, intr

    def _lambda_returns(self, r: torch.Tensor, cont: torch.Tensor, v: torch.Tensor, gamma: float
                        ) -> torch.Tensor:
        lam = self.cfg.train.lam
        out = [v[-1]]
        for i in reversed(range(r.shape[0])):
            out.append(r[i] + gamma * cont[i] * ((1 - lam) * v[i + 1] + lam * out[-1]))
        return torch.stack(out[1:][::-1])

    def _ac_update(self, h: torch.Tensor, z: torch.Tensor, ctx: torch.Tensor, nm: dict[str, float]
                   ) -> dict[str, float]:
        """Actor-critic step on imagined rollouts starting from (h, z)."""
        cfg = self.cfg
        H = cfg.train.imag_horizon
        for p in self.model_params:
            p.requires_grad_(False)
        im = self.imagine(h, z, ctx, H)
        feat = im["feat"]
        ctxs = ctx[None].expand(feat.shape[0], -1, -1)
        r, cont, intr = self._rewards(feat, im["action"], nm["cur_w"])
        v_slow = self.critic_slow(torch.cat([feat, ctxs], -1))
        gamma = nm["gamma"]
        R = self._lambda_returns(r, cont, v_slow, gamma)
        with torch.no_grad():
            w = torch.cumprod(torch.cat([torch.ones_like(cont[:1]), gamma * cont[:-1]]), 0)
            lo, hi = torch.quantile(R.flatten(), 0.05), torch.quantile(R.flatten(), 0.95)
            S = max(1.0, self.ret_scale.update(float(hi - lo)))
            v_cur = self.critic(torch.cat([feat[:-1], ctxs[:-1]], -1))
            adv = (R - v_cur) / S
        actor_loss = -(w * R / S).mean() - (w * adv * im["logp"]).mean() \
            - nm["ent"] * (w * im["entropy"]).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.train.grad_clip)
        self.opt_actor.step()
        for p in self.model_params:
            p.requires_grad_(True)

        v = self.critic(torch.cat([feat[:-1].detach(), ctxs[:-1]], -1))
        critic_loss = (w * (v - R.detach()) ** 2).mean()
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.train.grad_clip)
        self.opt_critic.step()
        with torch.no_grad():
            tau = cfg.train.slow_critic_tau
            for ps, p in zip(self.critic_slow.parameters(), self.critic.parameters()):
                ps.mul_(1 - tau).add_(tau * p)
        return {"ac/actor_loss": float(actor_loss.detach()), "ac/critic_loss": float(critic_loss.detach()),
                "ac/return": float(R.detach().mean()), "ac/imag_reward": float(r.detach().mean()),
                "ac/intrinsic": float(intr.mean()), "ac/entropy": float(im["entropy"].detach().mean()),
                "ac/return_scale": S, "ac/cont": float(cont.detach().mean())}

    # ------------------------------------------------------------------ reflex inhibition probe
    @torch.no_grad()
    def competence_probe(self, overrides: dict[str, tuple[list[int], np.ndarray | None, int]],
                         active: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
        """Per reflex, on bodies where it is active: has the learned policy taken over its job?

        Success if the policy's own (mean) action already does what the reflex does on the reflex's
        dimensions (cry: it vocalises), or if imagination says it is clearly better than the reflex:
        both arms are imagined with the same random seed (paired noise) for `competence_samples`
        samples, and the lower confidence bound of the return difference must exceed
        competence_margin x return scale. An uninformed world model (all returns ~equal) therefore
        cannot make a reflex fade. Babbling has no target action, so only the value test applies.
        Returns {reflex: (B,) 1/0, NaN where the reflex was not active}."""
        if self.updates < 50:
            return None
        bc = self.cfg.brainstem
        rs = [r for r in overrides if np.asarray(active[r]).any()]
        if not rs:
            return {}
        B, R, K, Hc = self.B, len(rs), max(2, bc.competence_samples), bc.inhibition_horizon
        ctx = torch.cat([self._t(self.last_drives, torch.float32), self._t(self.last_tfeat, torch.float32)], -1)
        feat = torch.cat([self.h, self.z], -1)
        _, parts = self.actor.sample(torch.cat([feat, ctx], -1))
        _, voc_d, _ = self.actor.dists(torch.cat([feat, ctx], -1))
        voc_mode = voc_d.probs.argmax(-1)
        learned = torch.cat([parts["mean"], F.one_hot(voc_mode, self.nv).float(), parts["sleep"][:, None]], -1)
        alt = learned[None].repeat(R, 1, 1)
        agree = np.zeros((R, B), bool)
        mean_np = parts["mean"].cpu().numpy()
        for i, r in enumerate(rs):
            dims, vals, voc = overrides[r]
            if vals is not None and dims:
                alt[i][:, dims] = self._t(np.asarray(vals)[:, dims], torch.float32)
                if r != "babbling":
                    gap = np.abs(mean_np[:, dims] - np.asarray(vals)[:, dims]).max(1)
                    agree[i] = gap <= bc.competence_agree_tol
            if voc >= 0:
                alt[i][:, self.nc:self.nc + self.nv] = 0.0
                alt[i][:, self.nc + voc] = 1.0
                agree[i] = voc_mode.cpu().numpy() > 0
        gamma = self._neuromod()["gamma"]

        def rollout(a0: torch.Tensor) -> torch.Tensor:  # a0 (R, B, n_act) -> returns (K, R, B)
            rep = lambda x: x[None, None].expand(K, R, *x.shape).reshape(K * R * B, x.shape[-1])  # noqa: E731
            A = a0[None].expand(K, R, B, a0.shape[-1]).reshape(K * R * B, -1)
            c = rep(ctx)
            im = self.imagine(rep(self.h), rep(self.z), c, Hc, first_action=A)
            r, cont, _ = self._rewards(im["feat"], im["action"], 0.0)
            v = self.critic_slow(torch.cat([im["feat"], c[None].expand(Hc + 1, -1, -1)], -1))
            return self._lambda_returns(r, cont, v, gamma)[0].reshape(K, R, B)

        seed = int(self.rng.integers(2**31))
        devs = [self.device] if self.device.type == "cuda" else []
        outs = []
        for a0 in (learned[None].expand(R, B, -1), alt):
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(seed)
                outs.append(rollout(a0))
        d = outs[0] - outs[1]
        lb = d.mean(0) - bc.competence_z * d.std(0) / np.sqrt(K)
        scale = max(1.0, float(self.ret_scale.value or 1.0))
        ok = (lb > bc.competence_margin * scale).cpu().numpy() | agree
        res: dict[str, np.ndarray] = {}
        for i, r in enumerate(rs):
            res[r] = np.where(np.asarray(active[r]) > 0, ok[i], np.nan)
        return res

    # ------------------------------------------------------------------ persistence
    # per-step state that is not weights or memory; saved so a resumed life continues exactly
    TRANSIENT = ("prev_vision", "last_drives", "last_tfeat", "last_surprise", "last_reward", "mem_now", "sim_now",
                 "concept_now", "last_sal", "last_attn", "idle", "inner_prev", "since_train", "sleep_rec",
                 "was_asleep", "holdout", "self_pred", "n_daydreams", "last_metrics",
                 "meta_med", "calib", "ign", "last_conf", "last_ast", "last_reality", "body_prev", "last_agency",
                 "last_agency_err", "last_share", "meta_train", "last_kl", "last_vocal")

    def _opts(self) -> list[tuple[str, torch.optim.Optimizer]]:
        out: list[tuple[str, torch.optim.Optimizer]] = [
            ("model", self.opt_model), ("ens", self.opt_ens), ("actor", self.opt_actor),
            ("critic", self.opt_critic)]
        return out + ([("meta", self.opt_meta)] if self.opt_meta is not None else [])

    def save(self, path: Path, store: Path | None = None) -> None:
        rng: dict[str, Any] = {"np": self.rng.bit_generator.state, "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        torch.save({
            "nets": {k: mod.state_dict() for k, mod in self._named()},
            "opts": {k: o.state_dict() for k, o in self._opts()},
            "state": {"h": self.h, "z": self.z, "prev_action": self.prev_action, "first": self.first,
                      "updates": self.updates, "env_steps": self.env_steps, "ticks": self.ticks,
                      "n_vocal": self.n_vocal, "inner_tok": self.inner_tok,
                      "ema": [self.surprise_mean.value, self.loss_fast.value, self.loss_slow.value,
                              self.intr_scale.value, self.ret_scale.value]},
            "index": self.index.state_dict(), "concepts": self.concepts.state_dict(),
            "transient": {k: getattr(self, k) for k in self.TRANSIENT}, "rng": rng,
        }, path / "brain.pt")
        if store is None:
            self.replay.save(path / "replay.npz")
        else:
            self.persist_stats = self.replay.save_incremental(path, store)

    def load(self, path: Path, store: Path | None = None) -> None:
        d = torch.load(path / "brain.pt", map_location=self.device, weights_only=False)
        for k, mod in self._named():
            if k in d["nets"]:  # a checkpoint from before Phase 5 has no "meta": those heads start fresh
                mod.load_state_dict(d["nets"][k])
        for k, o in self._opts():
            if k in d["opts"]:
                o.load_state_dict(d["opts"][k])
        s = d["state"]
        self.h, self.z, self.prev_action = s["h"], s["z"], s["prev_action"]
        self.first, self.updates, self.env_steps, self.ticks = s["first"], s["updates"], s["env_steps"], s["ticks"]
        self.n_vocal = int(s.get("n_vocal", 0))
        self.inner_tok = np.asarray(s.get("inner_tok", np.zeros(self.B, np.int64)))
        (self.surprise_mean.value, self.loss_fast.value, self.loss_slow.value,
         self.intr_scale.value, self.ret_scale.value) = s["ema"]
        self.index.load_state_dict(d["index"])
        self.concepts.load_state_dict(d["concepts"])
        for k, v in d.get("transient", {}).items():
            setattr(self, k, v)
        if "rng" in d:
            self.rng.bit_generator.state = d["rng"]["np"]  # shared with replay, index and concepts
            torch.set_rng_state(d["rng"]["torch"].cpu())
            if "cuda" in d["rng"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in d["rng"]["cuda"]])
        if (path / "replay_manifest.json").exists() and store is not None:
            self.replay.load_incremental(path, store)
        elif (path / "replay.npz").exists():
            self.replay.load(path / "replay.npz")

    def snapshot(self) -> dict[str, Any]:
        return {"updates": self.updates, "replay": len(self.replay), "env_steps": self.env_steps,
                "params": self.n_params(), "progress": self.progress,
                "tokens": list(self.token_names), "salience": self.last_sal[0].tolist(),
                "attention": self.last_attn[0].tolist() if self.ws is not None else None,
                "slot_sim": self.slot_similarity(),
                "recall_sim": float(self.sim_now[0]), "concept": int(self.concept_now[0]),
                "concept_counts": self.concepts.counts.tolist(), "memories_indexed": self.index.n,
                "idle": bool(self.idle[0]), "daydreams": self.n_daydreams,
                "inner_voice": int(self.inner_tok[0]), "inner_active": self.inner_active, "n_vocal": self.n_vocal,
                "self_pred": {k: float(v[0]) for k, v in self.self_pred.items()},
                "metrics": {k: v for k, v in self.last_metrics.items() if k.startswith(("wm/", "ac/", "lang/"))},
                "meta": self.meta_snapshot()}

    def meta_snapshot(self) -> dict[str, Any]:
        """Phase 5 panel data for body 0 (indicators, never evidence of consciousness)."""
        out: dict[str, Any] = {"metrics": {**self.meta_train, **self.meta_metrics()}}
        if self.meta is not None and self.meta.has("conf"):
            out["confidence"] = float(self.last_conf[0])
        if self.use_ast:
            out["ast_pred"] = self.last_ast[0].tolist()
            out["ast_text"] = self.attention_description(0)
        if self.meta is not None and self.meta.has("reality"):
            r = self.last_reality[0]
            out["reality"] = {"now_percept": float(r[0]), "recall_memory": None if np.isnan(r[1]) else float(r[1])}
        if self.meta is not None and self.meta.has("agency"):
            out["agency"] = float(self.last_agency[0])
        if self.ign is not None:
            out["ign_share"] = float(self.last_share[0])
            out["ign_counts"] = dict(zip(self.token_names, self.ign.count.tolist()))
        return out
