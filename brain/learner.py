"""LearningAgent: world model + curiosity + actor-critic in imagination, trained from replay.

Everything starts from random weights. Self-supervised losses only (reconstruction and
prediction); the only reward is the homeostatic/social reward from drives.py plus intrinsic
curiosity. Neuromodulation (config.neuromod) ties drives to learning:
  dopamine-like  learning progress scales the world-model loss weight
  arousal        raises exploration noise when acting and the entropy bonus when learning
  stress         lowers the curiosity weight
  mood           sets the discount factor (patience)
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .agent import AgentOut, Transition
from .clocks import N_TIME_FEATURES
from .config import Config
from .drives import IDX
from .drives import NAMES as DRIVE_NAMES
from .governor import Governor
from .memory import VEC_FIELDS, Replay, encode_action
from .nets import N_CTX, RSSM, Actor, Critic, Decoders, Encoder, Ensemble, kl_loss, preprocess, symexp, symlog

OBS_FIELDS = ("vision", *VEC_FIELDS)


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
        self.enc = Encoder(m, S)
        self.rssm = RSSM(m)
        feat = self.rssm.feat_dim
        self.dec = Decoders(m, feat, S)
        self.ens = Ensemble(cfg.curiosity.ensemble, feat, m.embed, m.hidden)
        self.actor = Actor(feat + N_CTX, m.hidden)
        self.critic = Critic(feat + N_CTX, m.hidden)
        self.critic_slow = copy.deepcopy(self.critic).requires_grad_(False)
        for mod in self.modules():
            mod.to(self.device)
        self.model_params = [*self.enc.parameters(), *self.rssm.parameters(), *self.dec.parameters()]
        self.opt_model = torch.optim.Adam(self.model_params, lr=t.lr_model, eps=1e-6)
        self.opt_ens = torch.optim.Adam(self.ens.parameters(), lr=t.lr_model)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=t.lr_actor, eps=1e-6)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=t.lr_critic, eps=1e-6)

        self.rng = np.random.default_rng(cfg.run.seed + 7)
        self.replay = Replay(B, cfg.memory.capacity, S, len(DRIVE_NAMES), N_TIME_FEATURES, self.rng,
                             cfg.memory.priority_alpha, cfg.memory.prioritised)
        self.h, self.z = self.rssm.initial(B, self.device)
        self.prev_action = torch.zeros(B, 21, device=self.device)
        self.first = np.ones(B, bool)
        self.last_drives = np.zeros((B, len(DRIVE_NAMES)), np.float32)
        self.last_surprise = np.zeros(B, np.float32)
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

    # ------------------------------------------------------------------ helpers
    def modules(self) -> list[torch.nn.Module]:
        return [self.enc, self.rssm, self.dec, self.ens, self.actor, self.critic, self.critic_slow]

    def n_params(self) -> int:
        return sum(p.numel() for mod in self.modules()[:-1] for p in mod.parameters())

    def _t(self, x: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        t = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        return t.to(dtype) if dtype is not None else t

    def _obs_t(self, obs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: self._t(obs[k]) if k == "vision" else self._t(obs[k], torch.float32) for k in OBS_FIELDS}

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
                    "da": 1.0, "explore": 1.0}
        return {
            "gamma": n.gamma_min + (n.gamma_max - n.gamma_min) * float(d[IDX["mood"]]),
            "ent": n.entropy_base * (1 + n.entropy_arousal_gain * float(d[IDX["arousal"]])),
            "cur_w": self.cfg.curiosity.weight * 2 * float(d[IDX["curiosity"]])
            * (1 - n.stress_curiosity_cut * float(d[IDX["stress"]])),
            "da": 1.0 + n.k_dopamine * max(self.progress, 0.0),
            "explore": 1.0 + 0.5 * float(d[IDX["arousal"]]),
        }

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray], drives: np.ndarray, tfeat: np.ndarray) -> AgentOut:
        self.last_drives = drives.copy()
        x = preprocess(self._obs_t(obs), self._t(tfeat, torch.float32))
        _, e = self.enc(x)
        self.h, prior = self.rssm.img_step(self.h, self.z, self.prev_action)
        post = self.rssm.post(self.h, e)
        self.z = post.sample()
        kl = torch.distributions.kl_divergence(post, prior).sum(-1).cpu().numpy()
        kl[self.first] = 0.0  # no expectation yet on a newborn's first step
        mean = self.surprise_mean.update(float(kl.mean()))
        sn = np.clip(kl / (3 * mean + 1e-6), 0, 1).astype(np.float32)
        self.last_surprise = sn
        ctx = torch.cat([self._t(drives, torch.float32), self._t(tfeat, torch.float32)], -1)
        feat = torch.cat([self.h, self.z], -1)
        nm = self._neuromod()
        explore = 1.0 + 0.5 * self._t(drives[:, IDX["arousal"]], torch.float32)[:, None] \
            if self.cfg.neuromod.enabled else 1.0
        _, parts = self.actor.sample(torch.cat([feat, ctx], -1), explore)
        value = self.critic(torch.cat([feat, ctx], -1))
        info = {"surprise": sn, "surprise_kl": kl.astype(np.float32),
                "progress": np.full(self.B, self.progress, np.float32),
                "value": value.cpu().numpy(), "gamma": np.full(self.B, nm["gamma"], np.float32)}
        return AgentOut(parts["cont"].cpu().numpy(), parts["vocal"].cpu().numpy(),
                        parts["sleep"].long().cpu().numpy(), info)

    def observe(self, tr: Transition) -> None:
        act = encode_action(tr.action, tr.vocal, tr.sleep)
        self.prev_action = self._t(act)
        for b in range(self.B):
            pain = float(tr.drives[b, IDX["pain"]])
            arousal = float(tr.drives[b, IDX["arousal"]])
            prio = abs(float(tr.reward[b])) / 5.0 + pain + 0.5 * arousal + float(self.last_surprise[b])
            row: dict[str, Any] = {k: tr.obs[k][b] for k in OBS_FIELDS}
            row.update(action=act[b], reward=tr.reward[b], terminal=bool(tr.terminal[b]),
                       is_first=bool(self.first[b]), drives=tr.drives[b], tfeat=tr.tfeat[b],
                       world_t=tr.world_t[b], real_t=tr.real_t, surprise=self.last_surprise[b],
                       priority=prio)
            self.replay.add(b, row)
            self.first[b] = False
            if tr.terminal[b] and tr.next_obs is not None:  # remember what death looked like
                dead: dict[str, Any] = {k: tr.next_obs[k][b] for k in OBS_FIELDS}
                dead.update(action=np.zeros(21, np.float32), reward=0.0, terminal=False, is_first=False,
                            drives=tr.drives[b], tfeat=tr.tfeat[b], world_t=tr.world_t[b],
                            real_t=tr.real_t, surprise=0.0, priority=prio + 1.0)
                self.replay.add(b, dead)
        self.env_steps += self.B
        self.since_train += self.B

    def reset_body(self, b: int) -> None:
        self.h[b] = 0
        self.z[b] = 0
        self.prev_action[b] = 0
        self.first[b] = True

    # ------------------------------------------------------------------ learning
    def train(self, governor: Governor, asleep: np.ndarray) -> dict[str, float]:
        t, sl = self.cfg.train, self.cfg.sleep
        if self.env_steps < t.warmup_steps or not self.replay.can_sample(t.seq_len):
            return {}
        n = self.since_train // t.train_every
        self.since_train -= n * t.train_every
        frac_asleep = float(np.mean(asleep))
        if sl.enabled and frac_asleep > 0:
            n += int(round(sl.updates_per_tick * frac_asleep))
        if not self.replay.can_sample(t.seq_len):
            return {}
        out: dict[str, list[float]] = {}
        done = 0
        for _ in range(n):
            if not governor.allow_update():
                break
            for k, v in self.update().items():
                out.setdefault(k, []).append(v)
            done += 1
        for b in np.nonzero(asleep)[0]:
            rec = self.sleep_rec.setdefault(int(b), {"updates": 0})
            rec["updates"] += done
        if not out:
            return {}
        self.last_metrics = {k: float(np.mean(v)) for k, v in out.items()}
        return self.last_metrics

    def _sample(self) -> dict[str, torch.Tensor]:
        t = self.cfg.train
        b = self.replay.sample(t.batch, t.seq_len)
        out = {k: self._t(v) for k, v in b.items() if not k.startswith("_")}
        for k in out:
            if out[k].dtype == torch.float64:
                out[k] = out[k].float()
        return out

    def observe_seq(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Run the RSSM over a batch of sequences (posterior). Returns feats, KL loss terms, embeds."""
        x = preprocess({k: batch[k] for k in OBS_FIELDS}, batch["tfeat"])
        _, e = self.enc(x)
        N, L = e.shape[:2]
        h, z = self.rssm.initial(N, self.device)
        a_prev = torch.zeros(N, 21, device=self.device)
        hs, zs, posts_m, posts_s, pri_m, pri_s = [], [], [], [], [], []
        for i in range(L):
            keep = (~batch["is_first"][:, i]).float()[:, None]
            h, z, a_prev = h * keep, z * keep, a_prev * keep
            h, prior = self.rssm.img_step(h, z, a_prev)
            post = self.rssm.post(h, e[:, i])
            z = post.rsample()
            hs.append(h)
            zs.append(z)
            posts_m.append(post.mean)
            posts_s.append(post.stddev)
            pri_m.append(prior.mean)
            pri_s.append(prior.stddev)
            a_prev = batch["action"][:, i]
        st = lambda xs: torch.stack(xs, 1)  # noqa: E731
        from torch.distributions import Normal

        return {"h": st(hs), "z": st(zs), "feat": torch.cat([st(hs), st(zs)], -1), "embed": e, "x": x,
                "post": Normal(st(posts_m), st(posts_s)), "prior": Normal(st(pri_m), st(pri_s))}

    def world_model_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float], dict]:
        m = self.cfg.model
        seq = self.observe_seq(batch)
        feat = seq["feat"]
        kl, raw_kl = kl_loss(seq["post"], seq["prior"], m.free_nats)
        errs = self.dec.recon_errors(feat, seq["x"])
        recon = torch.stack([v.mean() for v in errs.values()]).sum()
        mask = (~batch["is_first"][:, 1:]).float()
        r_pred = self.dec.reward(feat[:, 1:]).squeeze(-1)
        r_loss = ((r_pred - symlog(batch["reward"][:, :-1])) ** 2 * mask).sum() / mask.sum().clamp(min=1)
        c_logit = self.dec.cont(feat[:, 1:]).squeeze(-1)
        c_tgt = 1.0 - batch["terminal"][:, :-1].float()
        c_loss = (F.binary_cross_entropy_with_logits(c_logit, c_tgt, reduction="none") * mask).sum() \
            / mask.sum().clamp(min=1)
        loss = recon + m.kl_beta * kl + r_loss + c_loss
        metrics = {"wm/loss": float(loss.detach()), "wm/kl": float(raw_kl.detach().mean()),
                   "wm/recon": float(recon.detach()),
                   "wm/reward_loss": float(r_loss.detach()), "wm/cont_loss": float(c_loss.detach())}
        metrics.update({f"wm/err_{k}": float(v.detach().mean()) for k, v in errs.items()})
        return loss, metrics, seq

    def update(self) -> dict[str, float]:
        cfg = self.cfg
        nm = self._neuromod()
        batch = self._sample()
        loss, metrics, seq = self.world_model_loss(batch)
        self.opt_model.zero_grad(set_to_none=True)
        (loss * nm["da"]).backward()
        torch.nn.utils.clip_grad_norm_(self.model_params, cfg.train.grad_clip)
        self.opt_model.step()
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

        if cfg.train.enabled:
            metrics.update(self._behaviour(seq, batch, nm))
        self.updates += 1
        metrics["train/updates"] = float(self.updates)
        metrics["neuromod/gamma"] = nm["gamma"]
        metrics["neuromod/dopamine"] = nm["da"]
        metrics["neuromod/curiosity_w"] = nm["cur_w"]
        metrics["neuromod/entropy"] = nm["ent"]
        metrics["wm/progress"] = self.progress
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
        H = r.shape[0]
        out = [v[-1]]
        for i in reversed(range(H)):
            out.append(r[i] + gamma * cont[i] * ((1 - lam) * v[i + 1] + lam * out[-1]))
        return torch.stack(out[1:][::-1])

    def _behaviour(self, seq: dict, batch: dict[str, torch.Tensor], nm: dict[str, float]) -> dict[str, float]:
        cfg = self.cfg
        H = cfg.train.imag_horizon
        h = seq["h"].detach().flatten(0, 1)
        z = seq["z"].detach().flatten(0, 1)
        ctx = torch.cat([batch["drives"], batch["tfeat"]], -1).flatten(0, 1)
        if h.shape[0] > 512:
            idx = torch.randperm(h.shape[0], device=self.device)[:512]
            h, z, ctx = h[idx], z[idx], ctx[idx]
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
    def competence_probe(self, reflex_action: np.ndarray) -> np.ndarray | None:
        """Does the learned action reach at least the reflex action's imagined return? (per body)"""
        if self.updates < 50:
            return None
        Hc = self.cfg.brainstem.inhibition_horizon
        ctx = torch.cat([self._t(self.last_drives, torch.float32),
                         self._t(np.zeros((self.B, N_TIME_FEATURES), np.float32), torch.float32)], -1)
        feat = torch.cat([self.h, self.z], -1)
        _, parts = self.actor.sample(torch.cat([feat, ctx], -1))
        learned = torch.cat([parts["mean"], F.one_hot(parts["vocal"], 13).float(),
                             parts["sleep"][:, None]], -1)
        reflex = learned.clone()
        reflex[:, :7] = self._t(reflex_action, torch.float32)
        gamma = self._neuromod()["gamma"]
        rets = []
        for a0 in (learned, reflex):
            total = torch.zeros(self.B, device=self.device)
            for _ in range(4):  # a few samples to average imagination noise
                im = self.imagine(self.h, self.z, ctx, Hc, first_action=a0)
                r, cont, _ = self._rewards(im["feat"], im["action"], 0.0)
                v = self.critic_slow(torch.cat([im["feat"], ctx[None].expand(Hc + 1, -1, -1)], -1))
                total += self._lambda_returns(r, cont, v, gamma)[0]
            rets.append(total / 4)
        return (rets[0] >= rets[1]).float().cpu().numpy()

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        torch.save({
            "nets": {k: mod.state_dict() for k, mod in zip(
                ("enc", "rssm", "dec", "ens", "actor", "critic", "critic_slow"), self.modules())},
            "opts": {k: o.state_dict() for k, o in (("model", self.opt_model), ("ens", self.opt_ens),
                                                    ("actor", self.opt_actor), ("critic", self.opt_critic))},
            "state": {"h": self.h, "z": self.z, "prev_action": self.prev_action, "first": self.first,
                      "updates": self.updates, "env_steps": self.env_steps,
                      "ema": [self.surprise_mean.value, self.loss_fast.value, self.loss_slow.value,
                              self.intr_scale.value, self.ret_scale.value]},
        }, path / "brain.pt")
        self.replay.save(path / "replay.npz")

    def load(self, path: Path) -> None:
        d = torch.load(path / "brain.pt", map_location=self.device, weights_only=False)
        for k, mod in zip(("enc", "rssm", "dec", "ens", "actor", "critic", "critic_slow"), self.modules()):
            mod.load_state_dict(d["nets"][k])
        for k, o in (("model", self.opt_model), ("ens", self.opt_ens), ("actor", self.opt_actor),
                     ("critic", self.opt_critic)):
            o.load_state_dict(d["opts"][k])
        s = d["state"]
        self.h, self.z, self.prev_action = s["h"], s["z"], s["prev_action"]
        self.first, self.updates, self.env_steps = s["first"], s["updates"], s["env_steps"]
        (self.surprise_mean.value, self.loss_fast.value, self.loss_slow.value,
         self.intr_scale.value, self.ret_scale.value) = s["ema"]
        if (path / "replay.npz").exists():
            self.replay.load(path / "replay.npz")

    def snapshot(self) -> dict[str, Any]:
        return {"updates": self.updates, "replay": len(self.replay), "env_steps": self.env_steps,
                "params": self.n_params(), "progress": self.progress,
                "metrics": {k: v for k, v in self.last_metrics.items() if k.startswith(("wm/", "ac/"))}}

    def pop_sleep_record(self, b: int) -> dict[str, Any]:
        return self.sleep_rec.pop(b, {})
