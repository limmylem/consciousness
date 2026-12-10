"""Neural modules, all randomly initialised and trained only from MIND's own experience.

Encoders turn each sense into a token; the RSSM world model predicts the next latent state
from the action; decoders reconstruct every sense from the latent; an ensemble of one-step
predictors measures disagreement (curiosity); the actor and critic act and evaluate.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Bernoulli, Categorical, Normal, kl_divergence

from .clocks import N_TIME_FEATURES
from .config import ModelCfg
from .drives import NAMES as DRIVE_NAMES
from .memory import N_ACT

VEC_DIMS = {"audio": 4 * 16 + 3, "touch": 7, "proprio": 12, "chem": 7, "intero": 6,
            "time": 1 + N_TIME_FEATURES}
DECODE_VEC = ("audio", "touch", "proprio", "chem", "intero")
TOKENS = ("vision", *VEC_DIMS)
N_CTX = len(DRIVE_NAMES) + N_TIME_FEATURES


def mlp(i: int, h: int, o: int, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs())


def preprocess(obs: dict[str, torch.Tensor], tfeat: torch.Tensor) -> dict[str, torch.Tensor]:
    """Raw observation tensors (leading dims ...) -> network inputs per modality."""
    lead = obs["touch"].shape[:-1]
    return {
        "vision": obs["vision"].float().div(255.0).sub(0.5).movedim(-1, -3),
        "audio": torch.cat([obs["audio_spec"].reshape(*lead, 64), obs["audio_dir"]], -1),
        "touch": obs["touch"],
        "proprio": obs["proprio"],
        "chem": obs["chem"],
        "intero": obs["intero"],
        "time": torch.cat([obs["time"][..., 1:2], tfeat], -1),
    }


class VisionEncoder(nn.Module):
    def __init__(self, c: int, out: int, size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(c, 2 * c, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(2 * c, 4 * c, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(4 * c, 8 * c, 4, 2, 1), nn.SiLU(),
        )
        self.fc = nn.Linear(8 * c * (size // 16) ** 2, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-3]
        y = self.net(x.reshape(-1, *x.shape[-3:]))
        return self.fc(y.flatten(1)).reshape(*lead, -1)


class VisionDecoder(nn.Module):
    def __init__(self, inp: int, c: int, size: int):
        super().__init__()
        self.c, self.s = c, size // 16
        self.fc = nn.Linear(inp, 8 * c * self.s * self.s)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(8 * c, 4 * c, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(2 * c, c, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(c, 3, 4, 2, 1),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        lead = f.shape[:-1]
        y = self.fc(f.reshape(-1, f.shape[-1])).reshape(-1, 8 * self.c, self.s, self.s)
        return self.net(y).reshape(*lead, 3, self.s * 16, self.s * 16)


class Encoder(nn.Module):
    """One token per sense (for the workspace) and a joint embedding (for the world model)."""

    def __init__(self, cfg: ModelCfg, size: int):
        super().__init__()
        d = cfg.d_token
        self.vision = VisionEncoder(cfg.vision_channels, d, size)
        self.vec = nn.ModuleDict({k: mlp(n, cfg.hidden // 2, d, 1) for k, n in VEC_DIMS.items()})
        self.out = nn.Linear(d * len(TOKENS), cfg.embed)

    def forward(self, x: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        toks = [self.vision(x["vision"])] + [self.vec[k](x[k]) for k in VEC_DIMS]
        tokens = torch.stack(toks, -2)  # (..., M, d)
        return tokens, self.out(F.silu(tokens.flatten(-2)))


class RSSM(nn.Module):
    """Recurrent state-space model: h' = GRU(h, [z, a]); prior p(z|h); posterior q(z|h, e)."""

    def __init__(self, cfg: ModelCfg, extra_post: int = 0):
        super().__init__()
        self.deter, self.stoch = cfg.deter, cfg.stoch
        self.inp = nn.Sequential(nn.Linear(cfg.stoch + N_ACT, cfg.hidden), nn.LayerNorm(cfg.hidden),
                                 nn.SiLU())
        self.gru = nn.GRUCell(cfg.hidden, cfg.deter)
        self.prior_net = mlp(cfg.deter, cfg.hidden, 2 * cfg.stoch, 1)
        self.post_net = mlp(cfg.deter + cfg.embed + extra_post, cfg.hidden, 2 * cfg.stoch, 1)

    @staticmethod
    def _dist(x: torch.Tensor) -> Normal:
        m, s = x.chunk(2, -1)
        return Normal(m, F.softplus(s) + 0.1)

    def initial(self, n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(n, self.deter, device=device), torch.zeros(n, self.stoch, device=device)

    def img_step(self, h: torch.Tensor, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, Normal]:
        h = self.gru(self.inp(torch.cat([z, a], -1)), h)
        return h, self._dist(self.prior_net(h))

    def post(self, h: torch.Tensor, e: torch.Tensor) -> Normal:
        return self._dist(self.post_net(torch.cat([h, e], -1)))

    @property
    def feat_dim(self) -> int:
        return self.deter + self.stoch


def kl_loss(post: Normal, prior: Normal, free: float, balance: float = 0.8
            ) -> tuple[torch.Tensor, torch.Tensor]:
    """KL balancing (DreamerV2). Returns (loss, raw KL per element summed over latent dims)."""
    sg = lambda d: Normal(d.mean.detach(), d.stddev.detach())  # noqa: E731
    raw = kl_divergence(post, prior).sum(-1)
    lhs = kl_divergence(sg(post), prior).sum(-1)
    rhs = kl_divergence(post, sg(prior)).sum(-1)
    loss = balance * lhs.clamp(min=free).mean() + (1 - balance) * rhs.clamp(min=free).mean()
    return loss, raw


class Decoders(nn.Module):
    def __init__(self, cfg: ModelCfg, feat: int, size: int):
        super().__init__()
        self.vision = VisionDecoder(feat, cfg.vision_channels, size)
        self.vec = nn.ModuleDict({k: mlp(feat, cfg.hidden, VEC_DIMS[k], 2) for k in DECODE_VEC})
        self.reward = mlp(feat, cfg.hidden, 1, 2)
        self.cont = mlp(feat, cfg.hidden, 1, 2)

    def recon_errors(self, f: torch.Tensor, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Per-modality squared error, shape (...) each (summed over the modality's dims)."""
        out = {"vision": (self.vision(f) - x["vision"]).pow(2).sum((-3, -2, -1))}
        for k in DECODE_VEC:
            out[k] = (self.vec[k](f) - x[k]).pow(2).sum(-1)
        return out


class Ensemble(nn.Module):
    """K one-step predictors of the next embedding; their disagreement is the curiosity signal."""

    def __init__(self, k: int, feat: int, embed: int, hidden: int):
        super().__init__()
        self.members = nn.ModuleList([mlp(feat + N_ACT, hidden, embed, 2) for _ in range(k)])

    def forward(self, f: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([f, a], -1)
        return torch.stack([m(x) for m in self.members], 0)

    def disagreement(self, f: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self(f, a).var(0).mean(-1)


class Actor(nn.Module):
    """tanh-Gaussian for the 7 continuous dims, categorical vocalisation, Bernoulli sleep."""

    def __init__(self, inp: int, hidden: int):
        super().__init__()
        self.trunk = mlp(inp, hidden, hidden, 2)
        self.mean = nn.Linear(hidden, 7)
        self.std = nn.Linear(hidden, 7)
        self.vocal = nn.Linear(hidden, 13)
        self.sleep = nn.Linear(hidden, 1)
        with torch.no_grad():  # start quiet and awake: silence and no sleep are the default
            self.vocal.bias.zero_()
            self.vocal.bias[0] = 6.0  # P(silence) ~ 0.97 at birth (was 3.0 -> 0.63; see DECISIONS D-022)
            self.sleep.bias.fill_(-3.0)

    def dists(self, x: torch.Tensor, std_scale: float | torch.Tensor = 1.0
              ) -> tuple[Normal, Categorical, Bernoulli]:
        h = F.silu(self.trunk(x))
        std = (F.softplus(self.std(h)) + 0.05) * std_scale
        return Normal(self.mean(h), std), Categorical(logits=self.vocal(h)), \
            Bernoulli(logits=self.sleep(h).squeeze(-1))

    def sample(self, x: torch.Tensor, std_scale: float | torch.Tensor = 1.0
               ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Returns the encoded action (N_ACT) with a reparameterised continuous part, plus pieces."""
        n, v, s = self.dists(x, std_scale)
        raw = n.rsample()
        cont = torch.tanh(raw)
        voc = v.sample()
        slp = s.sample()
        a = torch.cat([cont, F.one_hot(voc, 13).float(), slp[..., None]], -1)
        logp_disc = v.log_prob(voc) + s.log_prob(slp)
        ent = n.entropy().sum(-1) + v.entropy() + s.entropy()
        return a, {"cont": cont, "vocal": voc, "sleep": slp, "logp_disc": logp_disc, "entropy": ent,
                   "mean": torch.tanh(n.mean)}


class Critic(nn.Module):
    def __init__(self, inp: int, hidden: int):
        super().__init__()
        self.net = mlp(inp, hidden, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
