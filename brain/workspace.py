"""Workspace: a perceiver-style attention bottleneck.

A few learned slot queries cross-attend over all module tokens (each sense, the world-model
state, and a recalled memory). Attention logits receive an additive salience bias
log(eps + salience_m) per token, so surprising, drive-relevant or emotionally loaded inputs
win the competition for the slots. Arousal raises the attention gain (sharper competition).
The slot contents are broadcast to the world model's posterior, and through it to everything
downstream (imagination, policy, value). Attention weights are exported to the dashboard.

Salience components (all from senses and drives, computed identically when acting and when
learning from replay):
  vision   frame-to-frame change              audio   loudness x (1 + social need)
  touch    strongest contact + pain           proprio body acceleration
  chem     taste + smell x hunger             intero  homeostatic deviation
  time     blackout flag                      state   constant baseline
  memory   similarity of the recalled episode inner   fixed value while the inner voice speaks
  self     fixed value (meta.selfrep.salience; Phase 5, only when the self token is enabled)
There is no explicit goal relevance yet (MIND has no explicit goals); see DECISIONS D-012.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

TOKEN_NAMES = ("vision", "audio", "touch", "proprio", "chem", "intero", "time", "state", "memory", "inner")
SELF_TOKEN = "self"  # Phase 5 higher-order self-representation (meta.selfrep); appended when enabled


def salience(obs: dict[str, torch.Tensor], prev_vision: torch.Tensor | None, drives: torch.Tensor,
             mem_sim: torch.Tensor, tfeat: torch.Tensor, inner: torch.Tensor | None = None,
             vis_dims: int = 3) -> torch.Tensor:
    """(..., 10) salience in [0, 1] per token. `drives` uses brain.drives.NAMES order.

    `inner` is the inner-voice salience (0 while silent or before the inner voice starts)."""
    from .drives import IDX

    v = obs["vision"].float() / 255.0  # (..., S, S, 3), or (..., V, S, S, 3) for a body with several views
    dims = tuple(range(-vis_dims, 0))
    if prev_vision is None:
        dv = torch.zeros(v.shape[:-vis_dims], device=v.device)
    else:
        dv = (v - prev_vision.float() / 255.0).abs().mean(dims) * 8.0
    loud = obs["audio_dir"][..., 2] * (1 + drives[..., IDX["social_need"]])
    touch = torch.maximum(obs["touch"][..., :6].amax(-1), drives[..., IDX["pain"]])
    prop = obs["proprio"][..., 7:9].abs().amax(-1)
    chem = torch.maximum(obs["chem"][..., 3:6].amax(-1), obs["chem"][..., 0] * drives[..., IDX["hunger"]])
    homeo = drives[..., :6].amax(-1)
    time = tfeat[..., 7]  # blackout flag after a restart
    state = torch.full_like(loud, 0.5)
    inner_s = torch.zeros_like(loud) if inner is None else inner.to(loud.dtype)
    s = torch.stack([dv, loud, touch, prop, chem, homeo, time, state, mem_sim, inner_s], -1)
    return s.clamp(0.0, 1.0)


class Workspace(nn.Module):
    def __init__(self, d: int, n_slots: int, heads: int, embed: int, use_salience: bool = True,
                 ortho_init: bool = False, query_scale: float = 0.1):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(n_slots, d) * 0.1)
        if ortho_init:  # distinct query directions; row norm = query_scale * sqrt(d)
            nn.init.orthogonal_(self.slots)
            with torch.no_grad():
                self.slots.mul_(query_scale * d ** 0.5)
        self.heads = heads
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm_kv = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.out = nn.Linear(n_slots * d, embed)
        self.use_salience = use_salience
        self.last_attn: torch.Tensor | None = None

    def forward(self, tokens: torch.Tensor, sal: torch.Tensor, gain: torch.Tensor | float = 1.0,
                tok_bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens (N, M, d), sal (N, M), gain (N,) -> (embed (N, E), attention (N, slots, M)).

        tok_bias (N, M): an extra additive bias per token (the attention schema's top-down control)."""
        N, M, _ = tokens.shape
        q = self.slots[None].expand(N, -1, -1)
        kv = self.norm_kv(tokens)
        bias = torch.log(1e-2 + sal) if self.use_salience else torch.zeros_like(sal)
        g = gain if isinstance(gain, float) else gain[:, None]
        # Additive float mask per (batch*head, query, key). The attention gain multiplies the bias.
        bias = bias * g
        if tok_bias is not None:
            bias = bias + tok_bias
        mask = bias[:, None, None, :].expand(N, self.heads, q.shape[1], M)
        mask = mask.reshape(N * self.heads, q.shape[1], M)
        slots, w = self.attn(q, kv, kv, attn_mask=mask, need_weights=True, average_attn_weights=True)
        slots = slots + self.ff(slots)
        self.last_attn = w.detach()
        return self.out(F.silu(slots.flatten(1))), w


def slot_similarity(attn: torch.Tensor) -> torch.Tensor:
    """Mean pairwise cosine similarity between the slots' attention maps. attn (..., S, M) -> (...).

    1 = every slot attends to the same tokens in the same proportions (collapse); lower is more diverse."""
    a = F.normalize(attn, dim=-1)
    sim = a @ a.transpose(-1, -2)
    S = attn.shape[-2]
    off = sim.sum((-2, -1)) - sim.diagonal(dim1=-2, dim2=-1).sum(-1)
    return off / max(S * (S - 1), 1)
