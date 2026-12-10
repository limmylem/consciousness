"""Episodic memory: a replay buffer of experience per body stream, with prioritised sampling.

Row t holds: obs_t, action a_t taken from it, reward r_{t+1} and terminal flag of the step it led to,
is_first_t (first step of a body's life), drives, time features, both clocks, surprise and a
priority = emotional intensity (|reward|, pain, arousal) + surprise.
When a body dies, the dead observation is stored as an extra row so the world model can learn
what death looks like (no continuation after it).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

VEC_FIELDS = {"audio_spec": (4, 16), "audio_dir": (3,), "touch": (7,), "proprio": (12,), "chem": (7,),
              "intero": (6,), "time": (2,)}
N_ACT = 7 + 13 + 1  # continuous + one-hot vocal + sleep


def encode_action(cont: np.ndarray, vocal: np.ndarray, sleep: np.ndarray) -> np.ndarray:
    n = cont.shape[0]
    out = np.zeros((n, N_ACT), np.float32)
    out[:, :7] = cont
    out[np.arange(n), 7 + vocal.astype(np.int64)] = 1.0
    out[:, 20] = sleep
    return out


class Replay:
    def __init__(self, B: int, capacity: int, image_size: int, n_drives: int, n_tfeat: int,
                 rng: np.random.Generator, alpha: float = 0.6, prioritised: bool = True,
                 extra: dict[str, tuple[int, ...]] | None = None):
        self.B = B
        self.T = max(capacity // B, 64)
        self.rng = rng
        self.alpha = alpha
        self.prioritised = prioritised
        S = image_size
        T = self.T
        self.data: dict[str, np.ndarray] = {
            "vision": np.zeros((B, T, S, S, 3), np.uint8),
            **{k: np.zeros((B, T, *shp), np.float32) for k, shp in VEC_FIELDS.items()},
            "action": np.zeros((B, T, N_ACT), np.float32),
            "reward": np.zeros((B, T), np.float32),
            "terminal": np.zeros((B, T), bool),
            "is_first": np.zeros((B, T), bool),
            "drives": np.zeros((B, T, n_drives), np.float32),
            "tfeat": np.zeros((B, T, n_tfeat), np.float32),
            "world_t": np.zeros((B, T), np.float64),
            "real_t": np.zeros((B, T), np.float64),
            "surprise": np.zeros((B, T), np.float32),
            "priority": np.zeros((B, T), np.float32),
            **{k: np.zeros((B, T, *shp), np.float32) for k, shp in (extra or {}).items()},
        }
        self.exclude_key: str | None = None  # rows with this field > 0.5 never start a window
        self.ptr = np.zeros(B, np.int64)
        self.size = np.zeros(B, np.int64)
        self.total_added = 0

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in self.data.values()))

    def __len__(self) -> int:
        return int(self.size.sum())

    def add(self, b: int, row: dict[str, np.ndarray | float | bool]) -> int:
        i = int(self.ptr[b])
        for k, v in row.items():
            self.data[k][b, i] = v
        self.ptr[b] = (i + 1) % self.T
        self.size[b] = min(self.size[b] + 1, self.T)
        self.total_added += 1
        return i

    def _valid_starts(self, b: int, L: int) -> np.ndarray:
        n = int(self.size[b])
        if n < L:
            return np.zeros(0, np.int64)
        if n < self.T:
            return np.arange(0, n - L + 1)
        # ring is full: any start whose window does not cross the write head
        starts = (self.ptr[b] + np.arange(0, self.T - L + 1)) % self.T
        return starts

    def can_sample(self, L: int) -> bool:
        return any(self.size[b] >= L for b in range(self.B))

    def sample(self, n: int, L: int) -> dict[str, np.ndarray]:
        cands = [(b, s) for b in range(self.B) for s in [self._valid_starts(b, L)] if len(s)]
        bs = np.concatenate([np.full(len(s), b) for b, s in cands])
        ss = np.concatenate([s for _, s in cands])
        allowed = np.ones(len(bs), np.float64)
        if self.exclude_key is not None and self.exclude_key in self.data:
            allowed = (self.data[self.exclude_key][bs, ss] < 0.5).astype(np.float64)
            if allowed.sum() == 0:  # nothing usable: fall back rather than crash
                allowed[:] = 1.0
        if self.prioritised:
            p = (self.data["priority"][bs, ss] + 1e-3) ** self.alpha * allowed
            p /= p.sum()
            pick = self.rng.choice(len(bs), size=n, p=p)
        else:
            pick = self.rng.choice(len(bs), size=n, p=allowed / allowed.sum())
        b_idx = bs[pick]
        t_idx = (ss[pick][:, None] + np.arange(L)[None, :]) % self.T
        out = {k: v[b_idx[:, None], t_idx] for k, v in self.data.items()}
        out["is_first"] = out["is_first"].copy()
        out["is_first"][:, 0] = True  # every sampled window starts from a fresh state
        out["_body"] = b_idx
        out["_t"] = t_idx
        return out

    def prune(self, fraction: float) -> int:
        """Forget: zero the priority of the least important memories (they stop being replayed)."""
        pr = self.data["priority"]
        filled = np.zeros_like(pr, dtype=bool)
        for b in range(self.B):
            filled[b, : self.size[b]] = True
        vals = pr[filled]
        if len(vals) == 0:
            return 0
        thr = np.quantile(vals, fraction)
        mask = filled & (pr <= thr) & (pr > 0)
        pr[mask] = 0.0
        return int(mask.sum())

    def save(self, path: Path) -> None:
        arrays: dict[str, np.ndarray] = {f"d_{k}": v for k, v in self.data.items()}
        arrays.update(ptr=self.ptr, size=self.size, total=np.array(self.total_added))
        np.savez_compressed(path, **arrays)  # type: ignore[arg-type]

    def load(self, path: Path) -> None:
        z = np.load(path)
        self.ptr, self.size, self.total_added = z["ptr"], z["size"], int(z["total"])
        for k in self.data:
            if f"d_{k}" in z:  # fields added later (e.g. vision flags) keep their zero default
                self.data[k] = z[f"d_{k}"]
