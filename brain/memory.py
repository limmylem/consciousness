"""Episodic memory: a replay buffer of experience per body stream, with prioritised sampling.

Row t holds: obs_t, action a_t taken from it, reward r_{t+1} and terminal flag of the step it led to,
is_first_t (first step of a body's life), drives, time features, both clocks, surprise and a
priority = emotional intensity (|reward|, pain, arousal) + surprise.
When a body dies, the dead observation is stored as an extra row so the world model can learn
what death looks like (no continuation after it).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from bridge.schema import BodySpec, load_body

_A = load_body("stage_a")
VEC_FIELDS = _A.vec_fields()  # Stage A: audio_spec, audio_dir, touch, proprio, chem, intero, time
N_ACT = _A.n_act  # Stage A: 7 continuous + one-hot vocal (13) + sleep


def encode_action(cont: np.ndarray, vocal: np.ndarray, sleep: np.ndarray, n_vocal: int = 13) -> np.ndarray:
    """(n, n_cont) continuous, (n,) voice token, (n,) sleep -> (n, n_cont + n_vocal + 1)."""
    n, nc = cont.shape
    out = np.zeros((n, nc + n_vocal + 1), np.float32)
    out[:, :nc] = cont
    out[np.arange(n), nc + vocal.astype(np.int64)] = 1.0
    out[:, nc + n_vocal] = sleep
    return out


class Replay:
    def __init__(self, B: int, capacity: int, image_size: int, n_drives: int, n_tfeat: int,
                 rng: np.random.Generator, alpha: float = 0.6, prioritised: bool = True,
                 extra: dict[str, tuple[int, ...]] | None = None, chunk: int = 2048,
                 spec: BodySpec = _A):
        self.B = B
        self.T = max(capacity // B, 64)
        self.rng = rng
        self.alpha = alpha
        self.prioritised = prioritised
        S = image_size
        T = self.T
        self.data: dict[str, np.ndarray] = {
            "vision": np.zeros((B, T, *spec.shapes(S)["vision"]), np.uint8),
            **{k: np.zeros((B, T, *shp), np.float32) for k, shp in spec.vec_fields().items()},
            "action": np.zeros((B, T, spec.n_act), np.float32),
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
        # incremental persistence: the ring is cut into chunks; only chunks written since the last
        # checkpoint are saved again (see save_incremental)
        self.chunk = max(1, min(chunk, T))
        self.n_chunks = -(-T // self.chunk)
        self.dirty = np.zeros((B, self.n_chunks), bool)
        self.stored: dict[str, str] = {}  # "b,c" -> file name in the chunk store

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
        self.dirty[b, i // self.chunk] = True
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
        self.dirty[:] = True
        self.stored = {}

    # ------------------------------------------------------------------ incremental persistence
    def _filled_chunks(self, b: int) -> int:
        return -(-int(self.size[b]) // self.chunk)

    def save_incremental(self, ckpt_dir: Path, store: Path) -> dict[str, int]:
        """Write the chunks changed since the last save into `store` (a run-level directory of
        immutable files) and a manifest + priorities into `ckpt_dir`.

        Chunk files are never overwritten (a new name per save), so an older checkpoint stays
        valid until checkpoint.gc_store removes files no retained checkpoint refers to.
        Priorities change after rows are written (sleep pruning), so they are saved whole.
        """
        store.mkdir(parents=True, exist_ok=True)
        tag = f"{time.time_ns():x}"
        written = 0
        for b in range(self.B):
            for c in range(self._filled_chunks(b)):
                key = f"{b},{c}"
                if not self.dirty[b, c] and key in self.stored and (store / self.stored[key]).exists():
                    continue
                lo, hi = c * self.chunk, min((c + 1) * self.chunk, self.T)
                name = f"b{b}_c{c}_{tag}.npz"
                tmp = store / f".tmp-{name}"
                with open(tmp, "wb") as f:
                    np.savez_compressed(f, **{k: v[b, lo:hi] for k, v in self.data.items() if k != "priority"})  # type: ignore[arg-type]
                os.replace(tmp, store / name)
                self.stored[key] = name
                self.dirty[b, c] = False
                written += 1
        with open(ckpt_dir / "replay_meta.npz", "wb") as f:
            np.savez_compressed(f, priority=self.data["priority"], ptr=self.ptr, size=self.size,
                                total=np.array(self.total_added))
        (ckpt_dir / "replay_manifest.json").write_text(json.dumps(
            {"B": self.B, "T": self.T, "chunk": self.chunk, "files": dict(self.stored)}))
        return {"chunks_written": written, "chunks_total": len(self.stored)}

    def load_incremental(self, ckpt_dir: Path, store: Path) -> None:
        man = json.loads((ckpt_dir / "replay_manifest.json").read_text())
        if (man["B"], man["T"], man["chunk"]) != (self.B, self.T, self.chunk):
            raise ValueError(f"replay shape in checkpoint {man['B']}x{man['T']}/{man['chunk']} does not match "
                             f"this brain's {self.B}x{self.T}/{self.chunk}")
        z = np.load(ckpt_dir / "replay_meta.npz")
        self.ptr, self.size, self.total_added = z["ptr"].copy(), z["size"].copy(), int(z["total"])
        self.data["priority"][:] = z["priority"]
        self.stored = {}
        self.dirty[:] = False
        for key, name in man["files"].items():
            b, c = (int(x) for x in key.split(","))
            lo = c * self.chunk
            with np.load(store / name) as cz:
                for k in self.data:
                    if k in cz:  # fields added later keep their zero default
                        self.data[k][b, lo: lo + len(cz[k])] = cz[k]
            self.stored[key] = name
