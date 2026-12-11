"""Retrieval over past latent states, and semantic concepts by clustering them.

The index stores world-model feature vectors every few steps with their clocks, circadian
phase, drives and valence. Queries: by similarity (cosine), by recency, or by time of day.
A recalled episode becomes one workspace token. Concepts are online k-means prototypes over
the stored latents (places, objects, people emerge as clusters if they are distinct in the
latent space); they are re-clustered during sleep.
"""

from __future__ import annotations

import numpy as np


class LatentIndex:
    def __init__(self, capacity: int, dim: int, rng: np.random.Generator):
        self.cap, self.dim, self.rng = capacity, dim, rng
        self.keys = np.zeros((capacity, dim), np.float32)
        self.unit = np.zeros((capacity, dim), np.float32)
        self.meta = np.zeros((capacity, 6), np.float64)  # body, step, world_t, real_t, phase, valence
        self.drives = np.zeros((capacity, 10), np.float32)
        self.n = 0
        self.ptr = 0

    def add(self, key: np.ndarray, body: int, step: int, world_t: float, real_t: float, phase: float,
            valence: float, drives: np.ndarray) -> None:
        i = self.ptr
        self.keys[i] = key
        self.unit[i] = key / (np.linalg.norm(key) + 1e-6)
        self.meta[i] = (body, step, world_t, real_t, phase, valence)
        self.drives[i] = drives
        self.ptr = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def similar(self, q: np.ndarray, k: int, min_age_steps: int, now_step: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """q (B, dim) -> recalled (B, dim) similarity-weighted mean, max sim (B,), indices (B, k)."""
        B = q.shape[0]
        if self.n == 0:
            return np.zeros((B, self.dim), np.float32), np.zeros(B, np.float32), np.zeros((B, 0), int)
        qu = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-6)
        sims = qu @ self.unit[: self.n].T  # (B, n)
        old = (now_step - self.meta[: self.n, 1]) >= min_age_steps
        sims = np.where(old[None, :], sims, -2.0)
        k = min(k, self.n)
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(sims, idx, 1)
        w = np.exp(5.0 * s) * (s > -1.5)
        w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
        rec = (w[..., None] * self.keys[idx]).sum(1).astype(np.float32)
        smax = np.clip(s.max(1), 0, 1).astype(np.float32)
        return rec, smax, idx

    def recent(self, k: int) -> np.ndarray:
        order = np.argsort(-self.meta[: self.n, 1])
        return order[:k]

    def at_phase(self, phase: float, k: int) -> np.ndarray:
        """Memories from a similar time of day (circular distance on the circadian phase)."""
        d = np.abs(np.angle(np.exp(1j * (self.meta[: self.n, 4] - phase))))
        return np.argsort(d)[:k]

    def sample(self, k: int, by_valence: bool = True) -> np.ndarray:
        if self.n == 0:
            return np.zeros(0, int)
        p = np.abs(self.meta[: self.n, 5]) + 0.1 if by_valence else np.ones(self.n)
        return self.rng.choice(self.n, size=min(k, self.n), p=p / p.sum())

    def state_dict(self) -> dict:
        return {"keys": self.keys[: self.n].copy(), "meta": self.meta[: self.n].copy(),
                "drives": self.drives[: self.n].copy(), "ptr": self.ptr}

    def load_state_dict(self, d: dict) -> None:
        keys, meta, drives = d["keys"], d["meta"], d["drives"]
        n, ptr = len(keys), int(d["ptr"])
        same_layout = (n < self.cap and ptr == n) or n == self.cap
        if not same_layout:
            # saved with another capacity (e.g. an evaluation copy of a life's memory): put the entries
            # in the order they were written (the ring starts at ptr) and keep the newest that fit
            order = np.roll(np.arange(n), -(ptr % n) if n else 0)[-self.cap:]
            keys, meta, drives = keys[order], meta[order], drives[order]
            n, ptr = len(order), len(order)
        self.keys[:n], self.meta[:n], self.drives[:n] = keys, meta, drives
        self.unit[:n] = self.keys[:n] / (np.linalg.norm(self.keys[:n], axis=1, keepdims=True) + 1e-6)
        self.n, self.ptr = n, ptr % self.cap


class Concepts:
    def __init__(self, k: int, dim: int, rng: np.random.Generator):
        self.k, self.rng = k, rng
        self.centroids = np.zeros((k, dim), np.float32)
        self.counts = np.zeros(k, np.int64)
        self.ready = False

    def assign(self, x: np.ndarray) -> np.ndarray:
        if not self.ready:
            return np.full(len(x), -1)
        d = ((x[:, None, :] - self.centroids[None]) ** 2).sum(-1)
        return d.argmin(1)

    def observe(self, x: np.ndarray, lr: float = 0.01) -> np.ndarray:
        """Online k-means step; returns concept ids."""
        c = self.assign(x)
        for i, ci in enumerate(c):
            if ci >= 0:
                self.centroids[ci] += lr * (x[i] - self.centroids[ci])
                self.counts[ci] += 1
        return c

    def recluster(self, data: np.ndarray, iters: int = 10) -> float:
        """Lloyd iterations over the memory index (done during sleep). Returns inertia."""
        if len(data) < self.k:
            return float("nan")
        if not self.ready:
            self.centroids = data[self.rng.choice(len(data), self.k, replace=False)].copy()
            self.ready = True
        for _ in range(iters):
            d = ((data[:, None, :] - self.centroids[None]) ** 2).sum(-1)
            a = d.argmin(1)
            for j in range(self.k):
                m = a == j
                if m.any():
                    self.centroids[j] = data[m].mean(0)
                else:  # re-seed an empty concept
                    self.centroids[j] = data[self.rng.integers(len(data))]
        self.counts = np.bincount(a, minlength=self.k)
        return float(d.min(1).mean())

    def state_dict(self) -> dict:
        return {"centroids": self.centroids, "counts": self.counts, "ready": self.ready}

    def load_state_dict(self, d: dict) -> None:
        self.centroids, self.counts, self.ready = d["centroids"], d["counts"], bool(d["ready"])
