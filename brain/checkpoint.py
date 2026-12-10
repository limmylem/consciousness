"""Checkpoint a whole life (weights, replay, drives, clocks, rng, world) and resume or fork it."""

from __future__ import annotations

import json
import pickle
import shutil
import time
from pathlib import Path
from typing import Any

LATEST = "LATEST"


def ckpt_root(run_dir: Path) -> Path:
    return run_dir / "ckpt"


def save(run_dir: Path, step: int, state: dict[str, Any], agent: Any, envs: list[Any] | None,
         keep: int = 5) -> Path:
    root = ckpt_root(run_dir)
    d = root / f"{step:012d}"
    tmp = root / f".tmp-{step:012d}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    state = dict(state, saved_real_t=time.time(), step=step)
    (tmp / "state.json").write_text(json.dumps(state, default=float))
    agent.save(tmp)
    if envs is not None:  # only in-process worlds can be checkpointed exactly
        with open(tmp / "worlds.pkl", "wb") as f:
            pickle.dump([e.world for e in envs], f)
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)  # atomic: a checkpoint is either complete or absent
    (root / LATEST).write_text(d.name)
    old = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    for p in old[:-keep]:
        shutil.rmtree(p)
    return d


def latest(run_dir: Path) -> Path | None:
    f = ckpt_root(run_dir) / LATEST
    if not f.exists():
        return None
    d = ckpt_root(run_dir) / f.read_text().strip()
    return d if d.exists() else None


def load_state(d: Path) -> dict[str, Any]:
    return json.loads((d / "state.json").read_text())


def load_worlds(d: Path) -> list[Any] | None:
    p = d / "worlds.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def fork(src_run: Path, dst_run: Path) -> Path:
    """Copy the latest checkpoint of src into a new run; the new life records its parent."""
    d = latest(src_run)
    if d is None:
        raise FileNotFoundError(f"no checkpoint in {src_run}")
    dst = ckpt_root(dst_run) / d.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(d, dst)
    (ckpt_root(dst_run) / LATEST).write_text(d.name)
    (dst_run / "PARENT").write_text(f"{src_run.name}:{d.name}")
    return dst
