"""Checkpoint a whole life (weights, optimisers, replay, drives, clocks, rng, world) and resume or fork it.

Layout of a run directory:

    <run>/ckpt/<step:012d>/        one checkpoint, written to .tmp-* first and renamed (atomic)
        state.json                 drives, clocks, brainstem, rng, metadata (run id, seed, git commit)
        brain.pt                   weights, optimiser state, per-step learner state, torch/numpy rng
        replay_manifest.json       which chunk files of the replay store make up this checkpoint
        replay_meta.npz            replay priorities and write pointers
        worlds.pkl                 in-process worlds (exact), transient.pkl (last obs, rng, ...)
        MILESTONE                  present on milestone checkpoints, which are never pruned
    <run>/ckpt/replay_store/       immutable compressed replay chunks shared by checkpoints
    <run>/ckpt/LATEST              name of the newest complete checkpoint

A `Mirror` copies each finished checkpoint (and the life log) to a second directory in a
background thread, e.g. Google Drive on Colab; `restore_from_mirror` brings it back after the
machine was reset.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

LATEST = "LATEST"
STORE = "replay_store"
MILESTONE = "MILESTONE"


def ckpt_root(run_dir: Path) -> Path:
    return run_dir / "ckpt"


def write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.write_text(text)
    os.replace(tmp, path)


def git_commit(repo: Path | None = None) -> str:
    """The code version a checkpoint was made with ('unknown' outside a git checkout)."""
    repo = repo or Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                             timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                               capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if not sha:
        return "unknown"
    return sha + ("+dirty" if dirty else "")


def _checkpoints(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())


def is_milestone(d: Path) -> bool:
    return (d / MILESTONE).exists()


def milestones(run_dir: Path) -> list[Path]:
    return [d for d in _checkpoints(ckpt_root(run_dir)) if is_milestone(d)]


def prune(root: Path, keep: int) -> list[Path]:
    """Keep the newest `keep` regular checkpoints; milestones are never removed."""
    regular = [d for d in _checkpoints(root) if not is_milestone(d)]
    gone = regular[: max(len(regular) - max(keep, 1), 0)]
    for d in gone:
        shutil.rmtree(d, ignore_errors=True)
    return gone


def referenced_chunks(root: Path) -> set[str]:
    names: set[str] = set()
    for d in _checkpoints(root):
        m = d / "replay_manifest.json"
        if m.exists():
            names.update(json.loads(m.read_text())["files"].values())
    return names


def gc_store(root: Path) -> int:
    """Delete replay chunks that no retained checkpoint refers to. Returns the number removed."""
    store = root / STORE
    if not store.exists():
        return 0
    keep = referenced_chunks(root)
    n = 0
    for f in store.iterdir():
        if f.name not in keep:
            f.unlink(missing_ok=True)
            n += 1
    return n


def save(run_dir: Path, step: int, state: dict[str, Any], agent: Any, envs: list[Any] | None,
         keep: int = 5, transient: dict[str, Any] | None = None, milestone: str | None = None) -> Path:
    root = ckpt_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    for stale in root.glob(".tmp-*"):  # left over from a crash mid-save
        shutil.rmtree(stale, ignore_errors=True) if stale.is_dir() else stale.unlink(missing_ok=True)
    d = root / f"{step:012d}"
    tmp = root / f".tmp-{step:012d}"
    tmp.mkdir(parents=True)
    state = dict(state, saved_real_t=time.time(), step=step)
    (tmp / "state.json").write_text(json.dumps(state, default=float))
    agent.save(tmp, store=root / STORE)
    if envs is not None:  # only in-process worlds can be checkpointed exactly
        with open(tmp / "worlds.pkl", "wb") as f:
            pickle.dump([e.world for e in envs], f)
    if transient is not None:
        with open(tmp / "transient.pkl", "wb") as f:
            pickle.dump(transient, f)
    if milestone:
        (tmp / MILESTONE).write_text(milestone)
    if d.exists():  # same step saved twice (e.g. a stop right after a periodic save)
        if is_milestone(d) and not milestone:
            (tmp / MILESTONE).write_text((d / MILESTONE).read_text())
        shutil.rmtree(d)
    tmp.rename(d)  # atomic: a checkpoint is either complete or absent
    write_text_atomic(root / LATEST, d.name)
    prune(root, keep)
    gc_store(root)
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


def load_transient(d: Path) -> dict[str, Any]:
    p = d / "transient.pkl"
    if not p.exists():
        return {}
    with open(p, "rb") as f:
        return pickle.load(f)


def _copy_checkpoint(d: Path, dst_root: Path) -> Path:
    """Copy one checkpoint and the replay chunks it uses into another ckpt root (atomically)."""
    dst_store = dst_root / STORE
    dst_store.mkdir(parents=True, exist_ok=True)
    m = d / "replay_manifest.json"
    if m.exists():
        for name in json.loads(m.read_text())["files"].values():
            if not (dst_store / name).exists():  # chunk files are immutable: copy once
                tmp = dst_store / f".tmp-{name}"
                shutil.copyfile(d.parent / STORE / name, tmp)
                os.replace(tmp, dst_store / name)
    tmp = dst_root / f".tmp-{d.name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(d, tmp)
    dst = dst_root / d.name
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)
    write_text_atomic(dst_root / LATEST, d.name)
    return dst


def list_checkpoints(run_dir: Path) -> list[dict[str, Any]]:
    out = []
    for d in _checkpoints(ckpt_root(run_dir)):
        st = d / "state.json"
        out.append({"name": d.name, "step": int(d.name), "milestone": (d / MILESTONE).read_text() if is_milestone(d)
                    else None, "saved_real_t": st.stat().st_mtime if st.exists() else None})
    return out


def fork(src_run: Path, dst_run: Path, name: str | None = None) -> Path:
    """Copy a checkpoint of src (the latest, or the one named) into a new run; the new life
    records its parent."""
    d = latest(src_run) if name is None else ckpt_root(src_run) / name
    if d is None or not d.is_dir() or not d.name.isdigit():
        raise FileNotFoundError(f"no checkpoint {name or ''} in {src_run}")
    ckpt_root(dst_run).mkdir(parents=True, exist_ok=True)
    dst = _copy_checkpoint(d, ckpt_root(dst_run))
    (dst_run / "PARENT").write_text(f"{src_run.name}:{d.name}")
    return dst


def backup_sqlite(src: Path, dst: Path) -> None:
    """Consistent copy of a live SQLite database (WAL mode allows a concurrent reader)."""
    tmp = dst.with_name(f".tmp-{dst.name}")
    tmp.unlink(missing_ok=True)
    s, t = sqlite3.connect(src), sqlite3.connect(tmp)
    try:
        s.backup(t)
    finally:
        s.close()
        t.close()
    os.replace(tmp, dst)


class Mirror:
    """Copies finished checkpoints of one run to a second directory (e.g. Google Drive).

    The copy runs in a background thread so the life does not stall on a slow network disk.
    If the previous copy is still running when a new checkpoint is ready, the new one is skipped
    (the next one will be mirrored); `wait()` blocks until the current copy is done.
    """

    def __init__(self, local_run: Path, mirror_run: Path, keep: int, log_every_min: float = 15.0):
        self.local_run, self.mirror_run, self.keep = local_run, mirror_run, keep
        self.log_every_s = log_every_min * 60.0
        self.thread: threading.Thread | None = None
        self.last_ok: str | None = None
        self.last_ok_t: float | None = None
        self.last_seconds = 0.0
        self.last_error: str | None = None
        self.skipped = 0
        self.copies = 0
        self._last_log_t = 0.0

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def submit(self, d: Path, force_log: bool = False) -> bool:
        if self.busy:
            self.skipped += 1
            return False
        self.thread = threading.Thread(target=self._copy, args=(d, force_log), name="mind-mirror", daemon=True)
        self.thread.start()
        return True

    def wait(self, timeout: float | None = None) -> bool:
        if self.thread is not None:
            self.thread.join(timeout)
        return not self.busy

    def _copy(self, d: Path, force_log: bool) -> None:
        t0 = time.time()
        try:
            root = ckpt_root(self.mirror_run)
            root.mkdir(parents=True, exist_ok=True)
            _copy_checkpoint(d, root)
            prune(root, self.keep)
            gc_store(root)
            for name in ("PARENT",):
                if (self.local_run / name).exists():
                    shutil.copyfile(self.local_run / name, self.mirror_run / name)
            db = self.local_run / "life.sqlite"
            if db.exists() and (force_log or time.time() - self._last_log_t >= self.log_every_s):
                backup_sqlite(db, self.mirror_run / "life.sqlite")
                self._last_log_t = time.time()
            self.last_ok, self.last_ok_t, self.last_error = d.name, time.time(), None
            self.copies += 1
        except Exception as e:  # never kill the life because the mirror disk misbehaves
            self.last_error = f"{type(e).__name__}: {e}"
        self.last_seconds = time.time() - t0

    def stats(self) -> dict[str, float]:
        age = time.time() - self.last_ok_t if self.last_ok_t else -1.0
        return {"ckpt/mirror_age_s": age, "ckpt/mirror_seconds": self.last_seconds,
                "ckpt/mirror_skipped": float(self.skipped), "ckpt/mirror_error": float(self.last_error is not None)}


def _step_of(d: Path | None) -> int:
    return int(d.name) if d is not None else -1


def restore_from_mirror(local_run: Path, mirror_run: Path) -> bool:
    """If the mirror holds a newer checkpoint than the local run (e.g. a fresh Colab VM), copy it
    back, with its replay chunks, the life log and PARENT. Returns True if anything was copied."""
    m = latest(mirror_run)
    if m is None or _step_of(m) <= _step_of(latest(local_run)):
        return False
    ckpt_root(local_run).mkdir(parents=True, exist_ok=True)
    _copy_checkpoint(m, ckpt_root(local_run))
    for name in ("life.sqlite", "PARENT"):
        if (mirror_run / name).exists() and not (local_run / name).exists():
            shutil.copyfile(mirror_run / name, local_run / name)
    return True


def resolve_run(run: str | None, runs_dir: Path | str = "runs") -> str | None:
    """`latest` (or None) becomes the newest checkpointed run in `runs_dir`; any other id is returned as is."""
    if run in (None, "latest"):
        found = latest_run(Path(runs_dir))
        if run == "latest" and found is None:
            raise SystemExit(f"no checkpointed run in {runs_dir}")
        return found if run == "latest" else None
    return run


def latest_run(*runs_dirs: Path) -> str | None:
    """Id of the run whose newest checkpoint was written most recently, across directories."""
    best: tuple[float, str] | None = None
    for rd in runs_dirs:
        if not rd.exists():
            continue
        for run in rd.iterdir():
            f = ckpt_root(run) / LATEST
            if f.exists() and (best is None or f.stat().st_mtime > best[0]):
                best = (f.stat().st_mtime, run.name)
    return best[1] if best else None
