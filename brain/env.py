"""The brain's only view of a world. Same interface for simworld in-process, in worker
processes (parallel childhood worlds) and over the bridge."""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from typing import Any, Protocol

from bridge.schema import Action

from .config import Config


class Env(Protocol):
    def reset(self, seed: int) -> dict[str, Any]: ...
    def step(self, action: Action) -> dict[str, Any]: ...
    def command(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]: ...
    def close(self) -> None: ...


class InProcessEnv:
    """simworld running inside the brain process (fast path for tests and childhood mode)."""

    def __init__(self, cfg: Config):
        from simworld.world import make_world

        self.world = make_world(cfg.world, cfg.physiology)

    def reset(self, seed: int) -> dict[str, Any]:
        return self.world.reset(seed)

    def step(self, action: Action) -> dict[str, Any]:
        return self.world.step(action)

    def command(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.world.command(name, args or {})

    def close(self) -> None:
        pass


class BridgeEnv:
    """Any world server speaking bridge/schema.json (e.g. simworld.server)."""

    def __init__(self, cfg: Config, url: str | None = None):
        from bridge.transport import BridgeClient

        self.cfg = cfg
        self.client = BridgeClient(url or cfg.world.url)

    def reset(self, seed: int) -> dict[str, Any]:
        reply = self.client.hello(seed, {"world": self.cfg.world.model_dump(),
                                         "physiology": self.cfg.physiology.model_dump()},
                                  body=self.cfg.world.body.name)
        return reply["obs"]

    def step(self, action: Action) -> dict[str, Any]:
        return self.client.request({"type": "step", "action": action.to_dict()})["obs"]

    def command(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.client.request({"type": "command", "name": name, "args": args or {}})["result"]

    def close(self) -> None:
        self.client.close()


def _world_worker(conn: Any, cfg_json: str, bodies: list[int]) -> None:
    """Runs in a child process: owns the simworld instances of some bodies."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from simworld.world import make_world

    cfg = Config.model_validate_json(cfg_json)
    worlds = {b: make_world(cfg.world, cfg.physiology) for b in bodies}
    while True:
        try:
            cmd, payload = conn.recv()
        except EOFError:
            return
        try:
            if cmd == "close":
                conn.send(None)
                return
            if cmd == "step":
                out: Any = [worlds[b].step(a) for b, a in payload]
            elif cmd == "call":
                b, name, args = payload
                out = getattr(worlds[b], name)(*args)
            elif cmd == "get":
                out = worlds[payload]
            elif cmd == "set":
                b, w = payload
                worlds[b] = w
                out = None
            else:
                raise ValueError(f"unknown command {cmd}")
            conn.send(("ok", out))
        except Exception:  # report to the brain process instead of dying silently
            conn.send(("error", traceback.format_exc()))


class WorldPool:
    """B simworld instances spread over worker processes; `step_all` steps them in parallel.

    Every world keeps its own RNG, so a pool gives exactly the same observations as in-process
    worlds with the same seeds (tested)."""

    def __init__(self, cfg: Config, B: int, workers: int = 0):
        n = workers if workers > 0 else min(B, os.cpu_count() or 1)
        n = max(1, min(n, B))
        ctx = mp.get_context("spawn")  # no fork after torch/threads were started
        self.owner = {b: b % n for b in range(B)}
        self.conns, self.procs = [], []
        for w in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_world_worker, args=(child, cfg.model_dump_json(),
                                                         [b for b in range(B) if b % n == w]),
                            name=f"mind-world-{w}", daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.closed = False

    @property
    def pids(self) -> list[int]:
        return [p.pid for p in self.procs if p.pid is not None]

    def _recv(self, w: int) -> Any:
        try:
            status, out = self.conns[w].recv()
        except (EOFError, ConnectionError) as e:
            raise RuntimeError(f"world worker {w} died (exit code {self.procs[w].exitcode}); a script that "
                               "starts world.parallel='process' needs an `if __name__ == '__main__':` guard") from e
        if status == "error":
            raise RuntimeError(f"world worker {w} failed:\n{out}")
        return out

    def request(self, b: int, cmd: str, payload: Any) -> Any:
        w = self.owner[b]
        self.conns[w].send((cmd, payload))
        return self._recv(w)

    def step_all(self, actions: dict[int, Action]) -> dict[int, dict[str, Any]]:
        per: dict[int, list[tuple[int, Action]]] = {}
        for b, a in actions.items():
            per.setdefault(self.owner[b], []).append((b, a))
        for w, items in per.items():  # send everything first: the workers step concurrently
            self.conns[w].send(("step", items))
        out: dict[int, dict[str, Any]] = {}
        for w, items in per.items():
            for (b, _), o in zip(items, self._recv(w)):
                out[b] = o
        return out

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for c in self.conns:
            try:
                c.send(("close", None))
                c.recv()
            except (EOFError, OSError, BrokenPipeError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


class WorkerEnv:
    """One body's world living in a WorldPool process. `.world` fetches or replaces the whole
    world (pickled), which is how checkpoints stay exact."""

    def __init__(self, pool: WorldPool, b: int):
        self.pool, self.b = pool, b

    def reset(self, seed: int) -> dict[str, Any]:
        return self.pool.request(self.b, "call", (self.b, "reset", (seed,)))

    def step(self, action: Action) -> dict[str, Any]:
        return self.pool.step_all({self.b: action})[self.b]

    def command(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.pool.request(self.b, "call", (self.b, "command", (name, args or {})))

    @property
    def world(self) -> Any:
        return self.pool.request(self.b, "get", self.b)

    @world.setter
    def world(self, w: Any) -> None:
        self.pool.request(self.b, "set", (self.b, w))

    def close(self) -> None:
        self.pool.close()


def has_world(env: Any) -> bool:
    """True if the env's world can be pickled into a checkpoint (in-process or worker process)."""
    return isinstance(env, InProcessEnv | WorkerEnv)


def step_all(envs: list[Env], actions: list[Action]) -> list[dict[str, Any]]:
    """Step every body's world; worlds in a WorldPool step in parallel."""
    if envs and all(isinstance(e, WorkerEnv) for e in envs):
        pool = envs[0].pool  # type: ignore[attr-defined]
        if all(e.pool is pool for e in envs):  # type: ignore[attr-defined]
            out = pool.step_all({e.b: a for e, a in zip(envs, actions)})  # type: ignore[attr-defined]
            return [out[e.b] for e in envs]  # type: ignore[attr-defined]
    return [e.step(a) for e, a in zip(envs, actions)]


def make_env(cfg: Config) -> Env:
    if cfg.world.backend == "sim":
        return InProcessEnv(cfg)
    return BridgeEnv(cfg)


def make_envs(cfg: Config, B: int) -> list[Env]:
    """The bodies' worlds: in-process, in worker processes (world.parallel='process'), or bridge."""
    if cfg.world.backend == "sim" and cfg.world.parallel == "process" and B > 1:
        pool = WorldPool(cfg, B, cfg.world.workers)
        return [WorkerEnv(pool, b) for b in range(B)]
    return [make_env(cfg) for _ in range(B)]
