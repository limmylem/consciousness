"""The brain's only view of a world. Same interface for simworld in-process and the bridge."""

from __future__ import annotations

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
        from simworld.world import World

        self.world = World(cfg.world, cfg.physiology)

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
                                         "physiology": self.cfg.physiology.model_dump()})
        return reply["obs"]

    def step(self, action: Action) -> dict[str, Any]:
        return self.client.request({"type": "step", "action": action.to_dict()})["obs"]

    def command(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.client.request({"type": "command", "name": name, "args": args or {}})["result"]

    def close(self) -> None:
        self.client.close()


def make_env(cfg: Config) -> Env:
    if cfg.world.backend == "sim":
        return InProcessEnv(cfg)
    return BridgeEnv(cfg)
