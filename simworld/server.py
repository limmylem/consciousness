"""Serve the Python fallback world over the bridge protocol."""

from __future__ import annotations

import argparse
from typing import Any

from bridge.schema import Action, protocol_version, schema_hash
from bridge.transport import serve_world

from .world import World


def make_session() -> Any:
    state: dict[str, World] = {}

    def handle(msg: dict[str, Any]) -> dict[str, Any]:
        from brain.config import PhysiologyCfg, WorldCfg

        t = msg.get("type")
        if t == "hello":
            if msg.get("schema_hash") != schema_hash():
                return {"type": "error", "message": "schema hash mismatch"}
            cfg = msg.get("config") or {}
            w = World(WorldCfg(**cfg.get("world", {})), PhysiologyCfg(**cfg.get("physiology", {})))
            state["w"] = w
            obs = w.reset(int(msg.get("seed", 0)))
            return {"type": "welcome", "protocol_version": protocol_version(),
                    "schema_hash": schema_hash(), "encodings": ["msgpack", "json"],
                    "world": "simworld", "obs": obs}
        cur = state.get("w")
        if cur is None:
            return {"type": "error", "message": "send hello first"}
        w = cur
        if t == "step":
            return {"type": "obs", "obs": w.step(Action.from_dict(msg["action"]))}
        if t == "command":
            return {"type": "ack", "ok": True, "result": w.command(msg["name"], msg.get("args", {}))}
        return {"type": "error", "message": f"unknown message type {t!r}"}

    return handle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    print(f"simworld serving on ws://{a.host}:{a.port}")
    serve_world(make_session, a.host, a.port)


if __name__ == "__main__":
    main()
