"""Serve the Python fallback world over the bridge protocol."""

from __future__ import annotations

import argparse
from typing import Any

from bridge.schema import DEFAULT_BODY, Action, body_hash, body_names, compat_versions, protocol_version, schema_hash
from bridge.transport import serve_world

from .world import World, make_world


def make_session() -> Any:
    state: dict[str, World] = {}

    def handle(msg: dict[str, Any]) -> dict[str, Any]:
        from brain.config import PhysiologyCfg, WorldCfg

        t = msg.get("type")
        if t == "hello":
            pv = msg.get("protocol_version")
            if pv == protocol_version():
                if msg.get("schema_hash") != schema_hash():
                    return {"type": "error", "message": "schema hash mismatch"}
                body = msg.get("body", DEFAULT_BODY)
                if body not in body_names():
                    return {"type": "error", "message": f"unknown body {body!r}"}
                if msg.get("body_hash") != body_hash(body):
                    return {"type": "error", "message": f"body spec hash mismatch for {body!r}"}
                reply_hash = schema_hash()
            elif pv in compat_versions():  # an older client: it gets the body that protocol had
                if msg.get("schema_hash") != compat_versions()[pv]["schema_hash"]:
                    return {"type": "error", "message": "schema hash mismatch"}
                body, reply_hash = compat_versions()[pv]["body"], compat_versions()[pv]["schema_hash"]
            else:
                return {"type": "error", "message": f"unsupported protocol version {pv!r}"}
            cfg = msg.get("config") or {}
            wcfg = WorldCfg(**cfg.get("world", {}))
            if wcfg.body.name != body:
                wcfg = wcfg.model_copy(update={"body": wcfg.body.model_copy(update={"name": body})})
            w = make_world(wcfg, PhysiologyCfg(**cfg.get("physiology", {})))
            state["w"] = w
            obs = w.reset(int(msg.get("seed", 0)))
            reply = {"type": "welcome", "protocol_version": pv, "schema_hash": reply_hash,
                     "encodings": ["msgpack", "json"], "world": "simworld", "obs": obs}
            if pv == protocol_version():
                reply |= {"body": body, "body_hash": body_hash(body)}
            return reply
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
