"""Websocket transport for the bridge. Synchronous on purpose: the loop is lock-step."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from websockets.sync.client import connect
from websockets.sync.server import ServerConnection, serve

from .codec import decode, encode
from .schema import protocol_version, schema_hash


class BridgeError(RuntimeError):
    pass


class BridgeClient:
    """Brain side. Connects to a world server and exchanges messages."""

    def __init__(self, url: str, timeout: float = 30.0):
        self.ws = connect(url, max_size=2**24, open_timeout=timeout)
        self.timeout = timeout
        self.text = True  # JSON until the world says it understands msgpack

    def request(self, msg: dict[str, Any]) -> dict[str, Any]:
        self.ws.send(encode(msg, text=self.text))
        reply = decode(self.ws.recv(timeout=self.timeout))
        if reply.get("type") == "error":
            raise BridgeError(reply.get("message", "unknown world error"))
        return reply

    def hello(self, seed: int, config: dict[str, Any]) -> dict[str, Any]:
        reply = self.request({"type": "hello", "protocol_version": protocol_version(),
                              "schema_hash": schema_hash(), "seed": seed, "config": config})
        if reply.get("protocol_version") != protocol_version():
            raise BridgeError(f"protocol mismatch: world {reply.get('protocol_version')}")
        if reply.get("schema_hash") != schema_hash():
            raise BridgeError(f"schema mismatch: world {reply.get('schema_hash')} != {schema_hash()}")
        self.text = "msgpack" not in reply.get("encodings", ["json"])
        return reply

    def close(self) -> None:
        try:
            self.ws.send(encode({"type": "bye"}, text=self.text))
        finally:
            self.ws.close()


Handler = Callable[[dict[str, Any]], dict[str, Any]]


def serve_world(make_session: Callable[[], Handler], host: str = "127.0.0.1", port: int = 8770,
                ready: Callable[[Any], None] | None = None) -> None:
    """Serve forever. `make_session()` returns a message handler per connection."""

    def on_conn(ws: ServerConnection) -> None:
        handle = make_session()
        for frame in ws:
            text = isinstance(frame, str)
            msg = decode(frame)
            if msg.get("type") == "bye":
                break
            try:
                reply = handle(msg)
            except Exception as e:  # report errors to the brain instead of dying
                reply = {"type": "error", "message": f"{type(e).__name__}: {e}"}
            ws.send(encode(reply, text=text))

    with serve(on_conn, host, port, max_size=2**24) as server:
        if ready is not None:
            ready(server)
        server.serve_forever()
