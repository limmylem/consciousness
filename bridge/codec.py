"""Message codec. Binary frames are msgpack, text frames are JSON (any non-Python world).

Numpy arrays are encoded as {"__nd__": 1, "dtype": str, "shape": [...], "data": bytes|base64}.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import msgpack
import numpy as np


def _pack_nd(a: np.ndarray, text: bool) -> dict[str, Any]:
    a = np.ascontiguousarray(a)
    data: Any = a.tobytes()
    if text:
        data = base64.b64encode(data).decode("ascii")
    return {"__nd__": 1, "dtype": a.dtype.str, "shape": list(a.shape), "data": data}


def _to_wire(x: Any, text: bool) -> Any:
    if isinstance(x, np.ndarray):
        return _pack_nd(x, text)
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _to_wire(v, text) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_to_wire(v, text) for v in x]
    return x


def _from_wire(x: Any) -> Any:
    if isinstance(x, dict):
        if x.get("__nd__") == 1:
            raw = x["data"]
            if isinstance(raw, str):
                raw = base64.b64decode(raw)
            return np.frombuffer(raw, dtype=np.dtype(x["dtype"])).reshape(x["shape"]).copy()
        return {k: _from_wire(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_from_wire(v) for v in x]
    return x


def encode(msg: dict[str, Any], text: bool = False) -> bytes | str:
    wire = _to_wire(msg, text)
    if text:
        return json.dumps(wire)
    return msgpack.packb(wire, use_bin_type=True)


def decode(frame: bytes | str) -> dict[str, Any]:
    wire = json.loads(frame) if isinstance(frame, str) else msgpack.unpackb(frame, raw=False)
    return _from_wire(wire)
