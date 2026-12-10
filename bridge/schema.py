"""Load and validate the shared bridge schema (bridge/schema.json)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_PATH = Path(__file__).with_name("schema.json")

OBS_KEYS = ("vision", "audio_spec", "audio_dir", "touch", "proprio", "chem", "intero", "time")
N_CONT = 7
N_VOCAL = 13
CONT_LABELS = ("forward", "turn", "look", "grip_l", "grip_r", "reach", "bite")


@lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    with open(SCHEMA_PATH) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def schema_hash() -> str:
    """sha256 of the schema file bytes."""
    return hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()[:16]


def protocol_version() -> int:
    return int(load_schema()["protocol_version"])


def obs_shapes(image_size: int, depth: bool = False) -> dict[str, tuple[int, ...]]:
    out: dict[str, tuple[int, ...]] = {}
    for k, spec in load_schema()["observation"].items():
        if spec.get("optional") and not (k == "depth" and depth):
            continue
        out[k] = tuple(image_size if d == "S" else int(d) for d in spec["shape"])
    return out


def obs_dtypes() -> dict[str, np.dtype]:
    return {k: np.dtype(s["dtype"]) for k, s in load_schema()["observation"].items()}


@dataclass
class Action:
    """One body's action. `cont` in [-1,1]^7, `vocal` in 0..12, `sleep` in {0,1}."""

    cont: np.ndarray
    vocal: int = 0
    sleep: int = 0

    @staticmethod
    def zero() -> Action:
        return Action(np.zeros(N_CONT, np.float32), 0, 0)

    def clipped(self) -> Action:
        return Action(
            np.clip(np.asarray(self.cont, np.float32).reshape(N_CONT), -1.0, 1.0),
            int(np.clip(self.vocal, 0, N_VOCAL - 1)),
            int(bool(self.sleep)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"cont": [float(x) for x in self.cont], "vocal": int(self.vocal),
                "sleep": int(self.sleep)}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Action:
        return Action(np.asarray(d["cont"], np.float32), int(d.get("vocal", 0)),
                      int(d.get("sleep", 0))).clipped()


def validate_obs(obs: dict[str, Any], image_size: int, depth: bool = False) -> None:
    """Raise ValueError if an observation does not match the schema."""
    shapes = obs_shapes(image_size, depth)
    dtypes = obs_dtypes()
    for k, shp in shapes.items():
        if k not in obs:
            raise ValueError(f"observation missing field {k!r}")
        a = np.asarray(obs[k])
        if a.shape != shp:
            raise ValueError(f"field {k!r}: shape {a.shape} != schema {shp}")
        if a.dtype != dtypes[k]:
            raise ValueError(f"field {k!r}: dtype {a.dtype} != schema {dtypes[k]}")
        if not np.all(np.isfinite(a.astype(np.float64))):
            raise ValueError(f"field {k!r}: non-finite values")
