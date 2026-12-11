"""Load and validate the shared bridge protocol (bridge/schema.json) and the body specs
(bridge/bodies/*.json).

Protocol v3 makes the body data: what a body senses (observation fields with shapes, dtypes and
labels) and what it does (continuous action labels, voice, sleep) live in one JSON file per body.
The brain sizes its encoders, decoders, replay and actor from the spec; the world builds the body
named in it. Protocol v2 clients (no body in hello) still work and get the Stage A body.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_PATH = Path(__file__).with_name("schema.json")
BRIDGE_DIR = SCHEMA_PATH.parent
DEFAULT_BODY = "stage_a"


@lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    with open(SCHEMA_PATH) as f:
        return json.load(f)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


@lru_cache(maxsize=1)
def schema_hash() -> str:
    """sha256 (first 16 hex digits) of the schema file bytes."""
    return _hash(SCHEMA_PATH)


def protocol_version() -> int:
    return int(load_schema()["protocol_version"])


def compat_versions() -> dict[int, dict[str, Any]]:
    """Older protocol versions a world still serves: {version: {schema_hash, body, ...}}."""
    return {int(k): v for k, v in load_schema().get("compat", {}).items()}


def body_names() -> tuple[str, ...]:
    return tuple(load_schema()["bodies"])


@lru_cache(maxsize=8)
def body_hash(name: str) -> str:
    return _hash(BRIDGE_DIR / load_schema()["bodies"][name])


@dataclass(frozen=True)
class FieldSpec:
    shape: tuple[Any, ...]  # ints, or "S" for the image size
    dtype: np.dtype
    optional: bool = False
    labels: tuple[str, ...] = ()

    def resolve(self, image_size: int) -> tuple[int, ...]:
        return tuple(image_size if d == "S" else int(d) for d in self.shape)


@dataclass(frozen=True)
class BodySpec:
    """One body as the protocol sees it. Every brain module that depends on the body reads it from here."""

    name: str
    stage: str
    fields: dict[str, FieldSpec]
    tokens: dict[str, tuple[str, ...]]  # workspace token -> observation fields concatenated into it
    decode: tuple[str, ...]  # tokens the world model reconstructs
    views: tuple[str, ...]  # vision views stacked on axis 0 of `vision` (empty: one plain camera)
    cont_labels: tuple[str, ...]
    n_vocal: int
    locked: dict[str, str]  # continuous action label -> stage that unlocks it
    raw: dict[str, Any] = field(repr=False, compare=False, default_factory=dict)

    # ---- sizes
    @property
    def n_cont(self) -> int:
        return len(self.cont_labels)

    @property
    def n_act(self) -> int:
        """Width of an encoded action: continuous + one-hot voice + sleep."""
        return self.n_cont + self.n_vocal + 1

    @property
    def n_views(self) -> int:
        return max(1, len(self.views))

    @property
    def vision_channels(self) -> int:
        return 3 * self.n_views

    @property
    def obs_keys(self) -> tuple[str, ...]:
        """Fields the brain stacks every step (the optional depth is added when present)."""
        return tuple(k for k, f in self.fields.items() if not f.optional)

    def shapes(self, image_size: int, depth: bool = False) -> dict[str, tuple[int, ...]]:
        return {k: f.resolve(image_size) for k, f in self.fields.items()
                if not f.optional or (k == "depth" and depth)}

    def dtypes(self) -> dict[str, np.dtype]:
        return {k: f.dtype for k, f in self.fields.items()}

    def vec_fields(self) -> dict[str, tuple[int, ...]]:
        """Every non-image float field stored in replay, with its shape (image size does not matter)."""
        return {k: f.resolve(0) for k, f in self.fields.items()
                if k not in ("vision", "depth") and not f.optional}

    def token_dims(self) -> dict[str, int]:
        sh = self.vec_fields()
        return {t: int(sum(int(np.prod(sh[f])) for f in fs)) for t, fs in self.tokens.items()}

    # ---- labels
    def idx(self, fieldname: str, label: str) -> int:
        return self.fields[fieldname].labels.index(label)

    def has(self, fieldname: str, label: str | None = None) -> bool:
        if fieldname not in self.fields:
            return False
        return label is None or label in self.fields[fieldname].labels

    def act(self, label: str) -> int:
        return self.cont_labels.index(label)

    def locked_dims(self, stage: str) -> list[int]:
        """Continuous dims that are still locked at `stage` (they do nothing in the world)."""
        return [self.act(lbl) for lbl, s in self.locked.items() if s > stage]

    # ---- display
    def mosaic(self, vision: np.ndarray) -> np.ndarray:
        """One RGB image of all views for dashboards: (S,S,3) as is; four views as a 2x2 grid
        (top: left and right fovea, bottom: left and right periphery)."""
        v = np.asarray(vision)
        if not self.views:
            return v
        n, S = v.shape[0], v.shape[1]
        cols = 2 if n >= 2 else 1
        rows = -(-n // cols)
        out = np.zeros((rows * S, cols * S, 3), v.dtype)
        for i in range(n):
            r, c = divmod(i, cols)
            out[r * S:(r + 1) * S, c * S:(c + 1) * S] = v[i]
        return out

    def wide_view(self, vision: np.ndarray) -> np.ndarray:
        """(B, S, S, 3) widest view, for reflexes that look at the whole scene (mean of the peripheries)."""
        if not self.views:
            return vision
        ps = [i for i, v in enumerate(self.views) if v.startswith("periph")] or [0]
        return vision[:, ps].astype(np.float32).mean(1)


@lru_cache(maxsize=8)
def load_body(name: str = DEFAULT_BODY) -> BodySpec:
    bodies = load_schema()["bodies"]
    if name not in bodies:
        raise ValueError(f"unknown body {name!r}; bridge/schema.json lists {sorted(bodies)}")
    with open(BRIDGE_DIR / bodies[name]) as f:
        d = json.load(f)
    fields = {k: FieldSpec(tuple(v["shape"]), np.dtype(v["dtype"]), bool(v.get("optional", False)),
                           tuple(v.get("labels", ()))) for k, v in d["observation"].items()}
    a = d["action"]
    return BodySpec(name=d["name"], stage=d["stage"], fields=fields,
                    tokens={k: tuple(v) for k, v in d["tokens"].items()}, decode=tuple(d["decode"]),
                    views=tuple(d.get("vision_views", ())), cont_labels=tuple(a["continuous"]["labels"]),
                    n_vocal=int(a["vocal"]["n"]), locked=dict(d.get("locked", {})), raw=d)


# ---- Stage A constants (protocol v2 names, kept for existing code and tests)
_A = load_body(DEFAULT_BODY)
OBS_KEYS = _A.obs_keys
N_CONT = _A.n_cont
N_VOCAL = _A.n_vocal
CONT_LABELS = _A.cont_labels


def obs_shapes(image_size: int, depth: bool = False, body: str = DEFAULT_BODY) -> dict[str, tuple[int, ...]]:
    return load_body(body).shapes(image_size, depth)


def obs_dtypes(body: str = DEFAULT_BODY) -> dict[str, np.dtype]:
    return load_body(body).dtypes()


@dataclass
class Action:
    """One body's action. `cont` in [-1,1]^n_cont (7 for Stage A), `vocal` in 0..12, `sleep` in {0,1}."""

    cont: np.ndarray
    vocal: int = 0
    sleep: int = 0

    @staticmethod
    def zero(n_cont: int = N_CONT) -> Action:
        return Action(np.zeros(n_cont, np.float32), 0, 0)

    def clipped(self) -> Action:
        return Action(
            np.clip(np.asarray(self.cont, np.float32).reshape(-1), -1.0, 1.0),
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


def validate_obs(obs: dict[str, Any], image_size: int, depth: bool = False, body: str = DEFAULT_BODY) -> None:
    """Raise ValueError if an observation does not match the body spec."""
    spec = load_body(body)
    dtypes = spec.dtypes()
    for k, shp in spec.shapes(image_size, depth).items():
        if k not in obs:
            raise ValueError(f"observation missing field {k!r}")
        a = np.asarray(obs[k])
        if a.shape != shp:
            raise ValueError(f"field {k!r}: shape {a.shape} != schema {shp}")
        if a.dtype != dtypes[k]:
            raise ValueError(f"field {k!r}: dtype {a.dtype} != schema {dtypes[k]}")
        if not np.all(np.isfinite(a.astype(np.float64))):
            raise ValueError(f"field {k!r}: non-finite values")
