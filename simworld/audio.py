"""Sound synthesis at the spectral level: sources -> 4 frames x 16 bins + direction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_BINS = 16
N_FRAMES = 4


def _load_sounds() -> dict:
    path = Path(__file__).resolve().parent.parent / "bridge" / "sounds.json"
    with open(path) as f:
        return json.load(f)


_SOUNDS = _load_sounds()
SYLLABLES = np.asarray(_SOUNDS["syllables"], np.float32)  # (12, 2, 16): onset, vowel frames
NOISE_SIGS = {k: np.asarray(v, np.float32) for k, v in _SOUNDS["noises"].items()}


@dataclass
class Sound:
    pos: np.ndarray | None  # None = ambient / everywhere
    loud: float  # loudness at 1 m (or ambient level)
    spec: np.ndarray  # (frames, N_BINS) or (N_BINS,)
    source: str = ""


def syllable_sound(tokens: list[int], pos: np.ndarray | None, loud: float, source: str
                   ) -> list[Sound]:
    """A list of tokens (1-based) becomes one Sound per syllable (each 2 frames)."""
    return [Sound(pos, loud, SYLLABLES[t - 1], source) for t in tokens if 1 <= t <= len(SYLLABLES)]


def mix(sounds: list[Sound], ear_pos: np.ndarray, heading: float, rng: np.random.Generator
        ) -> tuple[np.ndarray, np.ndarray]:
    """Mix active sounds into a (4,16) log-spectrogram and (sin, cos, loudness) direction."""
    spec = np.zeros((N_FRAMES, N_BINS), np.float32)
    best, best_dir = 0.0, (0.0, 1.0)
    for s in sounds:
        if s.pos is None:
            gain, az = s.loud, None
        else:
            d = s.pos - ear_pos
            dist = float(np.hypot(*d))
            gain = s.loud / (1.0 + dist)
            az = float(np.arctan2(d[1], d[0]) - heading)
        sp = s.spec
        if sp.ndim == 1:
            frames = np.broadcast_to(sp, (N_FRAMES, N_BINS))
        else:  # 2-frame syllable placed in frames 1..2 of this step
            frames = np.zeros((N_FRAMES, N_BINS), np.float32)
            frames[1 : 1 + sp.shape[0]] = sp
        spec += gain * frames
        if az is not None and gain > best:
            best, best_dir = gain, (np.sin(az), np.cos(az))
    spec += rng.uniform(0, 0.01, spec.shape).astype(np.float32)
    logspec = np.clip(np.log1p(8.0 * spec) / np.log1p(8.0), 0.0, 1.0).astype(np.float32)
    loud = float(np.clip(np.log1p(8.0 * best) / np.log1p(8.0), 0, 1))
    return logspec, np.array([best_dir[0] * (best > 0), best_dir[1] * (best > 0), loud],
                             np.float32)


# Head shadow per frequency bin: the far ear loses more of the high frequencies.
SHADOW = np.linspace(0.15, 0.6, N_BINS).astype(np.float32)


def mix_binaural(sounds: list[Sound], head_pos: np.ndarray, head_yaw: float, rng: np.random.Generator,
                 binaural: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Two ears (left, right): a (2,4,16) log-spectrogram and the loudest directional source's cues
    (itd, ild, loudness). itd is sin(azimuth) (+ = sound reaches the left ear first), ild is the
    broadband level difference (+ = left louder). Neither tells front from back.
    `binaural=False` gives both ears the same mono mix and no cues (ablation)."""
    spec = np.zeros((2, N_FRAMES, N_BINS), np.float32)
    best, cues = 0.0, (0.0, 0.0)
    for s in sounds:
        if s.pos is None:
            gain, lat = s.loud, 0.0
        else:
            d = s.pos - head_pos
            dist = float(np.hypot(*d))
            gain = s.loud / (1.0 + dist)
            lat = float(np.sin(np.arctan2(d[1], d[0]) - head_yaw)) if dist > 1e-6 else 0.0
        sp = s.spec
        if sp.ndim == 1:
            frames = np.broadcast_to(sp, (N_FRAMES, N_BINS))
        else:
            frames = np.zeros((N_FRAMES, N_BINS), np.float32)
            frames[1 : 1 + sp.shape[0]] = sp
        fl = 1.0 - SHADOW * max(0.0, -lat)  # left ear shadowed by sounds on the right
        fr = 1.0 - SHADOW * max(0.0, lat)
        spec[0] += gain * frames * fl[None, :]
        spec[1] += gain * frames * fr[None, :]
        if s.pos is not None and gain > best:
            gl, gr = float(fl.mean()), float(fr.mean())
            best, cues = gain, (lat, (gl - gr) / (gl + gr))
    if not binaural:
        spec[:] = spec.mean(0, keepdims=True)
        cues = (0.0, 0.0)
    # independent noise per ear; one mono channel copied to both ears when binaural is off
    spec += rng.uniform(0, 0.01, spec.shape if binaural else spec.shape[1:]).astype(np.float32)
    logspec = np.clip(np.log1p(8.0 * spec) / np.log1p(8.0), 0.0, 1.0).astype(np.float32)
    loud = float(np.clip(np.log1p(8.0 * best) / np.log1p(8.0), 0, 1))
    on = float(best > 0)
    return logspec, np.array([cues[0] * on, cues[1] * on, loud], np.float32)
