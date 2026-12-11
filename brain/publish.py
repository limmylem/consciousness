"""One-way publisher of low-rate state records for the observatory (Phase 3).

Information flows only out of the life: the publisher reads world and brain state a few times a
second, puts a record into a queue and returns at once. It never blocks (a full queue drops the
record), uses no random numbers and changes no state, so a life with the observatory is identical
to one without (tests/test_observatory.py). Nothing here imports the observatory package; the
other end of the queue can be any consumer.
"""

from __future__ import annotations

import queue
import time
from typing import Any, Protocol

import numpy as np

from .config import ObservatoryCfg
from .drives import NAMES

RECORD_VERSION = 1


class Channel(Protocol):
    def put_nowait(self, item: Any) -> None: ...


class Publisher:
    def __init__(self, cfg: ObservatoryCfg, channel: Channel):
        self.cfg = cfg
        self.channel = channel
        self.last_t = 0.0
        self.events: list[dict[str, Any]] = []
        self.sent = 0
        self.dropped = 0
        self.seconds = 0.0  # wall time spent building and queueing records (the publisher's whole cost)
        self.need_layout = True

    def add_events(self, body: int, step: int, events: list[dict[str, Any]]) -> None:
        for e in events:
            self.events.append(dict(e, body=body, step=step))
            if e.get("type") in ("world_changed", "born"):
                self.need_layout = True
        if len(self.events) > 2000:  # nobody is reading: keep the newest
            del self.events[:-1000]

    def maybe_publish(self, life: Any, new_obs: list[dict[str, Any]], nob: dict[str, np.ndarray]) -> bool:
        now = time.time()
        if now - self.last_t < self.cfg.record_every_s:
            return False
        t0 = time.perf_counter()
        self.last_t = now
        rec = build_record(life, new_obs, nob, self.events, self.need_layout, self.cfg.ghost)
        try:
            self.channel.put_nowait(rec)
            self.sent += 1
            self.need_layout = False
        except queue.Full:
            self.dropped += 1
        self.events = []
        self.seconds += time.perf_counter() - t0
        return True

    def stats(self) -> dict[str, float]:
        return {"observatory/sent": float(self.sent), "observatory/dropped": float(self.dropped),
                "observatory/publish_seconds": self.seconds}


def _audio_dir(spec: Any, a: np.ndarray) -> list[float]:
    """(sin, cos, loudness) of the loudest source for display. Binaural bodies sense only the
    interaural time difference (sin of the azimuth); the display assumes the source is in front."""
    if spec.has("audio_dir", "itd"):
        s = float(np.clip(a[0], -1, 1))
        return [s, float(np.sqrt(1 - s * s)), float(a[2])]
    return a.tolist()


def build_record(life: Any, new_obs: list[dict[str, Any]], nob: dict[str, np.ndarray],
                 events: list[dict[str, Any]], with_layout: bool, ghost: bool) -> dict[str, Any]:
    """Copy what the observatory needs. Read-only: world 'state' commands and the agent's
    observatory_view consume no random numbers."""
    B = life.B
    worlds = []
    for b, env in enumerate(life.envs):
        st = env.command("state", {"layout": True} if with_layout else {})
        st["vision"] = np.asarray(life.spec.mosaic(nob["vision"][b]), np.uint8)  # several eyes: one mosaic
        worlds.append(st)
    view = getattr(life.agent, "observatory_view", None)
    agent = view(ghost=ghost) if view is not None else {}
    bodies = []
    for b in range(B):
        bodies.append({
            "drives": {n: float(life.drives.x[b, i]) for i, n in enumerate(NAMES)},
            "intero": nob["intero"][b].tolist(),
            "reflexes": {k: float(v[b]) for k, v in life.brainstem.last_activation.items()},
            "beta": dict(life.brainstem.beta),
            "time_features": life.clocks.features()[b].tolist(),
            "audio_dir": _audio_dir(life.spec, nob["audio_dir"][b]), "touch": nob["touch"][b].tolist(),
        })
    return {
        "v": RECORD_VERSION, "run_id": life.run_id, "step": life.step, "real_t": time.time(),
        "world_t": nob["time"][:, 0].tolist(), "B": B, "mode": life.cfg.run.mode,
        "worlds": worlds, "bodies": bodies, "agent": agent, "events": list(events),
        "compute": {**{k: v for k, v in life.compute.items() if isinstance(v, (int, float))},
                    "governor/pressure": float(life.governor.pressure),
                    **(life.publisher.stats() if life.publisher is not None else {})},
        "curriculum_stage": int(life.curriculum.stage), "deaths": len(life.deaths),
        "time_multiplier": life.time_multiplier, "paused": life.paused.is_set(),
    }
