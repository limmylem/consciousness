import threading

import numpy as np
import pytest

from bridge.codec import decode, encode
from bridge.schema import Action, obs_shapes, schema_hash, validate_obs


def test_schema_shapes():
    s = obs_shapes(64)
    assert s["vision"] == (64, 64, 3)
    assert "depth" not in s
    assert obs_shapes(64, depth=True)["depth"] == (64, 64)
    assert len(schema_hash()) == 16


@pytest.mark.parametrize("text", [False, True])
def test_codec_roundtrip(text):
    msg = {"type": "obs", "obs": {"v": np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
                                  "f": np.array([1.5, -2], np.float32),
                                  "h": np.ones(3, np.float16)}, "events": [{"type": "x"}]}
    out = decode(encode(msg, text=text))
    for k in ("v", "f", "h"):
        np.testing.assert_array_equal(out["obs"][k], msg["obs"][k])
        assert out["obs"][k].dtype == msg["obs"][k].dtype
    assert out["events"] == [{"type": "x"}]


def test_action_clipping():
    a = Action(np.full(7, 5.0, np.float32), vocal=99, sleep=3).clipped()
    assert a.cont.max() == 1.0 and a.vocal == 12 and a.sleep == 1
    assert Action.from_dict(a.to_dict()).vocal == 12


def test_validate_rejects_bad_obs(cfg):
    from simworld.world import World

    obs = World(cfg.world, cfg.physiology).reset(0)
    validate_obs(obs, 64)
    obs["touch"] = np.zeros(5, np.float32)
    with pytest.raises(ValueError):
        validate_obs(obs, 64)


def _serve(port_box, stop):
    from bridge.transport import serve_world
    from simworld.server import make_session

    def ready(server):
        port_box.append(server.socket.getsockname()[1])
        stop.append(server)

    serve_world(make_session, "127.0.0.1", 0, ready=ready)


def test_bridge_matches_inprocess(cfg):
    """The same seed and actions give identical observations in-process and over the bridge."""
    from brain.env import BridgeEnv, InProcessEnv

    port, servers = [], []
    th = threading.Thread(target=_serve, args=(port, servers), daemon=True)
    th.start()
    for _ in range(100):
        if port:
            break
        threading.Event().wait(0.05)
    remote = BridgeEnv(cfg, f"ws://127.0.0.1:{port[0]}")
    local = InProcessEnv(cfg)
    o1, o2 = local.reset(3), remote.reset(3)
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = Action(rng.uniform(-1, 1, 7).astype(np.float32), int(rng.integers(0, 13)), 0)
        o1, o2 = local.step(a), remote.step(a)
        for k in ("vision", "audio_spec", "touch", "proprio", "chem", "intero", "time"):
            np.testing.assert_array_equal(o1[k], o2[k])
    assert remote.command("state")["t"] == local.command("state")["t"]
    remote.close()
    servers[0].shutdown()
