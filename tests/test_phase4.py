"""Phase 4: body specs, bridge protocol v3 with v2 negotiation, the infant body (Stage B/C),
its senses and priors, the generalised brain, the reach-and-grasp benchmark and the stage gate."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np
import pytest

from brain.config import BodyCfg, Config, SensesCfg, WorldCfg, config_with, load_config
from bridge.schema import (
    CONT_LABELS,
    N_CONT,
    OBS_KEYS,
    Action,
    body_hash,
    compat_versions,
    load_body,
    schema_hash,
    validate_obs,
)
from simworld.world import make_world

INFANT = load_body("infant")
A = {n: i for i, n in enumerate(INFANT.cont_labels)}


def infant_world(seed: int = 0, **body: object) -> object:
    w = make_world(WorldCfg(image_size=32, body=BodyCfg(name="infant", **body)))  # type: ignore[arg-type]
    w.reset(seed)
    return w


def act(**kw: float) -> Action:
    a = np.zeros(INFANT.n_cont, np.float32)
    for k, v in kw.items():
        a[A[k]] = v
    return Action(a)


# ---------------------------------------------------------------------------- specs and protocol
def test_stage_a_spec_is_the_v2_protocol() -> None:
    import json

    v2 = json.loads((Path("bridge/legacy/schema_v2.json")).read_text())
    a = load_body("stage_a")
    assert a.raw["observation"] == v2["observation"] and a.raw["action"] == v2["action"]
    assert N_CONT == 7 and tuple(v2["action"]["continuous"]["labels"]) == CONT_LABELS
    assert OBS_KEYS == ("vision", "audio_spec", "audio_dir", "touch", "proprio", "chem", "intero", "time")
    # the v2 hash the world accepts is the hash of the frozen v2 file
    v2_hash = hashlib.sha256(Path("bridge/legacy/schema_v2.json").read_bytes()).hexdigest()[:16]
    assert compat_versions()[2]["schema_hash"] == v2_hash


def test_infant_spec_shapes() -> None:
    sh = INFANT.shapes(32)
    assert sh["vision"] == (4, 32, 32, 3) and INFANT.vision_channels == 12
    assert sh["audio_spec"] == (2, 4, 16)
    # the first fields keep Stage A meanings, so brain code that reads them works on both bodies
    a = load_body("stage_a")
    for f in ("touch", "intero", "proprio"):
        n = len(a.fields[f].labels)
        assert INFANT.fields[f].labels[:n] == a.fields[f].labels
    assert set(INFANT.locked) == {"roll", "crawl", "crawl_turn"}
    assert INFANT.locked_dims("B") and not INFANT.locked_dims("C")
    # every joint is sensed
    joints = INFANT.raw["joints"]
    assert all(f"q_{j}" in INFANT.fields["proprio"].labels for j in joints)


@pytest.fixture()
def world_server() -> object:
    from bridge.transport import serve_world
    from simworld.server import make_session

    holder: dict = {}

    def ready(srv: object) -> None:
        holder["srv"] = srv

    t = threading.Thread(target=serve_world, args=(make_session, "127.0.0.1", 0, ready), daemon=True)
    t.start()
    for _ in range(200):
        if "srv" in holder:
            break
        threading.Event().wait(0.02)
    srv = holder["srv"]
    yield f"ws://127.0.0.1:{srv.socket.getsockname()[1]}"
    srv.shutdown()


def _cfg_dict(c: Config) -> dict:
    return {"world": c.world.model_dump(), "physiology": c.physiology.model_dump()}


def test_v2_client_negotiates_stage_a(world_server: str) -> None:
    """A v2 client (no body in hello, v2 schema hash) is served the Stage A body and sees protocol 2."""
    from bridge.transport import BridgeClient
    from simworld.world import World

    c = Config()
    cl = BridgeClient(world_server)
    reply = cl.hello(4, _cfg_dict(c), protocol=2)
    assert reply["protocol_version"] == 2 and reply["schema_hash"] == compat_versions()[2]["schema_hash"]
    assert "body" not in reply
    w = World(c.world, c.physiology)
    ref = w.reset(4)
    for k in OBS_KEYS:
        assert np.array_equal(np.asarray(reply["obs"][k]), ref[k]), k
    a = Action(np.full(7, 0.3, np.float32))
    o = cl.request({"type": "step", "action": a.to_dict()})["obs"]
    r = w.step(a)
    assert np.array_equal(np.asarray(o["vision"]), r["vision"])
    cl.close()


def test_v3_infant_over_bridge_matches_in_process(world_server: str) -> None:
    from brain.env import BridgeEnv, InProcessEnv

    c = config_with(Config(), **{"world.image_size": 32, "world.body.name": "infant"})
    br, ip = BridgeEnv(c, world_server), InProcessEnv(c)
    o1, o2 = br.reset(3), ip.reset(3)
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = Action(rng.uniform(-1, 1, INFANT.n_cont).astype(np.float32))
        o1, o2 = br.step(a), ip.step(a)
    for k in INFANT.obs_keys:
        assert np.allclose(np.asarray(o1[k], np.float64), np.asarray(o2[k], np.float64)), k
    br.close()


def test_bridge_rejects_wrong_body_hash(world_server: str) -> None:
    from bridge.transport import BridgeClient, BridgeError

    cl = BridgeClient(world_server)
    msg = {"type": "hello", "protocol_version": 3, "schema_hash": schema_hash(), "seed": 0, "config": {},
           "body": "infant", "body_hash": "0" * 16}
    with pytest.raises(BridgeError, match="body spec hash"):
        cl.request(msg)
    assert body_hash("infant") != body_hash("stage_a")
    cl.close()


# ---------------------------------------------------------------------------- the infant body
def test_infant_observation_matches_spec_and_stays_stable() -> None:
    """Physics stability: random and extreme actions keep every joint in range and every sense finite."""
    w = infant_world(1)
    rng = np.random.default_rng(1)
    for i in range(600):
        if i % 50 < 25:
            a = Action(rng.uniform(-1, 1, INFANT.n_cont).astype(np.float32), int(rng.random() < 0.05), 0)
        else:
            a = Action(np.where(rng.random(INFANT.n_cont) < 0.5, -1.0, 1.0).astype(np.float32))
        o = w.step(a)
        assert np.all(w.q >= w.lo - 1e-9) and np.all(w.q <= w.hi + 1e-9)
    validate_obs(o, 32, body="infant")


@pytest.mark.slow
def test_infant_physics_long_run_stable() -> None:
    w = infant_world(2, stage="C")
    rng = np.random.default_rng(2)
    for _ in range(20000):
        o = w.step(Action(rng.uniform(-1, 1, INFANT.n_cont).astype(np.float32), 0, int(rng.random() < 0.01)))
        assert np.isfinite(w.q).all() and np.isfinite(w.pos).all()
    validate_obs(o, 32, body="infant")


def test_eyelids_close_and_frames_are_labelled() -> None:
    from brain.vision_quality import CODE, label

    w = infant_world()
    for _ in range(3):
        o = w.step(act(lids=1.0))
    assert o["eyes_closed"][0] == 1.0 and o["vision"].max() == 0
    ob = {k: np.asarray(o[k])[None] for k in ("vision", "intero", "eyes_closed")}
    _, code, ok = label(ob, 20.0, 2.0)
    assert code[0] == CODE["eyes_closed"] and ok[0] == 1.0
    o = w.step(act(lids=-1.0))
    o = w.step(act(lids=-1.0))
    assert o["eyes_closed"][0] == 0.0 and o["vision"][0].max() > 0  # left fovea sees again


def test_stereo_views_differ_and_stereo_ablation_blacks_the_right_eye() -> None:
    o = infant_world().step(act())
    assert not np.array_equal(o["vision"][0], o["vision"][1])  # two eyes 4 cm apart see different images
    w = infant_world(senses=SensesCfg(stereo=False))
    o = w.step(act())
    assert o["vision"][1].max() == 0 and o["vision"][3].max() == 0 and o["vision"][0].max() > 0


def test_binaural_cues_point_to_the_source() -> None:
    from simworld import audio

    rng = np.random.default_rng(0)
    head = np.array([5.0, 5.0])
    left = [audio.Sound(head + np.array([0.0, 2.0]), 2.0, audio.NOISE_SIGS["thump"], "x")]  # yaw 0: +y is left
    spec, cues = audio.mix_binaural(left, head, 0.0, rng)
    assert cues[0] > 0.9 and cues[1] > 0  # left ear first and louder
    assert spec[0].mean() > spec[1].mean()
    spec, cues = audio.mix_binaural(left, head, 0.0, rng, binaural=False)
    assert cues[0] == 0 and np.array_equal(spec[0], spec[1])


def test_palm_contact_and_power_synergy_grasp() -> None:
    w = infant_world()
    hp = w.hand_pos3(0)
    oid = w.command("spawn", {"kind": "rattle", "pos": hp[:2].tolist(), "radius": 0.04, "height": 0.1})["oid"]
    w.objs[oid].y_base = float(hp[2]) - 0.05
    hold = {"arm_l_yaw": w.q[w.J["shoulder_l_yaw"]], "arm_l_pitch": w.q[w.J["shoulder_l_pitch"]],
            "arm_l_elbow": w.q[w.J["elbow_l"]]}
    targets = {k: float(2 * (v - w.lo[w.J[j]]) / (w.hi[w.J[j]] - w.lo[w.J[j]]) - 1)
               for (k, v), j in zip(hold.items(), ("shoulder_l_yaw", "shoulder_l_pitch", "elbow_l"))}
    o = w.step(act(**targets))
    assert o["touch"][INFANT.idx("touch", "hand_l")] >= 0.4  # palm contact (the grasp reflex's trigger)
    events = []
    for _ in range(4):
        o = w.step(act(power_l=1.0, **targets))
        events += [e["type"] for e in o["events"]]
    assert "grasped" in events and w.held[0] == oid
    for _ in range(4):
        o = w.step(act(open_l=1.0, **targets))
    assert w.held[0] is None


def test_lean_too_far_falls_with_mild_pain_that_heals() -> None:
    w = infant_world()
    events: list[dict] = []
    for _ in range(8):
        o = w.step(act(lean=1.0, arm_l_pitch=-0.2, arm_r_pitch=-0.2, arm_l_elbow=-1.0, arm_r_elbow=-1.0))
        events += o["events"]
    fell = [e for e in events if e["type"] == "fell"]
    assert fell and 0 < fell[0]["impact"] <= 1
    assert w.posture == "prone"
    assert 0 < w.damage <= w.bc.fall_damage + 1e-6  # mild, never lethal
    pain = INFANT.idx("touch", "pain")
    assert max(o["touch"][pain] for o in [o]) >= 0 and w.pain > 0
    for _ in range(400):
        w.step(act())
    assert w.damage < 0.005 and w.alive  # it heals


def test_voice_costs_breath() -> None:
    w = infant_world()
    events: list[str] = []
    for _ in range(12):
        o = w.step(Action(np.zeros(INFANT.n_cont, np.float32), vocal=3))
        events += [e["type"] for e in o["events"]]
    assert "out_of_breath" in events and events.count("vocal") < 12
    w2 = infant_world(senses=SensesCfg(voice_breath=False))
    ev2: list[str] = []
    for _ in range(12):
        ev2 += [e["type"] for e in w2.step(Action(np.zeros(INFANT.n_cont, np.float32), vocal=3))["events"]]
    assert "out_of_breath" not in ev2


def test_heartbeat_and_breathing_follow_arousal() -> None:
    w = infant_world()
    hr, br = INFANT.idx("intero", "heart_rate"), INFANT.idx("intero", "breath_rate")
    calm = w.step(act())["intero"]
    w.command("set_physiology", {"arousal": 1.0})
    excited = w.step(act())["intero"]
    assert excited[hr] > calm[hr] + 0.2 and excited[br] > calm[br] + 0.2
    w3 = infant_world(senses=SensesCfg(interoception=False))
    assert np.all(w3.step(act())["intero"][6:] == 0)


def test_sense_ablations_zero_their_channels() -> None:
    o = infant_world(senses=SensesCfg(vestibular=False, joint_sense=False, pain=False, temperature=False,
                                      touch_zones=False, foveation=False)).step(act())
    assert np.all(o["vestib"] == 0)
    assert np.all(o["proprio"][12:] == 0)
    assert o["touch"][INFANT.idx("touch", "pain")] == 0 and o["touch"][INFANT.idx("touch", "skin_temp")] == 0.5
    assert np.all(o["touch"][7:14] == 0)
    assert o["vision"][0].max() == 0 and o["vision"][2].max() > 0  # periphery only


def test_stage_c_is_locked_until_unlocked() -> None:
    w = infant_world()
    w.command("set_posture", {"posture": "prone"})
    p0 = w.pos.copy()
    for _ in range(20):
        w.step(act(crawl=1.0))
    assert np.allclose(w.pos, p0)  # Stage B: the crawl pattern does nothing
    assert w.command("set_stage", {"stage": "D"}).get("error")  # D and E are TODO
    w.command("set_stage", {"stage": "C"})
    for _ in range(20):
        w.step(act(crawl=1.0, head_pitch=1.0))
    assert float(np.hypot(*(w.pos - p0))) > 0.5  # crawled
    events: list[str] = []
    w.command("set_posture", {"posture": "supine"})
    for _ in range(10):
        events += [e["type"] for e in w.step(act(roll=1.0))["events"]]
    assert "rolled" in events and w.posture == "prone"


def test_caregiver_offers_milk_and_rooting_finds_it() -> None:
    from brain.brainstem import Brainstem
    from brain.config import BrainstemCfg

    w = infant_world()
    w.energy = 0.3
    w.command("caregiver", {"action": "feed"})
    o = w.step(act())
    cheeks = o["touch"][[INFANT.idx("touch", "cheek_l"), INFANT.idx("touch", "cheek_r")]]
    assert cheeks.max() >= 0.5
    bs = Brainstem(BrainstemCfg(), 1, np.random.default_rng(0), INFANT)
    stomach = w.stomach
    ate = False
    for _ in range(24):  # reflexes alone: rooting turns the head, sucking drinks
        ob = {k: np.asarray(o[k])[None] for k in INFANT.obs_keys}
        prop, ract, _, _ = bs.propose(ob, np.zeros((1, 11), np.float32) + 0.5, 0.25)
        a, _ = bs.blend(np.zeros((1, INFANT.n_cont), np.float32), prop, {**ract, "babbling": ract["babbling"] * 0})
        o = w.step(Action(a[0]))
        ate |= any(e["type"] == "ate" and e["kind"] == "milk" for e in o["events"])
    assert ate and w.stomach > stomach



def test_caregiver_keeps_a_reflex_only_infant_fed() -> None:
    """Feeding is the caregiver's job in Stage B: one feed must outweigh the loss between feeds, a very
    thirsty infant gets milk at the mouth, an offer not taken is repeated, and the milk object is reused."""
    bc = BodyCfg()
    loss = bc.caregiver_feed_every_s / 600.0  # hydration lost between proactive feeds (awake)
    assert bc.milk_hydration > loss
    w = infant_world()
    n_objs = len(w.objs)
    w.hydration = 0.1
    w.command("caregiver", {"action": "feed", "at_mouth": True})
    o = w.step(act(mouth=1.0))
    assert any(e["type"] == "ate" and e["kind"] == "milk" for e in o["events"])
    assert w.hydration >= 0.1 + bc.milk_hydration - 0.01
    for _ in range(3):
        w.command("caregiver", {"action": "feed"})
        w.step(act())
    assert len(w.objs) == n_objs + 1  # one milk object, reused
    w.feed_timer = 1e9
    for _ in range(30):  # 7.5 s: the cheek offer (6 s) is not taken and withdrawn
        o = w.step(act())
    assert w.offer is None and w.feed_timer <= bc.caregiver_retry_s

def test_infant_brainstem_dims_and_stepping_stub() -> None:
    from brain.brainstem import INFANT_MASKS, Brainstem
    from brain.config import BrainstemCfg, ReflexToggles

    bs = Brainstem(BrainstemCfg(reflexes=ReflexToggles(stepping=True)), 2, np.random.default_rng(0), INFANT)
    assert set(bs.reflexes) >= {"rooting", "grasp", "startle", "orienting", "stepping"}
    for r, labels in INFANT_MASKS.items():
        assert all(lbl in INFANT.cont_labels for lbl in labels), r
    w = infant_world()
    o = w.step(act())
    ob = {k: np.repeat(np.asarray(o[k])[None], 2, 0) for k in INFANT.obs_keys}
    prop, ract, vocal, sleep = bs.propose(ob, np.zeros((2, 11), np.float32), 0.25)
    assert all(p.shape == (2, INFANT.n_cont) for p in prop.values())
    assert ract["stepping"].max() == 0  # stub: nothing holds the infant upright before Stage D
    a, wgt = bs.blend(np.zeros((2, INFANT.n_cont), np.float32), prop, ract)
    assert a.shape == (2, INFANT.n_cont) and np.all(np.abs(a) <= 1)
    off = Brainstem(BrainstemCfg(reflexes=ReflexToggles(rooting=False)), 1, np.random.default_rng(0), INFANT)
    _, ract2, _, _ = off.propose({k: v[:1] for k, v in ob.items()}, np.zeros((1, 11), np.float32), 0.25)
    assert ract2["rooting"].max() == 0


# ---------------------------------------------------------------------------- the brain on the infant body
def _infant_cfg(tmp: Path, **over: object) -> Config:
    return config_with(load_config("configs/infant.yaml"), **{
        "run.runs_dir": str(tmp), "run.dashboard": False, "train.warmup_steps": 30, "train.train_every": 8,
        "train.batch": 2, "train.seq_len": 8, "train.imag_horizon": 4, "memory.capacity": 2000,
        "stages.enabled": False, **over})


def test_brain_runs_on_the_infant_body_within_budget(tmp_path: Path) -> None:
    from brain.runtime import Life

    life = Life(_infant_cfg(tmp_path), run_id="inf")
    for _ in range(60):
        life.tick()
    ag = life.agent
    assert ag.updates > 0  # type: ignore[attr-defined]
    assert ag.n_params() < 50_000_000
    assert ag.replay.data["vision"].shape[2:] == (4, 32, 32, 3)  # type: ignore[attr-defined]
    assert ag.replay.data["action"].shape[-1] == INFANT.n_act  # type: ignore[attr-defined]
    v = ag.observatory_view(ghost=True)  # type: ignore[attr-defined]
    assert v["ghost"].shape == (1, 64, 64, 3)  # 2x2 mosaic of the four views
    assert life.snapshot == {} or life.snapshot["vision"].shape == (64, 64, 3)
    life.close()


def test_infant_resume_is_exact(tmp_path: Path) -> None:
    from brain.runtime import Life

    cfg = _infant_cfg(tmp_path, **{"run.seed": 3, "run.blackout_signal": False})
    a = Life(cfg, run_id="a")
    for _ in range(40):
        a.tick()
    a.save_checkpoint()
    for _ in range(20):
        a.tick()
    ref = (a.drives.x.copy(), np.asarray(a.obs[0]["proprio"]).copy(), np.asarray(a.obs[0]["vision"]).copy())
    a.close()
    b = Life(cfg, run_id="a", resume=True)
    assert b.step == 40
    for _ in range(20):
        b.tick()
    assert np.array_equal(b.drives.x, ref[0])
    assert np.array_equal(np.asarray(b.obs[0]["proprio"]), ref[1])
    assert np.array_equal(np.asarray(b.obs[0]["vision"]), ref[2])
    b.close()


def test_reach_and_grasp_benchmark_and_stage_gate(tmp_path: Path) -> None:
    from brain.runtime import Life
    from evals.body_benchmarks import reach_and_grasp, toy_positions

    pos = toy_positions(0, 5)
    assert len(pos) == 5 and pos == toy_positions(0, 5)  # seeded
    cfg = _infant_cfg(tmp_path)
    thr = {"episodes": 3, "steps": 12, "hold_steps": 4, "margin": 0.15, "alpha": 0.05}
    r = reach_and_grasp(cfg, None, thr, seed=0, controllers=("reflexes_only", "random"))
    assert 0 <= r["random"]["success"] <= 1 and r["random"]["n"] == 3 and r["passed"] is None
    stage_a = reach_and_grasp(Config(), None, thr)
    assert stage_a["passed"] is None  # needs the infant body

    # the gate: a forced pass unlocks Stage C in every world
    life = Life(_infant_cfg(tmp_path, **{"stages.enabled": True, "stages.eval_every_steps": 10,
                                         "stages.episodes": 2}), run_id="gate")
    calls = {}

    def fake(cfg: Config, run_dir: Path, step: int) -> dict:
        calls["n"] = calls.get("n", 0) + 1
        life.stage_gate.stage = "C"
        return {"step": step, "stage": "B", "passed": True, "agent": 1.0, "random": 0.0, "p_value": 0.0,
                "unlocked": "C"}

    life.stage_gate.evaluate = fake  # type: ignore[method-assign]
    life.run(12)
    assert calls["n"] == 1 and life.stage_gate.stage == "C"
    assert life.envs[0].world.stage == "C"  # type: ignore[attr-defined]
    assert life._state()["stages"]["stage"] == "C"
    life.close()


def test_stage_a_life_unchanged_by_body_generalisation(tmp_path: Path) -> None:
    """The Stage A brain is built exactly as before Phase 4 (same parameter count and shapes)."""
    from brain.learner import LearningAgent

    cfg = config_with(load_config("configs/cpu.yaml"), **{"run.runs_dir": str(tmp_path)})
    ag = LearningAgent(cfg, 1)
    assert ag.n_act == 21 and ag.replay.data["vision"].shape[2:] == (64, 64, 3)
    assert ag.enc.vision.net[0].in_channels == 3 and ag.actor.mean.out_features == 7


def test_latent_index_loads_into_a_smaller_capacity() -> None:
    """The evaluation harness loads a life's memory index into a smaller one; it must keep the newest
    entries and keep writing inside its bounds (a 20k-step infant life crashed here)."""
    from brain.retrieval import LatentIndex

    rng = np.random.default_rng(0)
    big = LatentIndex(10, 3, rng)
    for i in range(14):  # wraps: the ring starts at ptr = 4
        big.add(np.full(3, i, np.float32), 0, i, 0.0, 0.0, 0.0, 0.0, np.zeros(10))
    small = LatentIndex(4, 3, rng)
    small.load_state_dict(big.state_dict())
    assert small.n == 4 and small.meta[:4, 1].tolist() == [10, 11, 12, 13]
    small.add(np.full(3, 99, np.float32), 0, 99, 0.0, 0.0, 0.0, 0.0, np.zeros(10))  # overwrites the oldest
    assert small.meta[:, 1].tolist() == [99, 11, 12, 13]
    exact = LatentIndex(4, 3, rng)
    part = LatentIndex(10, 3, rng)
    for i in range(4):  # exactly fills the smaller index: the next write must wrap to slot 0
        part.add(np.full(3, i, np.float32), 0, i, 0.0, 0.0, 0.0, 0.0, np.zeros(10))
    exact.load_state_dict(part.state_dict())
    exact.add(np.full(3, 7, np.float32), 0, 7, 0.0, 0.0, 0.0, 0.0, np.zeros(10))
    assert exact.meta[:, 1].tolist() == [7, 1, 2, 3]
    same = LatentIndex(10, 3, rng)  # same capacity: the layout is kept as is (exact resume)
    same.load_state_dict(big.state_dict())
    assert same.ptr == big.ptr and np.array_equal(same.keys, big.keys)


def test_additive_babbling_lets_the_policy_act() -> None:
    """D-045: with babbling at beta 1, 'replace' executes pure babbling whatever the policy says;
    'additive' keeps the policy's action and adds the babbling noise around it."""
    from brain.brainstem import Brainstem
    from brain.config import BrainstemCfg

    nc = INFANT.n_cont
    prop = {"babbling": np.full((1, nc), 0.2, np.float32)}
    act_ = {"babbling": np.ones(1, np.float32)}
    pol_a, pol_b = np.full((1, nc), -0.8, np.float32), np.full((1, nc), 0.8, np.float32)
    rep = Brainstem(BrainstemCfg(babbling_mode="replace"), 1, np.random.default_rng(0), INFANT)
    add = Brainstem(BrainstemCfg(babbling_mode="additive", babble_additive_scale=0.5), 1,
                    np.random.default_rng(0), INFANT)
    for bs in (rep, add):
        bs.masks = {"babbling": bs.masks["babbling"]}
    assert np.allclose(rep.blend(pol_a, prop, act_)[0], rep.blend(pol_b, prop, act_)[0])  # policy ignored
    out_a, out_b = add.blend(pol_a, prop, act_)[0], add.blend(pol_b, prop, act_)[0]
    assert np.allclose(out_a, -0.8 + 0.5 * 0.2) and np.allclose(out_b, 0.8 + 0.5 * 0.2)
    add.beta["babbling"] = 0.0  # a fully inhibited babbler adds nothing
    assert np.allclose(add.blend(pol_a, prop, act_)[0], -0.8)


def test_startle_habituates_and_recovers() -> None:
    from brain.brainstem import Brainstem
    from brain.config import BrainstemCfg

    bs = Brainstem(BrainstemCfg(), 1, np.random.default_rng(0), INFANT)
    on, off = np.ones(1, bool), np.zeros(1, bool)
    peaks = []
    for _ in range(5):  # five loud onsets 2 s apart
        peaks.append(float(bs._startle(on, 0.25)[0]))
        for _ in range(8):
            bs._startle(off, 0.25)
    assert peaks[0] == 1.0 and all(b < a for a, b in zip(peaks, peaks[1:])) and peaks[-1] < 0.4
    for _ in range(4 * 300):  # five quiet minutes
        bs._startle(off, 0.25)
    assert float(bs._startle(on, 0.25)[0]) > 0.9
    assert "startle_h" in bs.state_dict()
    plain = Brainstem(BrainstemCfg(startle_habituation=False), 1, np.random.default_rng(0), INFANT)
    assert all(float(plain._startle(on, 0.25)[0]) == 1.0 for _ in range(5))
