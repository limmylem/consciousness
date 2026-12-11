# Upgrade Phase 4 — the human body (staged embodiment ladder)

Date: 2026-12-11. Branch `claude/focused-heisenberg-3sx8k2`. Decisions D-037 … D-044.

The body is now data, and there is a second one: an infant-proportioned human body (Stage B),
seated or lying, with stereo foveated eyes, two ears, skin, joints, inner-body signals, hands driven
through grasp synergies and a voice that costs breath. The old body is kept unchanged as Stage A.
Stage C (rolling and crawling from innate rhythmic patterns) has a simple version. Stages D and E
are documented TODOs. Nothing here claims that the agent is conscious or sentient.

## What changed

| Area | Change | Where |
|---|---|---|
| Body spec | `bridge/bodies/<name>.json`: observation fields (shape, dtype, labels), continuous action labels, vocal tokens, workspace token groups, camera views, per-stage locked actions, joints, synergies, geometry, stage descriptions. `BodySpec` derives every size the brain needs. `stage_a.json` was generated from the v2 schema. | `bridge/schema.py`, `bridge/bodies/` |
| Bridge v3 | Protocol 3: the hello names a body and its hash; the welcome echoes them. A v2 client (protocol 2 + the v2 schema hash, from the frozen `bridge/legacy/schema_v2.json`) still gets Stage A and v2 replies. A wrong body hash is refused. | `bridge/schema.json`, `bridge/transport.py`, `simworld/server.py`, `brain/env.py` |
| Infant world | `InfantWorld(World)`: 42 joints with limits and a first-order response, rate limit, muscle fatigue; head, eyes (gaze and vergence) and eyelids; two arms with shoulder/elbow/wrist; five-finger hands (two joints per finger) driven by power, pinch and open synergies; trunk and legs. Contacts by distance: palm, fingers, mouth, cheeks, face, torso, feet. Power grasp needs closure ≥ 0.6 within 16 cm, pinch ≥ 0.6 within 6 cm; release below 0.35. Balance rule: a sitting infant leaning past `balance_margin` falls prone or supine, with pain and damage scaled by the impact; damage heals. | `simworld/infant.py` |
| Senses | Stereo foveated vision: per eye a 30° sharp fovea and a 120° periphery rendered at half resolution, as 4 views; eyelids give black views labelled `eyes_closed`. Binaural audio (ITD + ILD, 2 ears × 4 bands × 16 frames; `audio_dir` = ITD, ILD, loudness). 16 touch channels (7 as Stage A, then fingers, cheeks, face, feet, pain, temperature). 70 proprioceptive channels (12 as Stage A, then all joint angles and 16 joint velocities). Vestibular (6: angular velocity and gravity direction). 15 interoceptive channels (6 as Stage A, then heart rate, heartbeat phase as sin/cos, breathing rate, breathing phase as sin/cos, stomach, muscle fatigue, breath reserve; arousal itself is not sensed, only through heart and breathing). Every sense has a switch in `world.body.senses`; a switched-off sense reads zeros (mono for hearing), so the network is the same size. | `simworld/infant.py`, `simworld/audio.py`, `simworld/render.py`, `brain/config.py` |
| Physiology | Milk fills the stomach, which empties into energy. Autonomic arousal (pain, loud onsets, falls, crying; soothed by caregiver touch) sets heart and breathing rate. Each syllable costs breath, refilled by breathing. Links to drives: hunger × (1 − 0.5 · stomach), fatigue = max(sleep pressure, muscle fatigue). | `simworld/infant.py`, `brain/drives.py`, `brain/runtime.py` |
| Actions | 27 continuous: head yaw/pitch, gaze yaw/pitch, vergence, eyelids, per arm yaw/pitch/elbow/wrist, per hand power/pinch/open, mouth, per leg, lean, Stage C roll/crawl/crawl_turn; 13 vocal tokens (syllables), sleep. The eyes move together plus vergence, so each eye can turn on its own only horizontally. | `bridge/bodies/infant.json` |
| Brain | Sized from the spec: the 4 views are stacked as 12 image channels (first conv and decoder output change), audio has both ears, vector senses concatenated per token group, the actor has 27 + 13 outputs. Stage A constants removed from `nets.py`, `learner.py`, `memory.py`, `workspace.py`, `agent.py`. | `brain/` |
| Priors | Infant reflex set: Moro/startle, pain withdrawal, suck, rooting, palmar grasp, orienting to sound (ITD), novelty orienting (wide view), babbling, cry, sleep; stepping stub (always 0 until Stage D). Masks by action label. No reaching prior, on purpose (D-042). | `brain/brainstem.py`, `brain/config.py` (`brainstem.reflexes`) |
| Caregiver | Toys on a play mat within reach; milk offered at the cheek when hungry or thirsty (every 240 s); an awake infant left lying is sat up after 20 s in Stage B. | `simworld/infant.py`, `simworld/caregiver.py` |
| Benchmark | `reach_and_grasp`: a rattle 15–27 cm from the nearer shoulder; success = held for 4 consecutive steps within 40 steps (10 world-s). Controllers: agent, reflexes-only, policy-only, random. Pass = agent − random ≥ 0.15 and one-sided z-test p < 0.05. Added to the immutable core at the brief's request (D-043). | `evals/body_benchmarks.py`, `configs/benchmarks.yaml`, `brain/immutable.py` |
| Stages | `StageGate` every 25k steps: checkpoint, benchmark with the global RNGs saved and restored, `stage_gate` event; a pass sends `set_stage C`, which unlocks roll, crawl and crawl_turn. Stage C: hold `roll` 1.5 s to turn over; prone, a CPG moves the limbs and the base at `crawl` × 0.35 m/s, steered by `crawl_turn`. | `brain/stages.py`, `brain/runtime.py`, `simworld/infant.py` |
| Ablations | `evals/ablate.py` picks the table for the configured body. Infant: one variant per sense switch (no_stereo, no_foveation, mono, no_touch_zones, no_pain, no_temperature, no_vestibular, no_joint_sense, no_interoception, no_voice_breath), per prior (no_rooting, no_grasp_reflex, no_moro, no_orienting, no_suck, no_priors) and no_falls. | `evals/ablate.py` |
| Dashboard | A Body panel built from the spec's labels: body, stage, posture, camera views, every touch channel and every interoceptive channel as bars. Vision panels show the 4 views as a 2×2 mosaic. | `dashboard/static/*`, `brain/runtime.py`, `brain/publish.py` |
| Config | `configs/infant.yaml`: the infant body with a CPU-size brain and 32 px views. | `configs/infant.yaml` |

![The infant's four views at three moments](phase4/infant_views.png)

*Each 2×2 tile: top, left and right fovea (30°); bottom, left and right periphery (120°, half
resolution). Left: at rest, seated, looking ahead (a red ball in the fovea). Middle: head and eyes
down, at the toys on the mat. Right: head down, left arm reaching; the hands are drawn as skin
cylinders.*

## Acceptance

PENDING

## Tests

`tests/test_phase4.py`, 22 tests (one slow): Stage A spec = the v2 protocol; infant spec shapes;
a v2 client negotiates Stage A; the infant over the bridge equals the infant in process; a wrong body
hash is refused; observations match the spec and stay finite; 20k random steps in Stage C stay finite
(slow); eyelids black the views and label the frame; stereo views differ and the stereo switch blacks
the right eye; binaural cues point at the source and mono removes them; palm contact plus the power
synergy grasps; leaning too far falls with mild pain that heals; the voice costs breath; heartbeat and
breathing follow arousal; every sense switch zeroes its channels; Stage C actions are locked until
unlocked; the caregiver's milk at the cheek is found by rooting; infant reflex masks and the stepping
stub; the brain runs on the infant within the parameter budget; infant resume is exact; the benchmark
and the gate run; Stage A agent shapes are unchanged.

Determinism of Stage A against the commit before Phase 4: a 2000-step world hash and a 200-tick life
hash (25 gradient updates) are identical.

## Still broken or not done

PENDING
