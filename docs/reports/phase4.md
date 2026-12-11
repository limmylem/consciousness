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

The brief's acceptance: a Stage B agent runs for 50k steps without crashes, beats a random-action
baseline on reach-and-grasp, and stays within the compute budget.

### (a) The 50k-step life

`configs/infant.yaml` (CPU-size brain, 32 px views), 2 bodies in worker processes, seed 11, this machine
(4 CPU cores, no GPU). Three attempts. The first two found bugs, which were fixed before the next start:

| Attempt | What happened | Fix |
|---|---|---|
| 1 | Started on code from before the sit-up fix: after the caregiver sat the infant up, its trunk was still at the lying angle, so it fell straight back (impact 1.0) about every 9 s. Damage reached 0.78, and 4 deaths from thirst by step 6k. Stopped. | (already in the code) |
| 2 | Every reflex-only infant died of thirst within ~500 world-s. One feed gave +0.15 hydration, at most every 240 s, from the caregiver's 3-fruit pocket, while thirst costs ~0.4 per 240 s. And the caregiver deadlocked: its walk ended a rounding error short of its stop distance, so next to a body that never moves it never "arrived" (a pre-existing bug, masked in Stage A because that body moves). | Feeding and caregiver fix (D-044); Stage A hashes unchanged |
| 3 | Ran to step 20,000, then **crashed** in the Stage A curriculum's foraging gate, which should not run on the infant: the evaluation harness loaded the life's 4000-entry memory index into a 4000-slot index with the write pointer at slot 4000 (IndexError). | Index loading is capacity-safe; the curriculum runs only for Stage A |
| 3, resumed | Resumed from its step-20,000 checkpoint (the exact-resume path from Phase 2) on the fixed code, ran to step 51,233 (stopped by SIGTERM, which checkpoints) | |

So the life reached 50k steps, but not in one uninterrupted process. The crash came from the evaluation
path, not from the body or the world: no NaN, no joint outside its limits, no world error in 102k
body-steps. The slow 20k-step random-action stability test (Stage C) also passes.

The life, per 5k steps (both bodies; `phase4/life50k_summary.txt`):

| Steps | Falls | Grasps | Feeds taken | Max damage | Min hydration | Min energy | Babbling β (mean) |
|---|---|---|---|---|---|---|---|
| 0–5k | 33 | 109 | 15 | 0.04 | 0.50 | 0.75 | 0.72 |
| 5–10k | 31 | 59 | 16 | 0.04 | 0.57 | 0.92 | 0.84 |
| 10–15k | 14 | 15 | 15 | 0.02 | 0.56 | 0.90 | 1.00 |
| 15–20k | 11 | 9 | 15 | 0.02 | 0.58 | 0.91 | 0.99 |
| 20–25k | 9 | 4 | 15 | 0.02 | 0.55 | 0.90 | 1.00 |
| 25–30k | 12 | 10 | 16 | 0.02 | 0.53 | 0.89 | 1.00 |
| 30–35k | 11 | 22 | 16 | 0.02 | 0.54 | 0.90 | 1.00 |
| 35–40k | 11 | 13 | 16 | 0.02 | 0.63 | 0.91 | 1.00 |
| 40–45k | 9 | 7 | 15 | 0.01 | 0.58 | 0.91 | 1.00 |
| 45–50k | 11 | 18 | 15 | 0.02 | 0.52 | 0.87 | 1.00 |

No deaths. Falls are mild (damage ≤ 0.04, healed). The world model kept learning: loss 166 → 57 → 43 →
39 (means over 2.5k steps at 0, 10k, 25k and 47.5k), vision error 149 → 28, joint-sense error 3.2 → 0.68.
Interoception error stayed flat (0.60 → 0.54).

Two behaviours to watch. The policy learned to **vocalise on nearly every step**: 33k voiced syllables and
53k attempts blocked for lack of breath, in 102k body-steps. That keeps the caregiver close and talking,
the same pattern as Phase 1's run B. **Grasps fell** from 109 per 5k steps to 4–22 although the toys stayed
within reach (0.11–0.24 m in the checkpointed worlds). A probe (400 steps, newborn vs 25k weights, same
seed) points at the Moro reflex: it was active 43 % of the time with the trained policy against 18 % at
birth, because the caregiver's speech near a constantly crying infant is a stream of loud onsets, and
Moro flings the arms out with open hands. The Moro prior has no habituation; a real one habituates.

### (b) Reach-and-grasp against random actions

40 episodes per controller, 10 world-s each, the same seeded toy positions for every controller
(`phase4/rg_*.json`). Success = a toy held for 4 consecutive steps.

| Brain | Seed | Agent | Reflexes only | Policy only | Random | Agent − random | p | Pass |
|---|---|---|---|---|---|---|---|---|
| newborn | 0 | 0.175 | 0.225 | 0.200 | 0.150 | +0.025 | 0.38 | no |
| 20k steps | 0 | 0.250 | 0.225 | 0.175 | 0.150 | +0.100 | 0.13 | no |
| 25k (the life's gate) | 1000 | 0.275 | – | – | 0.175 | +0.100 | 0.14 | no |
| 50k steps | 0 | 0.225 | 0.225 | 0.150 | 0.150 | +0.075 | 0.20 | no |
| 50k steps | 1 | 0.250 | 0.250 | 0.100 | 0.200 | +0.050 | 0.30 | no |
| 50k steps | 1000 | 0.275 | 0.275 | 0.050 | 0.175 | +0.100 | 0.14 | no |
| 50k steps (the life's gate) | 1001 | **0.375** | **0.375** | 0.125 | 0.175 | +0.200 | **0.023** | **yes** |

**The gate passed at 50k and unlocked Stage C, but the pass is not learning.** On every seed the trained
agent scores exactly what a newborn brain with only its reflexes scores, and the policy without
reflexes is below random. Pooled over the four 50k seeds (160 episodes each), agent and reflexes-only
both reach 0.281 against random's 0.175 (z = 2.26, p = 0.012). The reflexes really do beat random by about
0.1, but that is below the 0.15 margin, and the gate's seed 1001 happened to be a favourable draw.

Why the policy has no effect: babbling's β returned to 1 after 10k steps (it fell to 0.43 early, then
the competence test kept preferring babbling). Babbling covers every continuous dimension at
activation 1, so the blend (`(1 − w)·policy + w·reflex`, w = β·activation) executes pure babbling and
ignores the policy's body actions entirely. The policy controls only the voice, and there it learned to
cry. The probe shows the trained policy's own arm and hand outputs are saturated at ±1; they are
simply never executed.

**Criterion (b) is not met in substance.** The life's own gate passed, but a reflex-only brain passes it
just as well, and on independent seeds no controller clears the margin.

### (c) Compute budget

| | Parameters | Replay (capacity) | Measured |
|---|---|---|---|
| `configs/infant.yaml` (the acceptance life) | 1.31 M | 0.53 GiB | process RSS 0.8–1.5 GB over the life |
| infant with the default brain, 32 px views | 5.53 M | 1.37 GiB | not run |
| infant with the default brain, 64 px views | 6.81 M | 4.80 GiB | not run |
| Stage A default (for comparison) | 6.71 M | 1.31 GiB | |

All far under the 50 M-parameter budget. **VRAM was not measured** (no GPU here); replay is numpy in CPU memory, so
the GPU holds only the networks (≤ 6.8 M parameters), their optimisers and one training batch, which
should be far below the 12 GB budget; the notebook's speed cell measures it on a T4. The life ran at
about 4.5 steps/s (9 body-steps/s) of wall time on 4 cores with 2 bodies, part of the time sharing the CPU
with tests and probes; 51k steps took 3 h 10 min.

### (d) Ablation switches

Every new sense (`world.body.senses.*`: stereo, foveation, binaural, touch_zones, pain, temperature,
vestibular, joint_sense, interoception, voice_breath) and every prior (`brainstem.reflexes.*`: rooting,
mouth (suck), grasp, startle (Moro), pain_withdrawal, orienting, novelty, babbling, cry, sleep_need,
stepping) has a switch, and `evals/ablate.py
--config configs/infant.yaml` trains and benchmarks one variant per switch. `test_sense_ablations_zero_their_channels`
checks every sense switch. **The ablation table was not run:** at ~3 h per 50k-step life on this machine
it is ~70 CPU-hours, and with the policy unable to act (above) it would only compare reflex sets.

## Tests

`tests/test_phase4.py`, 24 tests (one slow): Stage A spec = the v2 protocol; infant spec shapes;
a v2 client negotiates Stage A; the infant over the bridge equals the infant in process; a wrong body
hash is refused; observations match the spec and stay finite; 20k random steps in Stage C stay finite
(slow); eyelids black the views and label the frame; stereo views differ and the stereo switch blacks
the right eye; binaural cues point at the source and mono removes them; palm contact plus the power
synergy grasps; leaning too far falls with mild pain that heals; the voice costs breath; heartbeat and
breathing follow arousal; every sense switch zeroes its channels; Stage C actions are locked until
unlocked; the caregiver's milk at the cheek is found by rooting; infant reflex masks and the stepping
stub; the brain runs on the infant within the parameter budget; infant resume is exact; the benchmark
and the gate run; Stage A agent shapes are unchanged; the caregiver keeps a reflex-only infant fed (feed
size, mouth feeding, retry, one reused milk object); a memory index loads into a smaller capacity.

Determinism of Stage A against the commit before Phase 4: a 2000-step world hash and a 200-tick life
hash (25 gradient updates) are identical.

## Still broken or not done

* **Learning does not yet show in behaviour.** The policy never acts on the body because babbling (β = 1,
  every dimension) overrides it, so reach-and-grasp measures the reflexes. The Phase 1 design (a reflex
  is inhibited only when the policy's value beats it) keeps babbling on. Possible fixes, which need a
  decision: babbling as exploration noise added around the policy instead of replacing it; or a slow
  developmental schedule for babbling's β; or let the policy act on dimensions where no reflex is
  *specifically* active.
* **The gate cannot tell reflexes from learning.** It compares agent and random only, so a reflex-only
  brain unlocked Stage C here. Requiring the agent to beat the reflexes-only controller as well would
  fix that; the gate is in the immutable core, so it needs a person's go-ahead.
* **Moro without habituation** fires 18–43 % of the time near a talking caregiver and works against
  grasping.
* **Constant vocalising** (also in Phase 1): crying is free apart from breath, and it brings the
  caregiver. Not fixed.
* **Stage C barely exercised:** unlocked at step 50k; in the 1.2k Stage C steps that followed there were
  no rolls (nothing drives `roll` yet: no reflex, and the policy cannot act).
* The acceptance life crashed once (evaluation path, fixed) and was resumed from a checkpoint; it did not
  run 50k steps in one process.
* Not measured: VRAM and speed on a T4, the infant ablation table, the bridge path for the infant over
  a long run (only a short test equals in-process).
* Renderer limits (D-039): of its own body the infant sees only its hands; lying, it sees the sky; head
  pitch is a shear. Heartbeat phase aliases at dt = 0.25 s. Binaural cues cannot tell front from back.
  No contact physics; MuJoCo deferred to Stage D (D-038). Stages D and E are TODO.
* `run.max_steps` counts steps per process, so a resumed life runs that many more steps.
