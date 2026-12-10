# MIND — Design

MIND is a developmental learning agent with simulated drives. It starts with
random weights and learns only from its own experience in a 3D world. We make
**no claim** that it is conscious or sentient; words such as "feels", "sleeps"
or "dreams" name engineered mechanisms that are loosely modelled on infant
development.

This document is the architecture of record. `CLAUDE.md` is the short working
guide; `docs/DECISIONS.md` records every simplification and trade-off.

---

## 1. Processes and data flow

```
 ┌──────────────────────────┐   bridge (ws, msgpack|JSON)  ┌──────────────────────────────┐
 │ World                    │  ── observation ───────────▶ │ Brain process (Python/Torch) │
 │  simworld (Python)       │                              │  runtime.Life                │
 │  in-process or over ws   │  ◀────────────── action ──── │   ├ brainstem (reflexes)     │
 │  physics, body, NPC,     │                              │   ├ drives / hormones        │
 │  physiology, day/night   │                              │   ├ encoders + world model   │
 └──────────────────────────┘                              │   ├ workspace (slots)        │
                                                           │   ├ actor-critic             │
                                                           │   ├ memory (episodic/sem.)   │
                                                           │   ├ sleep / consolidation    │
                                                           │   └ governor, checkpoints    │
                                                           │  SQLite logs ── dashboard    │
                                                           └──────────────────────────────┘
```

* The **world** owns physics, the body, physiology (energy, hydration, body
  temperature, tissue damage, sleep pressure), the caregiver NPC and the
  day/night cycle. It never sees brain internals.
* The **brain** sees only the egocentric observation defined in
  `bridge/schema.json`. Drives and hormones are computed brain-side from
  interoceptive signals and events.
* The world is **simworld**, a Python 2.5D simulator (see DECISIONS D-001:
  Godot was dropped). It can run in-process (fast) or as a separate process
  behind the bridge; the brain runs unmodified on either path.
* Stepping is **lock-step**: the brain sends an action, the world advances
  `dt` world-seconds and replies with the next observation. Life mode paces
  the loop to wall-clock (`time_multiplier`, default 1); childhood mode runs
  as fast as compute allows with several worlds in parallel. The multiplier
  actually achieved is measured and logged every metrics tick.

## 2. Bridge protocol (`bridge/`)

* `bridge/schema.json` is the single shared definition: protocol version,
  every observation field (name, dtype, shape, range), the action vector,
  discrete heads and message types. Python loads it at import.
  `schema_hash` (sha256 of the file bytes) is exchanged in
  the handshake and a mismatch is a hard error.
* Transport: websocket. Binary frames are msgpack; text frames are JSON with
  binary arrays as base64 (kept so a non-Python world could be plugged in
  later). The receiver detects the frame type; `hello` is JSON, and the world
  advertises `encodings` so the client switches to msgpack.
* Messages: `hello` → `welcome{obs}`; `step{action}` → `obs`;
  `command{name,args}` → `ack` (caregiver control, curriculum, layout);
  `bye`.
* `brain.env.Env` is the brain's only view of a world. Implementations:
  `InProcessEnv` (simworld in-process, used by tests and childhood mode) and
  `BridgeEnv` (any world server speaking the schema, e.g. `simworld.server`).

## 3. Observation and action

| Field          | Shape      | Notes |
|----------------|------------|-------|
| `vision`       | 64×64×3 u8 | egocentric RGB from the head camera |
| `depth`        | 64×64 f16  | optional (schema flag) |
| `audio_spec`   | 4×16 f32   | 4 frames × 16 mel-like bins, log-loudness |
| `audio_dir`    | 3 f32      | sin, cos of loudest source azimuth, loudness |
| `touch`        | 7 f32      | force per zone: mouth, hand_l, hand_r, front, back, feet; plus `gentle` (affective touch) |
| `proprio`      | 12 f32     | head pitch, grip l/r, reach, fwd/lat velocity, yaw rate, accel×3, sin/cos heading drift |
| `chem`         | 7 f32      | smell intensity, smell gradient (fwd, lat), taste: sweet, bitter, water, none |
| `intero`       | 6 f32      | energy, hydration, body temp (norm), damage, sleep pressure, asleep flag |
| `time`         | 2 f32      | world time (s), light level as felt on the skin (warmth of sun) |
| `events`       | list       | for logging only (ate, drank, hurt…); **never** fed to the network |

Action: continuous vector in [-1, 1]^7 — `forward, turn, look, grip_l,
grip_r, reach, bite` — plus discrete heads `vocal` (0 = silence, 1..12 =
syllable tokens) and `sleep` (0/1).

Caregiver speech reaches the agent **only as sound**: each syllable token has
a fixed, seeded spectral signature. The agent must learn to segment it.

## 4. Newborn priors (`brain/brainstem.py`)

Each reflex is a function `obs, drives → (action proposal, activation in
[0,1])`, individually toggled in config (`brainstem.reflexes.*`):
startle, pain_withdrawal, mouth (bite when sweet taste/food touch),
grasp (close grip on palm touch), orienting (turn toward loud/sudden sound),
novelty (approach unexplained visual change), babbling (structured OU noise +
syllable babble), sleep_need (forces the sleep flag when pressure > 0.95).

Blending: `a = (1-w) * a_policy + w * a_reflex`, where
`w = activation * β_r` and `β_r` is the per-reflex inhibition weight.
`β_r` starts at 1 and falls as the learned policy proves reliable:
every `inhibition.eval_every` steps the world model imagines short rollouts
from the learned action and from the reflex action; the fraction of cases in
which the learned action reaches at least the reflex action's imagined return
is tracked as an EMA called *competence*; `β = max(β_min_r, 1 − competence)`.
Safety reflexes (pain withdrawal, startle) keep a floor `β_min > 0`.
`β` is logged as `brainstem/blend`.

## 5. Drives and hormones (`brain/drives.py`)

All values in [0, 1], each with set point, decay toward baseline and bounded
updates (`x ← clip(x + Δ, 0, 1)`; stress additionally has a soft cap, its
increase multiplied by `(1 − stress/stress_cap)`).

| Drive        | Source |
|--------------|--------|
| hunger       | 1 − energy |
| thirst       | 1 − hydration |
| fatigue      | sleep pressure |
| temperature  | `|body_temp − 0.5| * 2` |
| pain         | damage signal (fast) |
| curiosity    | ↑ by learning progress, ↓ by stress, slow baseline |
| arousal      | ↑ by loud/sudden sound, pain, surprise; decays fast |
| stress       | ↑ by sustained deviation + pain; decays slowly; capped |
| social_need  | ↑ with time since caregiver contact; ↓ on touch/voice |
| mood         | slow EMA of homeostatic reward + learning progress |

**Homeostatic reward**: `D_t = Σ_i w_i (d_i − s_i)²` over the
homeostatic drives (hunger, thirst, fatigue, temperature, pain, social_need);
`r_homeo = (D_{t-1} − D_t) * scale`. The reward is a difference, so it
cannot be farmed by standing still.

**Neuromodulation** (`brain/neuromod.py`), computed from hormones each step:
* dopamine-like: `lr_scale = 1 + k_da * clip(learning progress)` multiplies
  world-model learning rate on the current batch (via loss weight).
* arousal → actor entropy coefficient and workspace attention temperature.
* stress → curiosity reward weight ↓, reward-for-pain weight ↑ (risk aversion).
* mood → discount γ ∈ [γ_min, γ_max] (patience).
* social_need → weight of social reward and of auditory tokens in salience.

## 6. Brain (`brain/`)

All modules are PyTorch, random init, self-supervised only. Total budget:
< 50 M parameters (default config ≈ 3–5 M so it trains on CPU in CI).

* **Encoders** (`encoders.py`): 4-layer conv for 64×64 vision → 256;
  MLPs for audio, touch, proprio, chem, intero, time features. Each module
  emits one *token* (dim `d_token`) for the workspace and the world model.
* **World model** (`world_model.py`): RSSM with deterministic GRU state
  `h` (256) and Gaussian stochastic state `z` (32). Posterior `q(z|h,e)`,
  prior `p(z|h)`. Decoders reconstruct each modality from `(h,z)` and a
  reward head predicts total reward. Loss = recon + β_kl·KL with free bits.
  **Surprise** = per-step KL(posterior‖prior) in nats, plus per-modality
  reconstruction error of the prior prediction (logged per modality).
* **Curiosity** (`curiosity.py`): an ensemble of 4 one-step latent
  predictors; intrinsic reward = ensemble disagreement (variance),
  normalised by a running std. Learning progress = decrease of the world
  model's loss EMA (fast EMA vs slow EMA).
* **Workspace** (`workspace.py`): `n_slots` (default 6) learned slot queries
  cross-attend over the module tokens (vision, audio, touch, proprio, chem,
  intero, time, world-model state, retrieved memory, inner voice). Attention logits get an
  additive salience bias `log(ε + salience_m)` per token, where salience
  combines modality surprise, drive relevance and goal relevance. The slots
  are broadcast back: the policy and the world-model posterior both condition
  on the slot summary. Slot attention maps are exported to the dashboard.
* **Actor-critic** (`policy.py`): Dreamer-style learning in imagination
  (horizon 15, λ-returns) plus a value regression on real trajectories.
  Actor: tanh-Gaussian for the 7 continuous dims, categorical for `vocal`,
  Bernoulli for `sleep`. Inputs: `(h, z)`, workspace summary, drives,
  time features. Reward = `r_homeo + w_cur·r_curiosity + w_soc·r_social`.
* **Memory** (`memory.py`):
  * Episodic replay: ring buffer of sequences (obs, action, reward, drives,
    surprise, both clocks). Priority = `|emotional intensity| + surprise`.
  * Retrieval: a cosine index over stored latents (`h`); top-k recalled
    latents become one workspace token. Queries can be by similarity, by
    recency or by circadian phase.
  * Semantic: online k-means over latents → concept prototypes, re-clustered
    during sleep.
* **Idle thought** (`imagination.py`): when salience is low and the budget
  allows, start imagined rollouts from recalled latents; logged as
  "daydreams" (start time, seed episode, predicted reward).
* **Learning schedule**: awake: one small update every `train_every` env
  steps; asleep: `sleep.updates_per_tick` large updates from prioritised
  replay. Governor caps both.

### Language, inner voice and self-model (M12)

* **Grounded words** (`learner.word_contrast`): words exist only as sound
  (D-007). Whenever something loud is heard, the audio token and the vision
  token of the same step are projected (`perc.lang_a`, `perc.lang_v`) and
  trained with a symmetric InfoNCE loss against the other heard moments in the
  batch (weight `language.contrast_weight`). Nothing labels which sound goes
  with which object. Because the caregiver names a toy while holding and
  pointing at it, sound–scene pairs that co-occur reliably can come to match.
  The same loss also pairs the caregiver's "nana" with being fed.
* **Inner voice**: once the body has produced `language.inner_after_vocal`
  outward vocalisations, each step the vocal head is sampled a second time.
  That token is never sent to the world; it becomes the `inner` workspace
  token on the next step (embedding `perc.inner`, salience
  `language.inner_salience` while non-silent). It is stored in replay, so
  learning sees the same input. It is logged in the `inner_voice` table,
  separate from outward `vocal` events.
* **Self-model** (`brain/selfmodel.py`), in layers:
  1. body model — error of the world model's *prior* (before the step is seen)
     in predicting proprioception;
  2. interoceptive self-prediction — the same for interoception;
  3. autobiography — per-body episodes cut at birth, death, sleep onset, waking
     or `episode_max_steps`, with event counts and mean drives (`episodes`
     table);
  4. temperament — slow EMAs of activity, vocal rate, turning, social contact,
     time asleep, surprise and hunger/stress/mood baselines.
  These are measured and shown on the dashboard. They do not feed control.
* **Display adapter** (`dashboard/adapter.py`, `adapter.enabled`, off by
  default) glosses syllables with human-written words from
  `configs/lexicon.yaml`. It lives outside `brain/`, a test checks that the
  brain never imports it, and the dashboard labels it as breaking the
  born-from-scratch premise.

## 7. Sleep (`brain/sleep.py`)

Onset when the policy (or the sleep reflex) raises the sleep flag and the
world accepts it (body lies down). During sleep the body is inert, the world
reduces sleep pressure, and the brain: replays prioritised memories (world
model + policy updates), re-clusters concepts, prunes low-priority memories,
and runs dream rollouts that splice latents from two memories. Wake on low
sleep pressure, loud sound or pain. Every sleep logs pre/post world-model
loss on a fixed held-out batch, so consolidation benefit is measurable;
`sleep.enabled=false` is the ablation (fatigue then resets by a forced
short rest with no offline learning).

## 8. Time

* Clocks on every record: `real_t` (unix s) and `world_t` (world s).
* Day length is a config value (default 1200 world-seconds = 20 world-min;
  a "day" is short so development fits a compute budget, see DECISIONS).
* Time features into the brain (`brain/timefeat.py`): log1p of seconds since
  last food, drink, sleep, caregiver contact and pain; an internal circadian
  oscillator (sin, cos) that free-runs and is entrained by light; blackout
  flag + log gap after a restart.
* Felt time: `dt_felt = dt * (1 + a·arousal − b·boredom)`; it scales how far
  the internal oscillator advances and is logged.

## 9. Runtime (`brain/runtime.py`)

`Life` owns: brain, N envs, clocks, drives per body, replay, logger,
governor, checkpointer. Loop: read obs → encode → workspace → policy +
brainstem blend → act → record → maybe train → maybe sleep-consolidate →
maybe checkpoint → maybe publish dashboard snapshot. It never waits for a
user. Kill switch: dashboard button, `make kill`, or a `KILL` file in the run
directory; it checkpoints then exits.

## 10. Persistence

* `runs/<run_id>/life.sqlite`: tables `runs`, `metrics`, `events`, `sleeps`,
  `daydreams`, `benchmarks`.
* `runs/<run_id>/ckpt/<step>/`: `brain.pt`, `optim.pt`, `replay.npz`,
  `state.json` (drives, clocks, rng states, β, step counters). Fork =
  copy a checkpoint into a new run id with a parent pointer.

## 11. Evaluation (`evals/`)

Each benchmark is a function `(brain, seed) → score dict` run on fixed seeds
and replicates, with pass thresholds in `configs/benchmarks.yaml`.
`evals/ablate.py` trains the full agent and each ablation for the same budget
and writes a comparison table.

**Curriculum** (`brain/curriculum.py`, stages in `curriculum.stages`): each
stage fixes the layout level and the caregiver's scaffolding. The default
stages are nursery (level 0, the caregiver feeds from its pocket), weaning
(level 0, no feeding; when the infant is hungry the caregiver walks to food and
points at it, calling "nana"), yard (level 1, food further away, more hazards)
and wild (level 2, no demonstrations). Every `check_every_steps` the life saves
a checkpoint and runs the current stage's gate benchmarks on frozen copies of
its brain. The stage advances only if every gate (`benchmark.field >= value`)
passes. Stages never go back and never advance on a timer. Advancing
regenerates the outdoor layout and keeps the house, time, weather and body
state.

## 12. Safety & self-improvement

* **Experiment loop** (`lab/loop.py`) proposes config diffs only (keys and ranges
  in `lab/policy.py`). It runs each proposal and a control on forks of a life's
  latest checkpoint for the same budget and writes a before/after report from
  the full benchmark suite. It never adopts anything itself.
* **Approval** (`brain/approval.py`): a person types `adopt <id>` at a
  terminal. Adopted diffs go to `configs/adopted.yaml` and apply to new lives.
  A later cycle whose control arm (the adopted settings) regresses past the
  tolerance rolls the latest adoption back automatically.
* **Immutable core** (`brain/immutable.py`): evaluators, thresholds,
  governor, kill switch (`brain/killswitch.py`), approval and the loop policy,
  checksummed in `configs/immutable.sha256`. Verified in CI and before every
  loop action. The loop refuses to run on a mismatch.
* **Rate limits**: the governor caps updates and compute per life. The loop
  policy caps experiments per day and steps per experiment.
* **No network at runtime**: the brain opens only the world bridge (localhost
  by default), the dashboard binds to 127.0.0.1, and the lab writes only inside
  the project.
