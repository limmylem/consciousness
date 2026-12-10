# Milestone log

## M0 — repo, tooling, docs (done)
- `pyproject.toml`, `Makefile`, ruff + mypy config, GitHub Actions CI (CPU torch, Python 3.11).
- `brain/config.py`: every tunable typed with pydantic; `configs/default.yaml` is generated from it;
  `configs/tiny.yaml` for tests. CLI overrides with `--set a.b=c`.
- `CLAUDE.md`, `docs/DESIGN.md`, `docs/DECISIONS.md`.

## M1 — bridge, world, random agent end to end (done)
**Works**
- `bridge/schema.json` is the single protocol definition (observation fields, action vector, messages);
  `bridge/sounds.json` holds the world's sound signatures. Websocket transport, msgpack binary frames with
  JSON fallback, protocol version + schema hash checked in the handshake.
- `simworld/`: a 40×40 m world with a house (bed, hot stove, interior partition), garden with fruit bushes
  that regrow, a pond with a cold deep centre, thorn bushes, bitter mushrooms, toys and boxes, day/night
  lighting and temperature, rain and thunder, ambient sounds, and the caregiver NPC (responds to crying,
  feeds, comforts, names objects while pointing, mirrors syllables; human takeover via commands).
  The body: locomotion, head pitch, two grippers with reach, a mouth (eat, drink), physiology.
  All senses in the schema: 64×64 RGB vision (optional depth), audio spectrogram + direction, touch per
  zone, proprioception, smell and taste, interoception, time.
- `brain/env.py`: the brain's only view of a world, in-process or over the bridge.
- `brain/random_life.py` + `python -m brain.cli random`: random-action body, metrics and events in
  SQLite with both clocks.

**Measured**
- Rendering + stepping: about 1.5 ms per step on CPU (64×64).
- Bridge and in-process worlds give bit-identical observations for the same seed and actions (test).

**Decisions**: D-001 (Godot dropped at the user's request), D-003 to D-008.

**Stubbed / not yet**: everything in the brain beyond random actions; `life`/`childhood` CLI modes (M4).

## Mortality (user request, 2026-12-10)
The body can die (injury, starvation, dehydration); see D-005. Default `run.on_death: rebirth` keeps the
brain and memories and gives a new body; `new_life` starts a fresh brain in a new run; `stop` ends.
Death is terminal in replay and carries the value of maximal deviation forever (D-010).

## M2 — senses and world features (done)
Tests check that each sense responds to what it should: hearing direction and distinct syllables, smell
gradient toward food, touch on walls, head pitch in proprioception, depth, day/night brightness, and that an
object behind the house partition is invisible until it is moved into view.
Added a 7th touch channel, `gentle` (affective touch), so caregiver comfort reaches the drives through a sense.
**Bug found and fixed:** at full speed the body moved further per step than its radius and walked through
walls; movement is now swept in sub-steps (also for thrown objects).

## M3 — drives, homeostatic reward, brainstem (done)
- `brain/drives.py`: hunger, thirst, fatigue, temperature, pain, social need from interoception and gentle
  touch; curiosity, arousal, stress (soft cap), mood as bounded dynamics. Reward = drive reduction + level
  term (D-010). Tested: eating is rewarded, death scores below a bad life, all values stay in [0, 1] under
  5,000 steps of maximal deprivation, stress stays under its cap.
- `brain/brainstem.py`: startle, pain withdrawal, mouth, grasp, orienting, novelty, babbling, cry (D-009),
  sleep need. Each toggleable. Blending and reflex inhibition (`beta`, floors for safety reflexes, sleep need
  never inhibited). A reflex-only body runs 800 steps with drives in range.
**Not yet measured:** whether reflexes alone keep the body alive (needs the benchmark suite, M11).

## M4 — continuous runtime, clocks, run modes, checkpoints (done)
- `brain/runtime.py` `Life`: one brain, B bodies; sense → brainstem + policy blend → act → drives →
  record → train → log; never waits for a user. Life mode paces to the wall clock (`time_multiplier`),
  childhood mode is unpaced with parallel worlds; the achieved multiplier is measured and logged.
- `brain/clocks.py`: real and world clocks; time since food, drink, sleep, contact, pain (from senses only);
  a circadian oscillator entrained by light; felt time from arousal and boredom; blackout flag and gap.
- `brain/checkpoint.py`: atomic checkpoints of the whole life (agent, drives, brainstem, clocks, rng, and
  the in-process worlds), resume with a blackout signal, fork into a new run with a parent pointer.
- `brain/governor.py`: parameter budget, token bucket on updates per second, replay size, wall-clock limit.
- Kill switch: `python -m brain.cli kill --run <id>` (or `make kill`), which checkpoints then exits.
- `python -m brain.cli life | childhood [--resume --run ID] | fork`.
**Stubbed:** the agent is `NullAgent` (zero policy, reflexes act) until M5/M6.

## M5 — encoders and world model (done)
- `brain/nets.py`: conv vision encoder + MLP encoders, one token per sense; RSSM (GRU deterministic state,
  Gaussian stochastic state); decoders for every sense, reward and continuation; KL balancing with free nats.
- Surprise = KL(posterior ‖ prior) per step, normalised by a running mean, logged as `agent/surprise`;
  per-modality reconstruction errors logged as `wm/err_*`.
- **Measured:** on a fixed replay of 120 steps, 60 updates cut the world-model loss by more than 30% (test).
  In a sleep test the held-out loss fell from 150.9 to 12.6 across one sleep (early training, so most of that
  is ordinary learning, not a sleep-specific effect).

## M6 — policy learning, curiosity, reflex inhibition (done, not yet shown to help)
- Actor-critic in imagination (λ-returns, slow critic, return normalisation); tanh-Gaussian motor actions,
  categorical vocalisation, Bernoulli sleep; dynamics backprop for continuous, REINFORCE for discrete.
- Curiosity = disagreement of an ensemble of next-embedding predictors; learning progress = slow vs fast
  EMA of the world-model loss.
- Neuromodulation wired in: dopamine-like progress → world-model loss weight; arousal → exploration noise,
  entropy bonus, attention gain; stress → lower curiosity weight; mood → discount factor.
- Reflex inhibition: every `inhibition_eval_every` steps the world model imagines the learned action and the
  reflex action; competence is the EMA of "learned ≥ reflex"; β = max(floor, 1 − competence).
- Prioritised replay with death stored as a terminal transition.
- **Measured:** about 6.3 M parameters at default sizes (~1.5 s per update on 4 CPU cores); `configs/cpu.yaml`
  ≈1 M parameters at ≈19 env steps/s including learning.
- **Not yet shown:** that learning beats reflexes alone. A first comparison was started before M7/M8 and
  was stopped (CPU contention made it far too slow). See the experiment entry below when it lands.

## M7 — episodic memory, retrieval, idle imagination (done)
`brain/retrieval.py`: a latent index (similar / recent / same time of day queries) and online k-means concepts.
The recalled episode enters the workspace as a token. Idle thought and dreams train the policy on imagined
rollouts from recalled (or spliced) memories; logged in `daydreams` (D-015).

## M8 — workspace and neuromodulation of learning (done)
`brain/workspace.py`: slot attention over 9 tokens with salience bias and arousal-driven gain, feeding the
posterior (D-011, D-012). `workspace.enabled=false` is the ablation. Attention maps reach the dashboard.

## M9 — sleep and consolidation (done)
Per sleep: held-out world-model loss before and after, extra replay updates, pruning of the least important
memories, concept re-clustering and spliced-memory dreams; all in the `sleeps` table. `sleep.enabled=false`
is the ablation (the body still sleeps; no offline learning).
**World fix:** the caregiver's voice was loud enough to wake the body; it is now below the wake threshold and
the caregiver leaves a sleeping body alone.

## M10 — dashboard, caregiver and curriculum (done)
- `dashboard/`: camera next to the world model's reconstruction, drives, workspace attention heatmap with
  salience, drive history, surprise, learning curves, reflex β, time controls, compute, kill switch,
  caregiver controls (take over, go to, come, feed, comfort, speak), memory browser with thumbnails
  (by intensity, recency, time window or drive), concept map, sleep log, deaths, benchmarks, events.
  Binds to 127.0.0.1 only (refuses other hosts).
- Caregiver NPC is from M1.
- Automatic curriculum (`brain/curriculum.py`, D-017): nursery → weaning → yard → wild, advanced only when
  the stage's benchmark gates pass. Gate checks run every `curriculum.check_every_steps` on frozen copies of
  the brain; results and advances are logged as `curriculum_check` / `curriculum_advance` events, and the
  stage is checkpointed.
- Caregiver food demonstrations (`demo_food`): when scaffolding says so and the infant is hungry, the
  caregiver walks to the nearest fruit, points at it and calls "nana" until the infant arrives (≤ 20 s).
- Tests cover gate logic, in-place layout regeneration, demonstrations and an advance with stubbed results.
  **Not shown yet:** that any real life passes the nursery gate (foraging ≥ 0.25 with stable survival).
  Gates are untuned first guesses.

## M11 — benchmark suite and ablation runner (done; results pending)
- `evals/benchmarks.py`: reflex integration, foraging, object permanence (violation of expectation),
  causal prediction (vs copy-last-frame), habituation + dishabituation, memory use, time awareness
  (sleep-onset phase concentration), social following (pointing), stability; language grounding is a
  placeholder until M12. Thresholds in `configs/benchmarks.yaml`; results go to the run's `benchmarks` table.
- `evals/ablate.py`: full, no_sleep, no_curiosity, no_workspace, no_drives, no_priors, no_learning with the
  same budget, writing a markdown comparison.
