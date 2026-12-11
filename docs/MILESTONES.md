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
  (sleep-onset phase concentration), social following (pointing), stability, and language grounding
  (added in M12). Thresholds in `configs/benchmarks.yaml`; results go to the run's `benchmarks` table.
- `evals/ablate.py`: full, no_sleep, no_curiosity, no_workspace, no_drives, no_priors, no_learning (and, since
  M12, no_curriculum and no_language) with the same budget, writing a markdown comparison.

## M12 — grounded language, inner voice, self-model (done; stretch goals, unmeasured)
- Words are sound only. A contrastive loss (`learner.word_contrast`, D-018) aligns what is heard with what
  is seen at the same moment, against other heard moments in the batch. Nothing labels the words.
- The inner voice (D-019) is a second, never-emitted sample from the vocal head. It starts after 50 outward
  vocalisations, re-enters as the 10th workspace token on the next step, and is logged in its own
  `inner_voice` table, separate from outward `vocal` events.
- The self-model (`brain/selfmodel.py`, D-020) has four layers: body-model and interoceptive self-prediction
  errors from the world model's prior, an autobiography (`episodes` table, cut at birth, death, sleep and
  wake), and a temperament vector of slow behaviour and drive statistics. All are shown on the dashboard and
  logged as `self/*`. They are descriptive and do not feed control.
- The display adapter (`dashboard/adapter.py`, D-021) is off by default, a human-written lexicon, and
  labelled on the dashboard as breaking the born-from-scratch premise. A test checks that `brain/` never
  imports it.
- The language-grounding benchmark scores a word-to-view probe (chance 0.25) and also reports looking
  toward the named toy (chance 0.5) and naming (chance ≈ 0.25).
- **Not measured:** none of this has been trained long enough to say whether word–object associations form.
  Looking and naming are expected to sit at chance, because nothing rewards the policy for them.
  "Asking for food or comfort" is only the innate cry so far.

## M13 — sandboxed experiment loop (done)
- `brain/immutable.py`: the immutable core (benchmarks, thresholds, summary, governor, kill switch,
  approval system, loop policy and itself) with sha256 checksums in `configs/immutable.sha256`, verified in
  CI (`make verify-core`) and before every loop action. `make immutable` re-records them and is for humans
  only.
- `lab/policy.py` (core): the search space (hyperparameters, module switches, loss weights, each with a
  range), at most 3 keys per proposal, 12 experiments per day, 50 k steps per experiment, and the regression
  tolerance.
- `lab/loop.py`: a rule-based proposer maps failing benchmarks to a written hypothesis, or explores at
  random and says so. Each experiment forks the base life's latest checkpoint twice (control and candidate),
  trains both for the same steps, scores both on the full suite, and writes `report.md` (before/after) and
  `results.json`. Writes stay under `runs/lab`; a lab directory outside the project is refused.
- `brain/approval.py` (core): adoption needs a person at a terminal typing `adopt <id>`. Adopted changes go
  to `configs/adopted.yaml`, which `brain.cli` applies to new lives (`--no-adopted` to skip). A cycle rolls
  back the latest adoption automatically if the control arm (the adopted settings) falls below its
  approval-time objective by more than the tolerance.
- Tests: core intact, tampering detected, policy limits, the loop never calls approve/reject, and a full
  propose → run → (wrong phrase refused) → approve → regression rollback cycle on a tiny brain.
- **Limitations:** one fork per arm, so small differences are noise. The proposer's rules are hand-written
  guesses. The loop has not yet been run on a long life.

## Upgrade Phase 0 + 1 — orientation and first-run fixes (done)
Report: `docs/reports/phase0.md`, `docs/reports/phase1.md`. State of every part: `docs/STATUS.md`.
- **Black vision** was sleep, not rendering: an untrained policy fell asleep ~5 % of steps and the
  sleep reflex held it; sleeping bodies see black (78 % of frames in a reproduction). The world now
  refuses sleep below sleep pressure 0.35 (D-022). New `brain/vision_quality.py` labels dark frames
  (sleep, eyes_closed, night, dead, blank_error), keeps blank_error frames out of learning and logs
  brightness; dashboard panel added. Awake daytime frames above threshold: 100 %.
- **Arousal** responds to change with habituation and an efference copy of the body's own voice
  (D-024): mean 0.93 → 0.29–0.37. A 100k-step test checks that no drive is pinned without a reason.
- **Workspace slots** no longer collapse (orthogonal queries + diversity loss, D-025): similarity
  0.9996 → ~0.5, with unchanged world-model learning over four seeds.
- **Reflex inhibition** is per reflex and needs evidence (D-026); untrained brains keep β = 1.
- The old "world model learns on fixed data" test passed only because frames were black; it now
  measures a fixed batch. A pre-existing failing test (attention shape 9 vs 10 tokens) was fixed.
- **Not shown:** that learning beats reflexes; that diverse slots or per-reflex β help any benchmark.

## Upgrade Phase 2 — robust long runs on Colab (done; notebook not yet run on Colab)
Report: `docs/reports/phase2.md`. Decisions D-027 … D-032.
- **Exact resume:** a life split by a checkpoint continues bit for bit (weights, replay, drives, clocks,
  world). After a real resume the brain gets the blackout flag and log(gap).
- **Checkpoints:** every 5 min, atomic, keep 5 + milestones (50k steps, curriculum advances), replay saved
  as incremental immutable chunks, run id / seed / git commit / config inside, SIGTERM → checkpoint → exit.
- **Drive:** background mirror (`run.mirror_dir`) with restore after a VM reset; `--resume --run latest`.
- **Childhood:** worlds in worker processes (`world.parallel: process`), time multiplier honoured, compute
  panel with steps/s, ETA, GPU memory and RAM; `make speed`.
- **Measured (CPU, 4 cores):** default brain 4.9 body-steps/s with 4 bodies; reflex-only worlds 1.9–2.2×
  faster in worker processes, but with learning on, workers gave ≤4 % because updates take ~90 % of a step.
  SIGTERM lost nothing; SIGKILL lost less than one checkpoint interval.
- **Not shown:** T4 speed and the notebook on real Colab/Drive (no GPU or Drive here).

## Upgrade Phase 3 — the observatory (done; not yet used on Colab)
Report: `docs/reports/phase3.md`. Decisions D-033 … D-036.
- A read-only window in its own process (port 8766). The life publishes ≤ 2 records per wall-second
  into a queue it never waits on, and nothing comes back. A life with and without it is bit-identical (tested).
- Views from a replica of the scene (simworld cannot render a second camera): god view with orbit and
  free-fly, follow cam, top-down map, the agent's eyes beside the world model's predicted frame,
  1/2/4-view grid. Eight toggleable overlays: drives, attention rays, prediction ghost, recall
  marker, trail, heat maps, concept labels, caregiver proximity.
- Timeline with replay (scrub, 0.5–64×, jump to events), bookmarks that survive a 2 GB rolling cap, and
  forks from retained checkpoints. Event feed (firsts, concerns) with optional desktop/Discord
  notifications (off by default), rule-based captions, a delayed spectator page with no controls.
- **Speed:** publishing costs < 1 %. Rendering for a viewer cost 12 % on 2 cores until the observatory
  was niced and given a CPU budget. After that the medians are within 5 %, but 2 of 5 viewer runs were
  still 12–14 % slower.
- **Not shown:** use on Colab and on a T4; real notification delivery.

## Upgrade Phase 4 — the human body, Stage B (done; reach-and-grasp acceptance not met in substance)
Report: `docs/reports/phase4.md`. Decisions D-037 … D-044.
- Bodies are data (`bridge/bodies/`); bridge protocol 3 negotiates the body; v2 clients still get Stage A,
  which is bit-identical to before.
- An infant body (Stage B): stereo foveated eyes with eyelids, two ears with time and level differences,
  16 touch zones with pain and temperature, vestibular, joint sense, interoception linked to drives,
  five-finger hands through grasp synergies, a voice that costs breath, falls with mild pain that heals.
  Kinematic physics in simworld (no Godot, no MuJoCo yet). Every sense and prior has a switch.
- Infant priors: rooting, suck, palmar grasp, Moro, pain withdrawal, orienting, novelty, babbling, cry;
  stepping stub. No reaching prior, on purpose.
- Reach-and-grasp benchmark against random actions; a gate every 25k steps unlocks Stage C (rolling,
  CPG crawling modulated by the policy). Stages D and E are TODO.
- Two bugs found by the acceptance run and fixed before it was restarted: an infant sat up with its
  trunk still at the lying angle fell straight back (fixed before, but the first run had started on the
  older code), and the infant died of thirst because the caregiver could not feed enough and could
  deadlock next to a body that does not move.
- A third bug crashed the life at 20k (evaluation index capacity); fixed, resumed from the checkpoint, ran to 51k.
  No deaths, falls mild, world model kept improving (loss 166 → 39).
- **Reach-and-grasp:** the life's gate passed at 50k (0.375 vs random 0.175, p = 0.023) and unlocked Stage C,
  but a reflex-only newborn scores the same on every seed; on independent seeds no controller clears the
  margin. The policy never acts on the body: babbling (β = 1, all dimensions) overrides it, and it learned
  to vocalise on nearly every step instead. **Learning did not improve reach-and-grasp.**
- Budget: 1.3 M parameters (acceptance config), ≤ 6.8 M for the default-size infant; VRAM not measured.
  The infant ablation table was not run.

## Upgrade Phase 4 fixes (done; not yet run in a life)
Decision D-045. Babbling is exploration noise around the policy's action instead of replacing it; Moro
habituates; at the user's request the reach-and-grasp gate must also beat the reflexes-only controller by 0.1
(immutable core, `make immutable`). No life has run since: the Phase 6 run is the test.

## Upgrade Phase 5 — indicator mechanisms (done; measured only in short checks)
Report: `docs/reports/phase5.md`. Checklist: `docs/indicators.md`. Decisions D-046 … D-049.
- `brain/meta.py`: attention schema (predicts the workspace's attention, describes it in text and biases it),
  metacognition (confidence with ECE, Brier and AUROC; low confidence raises exploration and, through an
  innate brainstem coupling, calls the caregiver), reality monitoring (perceived / recalled / imagined, with a
  confusion matrix), a self token in the workspace that predicts its own drives, an efference-copy agency model
  with a world `push` command, and an ignition monitor that logs each crossing with its trigger token.
  Every one has a switch, metrics, a dashboard panel, tests (`tests/test_phase5.py`) and an ablation.
- With all of them off a life is bit-identical to the Phase 4 code; meta heads add 0.18–0.25 M parameters.
- Six indicator benchmarks and a self-report checker that tests every report against the logged state (both in
  the immutable core). The indicator checklist (15 properties from Butlin et al. 2023) is scored by fixed rules,
  rewritten at every checkpoint and shown on the dashboard. Default build: 3 implemented, 11 partial, 1 missing.
- **Measured:** only in short checks (≤ 1200 steps on `configs/cpu.yaml`). Metacognition and ignition
  passed, agency passed in one of two, reality monitoring passed in one of two; the attention schema did not
  beat a constant guess at top-1, the self token did not beat "no change", self-report scored 0. None of this
  says anything about experience.

## Upgrade Phase 6 — evaluation and the long run (tooling done; the run is the user's, on Colab)
Decision D-050. The benchmark suite runs the indicator benchmarks; `evals/ablate.py` covers every Phase 5
module (8 variants) and the infant senses and priors, resumes from Drive and writes a comparison table;
`evals/long_run.py` writes `docs/reports/long_run.md` with plots and a rule-based assessment;
`configs/infant_gpu.yaml` and notebook sections 7–10 run the ≥ 200k-step life, evaluation, ablations and report.
**No long run has been done**, at the user's request; `docs/reports/long_run.md` is a placeholder.
