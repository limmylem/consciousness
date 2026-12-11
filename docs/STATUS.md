# MIND — current status

Last updated: 2026-12-11, after Phase 5 (indicator mechanisms) and the Phase 6 tooling of the upgrade.
The Phase 6 long run has not been run yet: the user runs it on Colab (`notebooks/run_mind.ipynb`, sections 7–10).
Keep this file current; it is the map of what exists, what is stubbed and how the parts connect.

MIND is a developmental learning agent with simulated drives. Nothing here claims that it is
conscious or sentient.

## How the parts connect

```
simworld.World  (numpy 2.5D ray-caster, physics, physiology, caregiver NPC, day/night, weather)
   │  obs dict per the body spec (bridge/bodies/<name>.json): Stage A = vision 64×64×3 u8, audio,
   │  touch, proprio, chem, intero, time; infant = 4 foveated stereo views, binaural audio, 16 touch
   │  zones, 70 joint senses, vestibular, 15 intero channels, eyelids. events/debug never reach the networks
simworld.InfantWorld (simworld/infant.py, world.body.name = infant): kinematic 42-joint infant,
   │  grasp synergies, falls, physiology/arousal, voice with breath cost, Stage C rolling/crawling
   ▼
brain.env.Env ── InProcessEnv (same process; default, used by tests and childhood mode)
             ├─ WorkerEnv    (world.parallel=process: worlds in spawned worker processes, stepped together)
             └─ BridgeEnv    (websocket client → simworld.server, msgpack frames, schema-hash handshake)
   ▼
brain.runtime.Life.tick()  one brain, B bodies
   ├ brainstem.propose / blend         innate reflexes, per-reflex inhibition β
   ├ agent.act  (learner.LearningAgent) encoders (+ self token) → workspace (slot attention, attention-
   │                                    schema bias) → RSSM posterior, retrieval, actor sample, inner voice,
   │                                    vision-quality gate; meta heads: confidence, reality tag, agency
   │                                    error; ignition monitor (measurement only)
   ├ brainstem.call_when_unsure        long low confidence → "ma" (innate coupling, D-047)
   ├ env.step_all                      every body's world advances dt = 0.25 world-s
   ├ drives.update                     drives, hormone-like signals, homeostatic reward
   ├ agent.observe / agent.train       replay write, world-model + actor-critic updates, dreams
   ├ selfmodel.tick                    descriptive self statistics
   └ _bookkeeping                      SQLite log (runs/<id>/life.sqlite), snapshot for the dashboard,
                                       curriculum gate checks, deaths and rebirth
   ├ checkpoint.save (every 5 min, on milestones, on stop/SIGTERM) → runs/<id>/ckpt/<step>/ + replay_store/
   │   └ checkpoint.Mirror thread → run.mirror_dir/<id>/ (Google Drive on Colab)
   └ compute meter                     steps/s, ETA, GPU memory, RAM → compute/* metrics and panel
   ▼
dashboard.server (FastAPI on 127.0.0.1, a thread in the same process) reads Life.snapshot and the
SQLite log; it only displays, except for the explicit controls (pause, speed, kill, caregiver).

   └ publish.Publisher (in tick, ≤ 2 records per wall-second, put_nowait, drops when full)
        │  one way only: a spawn queue; nothing comes back
        ▼
observatory.service  (its own process, started by brain/cli.py with the dashboard)
   ├ scene     replica of the world: layout, trails, heat maps, concept places
   ├ timeline  runs/<id>/observatory/timeline.sqlite: states, eye + predicted-frame JPEGs, events,
   │           captions, bookmarks; rolling cap (2 GB) that spares bookmarks
   ├ events    firsts and concerns → notifications (desktop / Discord webhook, off by default)
   ├ narrator  rule-based captions; optional plugin gets copies of events only
   ├ render    Pillow replica renderer: god (orbit / free-fly), follow, map, eyes; 8 overlays
   └ FastAPI on 127.0.0.1:8766 (/, /spectator, /api/*); optional spectator-only port
```

The brain never sees world internals: `events` and `debug` are for logs and evaluation only.

## How to run

```bash
make setup                                   # .venv + editable install (needs torch)
make test                                    # fast tests, CPU only
python -m brain.cli life --steps 2000        # real-time life with the dashboard on 127.0.0.1:8765
python -m brain.cli childhood --config configs/cpu.yaml --steps 20000   # headless, 4 bodies
python -m brain.cli childhood --config configs/infant.yaml --steps 50000 # the Stage B infant body
python -m evals.ablate --config configs/infant.yaml --steps 20000        # infant sense/prior ablations
python -m evals.run --run <run-id>           # benchmark suite + Phase 5 indicator benchmarks on a life
python -m evals.indicators --run <run-id>    # indicator checklist → runs/<id>/indicators.md (make indicators)
python -m evals.long_run --run <run-id> --bench <json> --ablations <json>   # docs/reports/long_run.md
python -m evals.ablate --steps 20000         # ablation table
make world-server                            # simworld over the websocket bridge (port 8770)
```

On Colab, use `notebooks/run_mind.ipynb`: it mounts Drive, starts a new life or resumes the newest
(copying it back from Drive after a VM reset), runs the CLI in the background with the Drive mirror,
and prints the dashboard link (Colab's port proxy). `python -m brain.cli speed` (`make speed`) measures
childhood steps/s for serial and process worlds on the current machine. The notebook has **not been run on
Colab yet**: everything in it except the Colab calls (Drive mount, port proxy) was exercised here.

## Parts: done, partial, missing

Status against `docs/DESIGN.md` and this upgrade's brief.

| Part | Status | Notes |
|---|---|---|
| Bridge protocol (`bridge/`) | done; v3 in Phase 4 | protocol 3 with body specs (`bridge/bodies/`) and a body hash; v2 clients get Stage A (D-037) |
| World (`simworld/`) | done | 2.5D, Python only (Godot dropped, D-001). No headless GPU rendering is involved |
| Senses | done | vision, audio + direction, touch (7), proprio, smell/taste, intero, time |
| Mortality and rebirth | done | D-005 |
| Drives, hormones, homeostatic reward | done; arousal reworked in Phase 1 | see "Phase 1" below |
| Brainstem reflexes | done; inhibition reworked in Phase 1 | per-reflex competence since Phase 1 |
| Runtime, clocks, blackout | done | blackout gap uses wall-clock time between checkpoint and resume |
| Checkpoints | done (Phase 2) | exact resume, atomic, every 5 min, keep 5 + milestones, incremental replay chunks, Drive mirror, SIGTERM, metadata (run id, seed, git commit, config) |
| Encoders, RSSM world model | done | in `brain/nets.py` (DESIGN names `encoders.py`/`world_model.py` do not exist as files) |
| Curiosity (ensemble disagreement) | done | in `nets.py` + `learner.py` |
| Actor-critic in imagination | done | in `learner.py` (no separate `policy.py`) |
| Workspace | done; slot-diversity loss added in Phase 1 | `brain/workspace.py` |
| Episodic memory, retrieval, concepts | done | `memory.py`, `retrieval.py` |
| Idle imagination, dreams | done | in `learner.py` (no separate `imagination.py`/`sleep.py`) |
| Neuromodulation | done | inside `learner.py` (`_neuromod`), no `neuromod.py` file |
| Sleep consolidation | done | held-out loss before/after each sleep |
| Curriculum | done | benchmark-gated, gates are untuned guesses |
| Grounded words, inner voice, self-model | done (unmeasured) | M12 |
| Experiment loop + approval + immutable core | done | M13 |
| Dashboard | done; brightness, slot similarity, reflex competence panels added in Phase 1; Phase 5 panels and the indicator checklist added | observatory views are in the observatory's own page (Phase 3) |
| Benchmarks and ablations | done; Phase 5 indicator benchmarks and meta ablations added | never run on a long life yet; the Phase 6 notebook runs them |
| Colab notebook, Drive checkpoints, resume test | done (Phase 2); notebook untested on Colab | kill/resume tests: SIGTERM loses nothing, SIGKILL loses ≤ the interval |
| Childhood mode parallel worlds | done (Phase 2) | `world.parallel: process` (default serial, see D-031); time multiplier honoured; steps/s, ETA, GPU, RAM in the compute panel |
| Observatory (god view, replay, event feed) | done (Phase 3) | separate process, replica renderer (D-033), one-way queue (D-034), timeline with cap and bookmarks, fork from retained checkpoints (D-035), events, narrator, notifications, delayed spectator (D-036). Not yet used on Colab |
| Human body, Stage B (infant) | done (Phase 4) | `simworld/infant.py`, `configs/infant.yaml`; stereo foveated eyes with eyelids, binaural ears, 16 touch zones with pain and temperature, vestibular, joint sense, interoception linked to drives, five-finger hands through 3 synergies per hand, voice with breath cost, falls that heal. Kinematic physics (D-038). Every sense has a switch (`world.body.senses`) |
| Infant priors | done (Phase 4) | rooting, suck, palmar grasp, Moro, pain withdrawal, orienting, novelty, babbling, cry; stepping stub (D-042) |
| Stage gating, Stage C | done (Phase 4); C is simple | reach-and-grasp gate every 25k steps unlocks C: roll and CPG crawl modulated by the policy (D-043, D-044). Stages D and E are TODO |
| Indicator mechanisms (Phase 5) | done; unmeasured in a long life | `brain/meta.py`: attention schema (predicts and biases attention), metacognition (confidence, calibration, acts on uncertainty), reality monitoring, self token, agency forward model, ignition monitor. Each has a switch, metrics, a dashboard panel, tests and an ablation (D-046 … D-049) |
| Indicator benchmarks, self-report harness, checklist | done | `evals/indicator_benchmarks.py`, `evals/self_report.py` (immutable core), `evals/indicators.py`, `docs/indicators.md`; rewritten at every checkpoint, dashboard panel. Default build: 3 implemented, 11 partial, 1 missing (HOT-4); a score is never evidence of consciousness |
| Long run report (Phase 6) | tooling done; **not run** | `configs/infant_gpu.yaml`, notebook sections 7–10, `evals/long_run.py` (D-050). The user runs the ≥ 200k-step life, the evaluation and the ablations on Colab; `docs/reports/long_run.md` is a placeholder until then |

## Known problems

* **Learning has not been shown to beat reflexes alone.** No long life exists yet.
* **Infant body: in the Phase 4 life the policy never acted on the body** (babbling at β = 1 replaced it), and
  reach-and-grasp equalled a reflex-only newborn. Fixed in code by D-045 (babbling is noise around the
  policy's action; the gate must beat reflexes-only; Moro habituates), **but no life has run since**: whether
  the policy now learns to reach is the main open question for the Phase 6 run.
* **Phase 5 mechanisms are unmeasured in a trained brain.** Short checks (800–1200 steps on `cpu.yaml`):
  metacognition and ignition passed; agency passed in one of two; the attention schema's KL beat a constant
  predictor but its top-1 gain stayed ~0 (fails); the self token was no better than "no change"; self-report
  scored 0. A newborn infant brain fails all six, as expected. Ignition bimodality can come from softmax
  saturation alone. See docs/reports/phase5.md.
* A pre-Phase-5 checkpoint loads, but benchmarking it needs the meta modules switched off (the immutable
  `load_weights` expects every current module, D-049).
* Infant renderer: only the infant's hands of its own body are drawn, a lying infant sees sky, head pitch
  is a shear. Heartbeat phase aliases at dt = 0.25 s. Binaural cues cannot tell front from back. No contact
  physics (D-038). The infant ablation table has not been run. `run.max_steps` counts per process.
* The default brain (~6.7 M parameters) is slow on CPU: 4.9 body-steps/s with 4 bodies on 4 cores
  (Phase 2 measurement); use `configs/cpu.yaml` for local work. **T4 speed has not been measured** (no GPU
  here); the notebook's speed-test cell measures it.
* The governor caps gradient updates at 20 per wall second (`governor.max_train_updates_per_s`). On a GPU
  this cap, not the hardware, may set the learning speed; the compute panel shows the governor pressure.
* A Drive error is reported (`ckpt/mirror_error`, compute panel) but does not stop the life; a mirror copy
  still in progress when the VM dies is lost (the previous one is intact). A crashed world worker process
  stops the life with an error and no final checkpoint; the previous checkpoint is intact.
* The first Colab run's problems and their causes are in `docs/reports/phase1.md`.
* A learned policy (run B, Phase 1) vocalised on 69 % of steps, which summons the caregiver. Watch it.
* Reflex-only bodies rarely drink; no reflex leads to water.
* Observatory: replay shows today's heat maps, not those at the replayed moment; forks start only from
  retained checkpoints (last 5 + milestones), not from any replay moment. The views are a schematic
  replica, not simworld's own rendering; only the eyes view shows real pixels. On a 2-vCPU Colab VM a
  viewer with 4 views competes with the life for CPU. Measured on 2 cores after the fix (nice + render budget):
  median within 5 %, but 2 of 5 runs with a viewer were 12–14 % slower (docs/reports/phase3.md).

## Phase 1 changes (summary; details in docs/reports/phase1.md)

* Vision quality gate: brightness per frame, a reason label for dark frames (night, eyes_closed,
  sleep, dead, blank_error), blank frames excluded from world-model training and replay sampling, vision
  error on non-blank frames logged separately, brightness on the dashboard.
* Sleep no longer starts from a random 5 % policy sample every step (the main cause of black frames).
* Arousal is phasic: onsets of sound, pain and surprise spike it, sustained input habituates, and the
  agent's own voice is discounted (efference copy).
* Workspace slots: orthogonal slot queries, a diversity loss on slot attention, and the slot-similarity metric.
* Ablation switches for all of the above (`evals/ablate.py`: no_vision_gate, level_arousal,
  no_slot_diversity, pooled_reflex_competence, no_reflex_inhibition).
* Reflex inhibition is per reflex: each reflex has its own competence, measured only on the steps
  where it is active and on the action dimensions it controls.

## Phase 2 changes (summary; details in docs/reports/phase2.md)

* Exact resume (D-027): checkpoints hold every piece of state, including RNGs and the last observation;
  a split run equals a straight run bit for bit. After a resume the brain gets the blackout flag and log(gap).
* Incremental replay chunks (D-028), Drive mirror in a background thread with restore after a VM reset
  (D-029), keep 5 + milestones with metadata (D-030), SIGTERM → checkpoint → exit.
* Parallel worlds in worker processes and a per-mode time multiplier (D-031); a `speed` command.
* Compute panel: steps/s, body-steps/s, world speed, ETA to `run.target_steps`, GPU memory, RAM,
  checkpoint and mirror status. The dashboard's "Checkpoint now" no longer races the life loop.
* `notebooks/run_mind.ipynb` (D-032).

## Phase 5 and 6 changes (summary; details in docs/reports/phase5.md and docs/indicators.md)

* After Phase 4 (D-045): additive babbling, Moro habituation, the stage gate must beat reflexes-only.
* `brain/meta.py` with five learned heads and an ignition monitor, own optimiser and seed (D-046); with all
  of them off a life is bit-identical to Phase 4. The self token is a workspace token; the attention schema
  biases the workspace (`control_gain`).
* Innate call-when-unsure coupling in the brainstem (D-047). World `push` command (Stage A and infant).
* Six indicator benchmarks and a self-report checker in the immutable core; the indicator checklist with
  fixed scoring rules (D-048), regenerated at every checkpoint and shown on the dashboard.
* Dashboard panels: attention schema (predicted vs actual, text), metacognition (confidence, calibration),
  reality monitoring (confusion), self token and agency, ignition (share, events), indicator checklist.
* `evals/ablate.py` adds eight meta ablations to both tables, resumes from Drive, uses the same evaluation
  as the long run. `evals/long_run.py` writes the report with plots and a rule-based assessment (D-050).
* `configs/infant_gpu.yaml`, `run.stop_at_step`, notebook sections 7–10.

## Phase 4 changes (summary; details in docs/reports/phase4.md)

* Bodies are data (`bridge/bodies/stage_a.json`, `infant.json`); bridge protocol 3 negotiates the body and
  still serves v2 clients with Stage A (D-037). Stage A is bit-identical to before Phase 4.
* The brain is sized from the body spec: stereo foveated views as image channels (D-039), two-ear audio
  (D-040), the infant's 27 continuous actions (head, eyes, eyelids, arms, 3 hand synergies per hand,
  mouth, legs, lean, Stage C roll/crawl) and 13 vocal tokens.
* Interoception linked to drives and an autonomic arousal that sets heart and breathing rate (D-041).
* Infant priors in the brainstem, each switchable; no reaching prior on purpose (D-042).
* Reach-and-grasp benchmark against a random-action baseline; stage gate every 25k steps (D-043);
  Stage C rolling and crawling from rhythmic patterns (D-044).
* `evals/ablate.py` has an infant table: one variant per sense switch and per prior.
