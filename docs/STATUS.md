# MIND — current status

Last updated: 2026-12-10, after Phase 1 of the upgrade (fixes from the first Colab run).
Keep this file current; it is the map of what exists, what is stubbed and how the parts connect.

MIND is a developmental learning agent with simulated drives. Nothing here claims that it is
conscious or sentient.

## How the parts connect

```
simworld.World  (numpy 2.5D ray-caster, physics, physiology, caregiver NPC, day/night, weather)
   │  obs dict per bridge/schema.json (vision 64×64×3 u8, audio, touch, proprio, chem, intero, time,
   │  plus events/debug that never reach the networks)
   ▼
brain.env.Env ── InProcessEnv (same process; default, used by tests and childhood mode)
             └─ BridgeEnv    (websocket client → simworld.server, msgpack frames, schema-hash handshake)
   ▼
brain.runtime.Life.tick()  one brain, B bodies
   ├ brainstem.propose / blend         innate reflexes, per-reflex inhibition β
   ├ agent.act  (learner.LearningAgent) encoders → workspace (slot attention) → RSSM posterior,
   │                                    retrieval, actor sample, inner voice, vision-quality gate
   ├ env.step                          world advances dt = 0.25 world-s
   ├ drives.update                     drives, hormone-like signals, homeostatic reward
   ├ agent.observe / agent.train       replay write, world-model + actor-critic updates, dreams
   ├ selfmodel.tick                    descriptive self statistics
   └ _bookkeeping                      SQLite log (runs/<id>/life.sqlite), snapshot for the dashboard,
                                       curriculum gate checks, deaths and rebirth
   ▼
dashboard.server (FastAPI on 127.0.0.1, a thread in the same process) reads Life.snapshot and the
SQLite log; it only displays, except for the explicit controls (pause, speed, kill, caregiver).
```

The brain never sees world internals: `events` and `debug` are for logs and evaluation only.

## How to run

```bash
make setup                                   # .venv + editable install (needs torch)
make test                                    # fast tests, CPU only
python -m brain.cli life --steps 2000        # real-time life with the dashboard on 127.0.0.1:8765
python -m brain.cli childhood --config configs/cpu.yaml --steps 20000   # headless, 4 bodies
python -m evals.run --run <run-id>           # benchmark suite on a life
python -m evals.ablate --steps 20000         # ablation table
make world-server                            # simworld over the websocket bridge (port 8770)
```

On Colab the first run (`colab1`) used the default config on a T4. There is **no Colab notebook and
no Drive checkpointing yet** (Phase 2).

## Parts: done, partial, missing

Status against `docs/DESIGN.md` and this upgrade's brief.

| Part | Status | Notes |
|---|---|---|
| Bridge protocol (`bridge/`) | done | schema.json with protocol_version 2, msgpack/JSON, hash check |
| World (`simworld/`) | done | 2.5D, Python only (Godot dropped, D-001). No headless GPU rendering is involved |
| Senses | done | vision, audio + direction, touch (7), proprio, smell/taste, intero, time |
| Mortality and rebirth | done | D-005 |
| Drives, hormones, homeostatic reward | done; arousal reworked in Phase 1 | see "Phase 1" below |
| Brainstem reflexes | done; inhibition reworked in Phase 1 | per-reflex competence since Phase 1 |
| Runtime, clocks, blackout | done | blackout gap uses wall-clock time between checkpoint and resume |
| Checkpoints | partial | atomic, keep last 5, local `runs/` only; no Drive, no SIGTERM handler, no milestone keeps |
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
| Dashboard | done; brightness, slot similarity, reflex competence panels added in Phase 1 | |
| Benchmarks and ablations | done | never run on a long life yet |
| Colab notebook, Drive checkpoints, resume test | missing | Phase 2 |
| Childhood mode vectorised worlds | partial | B worlds stepped in a Python loop; no steps/s meter, no ETA, no GPU/RAM panel |
| Observatory (god view, replay, event feed) | missing | Phase 3 |
| Human body (Stage B), body spec, bridge v3 | missing | Phase 4 |
| Consciousness-science indicators | missing | Phase 5. The workspace, self-model and inner voice exist but none is scored |
| Long run report | missing | Phase 6. No life has been trained long enough to say what it learned |

## Known problems

* **Learning has not been shown to beat reflexes alone.** No long life exists yet.
* The default brain (~6.3 M parameters) is slow on CPU (~1.5 s per update on 4 cores); use
  `configs/cpu.yaml` for local work.
* The first Colab run's problems and their causes are in `docs/reports/phase1.md`.
* A learned policy (run B, Phase 1) vocalised on 69 % of steps, which summons the caregiver. Watch it.
* Reflex-only bodies rarely drink; no reflex leads to water.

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
