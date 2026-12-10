# Upgrade Phase 2 — robust long runs on Colab

Date: 2026-12-10. Branch `claude/focused-heisenberg-3sx8k2`. Decisions D-027 … D-032.

## What changed

| Area | Change | Where |
|---|---|---|
| Exact resume | Checkpoints now hold all state a step depends on: weights, Adam state, replay, retrieval index, concepts, the learner's per-step state (19 fields, `LearningAgent.TRANSIENT`), the numpy RNG shared by replay/index/concepts, torch CPU+CUDA RNG, numpy/Python global RNG, full clock state (felt rate, blackout, previous damage), brainstem state (startle timer, previous loudness/damage/vision), surprise EMA, open sleep and self-model episodes, and **the last observation** (re-observing a restored world consumed world RNG). | `brain/learner.py`, `brain/runtime.py`, `brain/clocks.py`, `brain/brainstem.py` |
| Blackout | After a resume the clock features carry blackout = 1 and log(1+gap)/16, gap = wall time since the checkpoint. Switch: `run.blackout_signal`. | `brain/clocks.py`, `brain/runtime.py` |
| Replay persistence | Incremental, immutable compressed chunks (2048 rows per body each) in `ckpt/replay_store/`; a checkpoint lists the chunks it uses; unreferenced chunks are garbage-collected. | `brain/memory.py`, `brain/checkpoint.py` |
| Retention + metadata | Keep 5 regular checkpoints; milestones (every 50k steps, every curriculum advance) are never pruned. `state.json` holds run id, seed, git commit and the config. Interval 10 → 5 min. | `brain/checkpoint.py`, `configs/default.yaml` |
| Drive | `run.mirror_dir`: a background thread copies each finished checkpoint (+ chunks, + the SQLite log every 15 min and at every stop) with tmp-then-rename. On resume, a newer mirror checkpoint is copied back first (fresh VM). `--resume --run latest` finds the newest life locally or on the mirror. | `brain/checkpoint.py`, `brain/cli.py` |
| SIGTERM | Handler sets the stop flag; the loop finishes the step, checkpoints, waits for the mirror, exits 0. | `brain/runtime.py` |
| Childhood | `world.parallel: process` runs worlds in spawned worker processes, all stepped concurrently. `run.time_multiplier` is honoured in childhood too (`null` = per mode: life 1.0, childhood unlimited); pacing is step by step. | `brain/env.py`, `brain/runtime.py`, `brain/cli.py` |
| Compute panel | steps/s (30 s window), body-steps/s, world speed, ETA to `run.target_steps`, GPU memory (allocated, reserved, peak, total), RAM (brain + world workers, machine available/total), last checkpoint and its duration, mirror state; sparks of steps/s, GPU reserved, RSS, checkpoint seconds. Metrics `compute/*`, `ckpt/*`. | `brain/compute.py`, `dashboard/static/*` |
| Speed test | `python -m brain.cli speed` / `make speed`: steps/s for each body count × serial/process. | `brain/speedtest.py` |
| Notebook | `notebooks/run_mind.ipynb`: mount Drive, clone/pull the branch, `pip install -e .`, optional speed test, start or resume (CLI in a background process), dashboard link through Colab's port proxy, clean stop with SIGTERM. | `notebooks/` |
| Fix | The dashboard's "Checkpoint now" saved from the web-server thread while the life kept stepping (a race, now worse with incremental chunks). It now sets a flag the loop handles between steps. | `dashboard/server.py` |

## Acceptance: kill mid-run, resume

| Test | Result |
|---|---|
| `test_resume_is_exact`: 160 steps straight vs 70 + checkpoint + new `Life` + 90 (2 bodies, learning on, 22+ updates) | **bit-identical**: every weight tensor, replay arrays and priorities, drives, clock features, β, world positions, last frames, RNG state. Negative controls: dropping the learner's per-step state, the saved observation, or the RNG state each makes it fail. |
| `test_sigterm_checkpoints_then_exits` (real `brain.cli` process) | exit 0, "stopped: sigterm", the checkpoint step equals the number of steps run: **nothing lost**. |
| `test_sigkill_loses_at_most_one_interval` (real process, SIGKILL, interval 3 s) | newest checkpoint ≤ interval + 5 s old at the kill; the life resumes from it. |
| `test_mirror_restores_after_local_loss` | local run directory deleted → resume copies checkpoint, chunks and log back from the mirror; same weights and replay. |
| End-to-end with the notebook's command line (tiny config, 4 bodies, process worlds, mirror, dashboard): SIGTERM at step 881, local runs moved away (simulated VM reset), same command again | "resuming the newest life", "restored … from the mirror", resumed at **step 881** (the SIGTERM checkpoint), blackout gap 5.0 s in the clock features. |

Worst case on Colab: the checkpoint interval (5 min) plus a Drive copy that was in progress when the
VM died (then the previous mirrored checkpoint is used). Measured: a real `brain.cli` childhood process
(tiny config, 2 bodies) with a 15 s interval, SIGKILLed after 52 s: the newest checkpoint (step 467) was
4.8 s old, i.e. about 48 steps at the measured 9.9 steps/s were lost, within one interval.

Test suite: **84 passed** (all tests including the slow 100k-step drive test; 12 new in
`tests/test_phase2.py`), ruff and mypy clean, immutable core intact.

## Measured speed (this machine: 4 CPU cores, **no GPU**)

Childhood, 4 bodies unless noted, 60 s per setting after warm-up (`brain.cli speed`):

| Config | Brain | Worlds | body-steps/s | steps/s | updates/s |
|---|---|---|---|---|---|
| cpu.yaml | reflexes only (no learning) | serial, 4 bodies | 523 | 131 | – |
| cpu.yaml | reflexes only | process, 4 bodies | 968 (1.9×) | 242 | – |
| cpu.yaml | reflexes only | serial, 8 bodies | 552 | 69 | – |
| cpu.yaml | reflexes only | process, 8 bodies | 1207 (2.2×) | 151 | – |
| cpu.yaml (1.6 M params) | learning | serial | 19.7 | 4.9 | 2.8 |
| cpu.yaml | learning | process | 20.5 | 5.1 | 2.9 |
| default.yaml (6.7 M params) | learning | serial | 4.9 | 1.2 | 0.62 |
| default.yaml | learning | process | 5.0 | 1.25 | 0.63 |

With learning on, a CPU step is ~90 % gradient updates (profiled: 174 ms of 189 ms per tick on
cpu.yaml), so parallel worlds do not help here. On a T4 the updates are much faster and the worlds'
share grows. **The T4 numbers are unknown**: the notebook's speed-test cell measures them in two minutes.
At the default brain's CPU speed, 200k steps would take ~45 h; this is not a plan to run on CPU.

Checkpoint cost, default config, 4 bodies (replay buffer allocated: 1.4 GB):

| Save | Time | Written |
|---|---|---|
| first save, 10 000 replay rows | 1.4 s | 8 chunks, 17.8 MB store; checkpoint dir 29.6 MB (weights etc.; no Adam state yet) |
| next save, after 1 200 more rows | 0.6 s | 4 chunks (each body's current chunk) |
| old method: `savez_compressed` of the whole buffer | 4.5 s for 21 MB with 90 % empty buffer; grows with content | everything, every time |

Estimate for a full buffer (100k rows): ~180 MB of chunks, written once and then only as experience
arrives. A checkpoint dir with Adam state is about 3 × the weights (~80 MB) — 5 kept + milestones.

## What is still broken or unverified

* **Not run on Colab.** Drive mounting, the port-proxy link, rename semantics on the Drive FUSE mount and
  real T4 steps/s are untested here (no Colab, no GPU, no Drive in this container). Everything else the
  notebook does was run locally with the same command line.
* **Learning speed may be capped by the governor** (20 updates per wall second by default), not by the GPU.
  If the compute panel shows high governor pressure on a T4, that is the limit; raising it is a decision
  for you (it is part of the immutable core's budget).
* **Exactness has limits by design:** with a finite update budget the number of updates per step depends
  on wall time (resumed or not), and the blackout signal deliberately changes the brain's input after a
  resume. The exactness test lifts the budget and turns the signal off.
* **Bridge worlds** cannot be checkpointed: a resumed life over the bridge starts its bodies in fresh
  worlds (in-process and worker-process worlds are exact).
* A crashed world worker stops the life without a final checkpoint (the previous one is intact).
* If a Drive copy takes longer than the checkpoint interval, intermediate checkpoints are not mirrored
  (counted in `ckpt/mirror_skipped`); only the newest finished one is.
* Drive use grows with milestones (each keeps its replay chunks): roughly +80 MB weights per milestone plus
  chunks no longer used by newer checkpoints.
