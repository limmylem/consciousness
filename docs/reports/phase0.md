# Phase 0 report: orientation

Date: 2026-12-10. Scope: read the repository and write `docs/STATUS.md`.

## What exists
MIND is further along than a skeleton. Milestones M0–M13 are implemented: the Python world
(`simworld`, 2.5D ray-caster; Godot was dropped earlier at the user's request, D-001), the websocket
bridge, drives and reflexes, the continuous runtime with checkpoints and a kill switch, the learning
brain (RSSM world model, curiosity ensemble, actor-critic in imagination, workspace, episodic memory,
retrieval, concepts, daydreams, sleep consolidation), a benchmark-gated curriculum, grounded-word
learning and an inner voice, a descriptive self-model, the dashboard, the benchmark suite, the ablation
runner and a sandboxed experiment loop with human approval. 58 tests.

## Done, partial, missing (against DESIGN.md and this upgrade)
See the table in `docs/STATUS.md`. In short:
* **Done:** world, bridge, senses, mortality, drives, reflexes, runtime, world model, workspace,
  memory, sleep, curriculum, language, self-model, dashboard, benchmarks, experiment loop.
* **Partial:** checkpoints (local and atomic, but no Drive, no SIGTERM, no milestone keeps);
  childhood mode (parallel worlds in a Python loop, no throughput meter); DESIGN.md names files
  (`encoders.py`, `world_model.py`, `policy.py`, `neuromod.py`, `imagination.py`, `sleep.py`,
  `timefeat.py`) whose contents actually live in `nets.py`, `learner.py` and `clocks.py`.
* **Missing:** Colab notebook and Drive persistence (Phase 2), observatory (Phase 3), human body
  (Phase 4), consciousness-science indicators (Phase 5), any long run (Phase 6).

## Things that differ from the upgrade brief
* The brief mentions headless EGL rendering and Godot physics. Neither is used: the world is pure
  numpy, so "black camera" cannot come from a rendering backend (see the Phase 1 report).
* The bridge schema is already `protocol_version: 2`. The body-spec bridge in Phase 4 will be v3.
* Learning has never been shown to beat reflexes alone; no life has run long enough.

## Environment notes
* Development container: 4 CPUs, no GPU, Python 3.13. The CPU-only PyTorch index is blocked by the
  network policy, so the venv uses the PyPI build (CUDA libraries installed but unused).
* The fast test suite takes 15+ minutes on 4 shared CPUs.
