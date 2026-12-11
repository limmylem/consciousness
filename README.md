# MIND

MIND is a **developmental learning agent with simulated drives**. It starts
with random weights and learns only from its own experience in a small
simulated 3D world: a house, a garden and a pond, with day and night, food,
hazards, toys and a caregiver.

**Honest framing.** MIND is an engineering project. We do not claim that it
is conscious or sentient, and nothing in this repository should be read that
way. Words such as *drive*, *sleep*, *dream* or *mood* name specific
mechanisms that are loosely modelled on infant development; see
`docs/DESIGN.md` for exactly what each one computes.

## Status
See `docs/MILESTONES.md`. Built: the world with all senses
and mortality, drives and reflexes, the continuous runtime, the learning brain
(world model, curiosity, actor-critic, memory, workspace, sleep), the dashboard,
the benchmark suite and a benchmark-gated curriculum (M0–M11), grounded-word
learning, an inner voice and a descriptive self-model (M12), and a sandboxed
experiment loop with human approval and a checksummed immutable core (M13).
Upgrade Phase 1 fixed the first Colab run's black vision (the body was asleep most of the time),
pinned arousal, collapsed workspace slots and uniform reflex inhibition; see `docs/STATUS.md` and
`docs/reports/`. Phase 2 made long runs robust: exact resume, checkpoints mirrored to Google Drive,
SIGTERM handling, parallel childhood worlds and a compute panel; on Colab use
`notebooks/run_mind.ipynb`. Phase 3 added the observatory: a separate, read-only process with a
god view, follow cam, map, the agent's own eyes, overlays, replay, an event feed, captions and a delayed
spectator page (http://127.0.0.1:8766 while a life runs with the dashboard). Phase 4 made the body
data-driven (`bridge/bodies/`) and added an infant body (Stage B: stereo foveated eyes, two ears, hands
with grasp synergies, interoception, a voice that costs breath) with gated stages; run it with
`--config configs/infant.yaml`. Whether learning beats reflexes alone has **not been demonstrated yet**.

Phase 5 added mechanisms that scientific theories of consciousness associate with it, so they can be
**measured, not claimed**. They are an attention schema, metacognitive confidence with calibration, reality
monitoring, a self token in the workspace, an efference-copy agency model and an ignition monitor
(`brain/meta.py`). Each has a switch, a dashboard panel and an ablation. The indicator checklist
(`docs/indicators.md`, scored by `evals/indicators.py`) says which indicator properties from Butlin et al. (2023)
the code implements. A score is never evidence that MIND is conscious. Phase 6 added the tooling for a
≥ 200k-step run on Colab: `configs/infant_gpu.yaml` and notebook sections 7–10 (evaluate, ablate, report).
`evals/long_run.py` then writes `docs/reports/long_run.md`. **That run has not been done yet.**

## Quick start
```bash
make setup      # venv + install
make test       # fast tests (CPU only)
python -m brain.cli life --steps 2000          # a life in real time; dashboard :8765, observatory :8766
python -m brain.cli childhood --steps 20000    # headless, accelerated, 4 bodies
python -m brain.cli childhood --config configs/cpu.yaml   # small brain for CPU-only machines
python -m brain.cli childhood --config configs/infant.yaml # the infant body (Stage B)
python -m evals.run --run latest --out bench.json   # developmental + indicator benchmarks
python -m evals.indicators --run latest        # indicator checklist → runs/<id>/indicators.md
python -m evals.ablate --steps 20000           # ablation comparison (--variants a,b,c to pick)
python -m evals.long_run --run latest --bench bench.json   # docs/reports/long_run.md with plots
python -m brain.cli kill --run latest          # kill switch
# evals.* commands need the same --config as the life they read (e.g. --config configs/infant_gpu.yaml)
make world-server   # serve the world over the websocket bridge
```

## Documents
- `CLAUDE.md`: working guide, rules, commands
- `docs/DESIGN.md`: architecture
- `docs/DECISIONS.md`: simplifications and trade-offs
- `docs/MILESTONES.md`: what works, what is stubbed, what was measured
- `docs/STATUS.md`: current state of every part, known problems
- `docs/indicators.md`: the indicator checklist and what its scores can and cannot mean
- `docs/reports/`: one report per upgrade phase; `long_run.md` after the Colab run
