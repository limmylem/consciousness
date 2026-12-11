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

## Quick start
```bash
make setup      # venv + install
make test       # fast tests (CPU only)
python -m brain.cli life --steps 2000          # a life in real time; dashboard :8765, observatory :8766
python -m brain.cli childhood --steps 20000    # headless, accelerated, 4 bodies
python -m brain.cli childhood --config configs/cpu.yaml   # small brain for CPU-only machines
python -m brain.cli childhood --config configs/infant.yaml # the infant body (Stage B)
python -m evals.run --run <run-id>             # developmental benchmarks
python -m evals.ablate --steps 20000           # ablation comparison
python -m brain.cli kill --run latest          # kill switch
make world-server   # serve the world over the websocket bridge
```

## Documents
- `CLAUDE.md`: working guide, rules, commands
- `docs/DESIGN.md`: architecture
- `docs/DECISIONS.md`: simplifications and trade-offs
- `docs/MILESTONES.md`: what works, what is stubbed, what was measured
