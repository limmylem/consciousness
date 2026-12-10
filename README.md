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
See `docs/MILESTONES.md`. Done so far: M0–M4 (tooling, bridge, world with all
senses and mortality, drives and reflexes, continuous runtime with clocks and
checkpoints). The learning brain starts at M5.

## Quick start
```bash
make setup      # venv + install
make test       # fast tests (CPU only)
python -m brain.cli life --steps 2000          # a life in real time
python -m brain.cli childhood --steps 20000    # headless, accelerated, 4 bodies
python -m brain.cli kill --run latest          # kill switch
make world-server   # serve the world over the websocket bridge
```

## Documents
- `CLAUDE.md`: working guide, rules, commands
- `docs/DESIGN.md`: architecture
- `docs/DECISIONS.md`: simplifications and trade-offs
- `docs/MILESTONES.md`: what works, what is stubbed, what was measured
