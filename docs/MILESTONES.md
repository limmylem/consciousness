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
