# Decisions and simplifications

Each entry: what we chose, why, and what it costs.

## D-001 — No Godot; simworld is the world
The brief asked for Godot 4 with a Python fallback. At the user's request
(2026-12-10) Godot was dropped. The Python simulator `simworld/` is the only
world. The bridge protocol (`bridge/schema.json`, websocket, msgpack/JSON) is
kept, so the world can still run as a separate process (`make world-server`)
and another world could be plugged in later without touching the brain.
*Cost:* rendering is 2.5D (D-004) rather than a full 3D engine, and physics
is a simple kinematic model rather than a rigid-body engine.

## D-002 — Python 3.13 in the dev container, 3.11 floor
The project targets `>=3.11` and CI runs 3.11. The development container has
3.13. No 3.12+-only syntax is used.

## D-003 — Physiology lives in the world, drives in the brain
The world simulates the body (energy, hydration, body temperature, damage,
sleep pressure) and sends it as interoception. The brain turns that into
drives and hormones. This keeps the brain's knowledge of its body limited to
what it senses, and lets the drive model be ablated without changing the world.

## D-004 — 2.5D ray-cast renderer
`simworld/render.py` floor-casts a material grid, ray-casts vertical wall
segments and draws everything else as upright cylinders, at 64×64 in ~1.5 ms
per frame on CPU. Head pitch is a vertical shear of the horizon. It gives
real egocentric vision with occlusion, perspective, lighting, day/night and
distance fog, which is what the learning problems need (object permanence,
navigation, gaze following). There are no roofs, no shadows and no
non-cylinder shapes.

## D-005 — The agent cannot die
Starvation, dehydration, heat and cold cause damage (pain) but never end the
life. A life is continuous by design; severe neglect shows up as high pain and
stress, which the stability benchmark checks.

## D-006 — Short world days
Default day length is 1200 world-seconds so circadian learning fits a compute
budget. It is a config value (`world.day_length_s`); physiology rates are
scaled to it.

## D-007 — Speech reaches the agent only as sound
Syllable tokens have fixed spectral signatures (`bridge/sounds.json`, part of
the world's physics). The agent never receives token ids from the caregiver,
so word learning has to come from audio–vision association.

## D-008 — Lock-step stepping in both run modes
The world advances exactly `dt` per action. Life mode paces the loop to the
wall clock; childhood mode runs unpaced. Reproducible from a seed in both.
