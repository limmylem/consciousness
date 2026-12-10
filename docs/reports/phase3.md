# Upgrade Phase 3 — the observatory

Date: 2026-12-10. Branch `claude/focused-heisenberg-3sx8k2`. Decisions D-033 … D-036.

A read-only window into a life. Information flows one way, from the simulation to the observatory.
The observatory is a separate process; the life only drops copies of its state into a queue it never
waits on.

## What changed

| Area | Change | Where |
|---|---|---|
| Publishing | `Publisher.maybe_publish` in the life loop: at most one record per `observatory.record_every_s` (0.5 wall-s), `put_nowait` on a spawn queue, dropped and counted when full. A record holds each world's state (bodies, objects, caregiver, physiology, day phase; the static layout once per world), the eye frame, drives and hormones, reflex β, the agent's attention, salience, recalled memory (body, step, place, similarity), concept, inner-voice tokens and the world model's predicted frame (decoded under `no_grad`). It uses no RNG and changes no state. | `brain/publish.py`, `brain/learner.py` (`observatory_view`), `simworld/world.py` (`state` command, read-only extras) |
| Process | `ObservatoryHandle` spawns `observatory.service.run_process`; the launcher starts it when the dashboard runs (or `observatory.force`) and closes it at the end. The process exits by itself if the life is killed. The brain never imports it (tested). | `observatory/service.py`, `brain/cli.py` |
| Views | Replica renderer with Pillow (simworld cannot render a second camera, D-033): **god** view with orbit (drag, shift-drag pan, wheel zoom) and free-fly (WASD, R/F, drag to look), **follow** cam, **top-down map** (ground, night tint, walls, objects, food, hazards, trail, caregiver), **the agent's eyes** next to the world model's predicted frame, and a grid of 1, 2 or 4 views, each with its own view and body. Frames are JPEG at a low rate (2 fps per view by default). | `observatory/render.py`, `observatory/scene.py`, `observatory/static/*` |
| Overlays (each toggleable) | drive and hormone bars above the agent; attention rays from the workspace slots to what each token is about (vision ahead, audio toward the sound, memory to the recalled place, body senses to the body); the prediction ghost; a recall marker at the remembered place with its similarity; the path trail; heat maps of time spent, food, pain and sleep locations; discovered concept labels at the places each concept was active; caregiver line and distance. | `observatory/render.py` |
| Timeline + replay | SQLite per run: state, eye and predicted-frame thumbnails, positions, layouts, events, captions, bookmarks. Rolling cap (2 GB) that deletes the oldest frames except bookmarked ones. Scrub, step, play at 0.5×–64×, live button, jump to any event, bookmarks (keep ±30 s past the cap). Fork a new life from any retained checkpoint into a new run directory. | `observatory/timeline.py`, `observatory/service.py`, `brain/checkpoint.py` (`list_checkpoints`, `fork(name=…)`) |
| Event feed | Firsts: grasp, food, drink, sleep, sleep in bed, bedtime anticipation (asleep in the dusk window), vocalisation, caregiver touch, inner-voice token, curriculum gates. Concerns: death, sustained stress, stuck loops, governor pressure, GPU memory near the 12 GB budget, low RAM, Drive mirror errors. Clicking an event jumps to its replay. Desktop (`notify-send`) or Discord-webhook notifications, both off by default. | `observatory/events.py`, `observatory/notify.py` |
| Narrator | Rule-based captions, e.g. "Body 0 is hungry and thirsty and heading toward the bushes; just grasped a cup." An optional plugin (`module:function`) receives copies of the new events only. No LLM is shipped or used. | `observatory/narrator.py` |
| Spectator | `/spectator`: delayed (`spectator_delay_s`, 30 s), no controls, an auto-orbiting god view, the follow cam and the eyes. `observatory.spectator_port` serves only that page and its delayed data, so it can be shared without the controls. | `observatory/static/spectator.html`, `observatory/service.py` |
| Elsewhere | Dashboard header links to the observatory; the notebook prints the observatory and spectator links through Colab's port proxy; `pillow` added to the dependencies; `make obs-speed`. | |

## Acceptance

### (a) Determinism

`tests/test_observatory.py::test_observatory_does_not_change_the_life` runs the same seed for 120
steps without and with a publisher that sends a record on **every** step (the worst case: ghost
decoded and world state queried every step), for in-process and for worker-process worlds. Every
weight tensor, replay arrays and priorities, drives, clock features, β, world positions, last frames,
retrieval index size and RNG state are **identical**. The test also checks that ≥ 100 records arrived
and none were dropped. A full queue drops records instead of blocking (`test_full_queue_drops_instead_of_blocking`).

### (b) Speed

BENCH

## Screenshots

Taken with Playwright from a live life (`configs/cpu.yaml`, 2 bodies) with the dashboard on:
`phase3/observatory.jpg` (four views with every overlay on, the event feed and the bodies),
`phase3/observatory_orbit.jpg` (god view after an orbit drag and zoom) and `phase3/spectator.jpg`. The predicted frame is a flat green: this brain was a few
hundred steps old and its world model had not learned anything yet.

## Tests

TESTS

## Still broken or not done

* **Not run on Colab.** The observatory link in the notebook uses Colab's port proxy as the dashboard
  does, which worked there in Phase 2's design but has not been exercised with port 8766.
* The views are a schematic replica (coloured boxes and billboards), not simworld's renderer. Only
  the eyes view shows what the body really sees.
* Replay shows the heat maps as they are now, not as they were at the replayed moment.
* A fork starts from a retained checkpoint (the last 5 + milestones), not from an arbitrary replay
  moment: the brain's state between checkpoints is not stored.
* The event rules are simple. "Bedtime anticipation" means only that a body fell asleep during dusk,
  before dark. Stuck-loop and stress thresholds are untuned guesses.
* Notifications (desktop, Discord) were tested with the send function replaced; no real webhook was
  called from here.
* The narrator says what the drives and the motion show. It does not know the agent's intentions,
  and the captions should not be read as such.
