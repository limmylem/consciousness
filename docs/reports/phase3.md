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

`python -m observatory.bench` (`make obs-speed`) runs the same seed in three modes: **off**, **on**
(observatory process running and publishing, no viewer) and **on + viewer** (a separate process acting
as a browser, pulling god, follow, map and eyes at 640×400, 2 fps each = 8 frames/s). Childhood mode,
`configs/cpu.yaml`, 4 bodies, learning on (warm-up 100), 150 warm-up steps then 200–300 timed steps.
Modes are interleaved in rotating order. Every run does identical work (determinism, above). This
machine: 4 CPU cores, no GPU. The publisher's own cost is 3.3–4.5 ms per record, at about 1.3 records per
wall-second: **under 1 % of the life's time**.

| Run | Cores | off | on | on + viewer | frames/s served |
|---|---|---|---|---|---|
| 1, 3 repeats (before the fix below; one "on" run overlapped a type check) | 4 | 3.92 | 3.74 (−4.4 %) | 3.91 (−0.3 %) | 8.0 |
| 2, 3 repeats (before the fix; test suite running on the other 2 cores) | 2 | 6.95 | 7.41 (+6.7 %) | 6.12 (**−11.9 %**) | 8.0 |
| 3, 5 repeats, idle machine, **after the fix** | 2 | 7.09 | 7.27 (+2.6 %) | 7.18 (+1.3 %) | 8.0 |

Median steps/s; the per-run numbers are in `phase3/bench_*.json`.

**What run 2 showed.** With only 2 cores (a Colab VM has 2 vCPUs), the life lost 12 % to the
observatory's rendering, not to publishing. **The fix:** the observatory process runs at `nice` 10,
so it yields the CPU to the life. Rendering is held to `observatory.render_budget` = 20 % of one core
of CPU time; beyond that, viewers wait for frames and the life does not. Identical requests for the
same record are served from a cache. A first version of the budget counted wall time and throttled
viewers to 2.5 frames/s under contention; it now counts the render thread's CPU time, and the viewer
gets its full 8 frames/s.

**Result, honestly stated.** After the fix, on 2 cores the medians are within 5 % (+2.6 % on, +1.3 %
on + viewer), so criterion (b) is met by the median. The runs with a viewer are bimodal, though:
three of five were at the "off" speed and two were 12–14 % slower (6.27 and 6.09 steps/s). By the mean,
on + viewer is −4.6 %, just inside the limit. Run-to-run noise without the observatory was ±5 % (6.56–7.55).
In this benchmark the "browser" is a process on the same two cores. On Colab the browser runs on the user's
machine, so only the observatory's rendering competes there. **Not measured:** a T4 run, where the brain's
work moves to the GPU and the CPU is freer. With no viewer open the observatory costs nothing measurable in
any run. To be safe on a small VM, close the page or use fewer views or a lower fps.

## Screenshots

Taken with Playwright from a live life (`configs/cpu.yaml`, 2 bodies) with the dashboard on:
`phase3/observatory.jpg` (four views with every overlay on, the event feed and the bodies),
`phase3/observatory_orbit.jpg` (god view after an orbit drag and zoom) and `phase3/spectator.jpg`. The predicted frame is a flat green: this brain was a few
hundred steps old and its world model had not learned anything yet.

## Tests

Full suite: **96 passed** (including slow tests; 12 new in `tests/test_observatory.py`), ruff and
mypy clean (mypy now also checks `observatory/`), immutable core intact (8 files, none touched).

New tests: determinism with and without the observatory (in-process and worker worlds); a full queue
drops records and does not block; event rules (each first fires once and survives a restart; stress
and stuck-loop concerns re-arm; curriculum gates; compute concerns); the timeline cap deletes only the
excess, spares bookmarks, keeps layouts and positions, shrinks the file and continues numbering after a
reopen; narrator captions and a plugin that receives copies only; notifications only for firsts and
concerns, rate-limited, off by default; `brain/` never imports `observatory/` or `dashboard.adapter`;
every view and every API route live and in replay, including fork (a new run; 400 for bad names, 409
for an existing run, 404 for a missing checkpoint) and static-path traversal; the spectator server is
delayed and exposes no controls or other routes; the scene's heat maps and firsts survive an
observatory restart; all views render with and without overlays; and (slow) a real spawned
observatory process fed by a running life over HTTP, which shuts down cleanly.

Bugs found while testing and fixed: the storage cap deleted in fixed batches of 200, which removed every
unbookmarked frame of a small timeline. `incremental_vacuum` ran a single step, so the file never shrank.
In WAL mode the file shrinks only at a checkpoint. The observatory process would have outlived a
SIGKILLed life. All are fixed.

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
