# CLAUDE.md — working guide for MIND

MIND is a developmental learning agent with simulated drives, trained from
random weights in a 3D world. **Never** write code, UI text or docs that claim
it is conscious or sentient. Architecture of record: `docs/DESIGN.md`.
Simplifications and choices: `docs/DECISIONS.md`. Milestone log:
`docs/MILESTONES.md`. Current state of every part: `docs/STATUS.md` (keep it current).
Upgrade phase reports: `docs/reports/`. Indicator checklist: `docs/indicators.md`.

## Hard rules
- No pretrained language/vision model in the default brain. All weights start
  random. The optional pretrained adapter (M12) is off by default and labelled
  as breaking the born-from-scratch premise.
- Innate knowledge only via documented, toggleable reflexes in
  `brain/brainstem.py`.
- Everything reproducible from a seed (`brain/seeding.py`); every life is
  checkpointed.
- No network access at runtime except the world bridge (localhost by default)
  and the dashboard bound to 127.0.0.1.
- The world is `simworld` (Python). The brain talks to it only through
  `brain/env.py`, either in-process or over the bridge; both paths must keep
  working and CI green. (Godot was dropped at the user's request, see D-001.)
- Be honest about results: if a component does not improve its benchmark,
  write that in the milestone summary.
- Immutable core (evaluators, governor, kill switch, approval, loop policy):
  see `brain/immutable.py`; checksums in `configs/immutable.sha256`. Do not
  edit those files as part of an experiment. If a human asks for a change to
  one, make it, then run `make immutable` and say so in the commit.
- The brain must never import `dashboard/adapter.py` (display only), nor `observatory/` (only the
  launcher starts it). Information flows one way: the life publishes, the observatory never writes back;
  `tests/test_observatory.py` checks that a life with and without it is identical.

## Layout
- `bridge/`    schema.json (shared, protocol 3), bodies/<name>.json (body specs: stage_a, infant),
               legacy/schema_v2.json (frozen, for v2 clients), codec, websocket server/client
- `simworld/`  the 3D world in Python (same schema), also served over ws; `infant.py` is the
               Stage B/C infant body (`world.body.name: infant`)
- `brain/`     config, drives, brainstem, encoders, world model, workspace,
               policy, memory, sleep, runtime, governor, checkpoints, logging,
               curriculum, self-model, kill switch, approval, immutable core
- `dashboard/` FastAPI server + static front end (plain JS); display-only adapter
- `observatory/` read-only whole-world view in its own process (replica renderer, timeline, events,
               narrator, spectator); fed only by `brain/publish.py`
- `lab/`       experiment loop (proposer, sandbox runner); `lab/policy.py` is core
- `brain/meta.py` Phase 5 indicator mechanisms (attention schema, metacognition, reality monitor, self token,
               agency model, ignition monitor); each switched under `meta:` in the config
- `evals/`     developmental benchmarks + ablation runner; `indicator_benchmarks.py` and `self_report.py`
               (immutable core), `indicators.py` (checklist), `long_run.py` (Phase 6 report generator)
- `configs/`   default.yaml (typed by `brain/config.py`), benchmarks.yaml
- `tests/`     pytest

## Commands
- `make setup`    create .venv and install
- `make test`     pytest (fast, CPU)
- `make lint`     ruff + mypy
- `make life`     life mode, real time, dashboard on http://127.0.0.1:8765
- `make childhood` headless, accelerated, parallel worlds
- `make speed`     steps/s of childhood mode here (serial vs process worlds)
- `make obs-speed` steps/s with the observatory off / on / on with a viewer
- Colab: `notebooks/run_mind.ipynb` (Drive mirror via `run.mirror_dir`, resume newest with `--resume --run latest`;
  sections 7–10 evaluate, ablate and write the Phase 6 long-run report)
- `make bench RUN=<id>` developmental benchmark suite on a life
- `make ablate`   train + benchmark every ablation for the same budget (`--variants` to pick some)
- `make indicators RUN=<id>` indicator checklist for a life (`DOC=1` regenerates `docs/indicators.md`)
- `make long-run-report RUN=<id> BENCH=<json> ABL=<json>` writes `docs/reports/long_run.md`
- `configs/infant_gpu.yaml` the infant body with the default-size brain (Colab T4, Phase 6 long run)
- `configs/cpu.yaml` small brain for CPU-only machines (D-014)
- `configs/infant.yaml` the infant body with a CPU-size brain; stages unlock through
  `brain/stages.py` (reach-and-grasp gate, D-043). Brain code must size itself from the body spec
  (`learner.spec`), never from Stage A constants
- `make kill RUN=<id>` kill switch (checkpoint, then exit)
- `make world-server` serve simworld over the bridge (for bridge tests)
- `make verify-core` check the immutable core; `make immutable` (humans only)
  re-records its checksums after a deliberate change
- `make propose RUN=runs/<life>`, `make experiment ID=<id>`, `make approve ID=<id>`
  experiment loop; adoption needs a person typing the confirmation

## Conventions
- Python 3.11+, type hints, `ruff` clean. Small modules, one concept each.
- Arrays: batch-first. Brain code is batched over B parallel bodies.
- Config: every tunable lives in `configs/default.yaml` and
  `brain/config.py` (pydantic). No magic numbers in modules beyond defaults.
- Every module that can be ablated has `enabled: bool` in config.
- Metrics: `logger.scalar(name, value)` with `/`-separated names
  (`drives/hunger`, `wm/kl`, `brainstem/blend`). Both clocks are attached
  automatically.
- Indicator scores describe mechanisms, never experience. The checklist's rules live in `evals/indicators.py`
  and are not tuned to make a run look better; self-reports are always checked against the logged state
  (`evals/self_report.py`), never taken at face value.
- Tests must not need a GPU or network. Long tests are marked `@pytest.mark.slow`
  (`make test-all` runs them, e.g. the 100k-step drive-pinning test).
- Vision frames are labelled by `brain/vision_quality.py`; only `blank_error` frames are kept out of
  learning. Dark frames from sleep or night are genuine input.
- After each milestone: tests + lint, update docs, commit, summary in
  `docs/MILESTONES.md`.
- State that must survive a resume goes into a `state_dict`, the learner's `TRANSIENT` list or
  `Life._transient`; `tests/test_phase2.py::test_resume_is_exact` fails if something is missed.
