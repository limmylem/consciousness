# Upgrade Phase 5 — indicator mechanisms (and the Phase 6 tooling)

**Nothing in this phase can show that MIND is conscious.** It adds mechanisms that leading theories of
consciousness associate with it, and measures them. The results are indicators of a mechanism, never proof of
experience. Decisions: D-046 … D-050. The checklist and what each score means: `docs/indicators.md`.

## What changed

### Phase 5 modules (`brain/meta.py`, switches under `meta:`)

| module | mechanism | metrics | dashboard panel | ablation |
|---|---|---|---|---|
| attention schema | predicts the workspace's attention over tokens from the state *before* this step's senses; `control_gain·log(prediction)` biases the workspace; a text description ("attending to touch (0.41), as predicted") | `ast/kl`, `ast/kl_constant`, `ast/top1_acc`, `agent/ast_hit` | Attention schema | `no_attention_schema`, `ast_no_control` |
| metacognition | confidence that this step's surprise (prior–posterior KL) stays below its running median; ECE, Brier, AUROC over a 4000-step window; low confidence scales exploration; a long low-confidence spell calls "ma" (innate, D-047) | `meta/ece`, `meta/brier`, `meta/auroc`, `meta/caregiver_calls` | Metacognition | `no_metacog`, `no_uncertainty_action` |
| reality monitoring | classifies (state, current senses) as perceived, recalled or imagined | `reality/acc`, `reality/<true>_as_<pred>` | Reality monitoring | `no_reality_monitor` |
| self token | a workspace token from drives, mood and the dominant need; predicts the next drives | `self/drive_pred_err` vs `self/drive_persist_err` | Self token and agency | `no_self_token` |
| agency | efference-copy forward model of the body sense; the world gains a `push` command | `agency/err`, `agency/err_shuffled_action`, `agency/err_zero` | Self token and agency | `no_agency_model` |
| ignition | measurement only: winner-token broadcast share, threshold crossings logged as `ignition` events with their trigger | `ign/bimodality`, `ign/steepness`, `ign/events_per_1k` | Ignition (with the event table) | – (no parameters) |

All five learned heads together: `no_meta`. The heads train with their own optimiser and are initialised from
their own seed. Their inputs and targets are detached, so they do not train the world model (D-046).

### Evaluation

* `evals/indicator_benchmarks.py` (immutable core): six benchmarks on a copy of the life's brain. Each
  records 600 steps in a fresh world, or 400 steps with random pushes for agency.
  * **agency**: AUROC of the agent's own prediction error, pushed steps vs its own largest quarter of moves. A
    size-only baseline is reported next to it.
  * **metacognition**: AUROC and ECE.
  * **reality monitoring**: accuracy on the life's replay.
  * **attention schema**: top-1 gain over a constant predictor.
  * **ignition**: bimodality and steepness.
  * **self-report**.

  Thresholds are under `indicators:` in `configs/benchmarks.yaml`. They were set before any run.
* `evals/self_report.py` (immutable core) checks every report against the logged state. It fits a decoder from
  reports to states on the first half of the recording and tests it on the second half, against the
  majority-class baseline and a permutation null. Reports are never taken at face value.
* `evals/indicators.py` scores 15 properties (Butlin et al. 2023) with fixed rules. It writes
  `runs/<id>/indicators.{json,md}` at every checkpoint, serves `/api/indicators` to the dashboard and
  regenerates the table in `docs/indicators.md`.
* `evals/run.py` runs the indicator benchmarks after the body's own suite. New flags: `--seeds`,
  `--body-seed`, `--out`, `--no-indicators`. `--run latest` now works.

### Phase 6 tooling (D-050)

* `evals/ablate.py`: eight meta ablations added to the Stage A and infant tables. The infant table already
  covers every sense and prior. Each variant uses the same evaluation as the long run, resumes from its
  checkpoint or the Drive mirror, and is skipped if it has finished. A comparison table is written to
  `runs/<prefix>-report.{md,json}`.
* `evals/long_run.py` writes `docs/reports/long_run.md` and `long_run/curves.png`. The report has learning
  curves as small multiples, the life summary, stage gates, benchmarks, ablations, a rule-based assessment
  ("what it learned" and "what it did not") and the indicator checklist.
* `configs/infant_gpu.yaml`: the infant body with the default-size brain for a T4.
* `run.stop_at_step`, plus notebook sections 7–10: wait, evaluate, ablate, report.
* Make targets: `make indicators` (`DOC=1` for the doc table) and `make long-run-report`.

## What was measured

Everything here is from short checks on CPU. **No long life was run**, at the user's request.

**Determinism.** These are hashes of a 200-tick `configs/cpu.yaml` life (seed 5, 25 gradient updates). They
cover drives and body sense at every tick.

| code | hash |
|---|---|
| Phase 4 code (fcebde1) | `0095b8415a25fed6` |
| this code, every meta module off | `0095b8415a25fed6` (identical) |
| this code, meta modules off, ignition monitor on | `0095b8415a25fed6` (identical: the monitor draws no random numbers) |
| this code, defaults (meta on) | `2bebee3e3bd1e3ef` (differs, as intended) |

**Parameters.** Every module is counted, including the slow critic.

| config | total | meta heads |
|---|---|---|
| `configs/default.yaml` | 7.09 M | 0.23 M |
| `configs/infant_gpu.yaml` | 5.93 M | 0.25 M |
| `configs/infant.yaml` | 1.52 M | 0.18 M |

All configs are far below the 50 M budget.

**Indicator benchmarks in short checks** (1 seed each, so these are smoke tests, not results):

| benchmark (pass) | cpu.yaml, 800 steps | cpu.yaml, 2 worlds, 1200 steps | infant newborn (0 training) |
|---|---|---|---|
| agency (AUROC ≥ 0.75) | 0.618 ✗ | 0.754 ✓ | 0.137 ✗ |
| metacognition (AUROC ≥ 0.6) | 0.647 ✓ | 0.719 ✓ | 0.598 ✗ |
| reality monitoring (acc ≥ 0.6) | 0.711 ✓ | 0.527 ✗ | 0.298 ✗ |
| attention schema (top-1 gain ≥ 0.05) | 0.000 ✗ | −0.002 ✗ | −0.592 ✗ |
| ignition (bimodality ≥ 0.555, steepness ≥ 0.3) | 0.745 ✓ | 0.575 ✓ | 0.449 ✗ |
| self-report (gain ≥ 0.05, p < 0.05) | 0.000 ✗ | 0.000 ✗ | 0.000 ✗ |

**Training curves** come from the 1200-step run. Each figure compares the first and last 10 % of the run:

* the confidence head's ECE fell from 0.35 to 0.07;
* the agency model's error fell from 0.43 to 0.040; with the actions shuffled the error was 0.32, so the
  model uses the action;
* the attention schema's KL was 0.057, against 0.177 for a constant predictor. So it tracks the attention
  distribution, but it did not pick the top token better than the constant guess;
* the self token's drive prediction was no better than "no change" (6.97e-5 vs 7.08e-5).

**The newborn infant check** ran the whole pipeline on the infant body: 47 joint pushes, four-view vision and
the meta heads. A brain with random weights fails every benchmark, which is expected and is what a benchmark
should do. Its agency AUROC is far below 0.5 (0.137, the same as the size-only baseline 0.134). That means
the infant's own large moves produced larger errors than the 0.3 rad pushes. A trained forward model has to
reverse that to pass.

**Cost.** I did not measure the speed cost here. The meta heads are small (0.25 M against 5.9 M parameters)
and run once per step and once per training batch. The notebook's speed test (cell 3) shows the real
steps/s on the T4.

**Tests.** `tests/test_phase5.py` has 15 tests:
* the meta modules leave every other module's weights and random streams unchanged;
* ignition is measurement only;
* old checkpoints load;
* the schema steers the workspace, and the gain changes attention;
* the self token is in the workspace;
* the calibration maths;
* the ignition threshold events;
* the uncertainty call;
* the push command and the agency error;
* the self-report harness on synthetic informative, random and silent reporters;
* the meta losses train and log;
* the checklist rules;
* the indicator benchmarks on a newborn;
* the long-run report and the ablation table.

The full fast suite and lint pass (see the commit).

## Still broken or not measured

* **No long run.** Nothing here says what a trained brain does. The Phase 6 run on Colab is the test, of
  these modules and of the D-045 fixes.
* **The attention schema's top-1 gain is about 0** in short runs. Attention is spread across a few tokens and
  the constant guess (the most common winner) is hard to beat at top-1. The KL shows the schema does
  learn the distribution. If this stays at 0 in the long run, the benchmark may be measuring the wrong thing,
  and the remedy is a human decision about the immutable benchmark, not a tweak.
* **Self-report scored 0 everywhere.** The policy babbles 12 syllables with no pressure to make them
  mean anything, so a 0 is the honest result. The harness works: its tests separate informative, random and
  silent reporters. It measures whether reports carry information about the logged state through a decoder
  fitted on held-out data, so a consistent code (even an "inverted" one) counts as accurate. Literal truth of a
  report would need a fixed vocabulary, which MIND does not have.
* **Ignition can pass for the wrong reason.** Softmax saturation alone makes the winner share bimodal.
  Compare with `ast_no_control` and `no_salience_bias` before reading anything into it.
* **Agency on the infant** may be hard to pass. The own-move comparison set is the infant's largest
  quarter of moves, and babbling makes those large. A pass requires the error, not the size of the
  move, to tell a push apart.
* The reality monitor's labels are synthetic. Memory is approximated by states from the episodic index or
  another sequence, not by replayed episodes the agent "remembers".
* Old (pre-Phase-5) checkpoints load into the brain. But benchmarking them needs the meta modules switched
  off, because the immutable `load_weights` expects every current module (D-049).
* VRAM and speed on a T4 are not measured (no GPU here). The default-size infant brain should be far
  below 12 GB, but this is unverified.
* Constant vocalising (Phases 1 and 4) is still unfixed. The uncertainty call adds "ma" calls on top, at most
  one per 30 s per body.
