# Indicator properties (Phase 5)

**Nothing here can show that MIND is conscious.** Leading scientific theories of consciousness name
mechanisms they consider relevant. Butlin et al. (2023, *Consciousness in Artificial Intelligence:
Insights from the Science of Consciousness*, arXiv:2308.08708) turn them into a list of *indicator
properties*. Phase 5 builds some of those mechanisms into MIND so they can be measured, and this page
scores which ones the code has. An indicator that is "implemented" means the mechanism exists, is
switched on, and passes the benchmark built for it. It says nothing about experience.

## How the checklist is made

- `evals/indicators.py` holds one entry per property: what MIND does for it, the modules, tests,
  metrics and benchmarks that support the score, and the config switches it needs.
- Status rules:
  - **missing**: a required switch is off, or nothing was built.
  - **partial**: the mechanism only approximates the property, or its benchmark has not run or has not
    passed.
  - **implemented**: the mechanism exists and every benchmark listed for it passed on this life.
- A life rewrites `runs/<id>/indicators.json` and `runs/<id>/indicators.md` at every checkpoint
  (`meta.indicators_every_checkpoint`), using the latest benchmark results and metrics in its log.
  The dashboard shows that file in the *Indicator checklist* panel.
- Benchmarks: `python -m evals.run --run <id>` runs the Phase 5 benchmarks
  (`evals/indicator_benchmarks.py`, thresholds under `indicators` in `configs/benchmarks.yaml`) and
  stores the results in the life's log. Run `python -m evals.indicators --run <id>` afterwards (or wait
  for the next checkpoint) to rescore.
- `python -m evals.indicators --doc` regenerates the table at the end of this page. That table is for
  the default build with no life, so every benchmark-backed property reads "partial (benchmark not run
  yet)".

## The Phase 5 modules

Every module is in `brain/meta.py`, has a switch under `meta:` in `configs/default.yaml`, logs metrics,
has a dashboard panel and an ablation (`evals/ablate.py`). With all of them off, the other modules get the
same initial weights and draw the same random numbers as before
(`tests/test_phase5.py::test_meta_off_keeps_other_modules_identical`,
`tests/test_phase5.py::test_ignition_monitor_is_measurement_only`); a 200-step `configs/cpu.yaml` life
with the meta modules off hashed bit-identical to the Phase 4 code (D-046).

| module | what it does | metrics | benchmark (pass) |
|---|---|---|---|
| attention schema | Predicts the workspace's attention over tokens from the state before perception, adds `control_gain·log(prediction)` to the attention bias, and describes it as text. | `ast/kl` vs `ast/kl_constant`, `ast/top1_acc`, `agent/ast_hit` | `attention_schema`: top-1 gain over a constant predictor ≥ 0.05 |
| metacognition | Confidence that this step's surprise will be below its running median. Low confidence raises exploration; a long low-confidence spell calls "ma" (innate coupling in `brain/brainstem.py`). | `meta/ece`, `meta/brier`, `meta/auroc`, `agent/meta_conf`, `meta/caregiver_calls` | `metacognition`: AUROC ≥ 0.6 |
| reality monitoring | Classifies (state, current senses) as perceived, recalled from the latent index, or imagined (rolled forward without senses). | `reality/acc`, `reality/<true>_as_<pred>` (confusion matrix) | `reality_monitoring`: accuracy ≥ 0.6 (chance 0.33) |
| self token | A workspace token built from drives, mood and the dominant need, trained to predict the next drives. | `self/drive_pred_err` vs `self/drive_persist_err` | indirectly: `self_report` |
| agency | Efference-copy forward model: predicts the change of the body sense from the action sent. A `push` world command shoves the body. | `agency/err`, `agency/err_shuffled_action`, `agent/agency` | `agency`: AUROC (pushed vs own largest moves) ≥ 0.75 |
| ignition | Measurement only: winner-token broadcast share, ignition events (threshold crossings with the trigger token). | `ign/bimodality`, `ign/steepness`, `ign/events_per_1k`; `ignition` events | `ignition`: bimodality ≥ 0.555 and steepness ≥ 0.3 |
| self-report | `evals/self_report.py`: every token (inner voice or outward) is checked against the logged state. | – | `self_report`: accuracy gain over majority ≥ 0.05, permutation p < 0.05 |

### What the measurements cannot say

- **Calibration** is measured against a target the module defines itself (surprise below its median).
  Good calibration means the confidence tracks how predictable the moment is. It is not
  confidence about anything the agent "believes".
- **Reality monitoring** is trained on labels the code provides. High accuracy means the sources are
  separable from the state and the current senses. It does not mean the agent experiences a
  difference.
- **Self-report**: MIND's only symbols are 12 babbled syllables, and its policy sees its drives
  directly. Tokens that covary with drives are therefore expected, and that is not introspection. The
  harness checks every token against the logged state and never takes a report at face value.
- **Ignition**: a bimodal broadcast share can come from softmax saturation alone. Compare it with the
  ablations (`no_salience_bias`, `ast_no_control`) before reading anything into it.

<!-- generated table below: python -m evals.indicators --doc -->

## Checklist for the default build (no life)

Properties from Butlin et al. 2023, arXiv:2308.08708. Scored: 3 implemented, 11 partial, 1 missing. A score describes the mechanism in the code; it is never evidence that the agent is conscious.

| id | property | status | why | evidence |
|---|---|---|---|---|
| RPT-1 | Input modules using algorithmic recurrence | **partial** | – | wm/kl, wm/loss |
| RPT-2 | Input modules generating organised, integrated perceptual representations | **partial** | – | object_permanence, causal_prediction, wm/recon, wm/err_vision_lit |
| GWT-1 | Multiple specialised systems operating in parallel | **implemented** | – | ws/slot_sim |
| GWT-2 | Limited-capacity workspace with a bottleneck and selective attention | **implemented** | – | ws/slot_sim, ws/slot_sim_train |
| GWT-3 | Global broadcast to all modules | **partial** | benchmark not run yet | ignition, ign/bimodality, ign/steepness, ign/events_per_1k |
| GWT-4 | State-dependent attention, used to query modules in succession for complex tasks | **partial** | – | ast/top1_acc |
| HOT-1 | Generative, top-down or noisy perception modules | **implemented** | – | dream/return, daydream/return |
| HOT-2 | Metacognitive monitoring distinguishing reliable perceptual representations from noise | **partial** | benchmark not run yet | metacognition, reality_monitoring, meta/ece, meta/auroc, reality/acc, reality/imagination_as_perception |
| HOT-3 | Agency guided by a general belief-formation and action-selection system that updates on metacognitive monitoring | **partial** | – | meta/caregiver_calls |
| HOT-4 | Sparse and smooth coding generating a quality space | **missing** | – | – |
| HOT-self | A representation of its own internal state available to the workspace and used in decisions | **partial** | benchmark not run yet | self_report, self/drive_pred_err, self/drive_persist_err |
| AST-1 | A predictive model representing and enabling control over the current state of attention | **partial** | benchmark not run yet | attention_schema, ast/kl, ast/kl_constant, ast/top1_acc |
| PP-1 | Input modules using predictive coding | **partial** | – | causal_prediction, wm/kl, agent/surprise |
| AE-1 | Learning from feedback and selecting outputs to pursue goals, with competing goals | **partial** | benchmark not run yet | foraging, reach_and_grasp, ac/return, reward/total |
| AE-2 | Modelling output-input contingencies and using the model in perception or control | **partial** | benchmark not run yet | agency, agency/err, agency/err_shuffled_action, agent/agency |

## How each property is met

- **RPT-1** (Recurrent processing): The world model (RSSM) is recurrent over time and the posterior of each step depends on the previous state; the sense encoders themselves are feed-forward within a step. Modules: brain/nets.py (RSSM), brain/learner.py (observe_seq). Tests: `tests/test_learner.py`.
- **RPT-2** (Recurrent processing): All senses are fused into one latent state that is trained to reconstruct every sense and predict the next. Whether that state is organised (objects, places) is only probed indirectly. Modules: brain/nets.py, brain/workspace.py. Tests: `tests/test_learner.py`.
- **GWT-1** (Global workspace): Separate encoders per sense, a recalled-memory token, the inner voice and the self token run in parallel and compete for the workspace. Modules: brain/nets.py (Encoder), brain/workspace.py. Tests: `tests/test_phase1.py`.
- **GWT-2** (Global workspace): A few slots cross-attend over all tokens with a salience bias; only the slot contents reach the posterior. Modules: brain/workspace.py. Tests: `tests/test_phase1.py`.
- **GWT-3** (Global workspace): The workspace output sets the posterior state that every downstream system reads (policy, value, decoders, memory, curiosity, meta-modules). Ignition is measured, not assumed. Modules: brain/learner.py (perceive), brain/meta.py (IgnitionMonitor). Tests: `tests/test_phase5.py::test_ignition_monitor_logs_threshold_crossings`.
- **GWT-4** (Global workspace): Attention depends on state (arousal gain, drive-weighted salience, the attention schema's top-down bias), but there is no sequential querying of modules for multi-step tasks. Modules: brain/workspace.py, brain/meta.py. Tests: `tests/test_phase5.py`.
- **HOT-1** (Higher-order theories): The world model is generative: it predicts the next observation (the ghost overlay), imagines rollouts while idle and dreams while asleep. Modules: brain/learner.py (imagine, dream). Tests: `tests/test_learner.py`.
- **HOT-2** (Higher-order theories): A confidence head predicts whether the coming observation will be predicted well (calibration measured); a reality monitor tags states as perceived, recalled or imagined. Modules: brain/meta.py. Tests: `tests/test_phase5.py::test_calibration_metrics`, `tests/test_phase5.py::test_meta_modules_train_and_log`.
- **HOT-3** (Higher-order theories): Low confidence raises exploration, and a long low-confidence spell calls the caregiver (innate coupling). There is no general belief-formation system beyond the world model. Modules: brain/learner.py (act), brain/brainstem.py (call_when_unsure). Tests: `tests/test_phase5.py::test_uncertainty_call`.
- **HOT-4** (Higher-order theories): Not built and not measured. Modules: none. Tests: none.
- **HOT-self** (Higher-order theories (MIND addition)): A self token built from drives, mood and the dominant need competes in the workspace (so it reaches the policy through the posterior) and is trained to predict how the drives change next. Modules: brain/meta.py (self_tok). Tests: `tests/test_phase5.py::test_self_token_in_workspace`.
- **AST-1** (Attention schema): The schema predicts the workspace's attention from the pre-perception state; log(prediction) x control_gain biases the workspace, so the model also steers attention (0 = describe only). Modules: brain/meta.py (ast), brain/workspace.py (tok_bias). Tests: `tests/test_phase5.py::test_attention_schema_controls_workspace`.
- **PP-1** (Predictive processing): The world model learns from prediction error (KL between prior and posterior, reconstruction); surprise drives salience and curiosity. It is not hierarchical predictive coding inside the input modules. Modules: brain/learner.py, brain/workspace.py (salience). Tests: `tests/test_learner.py`.
- **AE-1** (Agency and embodiment): Actor-critic on imagined rollouts maximises homeostatic and social reward from several competing drives, plus curiosity. Modules: brain/learner.py (_ac_update), brain/drives.py. Tests: `tests/test_learner.py`.
- **AE-2** (Agency and embodiment): The action-conditioned world model is used for control (imagination); an efference-copy model predicts the body's own sensory change, so being pushed is told apart from moving. Modules: brain/meta.py (agency), simworld push command. Tests: `tests/test_phase5.py::test_push_command_and_agency_error`.
