# Phase 1 report: fixing the first-run problems

Date: 2026-12-10. Measurements were made in the development container (4 CPUs, no GPU) with
`configs/cpu.yaml` (≈1 M parameters, same architecture as the default brain) unless stated.
The first Colab run (`colab1`, default config, ≈1,240 steps) was reproduced here with the original
code before any change ("before"); "after" is this commit.

## Summary

| Symptom in colab1 | Root cause | Before | After |
|---|---|---|---|
| Camera, reconstruction and most memory frames black | The body was asleep most of the time; a sleeping body gets a black frame | 78 % of frames black, **all of them asleep**; 0 % dark while awake | 11 % dark (one sleep after the body got tired); 100 % of awake daytime frames above threshold |
| Arousal ≈ 0.97 and flat | Arousal followed the *level* of sound; the untrained policy spoke on ~40 % of steps and heard itself at full loudness; the caregiver talked from 0.7 m | mean 0.93, min 0.62 | mean 0.29, std 0.12, > 0.9 on 0.4 % of steps |
| Six workspace slots identical | Near-zero slot queries plus one shared salience bias | pairwise cosine 0.9996 | 0.95 → 0.76 while acting (1,240 steps); 0.40–0.55 on training batches |
| Every reflex β = 0.79 | One competence value for all reflexes, decided by a noisy, untrained world model | all β equal (0.96 in the reproduction) | per reflex; all stay at 1.0 until there is evidence |
| Vision error drops fast then goes flat | Mostly a consequence of the black frames: black is trivial to predict | see 1.1 | see 1.1 |

## 1.1 Vision

### Root cause
Not rendering. The world is a numpy ray-caster (no Godot, no EGL, no GPU rendering; D-001, D-004).
I measured every phase of the day: an awake frame is never black. Its mean brightness ranges from
23–33 (moonless night) to 167 (noon), and daytime frames (light ≥ 0.5) are never below 56.

The black frames were **sleep**:
1. The untrained actor's sleep head gives P(sleep) ≈ 0.05 per step.
2. The world accepted a sleep request from any slow body, whatever its sleep pressure.
3. Once asleep, the sleep-need reflex holds the sleep flag until sleep pressure falls below 0.1, so
   each accidental sleep lasted 120–260 steps.
4. A sleeping body receives an all-zero frame.

Reproduction with the original code (1,240 steps, CPU brain): **78.4 % of frames were black, and
the asleep fraction was identical (78.4 %)**. Dark-and-awake frames: 0. Replay was mostly black, so
the world model learned to predict black. Its reconstruction (the dashboard's right panel) was black,
and its vision error fell quickly and then flattened.

This is also why the existing test "world model learns on fixed data" passed: it needed a 30 % loss
drop in 60 updates, which was easy on black frames. With the sleep gate disabled, 89 % of the test's
frames were dark and the loss fell 2219 → 850. With real frames it no longer passed. I rewrote it to
measure what its name says: the loss on one fixed batch before and after 100 updates must fall by
20 %. With the default workspace settings it falls 22–71 % over four seeds (43 % for the test's seed).

### Changes
* `physiology.min_sleep_pressure_to_sleep` (0.35): a body that is not tired cannot fall asleep
  (D-022). A sleeping body cannot vocalise.
* `brain/vision_quality.py`: brightness per frame and a reason for every dark frame: `sleep`,
  `eyes_closed` (for bodies with eyelids, Phase 4), `night` (dark but structured), `dead` (the step the
  body died), and `blank_error` (awake, eyes open, flat frame, at any brightness). Labels use only the observation (D-023).
* `blank_error` frames are kept out of learning: the world model's vision loss is masked, and such a
  frame never starts a replay window. They are counted (`vision/blank_error_count`, `_frac`,
  `vision/blank_in_batch`).
* Metrics: `vision/brightness`, `vision/dark_frac_<reason>`, `vision/awake_day_bright_frac` (the
  acceptance statistic, using the world's light level from `debug`), `wm/err_vision_lit` (vision error
  on non-blank, non-dark frames) and `wm/err_vision_dark`.
* Dashboard: a "Vision quality" panel (brightness and dark-fraction graphs, the acceptance
  statistic, the blank-error count) and the current frame's brightness and label under the camera.
* Config: `vision.enabled`, `vision.exclude_blank`, `vision.dark_threshold` (40), `vision.blank_std`,
  `vision.day_light`. Ablation: `no_vision_gate`.

### Acceptance
* ≥ 95 % of awake daytime frames above the threshold: **100 %** in both runs (A: 1,240 steps;
  B: 4 bodies × 2,500 ticks; see "Measurements"). No blank_error frame occurred: the renderer has no
  failure mode that produces one. The gate exists for other world backends and for Phase 4's renderer.
* Dashboard camera and reconstruction show real images: see the screenshots under "Measurements".
* Test: `test_daylight_camera_is_not_black` (noon, awake, random walk: every frame above the threshold
  with real contrast), plus label, replay-exclusion, loss-masking and sleep-gate tests.

## 1.2 Arousal and drive stability

### Root cause
`arousal = max(arousal, max(loudness², damage, 0.6·surprise))`, then a decay. Anything sustained held
it up. Three things were sustained:
* The untrained vocal head (P(silence) ≈ 0.63) spoke on ~40 % of steps (47 % in the reproduction),
  and the body heard its own voice at full loudness (gain 1.5 at distance 0 → loudness 1.0).
* The caregiver stays close to a crying infant (median 0.7 m, within 1.5 m 84 % of the time) and talks.
* Surprise was normalised by its own running mean, so its typical value kept a floor of ~0.2.

### Changes (D-024)
* Arousal responds to *change*. Sound must rise `arousal_sound_onset` (0.35) above a habituating
  baseline; pain counts when damage increases; surprise counts above its own running level.
  Habituation builds in ~1 s and recovers over ~30 s, so repeated speech stops arousing.
* Efference copy: on steps when the body vocalises, the loudness it hears is discounted by 90 %.
* Spikes are saturating (`a ← a + (1−a)·drive`) and decay with τ = 8 s toward a tonic level of
  0.15 + 0.3 × homeostatic deviation (0.05 asleep).
* The vocal head now starts at P(silence) ≈ 0.97 (bias 6.0, D-022).
* Ablation: `drives.arousal_mode: level` restores the old dynamics (`level_arousal` in the ablation runner).

### Measured (reflex-only body, tiny config, 6,000 steps)
Arousal mean after each successive change: phasic dynamics 0.74, then a sound-onset threshold 0.62,
then slow recovery from habituation 0.33 (std 0.15). For comparison, the original dynamics gave 0.93 in
the learning-brain reproduction. With every
input switched off it sits at its tonic 0.15, so the remaining elevation comes from real events.
A breakdown by sound source showed the caregiver's voice caused 180 of 216 arousal jumps before the
habituation fix.

### Long-run test
`tests/test_phase1.py::test_drives_not_pinned_100k` (slow; 4k-step version in the fast suite) runs a
reflex-only body for 100k steps (≈7 world-hours). Homeostatic drives (hunger, thirst, fatigue,
temperature, pain) must equal their physiological source exactly; an extreme is then justified by the
body's state. Social need may sit at 0 only soon after contact and at 1 only after ≥ 300 awake seconds
without it. Stress may rest at 0 only while nothing is wrong. Curiosity, arousal and mood may spend
under 5 % of the time at an extreme; arousal must move (std > 0.05), exceed 0.9 under 5 % of the time
and average under 0.6. Result: see "Measurements".

Honest note: in a reflex-only life thirst sits at 1 about 40 % of the time, because reflexes alone
never drink. That is a real problem of the body's competence, not of the drive dynamics, and the test
allows it because the body really is dehydrated.

## 1.3 Workspace slot collapse

### Root cause
Slot queries started at `randn · 0.1` (norm ≈ 1.1), so the query–key term was tiny next to the
additive salience bias, which is identical for every slot. Every slot therefore attended in the same
proportions: pairwise cosine 0.9996 in the reproduction.

### Changes (D-025)
* Orthogonal slot queries with row norm `workspace.query_scale · √d` (1.0).
* A diversity loss: `workspace.diversity_weight` (0.5) × the mean pairwise cosine similarity of the
  slots' attention maps, added to the world-model loss.
* Metrics `ws/slot_sim` (acting) and `ws/slot_sim_train`; a graph in the workspace panel; ablation
  `no_slot_diversity`.

### Measured (tiny config, 100 updates on fixed data, 4 seeds)
| setting | fixed-batch loss ratio after/before | slot similarity (training) |
|---|---|---|
| old (random small queries, no loss) | 0.55, 0.59, 0.81, 0.33 | 0.999–1.000 |
| orthogonal, scale 0.1, loss 0.5 | 0.57, 0.62, 0.75, 0.31 | 0.992–0.999 |
| orthogonal, scale 0.3, loss 0.5 | 0.57, 0.62, 0.73, 0.31 | 0.86–0.99 |
| **orthogonal, scale 1.0, loss 0.5 (default)** | 0.57, 0.60, 0.78, 0.29 | **0.40–0.55** |

World-model learning is unchanged within seed noise, and the slots separate only with the larger
query scale. A first single-seed check suggested the large scale starved the vision token
(attention ≈ 0.0004) and stopped learning. Over four seeds that was seed noise on random batches, so I
do not report it as an effect.

Not yet checked: whether diverse slots improve anything downstream (benchmarks). That needs the long
run (Phase 6). The brief asks to re-check slot similarity once vision is fixed: it is fixed, and the
numbers above use real frames.

## 1.4 Reflex inhibition

### Root cause
One competence value (an EMA of "learned ≥ reflex" over all evaluations) set the same β for every
reflex. The comparison used a world model whose imagined returns were still noise, so a reflex could
fade without any evidence that the policy did its job.

### Changes (D-026)
* Each reflex is evaluated only on steps where it is active (activation ≥ 0.2).
* The learned policy succeeds for reflex r if either
  * its mean action already does what r does on r's own action dimensions (within 0.25; for cry: it
    vocalises), or
  * paired imagined rollouts (same random seed for both arms, 4 samples) show it **clearly better**:
    the lower 1.64-σ bound of (learned − reflex) return exceeds 0.05 × the return scale.
* competence_r is an EMA of success, counted only above a chance level (0.2) and only after 20
  evaluations. β_r = max(floor_r, 1 − competence_r). Safety floors and the never-inhibited sleep
  reflex are unchanged. Babbling has no target action, so it can fade only on the value test.
* Dashboard: a table per reflex with activation, competence, number of evaluations and β.
  Metrics `brainstem/beta/<r>`, `brainstem/competence/<r>`.
* Ablations: `pooled_reflex_competence` (`brainstem.per_reflex: false`), `no_reflex_inhibition`.
* `brainstem/blend` (read by the immutable reflex-integration benchmark) is unchanged in meaning.
  Checkpoints keep the old scalar `competence` field, so the benchmark harness still loads them.

### Measured
A first version that counted "learned at least as good" made reflexes fade within 400 steps on an
untrained tiny brain (β down to 0.30–0.71), because an untrained reward head predicts about the same
return for everything. With the stricter test, all β stay at 1.0 in that setting and in run A.
Whether β falls once the policy really learns is **not shown yet**: no run here is long enough for
the policy to take over any reflex's job.

## Measurements

All runs use the CPU brain (`configs/cpu.yaml`) in childhood mode in this container.

**Reproduction of colab1, original code** (1 body, 1,240 steps): black frames 78.4 %, asleep 78.4 %,
dark-and-awake 0 %; arousal mean 0.93, min 0.62; vocalising on 47 % of steps; slot similarity 0.9996;
every β = 0.96.

**Run A, this commit, same setup** (1 body, 1,240 steps, 34 s wall, 77 updates):
dark frames 10.8 %, all of them sleep (one sleep, once the body was tired); awake daytime frames above
the threshold 100 %; blank errors 0; arousal mean 0.29, std 0.12, > 0.9 on 0.4 % of steps; vocalising
6.5 %; slot similarity while acting 0.95 (first 100 steps) → 0.76 (last 100); all β = 1.0 (2–3
evaluations per reflex, below the 20 needed).

**Run B** (4 bodies × 2,500 ticks = 10,000 body-steps, 642 s wall, 15.6 body-steps/s including
learning, 2,058 updates; the day reaches dusk): dark 15.4 % (sleep 14.3 %, night 0.5 %, dead or
blank 0 %); awake daytime frames above the threshold 100 %. World-model vision error 404 → 69
(lit frames only: 404 → 78); it is not flat. World-model loss 418 → 87. Arousal mean 0.37, std 0.15,
> 0.9 on 0.2 %. Slot similarity while acting 0.95 → 0.53, on training batches 0.62 → 0.51. β: cry 0.41
(competence 0.59, 55 evaluations), grasp 0.96, all others 1.0.
**Behaviour to watch:** in run B body 0 vocalised on 69 % of steps. That is the learned policy, not
the reflex: the cry reflex was inhibited *because* the policy vocalises when the reflex would, and
vocalising brings the caregiver. Whether this is useful calling or reward hacking on the caregiver's
attention needs the long run. Arousal stayed low thanks to the efference copy.

**Run C: 100k-step drive test** (reflex-only body, tiny config, 251 s): passes. Means and time at an
extreme (< 0.02 / > 0.98): arousal 0.33 (0 % / 0 %), curiosity 0.34 (0 / 0), mood 0.41 (0 / 0), stress
0.36 (12 % at rest, all while calm / 0); thirst 0.79 (0 / 47 %, the body really is dehydrated, see
below); social need 0.008 (93 % near 0, all within 60 awake seconds of the caregiver's touch).

**Dashboard** (CPU brain trained 3,000 steps, then paused and served; no console errors):
camera and reconstruction by day (`phase1/camera_day.png`) and at night (`phase1/camera_night.png`),
the vision-quality panel (`phase1/vision_quality.png`), workspace attention with slot similarity
(`phase1/workspace.png`) and the per-reflex table (`phase1/reflexes.png`).
The night screenshot run also exposed a mislabel: a body that died showed up as a blank_error
(a dead body gets a black frame and is not asleep). Death now has its own label, `dead`.

## Still broken or unknown
* **Learning beating reflexes is still not shown.** These fixes remove artefacts; they do not show
  learning. That needs the long run (Phase 6) on a GPU.
* Reflex-only bodies rarely drink: thirst sat at 1 about 40 % of the time, and a reflex-only body died
  5–6 times in 20k steps (≈1.4 world-hours; causes not broken down). Drinking needs the head pitched
  down at the water's edge while biting, and no reflex does that.
* The salience bias can give the vision token very little attention when nothing moves. That is by
  design (salience competition, D-012), but it is worth watching on the dashboard.
* The default (≈6.3 M parameter) brain was not run here (CPU only). The Colab numbers may differ in
  scale. The causes above do not depend on model size.
* Thresholds (dark 40/255, sleep pressure 0.35, arousal gains, competence margins) are first guesses.
