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

## D-005 — The agent can die (revised 2026-12-10 at the user's request)
The body dies when damage stays at or above `physiology.death_damage` for
`death_hold_s` (burns, thorns, cold, poison), or when energy or hydration has
been at zero for `starve_s`. The world emits a `died` event with the cause and
`terminal: true`; a dead body senses nothing and ignores actions until the
brain sends `respawn`. What follows is `run.on_death`:
* `rebirth` (default): a new body is born at the bed; the brain, its weights
  and memories carry on. Death is a terminal transition in replay (no value is
  bootstrapped across it), so the learned critic sees it as the end of all
  future reward. The body is new; the experience is kept.
* `new_life`: a new body and a fresh random brain under a new run id; the old
  life's checkpoint and log are kept.
* `stop`: the process checkpoints and exits.
Deaths, causes and lifespans are logged and shown on the dashboard, and the
stability benchmark counts them. `physiology.mortal=false` restores the old
behaviour. *Why rebirth by default:* the brief wants a continuous life that
keeps learning; a fresh brain after every early death would never get past
infancy.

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

## D-009 — An innate cry
The brief's reflex list has no cry, but the caregiver answers vocalisation, and
newborns cry when distressed. `brainstem.reflexes.cry` vocalises "ma" with a
probability that rises with the worst homeostatic drive above 0.55. It is
toggleable and inhibited like the other reflexes.

## D-010 — Homeostatic reward has a difference term and a level term
`r = scale·(D_{t-1} − D_t) − level·D_t·dt`, with `D` the weighted squared
excess of each homeostatic drive over its set point. The difference term alone
is equivalent to potential-based shaping and gives a weak, delayed signal; the
level term makes sustained deprivation costly. Because the level term is
negative, death would end the costs and look attractive, so death gives a
terminal reward equal to maximal deviation held forever:
`−level·D_max·dt/(1−γ)`. This is the one place where death is valued, and it
is a statement about the drives, not a task reward.

## D-011 — Where the workspace sits
The workspace sits between the sense tokens and the world model's posterior:
`q(z | h, workspace(sense tokens, state token, memory token))`. Everything
downstream (latent state, imagination, policy, value) therefore sees the world
through the slot bottleneck, which is our reading of "broadcast back to every
module". Imagination runs on the prior and does not need the workspace, so the
actor-critic can train in imagination unchanged. With `workspace.enabled=false`
the posterior reads a plain concatenation of the sense tokens (the ablation).

## D-012 — Salience without explicit goals
Salience = surprise-like change (vision frame difference), drive relevance
(loudness × social need, touch + pain, taste + smell × hunger, homeostatic
deviation) and the recalled memory's similarity. MIND has no explicit goal
representation, so goal relevance is not implemented. Salience is computed
from senses and drives only, so it is identical when acting and when learning
from replay.

## D-013 — Drives and time are held fixed inside imagination
Imagined rollouts condition the actor and critic on the drives and time
features of the state they start from. The world model predicts senses
(including interoception) but not hormone dynamics. This keeps the reward
learnable (predicted by the reward head from the latent) at the cost of
imagined futures where hunger does not change the policy's context.

## D-014 — Model sizes: default for a 12 GB GPU, `configs/cpu.yaml` for CPU
The default brain (≈6.3 M parameters) takes ~1.5 s per update on a 4-core CPU
and is meant for the target GPU. `configs/cpu.yaml` (≈1 M parameters) runs
≈19 env steps/s including learning on 4 CPU cores and is what experiments in
the development container use. Same architecture, different widths.

## D-015 — Dreams and daydreams train the policy
Idle thought (awake, nothing salient) and dreams (asleep) both start imagined
rollouts from the retrieval index; dreams splice the deterministic state of one
memory with the stochastic state of another. Both run an actor-critic update
on those rollouts, so remembered situations are practised without the body.
They are rate-limited by the governor and logged in the `daydreams` table.

## D-016 — Benchmarks freeze weights and reflex inhibition
Scenario benchmarks load the latest weights into a fresh one-body brain with
learning off and beta frozen at the life's value. The retrieval index and
concept prototypes still update during a scenario (they are part of how the
brain perceives); this is noted rather than prevented.

## D-017 — Curriculum by benchmark gates; scaffolding fades
The brief asks for stages driven by benchmark results. Gates reuse the
benchmark code exactly (with one seed rather than three, to keep checks
cheap). The world level changes the outdoor layout in place rather than
restarting the life, so memories of the house stay valid. The caregiver's
help is part of the stage: pocket feeding is withdrawn at weaning and
replaced by food demonstrations (walk to food, point, call). This is the
"caregiver demonstrations" item: the caregiver shows where things are; it never
moves the infant's body. Gate thresholds are first guesses and are not tuned
against results.

## D-018 — Word learning by audio–vision contrast, not a lexicon
The brief asks for cross-modal prediction and contrast. The audio token
already feeds the world model, which must predict sounds from the scene (and
the reverse). On top of that, a contrastive loss aligns heard sounds with the
scene at the same moment. "Heard" is a loudness threshold on the agent's own
hearing; the world never tells the brain when the caregiver speaks. The
language benchmark's headline score is a representational probe (does the
heard word pick out the right toy's view?). Looking at the named object and
naming are reported alongside it, behavioural and policy-frozen; they are
expected to sit near chance until the policy is rewarded for them, and nothing
rewards that yet.

## D-019 — The inner voice reuses the vocal head
The inner voice is a second sample from the same vocal distribution, perceived
on the next step as a workspace token and never emitted. A separate inner head
would have no training signal of its own. Sharing the head means inner speech
is "what it would have said". It starts only after the agent has vocalised
outwardly (`language.inner_after_vocal`), per the brief.

## D-020 — The self-model is descriptive
The four layers are statistics computed from signals the brain already has
(world-model prior errors, events, drives, actions). They are logged and shown
but not fed back into control, so they cannot yet be credited with any
behaviour. Feeding the temperament or autobiography into the policy would be a
later, separately ablated step.

## D-021 — The adapter is a lexicon lookup and lives in the dashboard
No pretrained model ships and the runtime has no network, so the optional
adapter is a lookup over human-written glosses with the same `translate`
interface a pretrained translator would have. It sits in `dashboard/`, so the
brain cannot use it for decisions or learning.

## D-022 — Sleep needs sleep pressure; an untrained policy is quiet (Phase 1)
The first Colab run was mostly black because the body was mostly asleep. The actor's sleep head starts
at P(sleep) ≈ 0.05 per step, the world accepted any sleep request from a slow body, and the
sleep-need reflex then held sleep until sleep pressure fell below 0.1. While asleep the world sends a
black frame. Now the world refuses sleep below `physiology.min_sleep_pressure_to_sleep` (0.35): a body
that is not tired cannot fall asleep. A sleeping body also cannot vocalise.
Separately, the vocal head started at P(silence) ≈ 0.63, so the newborn spoke on about 40 % of steps
and heard itself at full loudness. Its silence bias is now 6.0 (P(silence) ≈ 0.97 at birth).
*Cost:* sleep is now partly a physiological gate rather than purely the policy's choice; the
threshold is a guess.

## D-023 — Vision quality labels use only the observation (Phase 1)
Frame labels (sleep, eyes_closed, night, dead, blank_error) come from the frame itself, the asleep
flag, eyelids and the terminal flag, never from world ground truth, so they are the same online and in replay. "night" means
dark but structured; "blank_error" means awake, eyes open and flat (pixel std < 1), whatever its
brightness. Only blank_error frames are excluded from learning (vision loss masked, never the start
of a replay window). Sleep and night frames are genuine input and are kept. The "awake daytime"
acceptance statistic uses the world's light level from `debug`, and only for that statistic.
The dark threshold is 40/255: the renderer's darkest awake frame (moonless night) averages ≈ 25–35,
its darkest daytime frame ≈ 56.

## D-024 — Arousal responds to change, with fast habituation and slow recovery (Phase 1)
Arousal used to follow the *level* of loudness, pain and surprise (`max(arousal, target)`), so a
talking caregiver, the agent's own voice or ongoing damage held it near 1. Now only the excess of
each input over a habituating baseline drives it: sound must rise `arousal_sound_onset` above its
baseline; pain counts only when damage increases; surprise counts above its own running level. The
baseline rises in ~1 s and recovers over ~30 s, so repeated speech stops arousing. The agent's own
voice is discounted by 90 % (efference copy). Spikes decay toward a tonic level (0.15 + 0.3 × homeostatic
deviation; 0.05 asleep) with τ = 8 s.

## D-025 — Workspace slot diversity (Phase 1)
All slots shared the same salience bias and started with near-zero queries, so they attended
identically (pairwise cosine 0.9996). Slot queries now start orthogonal with norm √d, and the world
model loss adds `workspace.diversity_weight` × the mean pairwise cosine similarity of the slots'
attention maps. Similarity is logged as `ws/slot_sim` (acting) and `ws/slot_sim_train`.

## D-026 — Reflex inhibition per reflex, with evidence (Phase 1)
The single competence value gave every reflex the same β (0.79 in the first run), and an untrained
world model's imagined returns decided "learned ≥ reflex" mostly by noise. Now each reflex is evaluated
only when it is active. The policy succeeds if its mean action already does what the reflex does on
the reflex's dimensions (within 0.25; cry: any vocalisation) or if paired imagined rollouts show it
clearly better (lower 1.64-σ bound of the return difference above 0.05 × return scale). Competence is
an EMA of success, counted only above a chance level of 0.2 and only after 20 evaluations.
β_r = max(floor_r, 1 − competence_r). Babbling has no target action, so it fades only on the value test.
*Cost:* about 2 × 4 × (active reflexes) imagined rollouts per evaluation instead of 8.

## D-027 — Exact resume (Phase 2)
A checkpoint now holds everything a step depends on: weights, optimiser state, replay, index and
concepts, the learner's per-step state (last observation features, recalled memory, sleep records,
held-out batch …), the numpy RNG shared by replay/index/concepts, torch's CPU and CUDA RNG, numpy's and
Python's global RNG, the full clock and brainstem state, and the last observation itself. The world is
pickled (with its RNG) and the saved observation is used instead of observing again, because observing
consumes world RNG. Tested: 70 steps + checkpoint + a new Life + 90 steps is bit-identical to 160
steps straight (weights, replay, drives, clocks, world). The test fails if any of the learner's
per-step state, the saved observation or the RNG state is left out.
*Two things are not reproducible by design:* the governor's token bucket counts wall time (with a
finite update budget the number of updates per step depends on machine speed, resumed or not), and
after a resume the blackout signal (`run.blackout_signal`, default on) tells the brain about the gap,
which changes what it does next. The exactness test turns the signal off and lifts the budget.

## D-028 — Replay is checkpointed incrementally, as immutable chunks (Phase 2)
The default replay buffer is 1.4 GB in memory. Compressing all of it every five minutes would stall
the life and fill Drive. The ring is cut into chunks of `memory.persist_chunk` = 2048 rows per body.
A save writes only the chunks touched since the last save, each to a new file in
`ckpt/replay_store/`, and a checkpoint lists the files it uses. Files are never overwritten, so an older
checkpoint stays valid. After each save, files that no retained checkpoint lists are deleted.
Priorities change after a row is written (sleep pruning), so the whole priority array (0.4 MB) is saved
every time. Measured on the default config: 10k rows → 1.4 s; 1.2k more rows → 0.6 s (4 chunks).

## D-029 — A background mirror instead of writing checkpoints straight to Drive (Phase 2)
On Colab the life writes checkpoints to the VM's local disk, which is fast, and a `Mirror` thread copies
each finished checkpoint, the chunks it needs and (every 15 min, and at every stop) the SQLite life log
to `run.mirror_dir` on Drive. Each copy goes to a temporary name and is then renamed. If the previous
copy is still running, a new checkpoint is not mirrored (it is counted in `ckpt/mirror_skipped`);
the next one is. A stop waits for the copy. On resume, if the mirror's newest checkpoint is newer
than the local one (a fresh VM), it is copied back first. *Worst-case loss:* the checkpoint interval
plus one mirror copy.

## D-030 — Retention: the last K checkpoints plus milestones (Phase 2)
`run.keep_checkpoints` = 5 regular checkpoints; milestone checkpoints (a `MILESTONE` file inside) are
never pruned: every `run.milestone_every_steps` = 50 000 steps and on every curriculum advance.
`state.json` carries run id, seed, git commit (`+dirty` if tracked files differ) and the full config;
resuming on different code is noted in the life log. Default checkpoint interval: 10 → 5 min.

## D-031 — Parallel worlds in worker processes; time multiplier per mode (Phase 2)
`world.parallel: process` runs the bodies' worlds in spawned worker processes (`world.workers`, default
min(bodies, cores)). All step requests are sent before any reply is read, so the worlds step concurrently.
Each world keeps its own RNG, so observations are identical to in-process worlds (tested).
Checkpoints fetch the pickled worlds from the workers. The default stays `serial`: on a 4-core CPU the
learning brain takes about 90 % of a step, so the workers gave 0–4 %. Reflex-only stepping is
1.9× faster with 4 worlds and 2.2× with 8. The notebook measures both on the user's GPU.
`run.time_multiplier` is now `null` by default, meaning per mode: life 1.0 and childhood unlimited.
A number is honoured in both modes. Pacing is step by step, so a speed change from the dashboard
takes effect at once and a long checkpoint does not cause a catch-up burst. The dashboard's
"Checkpoint now" used to save from the web server thread while the life loop kept running. It now
sets a flag that the loop handles between steps.

## D-032 — Colab: the CLI in a subprocess, the dashboard through Colab's port proxy (Phase 2)
`notebooks/run_mind.ipynb` runs `python -m brain.cli` as a background process, so SIGTERM and the
kill switch work as on any machine, and the notebook stays responsive. The dashboard stays bound to
127.0.0.1. It is opened through Colab's own kernel port proxy (`google.colab.kernel.proxyPort`), which is
reachable only from the user's signed-in browser session. No third-party tunnel is used, and the repo
had no other access mechanism. A private repository is cloned with a `GITHUB_TOKEN` Colab secret.

## D-033 — The observatory renders a replica of the scene, in its own process (Phase 3)
simworld is a 2.5D ray-caster that can only draw what a body sees; it has no second camera and
nothing to render headless from above. The observatory therefore draws its views from a replica of
the scene state with Pillow: the ground grid merged into rectangles, walls as translucent quads
(painter's algorithm, clipped at the near plane), objects, bodies and the caregiver as billboards.
The static layout (ground, walls, bushes, house) is sent once per world (at birth and on a world
change); dynamic state goes in every record. The world's `state` command gained read-only fields
(object size and colour, physiology, the layout on request); the bridge schema did not change.
Views: god (orbit or free-fly), follow cam, top-down map, the agent's own eyes beside the world
model's predicted frame, and a grid of 1, 2 or 4 views. Frames are JPEG, requested by the page at a
low rate (2 fps per view by default, at most 10/s while the camera moves). Cost per frame here:
god/follow 17–35 ms at 640×400, map and eyes ~5 ms.
Rendering is the only part that can slow the life, by competing for CPU: on 2 cores, a viewer with
4 views at 2 fps cost 12 % (docs/reports/phase3.md). The observatory process therefore runs at
`nice` 10 (`observatory.nice`). Rendering is held to `observatory.render_budget` = 20 % of one core,
counted as CPU time; beyond that, page requests wait. Repeated requests for the same record are cached.

## D-034 — One-way publishing: a queue the life never waits on (Phase 3)
The life loop calls `Publisher.maybe_publish` once per tick. At most every
`observatory.record_every_s` = 0.5 wall-seconds it copies a record and `put_nowait`s it on a
spawn-context queue; if the queue is full the record is dropped and counted, never waited for.
The record is built from read-only calls: the world's `state` command and `observatory_view`, which
reuses what `act` computed (attention, recall indices) and decodes the predicted frame under
`no_grad`. It uses no random numbers and changes no state. `tests/test_observatory.py` runs the same seed with and
without a publisher (a record on every step, ghost on) for in-process and worker worlds and checks
that trajectories, weights, replay and RNG states are identical. Nothing flows back: the observatory
process has no handle on the life, and no module in `brain/` except the launcher (`cli.py`) imports it
(tested). The observatory starts with the dashboard (`run.dashboard`) or with `observatory.force`.
If the life is killed, the observatory process notices the orphaning and exits.

## D-035 — Timeline: SQLite with a rolling cap and permanent bookmarks; fork from checkpoints (Phase 3)
`runs/<id>/observatory/timeline.sqlite` holds each record's state (zlib JSON), the eye frame and the
predicted frame as JPEG thumbnails, positions, layouts, events, captions, bookmarks and the scene's
accumulated heat maps. About 10 KB per record with 2 bodies, so the default cap
(`observatory.storage_mb` = 2000) holds roughly 100 h at one record per 0.5 s. Past the cap the
oldest frames and thumbnails are deleted, except inside bookmarks. Positions, layouts and events are
kept (small), so trails and event jumps still work. Replay redraws a stored record with the stored
layout and trail. Limitation: heat maps in replay show the current totals, not the totals at that
moment. *Fork*: the brain's state exists only in checkpoints (the last 5 plus milestones,
D-030), so a new life can be forked from any retained checkpoint, not from an arbitrary replay
moment. The fork is a copy in a new run directory; the page prints the command that starts it. The
running life is never touched.

## D-036 — Events, narrator, notifications, spectator (Phase 3)
*Events* are rules over records: firsts (grasp, food, drink, sleep, sleep in bed, falling asleep in
the dusk window `observatory.bedtime_phase` = "bedtime anticipation", vocalisation, caregiver touch,
first inner-voice token, curriculum gate passed), kept across observatory restarts; concerns (death,
stress ≥ 0.8 for 60 world-s, a stuck loop of ≥ 2 m walked but ≤ 0.3 m net in 60 world-s, governor
pressure, GPU memory near the 12 GB budget, low RAM, a Drive mirror error), which re-arm once
cleared. "Bedtime anticipation" is a proxy: falling asleep before dark, not evidence of a plan.
*Narrator*: rule-based captions from the record ("Body 0 is hungry and heading toward the bushes").
An optional plugin (`observatory.narrator_plugin` = "module:function") receives copies of new events
only, runs in the observatory process and has no path back; none is shipped and no LLM is used.
*Notifications* (firsts and concerns, at most one per 10 s): desktop via `notify-send`, or a Discord
webhook. The webhook is the only outbound network the project makes besides the bridge and the
dashboard; it is off by default (`observatory.discord_webhook: null`) and sends only the event text.
*Spectator*: `/spectator` shows the life `observatory.spectator_delay_s` = 30 s late, with no
controls. To share it without exposing the controls, set `observatory.spectator_port`, which serves
only the spectator page and its delayed data. Both bind 127.0.0.1 by default.

## D-037 — Body spec files and bridge protocol v3 with v2 negotiation (Phase 4)
A body is data: `bridge/bodies/<name>.json` lists its observation fields (shape, dtype, labels), its
continuous action labels, vocal tokens, workspace token groups, camera views and the action
dimensions locked per stage. `bridge/schema.py` loads it as a `BodySpec`; the brain's encoders,
decoders, actor, replay, brainstem masks and dashboard sizes are all derived from the spec, so
Stage A's constants (21 continuous actions, 13 vocal tokens, 7 touch zones…) are no longer written in
the brain code. `stage_a.json` was generated from the v2 schema and the old body is unchanged
(a world hash and a 200-tick life hash with 25 updates are bit-identical to the commit before
Phase 4). `bridge/schema.json` is protocol 3: the hello names a body and carries its hash; the
welcome echoes them. A client that sends protocol 2 with the v2 schema hash (from the frozen copy
`bridge/legacy/schema_v2.json`) gets Stage A and replies in protocol 2, so old clients keep working
(the user approved this instead of a hard break). A wrong body hash is refused.

## D-038 — Body physics: kinematic joints in simworld, not Godot or MuJoCo (Phase 4)
The brief asked to test Godot physics for the body and fall back to MuJoCo. Godot was dropped in
D-001 and simworld is a 2.5D numpy world, so neither a Godot test nor a Godot/MuJoCo split applies.
The infant is a kinematic body: 42 joints, each following its target with an exact first-order step
(`joint_tau` 0.12 s), rate limited (`joint_max_speed`) and clipped to its limits; there are no
contact forces. Balance is a rule: a sitting infant whose centre of mass leans past
`balance_margin` falls prone or supine, with pain and damage scaled by the impact speed
(`fall_pain`, `fall_damage`), and damage heals as before, so a fall is never permanent. A 20k-step
random-action stability test (slow, Stage C so rolling and crawling are included) and the 50k-step
acceptance life check that it never produces NaN, leaves
joint limits or loses the body. MuJoCo is deferred to Stage D (standing with a harness), where
contact dynamics start to matter; Stage B (seated or lying, reaching) does not need it.

## D-039 — Stereo foveated vision as image channels (Phase 4)
Each eye renders two views: a fovea (`fovea_fov_deg` 30°, full resolution) and a periphery
(`periph_fov_deg` 120°, rendered at `image_size / periph_downsample` and upscaled). The four views
(fovea L/R, periphery L/R) are stacked as 12 channels of one image, so the vision encoder only
changes its first and last layers instead of gaining a second stream. The eyes turn with the
head plus a shared gaze and a vergence angle (independent horizontally only), and have eyelids; closed-lid views are black and the frame is labelled
`eyes_closed` by `brain/vision_quality.py`. `configs/infant.yaml` uses 32 px views because four 64 px
views would make replay 4.8 GiB (S = 32: 1.4 GiB). Limits of the 2.5D renderer: of the infant's own
body only the hands are drawn; a lying infant sees the sky; head pitch is a vertical shear, not a
true rotation.

## D-040 — Binaural hearing: time and level differences, no front/back cue (Phase 4)
Two ears `ear_sep` = 11 cm apart. Each sound reaches each ear with its own delay (ITD) and a head
shadow on the far ear (ILD, `audio.SHADOW`). `audio_spec` is (2 ears, 4 bands, 16 frames);
`audio_dir` is [ITD, ILD, loudness]. As in real heads, ITD and ILD do not tell front from back; only
turning the head does. The ablation (`senses.binaural: false`) gives both ears the same mono mix
from a single noise draw.

## D-041 — Interoception and arousal (Phase 4)
The infant body adds heart rate and heartbeat phase, breathing rate and phase, breath reserve,
stomach fullness and muscle fatigue to Stage A's energy, hydration (thirst), body temperature,
damage and sleep signals (15 channels). Autonomic arousal is internal and is felt only through heart
and breathing rate. Arousal rises with pain, loud onsets, falls and crying, decays with
`arousal_tau` (3× faster under gentle caregiver touch), and drives heart and breathing rate. Links to
the drives: hunger is scaled by (1 − 0.5·stomach fullness), fatigue is max(sleep pressure, muscle
fatigue). Milk fills the stomach, which empties into energy over `stomach_empty_s`. Each syllable
costs `breath_cost` breath; with too little breath the syllable is not voiced (an `out_of_breath`
event). Limitation: at dt = 0.25 s a 120–160 bpm heartbeat is sampled below its Nyquist rate, so
the phase channel aliases; the rate channel is exact.

## D-042 — Infant priors in the brainstem; no reaching prior (Phase 4)
`brain/brainstem.py` gets an infant reflex set, each documented and switchable in
`brainstem.reflexes`: rooting (turn the head toward a cheek touch), sucking (mouth contact), palmar
grasp (palm touch closes the power synergy), Moro/startle (loud onset or fast head pitch: arms fling
out with open hands, and come back as the activation fades), pain withdrawal, orienting (head and eyes toward a sound's ITD), novelty orienting
(toward the brightest change in the wide periphery), crying, babbling (slow OU noise over all
continuous dimensions), and a stepping-reflex stub whose activation is always 0 until Stage D.
Masks are built from action labels, so each reflex owns named dimensions. There is deliberately no
reaching or hand-to-object reflex: the reach-and-grasp benchmark should measure what is learned, and
a built-in reach would pass it by construction. The palmar grasp closes the hand on whatever touches
the palm, so reflexes alone do produce some grasps; the benchmark therefore also reports a
reflexes-only controller.

## D-043 — Reach-and-grasp benchmark and stage gating (Phase 4)
`evals/body_benchmarks.py::reach_and_grasp`: a rattle floats 15–27 cm from the nearer shoulder;
success is holding it for `hold_steps` consecutive steps within `steps`. Controllers: agent,
reflexes-only, policy-only (brainstem off) and random actions, each on the same seeded toy
positions. Pass: agent − random ≥ `margin` and a one-sided two-proportion z-test p < `alpha`
(`configs/benchmarks.yaml`). The episodes run in a fresh world with no caregiver, weather, falls or
death. `brain/stages.py::StageGate` evaluates every `stages.eval_every_steps` (25k): checkpoint,
run the benchmark with the global RNGs saved and restored (so the life is unchanged by being
measured), log a `stage_gate` event, and on a pass send `set_stage C` to every world, which unlocks
the `roll`, `crawl` and `crawl_turn` dimensions. As a human-requested change to the immutable core
(the brief asks for gated stages), `evals/body_benchmarks.py` was added to `IMMUTABLE_CORE` and the
reach-and-grasp thresholds to `configs/benchmarks.yaml`; checksums re-recorded with `make immutable`.

## D-044 — Stage C simple version; D and E documented TODOs (Phase 4)
Stage C adds innate rhythmic motor patterns that the policy modulates: holding `roll` for 1.5 s
turns a lying infant between supine and prone; when prone, a central pattern generator alternates
the limbs and moves the base at `crawl` × `crawl_speed` with `crawl_turn` steering. The policy sets
the drive and direction, not the limb trajectories. Stage D (standing and walking with a support
harness removed gradually) and Stage E (full-body skill and tool use) are listed in
`bridge/bodies/infant.json` (`stages`) as TODO, with the stepping-reflex stub as their hook.
Caregiver adaptations for the infant: toys on a play mat within reach; milk offered at the cheek
(rooting) every `caregiver_feed_every_s` (90 s) when energy or hydration is below
`caregiver_feed_below` (0.7), repeated after `caregiver_retry_s` (15 s) if not taken, and held to the
mouth (the suck reflex alone takes it) below `caregiver_mouth_feed_below` (0.25); one feed gives
`milk_hydration` (0.3), more than the ~0.15 lost between feeds. A Stage B infant cannot reach water
or food, so keeping it fed is the caregiver's job; with the first numbers (0.15 per feed, every
240 s, from the fruit pocket) every reflex-only infant died of thirst within ~500 world-s. An awake
infant left lying is sat up after `caregiver_sit_up_s` in Stage B (in Stage C only when crying),
with its trunk placed upright. A pre-existing caregiver bug surfaced here: its walk stopped a
rounding error short of the stop distance, so next to a body that never moves it never arrived
(fixed with a tolerance; Stage A hashes unchanged).

## D-045 — Babbling around the policy, Moro habituation, a gate that needs learning (after Phase 4)
The Phase 4 life showed the policy never acting on the body: babbling covers every continuous dimension,
and in the replace-style blend `(1 − w)·policy + w·reflex` its weight stayed at β = 1, so the executed
action was pure babbling (D-026's competence test kept preferring it). Babbling is now **exploration
noise added around** the action the policy and the other reflexes chose: `a + β_babbling ·
babble_additive_scale · OU` (`brainstem.babbling_mode: additive`; `replace` restores the old blend and is
an ablation). Competence still lowers β_babbling, which now shrinks the noise instead of handing over
control. The other reflexes keep the replace-style blend. **Moro/startle habituates**: each startle
leaves a trace h (+0.35·(1 − h)), the next one fires at 1 − h, and h decays over 60 s
(`brainstem.startle_habituation`); in the life the caregiver's speech next to a crying infant kept Moro
active 43 % of the time. Both changes apply to Stage A too, so Stage A is no longer bit-identical to
Phase 3 (intended). **The stage gate must beat the reflexes**: at the human's request, reach_and_grasp
now also runs the reflexes-only controller, and a pass needs agent − reflexes_only ≥ `learning_margin`
(0.1) besides agent − random ≥ 0.15 with p < 0.05 (`configs/benchmarks.yaml`, `evals/body_benchmarks.py`,
immutable core, checksums re-recorded with `make immutable`). None of this has been run in a long life
yet: the user will rerun on Colab.

## D-046 — Phase 5 indicator mechanisms: one file, own optimiser, own random stream
The Phase 5 mechanisms (attention schema, metacognition, reality monitoring, self token, agency model) are
small heads in `brain/meta.py` (`MetaNets`, a `ModuleDict` holding only the enabled ones), each with a switch
under `meta:`. They are trained by their own Adam (`opt_meta`, `meta.lr`), and their weights are built under
`torch.random.fork_rng` with seed `run.seed + 11`, so switching them on or off leaves every other module's
initial weights and the shared random streams untouched. The reality monitor draws its training samples
from its own generator for the same reason. Checked: with every meta module off (ignition on or off), a
200-step `configs/cpu.yaml` life hashes bit-identical to the Phase 4 code (fcebde1); with them on it
differs, as it should (the self token and the schema's bias change attention, and the meta loss shares
the backward pass). The meta losses share one backward pass with the world-model loss, but both the
inputs and the targets they read (states, attention, KL, drives, the body sense) are detached, so they do
not train the world model; the reverse does happen for the self token, which is a workspace token and so is
also trained by the world-model loss. With no
workspace (`workspace.enabled: false`) the self token and the attention schema are switched off.
Parameters with every meta head on (all modules, the slow critic copy included): default 7.09 M (meta 0.23 M),
`configs/infant_gpu.yaml` 5.93 M (meta 0.25 M), `configs/infant.yaml` 1.52 M (meta 0.18 M); the 50 M budget holds.

What each one learns:
- **Attention schema**: from the prior state (before this step's senses) and the drives, predict the
  workspace's mean attention over tokens (KL to the actual attention); `control_gain · log_softmax(pred)`
  (detached) is added to the attention bias, so it also steers. `control_gain: 0` = describe only.
- **Metacognition**: P(this step's KL between prior and posterior < its running median). The target
  is defined by the module itself, so calibration means "knows how predictable this moment is", nothing
  more. Low confidence scales exploration noise by `1 + explore_gain·(1 − conf)`.
- **Reality monitoring**: a classifier over (state, current senses' embedding) with labels the code
  provides: the posterior of this step (perception), a recalled state (the episodic index's nearest key,
  else a state from another sequence) or a prior rolled forward `imagine_steps` without senses
  (imagination). The current senses are always the real ones, so a recalled or imagined state must be
  told apart by its mismatch with them.
- **Self token**: an extra workspace token from drives, mood and a one-hot of the dominant homeostatic
  need, with its own salience (`selfrep.salience`), trained to predict the next drives (persistence plus a
  zero-initialised delta, so it starts as "no change" and is compared with that baseline).
- **Agency**: an efference-copy forward model: (body sense, action sent) → change in the body sense. The world gains
  a `push` command (Stage A velocity, infant joint offsets) that moves the body without an action, which
  the benchmark uses to test whether the error tells "pushed" from "moved myself".
- **Ignition** is measurement only (no parameters, no randomness): the winner token's broadcast share per
  step; an event is logged when it crosses `threshold` upward (at most once per `min_gap_steps`), with the
  trigger token. Bimodality (Sarle) and the largest step between salience quantile bins summarise whether
  broadcast is all-or-nothing. A bimodal share can come from softmax saturation alone.

## D-047 — Acting on uncertainty is an innate coupling
Calling the caregiver when unsure is not learned: `brainstem.call_when_unsure` vocalises "ma" (token 4)
after `call_after_steps` consecutive steps with confidence below `call_below`, at most every
`call_cooldown_s`, and only when the policy chose no vocal token itself. It is a documented reflex like the
others (CLAUDE.md: innate knowledge only via the brainstem), switched by `meta.metacog.call_caregiver`. The
learned part is the confidence it reads. Ablation `no_uncertainty_action` turns off both the call and the
exploration scaling.

## D-048 — Indicator scoring and the new evaluators
`evals/indicators.py` scores 15 properties from Butlin et al. (2023) (RPT, GWT, HOT, AST, PP, AE, plus a
MIND-specific HOT-self row) as **missing** (a required switch off, or nothing built), **partial** (the
mechanism only approximates the property, or a benchmark backing it has not run or not passed) or
**implemented** (built, on, and every listed benchmark passed on this life; AE-1 needs any one of its
benchmarks). The rules are fixed in code so a score cannot be nudged by hand; the "why" column says which
rule applied. A life rewrites `runs/<id>/indicators.{json,md}` at every checkpoint; the dashboard shows it.
The six indicator benchmarks (`evals/indicator_benchmarks.py`) and the self-report checker
(`evals/self_report.py`) are evaluators, so they joined the immutable core with their thresholds
(`indicators:` in `configs/benchmarks.yaml`); checksums re-recorded with `make immutable`. Thresholds were set
before any long run: agency AUROC ≥ 0.75 (pushed vs the agent's own largest quarter of moves, so "big
movement" alone does not pass; a size-only baseline is reported next to it), metacognition AUROC ≥ 0.6,
reality accuracy ≥ 0.6 (chance 0.33), attention-schema top-1 gain over a constant predictor ≥ 0.05,
ignition bimodality ≥ 0.555 and steepness ≥ 0.3, self-report accuracy gain over the majority class ≥ 0.05
with a permutation p < 0.05.

Self-report: MIND's only symbols are its 12 babbled syllables (outward or inner voice). The harness fits a
token → state decoder on the first half of a recording and checks **every** report in the second half
against the logged state (dominant need, confidence, attended token); the null shuffles the test reports
against the states. Its policy sees its drives directly, so tokens that track drives are expected and are
not introspection. The harness never takes a report at face value.

## D-049 — Small changes made along the way
- `LearningAgent.train()` merges its metrics into `last_metrics` instead of replacing them, so a step that
  only dreams no longer drops the world-model metrics from the log (found by `test_language_self`).
- The dashboard turns NaN and ±inf into `null` before sending JSON (a fresh calibration window is NaN).
- `run.stop_at_step`: a life stops (with a final checkpoint) when its global step reaches this number,
  unlike `run.max_steps`, which counts per process. The notebook uses it for the long run.
- `--run latest` works for `evals.run`, `evals.indicators` and `evals.long_run` (`checkpoint.resolve_run`);
  `make bench` defaulted to `latest` but `evals.run` did not understand it.
- `MODULE_NAMES` is derived from the modules that exist, so a checkpoint with or without the meta heads
  loads; an old checkpoint loads into a meta-enabled brain with fresh meta heads. The immutable
  `evals/benchmarks.load_weights` still expects every current module in the checkpoint, so benchmarking a
  pre-Phase-5 life needs the meta modules switched off (`--set meta.<x>.enabled=false`).

## D-050 — Phase 6: the long run is run by the user, the report is generated
At the user's request no long life was run here. The tooling makes one on Colab reproducible:
`configs/infant_gpu.yaml` (infant body, default-size brain with 6 slots, 4 worlds in processes; 5.93 M
parameters, replay ~1.4 GiB in CPU RAM), notebook sections 7–10 (wait, evaluate, ablate, report), and
`evals/long_run.py`, which writes `docs/reports/long_run.md` and `long_run/curves.png` from the life's log,
the benchmark JSON and the ablation table. Its "assessment" is produced by fixed rules (first vs last 10 %
of each curve; benchmark pass/fail; reach-and-grasp against the reflexes-only controller; the attention
schema against a constant predictor; the agency model against shuffled actions; the self token against
"no change"; ablation differences above 0.05 in any benchmark score), so it cannot be written to flatter
the run. A human should add notes below it. Ablations are trained for the same budget (`ABL_STEPS`, 20k by
default) from newborn brains, so they compare with each other and with the `full` variant, not with the
long run. `evals/ablate.py` resumes a variant from its checkpoint or the Drive mirror, and skips one that
already has `ablation_result.json`.
