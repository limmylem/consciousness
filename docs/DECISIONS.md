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
