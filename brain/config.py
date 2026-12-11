"""Typed configuration. Every tunable of MIND lives here and in configs/default.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunCfg(_M):
    seed: int = 0
    # What happens after the body dies: 'rebirth' = a new body, same brain, memories kept;
    # 'new_life' = a new body and a fresh random brain (new run id); 'stop' = end the process.
    on_death: Literal["rebirth", "new_life", "stop"] = "rebirth"
    runs_dir: str = "runs"
    run_id: str | None = None  # None -> timestamp-based id
    mode: Literal["life", "childhood"] = "life"
    n_worlds: int = 1  # parallel bodies sharing one brain (childhood mode)
    # world-seconds per wall-second target; <=0 = unlimited; None = per mode (life 1.0, childhood unlimited)
    time_multiplier: float | None = None
    max_steps: int | None = None  # stop after this many env steps (None = forever)
    stop_at_step: int | None = None  # stop when the life's own step count reaches this (survives resumes)
    checkpoint_every_min: float = 5.0
    keep_checkpoints: int = 5  # newest regular checkpoints kept (milestones are kept forever)
    milestone_every_steps: int | None = 50_000  # also a milestone on every curriculum advance
    milestone_on_curriculum: bool = True
    # second copy of every checkpoint (e.g. Google Drive on Colab), written in a background thread
    mirror_dir: str | None = None
    mirror_log_every_min: float = 15.0  # how often the life log (SQLite) is copied to the mirror
    blackout_signal: bool = True  # after a resume the brain is told it was away, and for how long
    handle_sigterm: bool = True  # SIGTERM -> checkpoint, then exit (Colab/preemption)
    target_steps: int | None = None  # for the ETA in the compute panel (None = max_steps)
    metrics_every: int = 10  # env steps between metric rows
    snapshot_every: int = 2  # env steps between dashboard snapshots
    dashboard: bool = True
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8765


class SensesCfg(_M):
    """Ablation switches for the Stage B senses. A switched-off sense keeps its shape and reads zeros
    (mono audio for binaural), so the brain is the same size with and without it."""

    stereo: bool = True  # false: the right eye's views are black (one-eyed)
    foveation: bool = True  # false: no sharp central crop (fovea views black), periphery only
    binaural: bool = True  # false: both ears hear the same mono mix, no time or level difference
    touch_zones: bool = True  # false: only the 7 Stage A zones (fingers, cheeks, face, feet L/R read 0)
    pain: bool = True  # false: the nociceptive touch channel reads 0
    temperature: bool = True  # false: the skin temperature channel reads 0.5
    vestibular: bool = True  # false: the vestibular organ reads 0
    joint_sense: bool = True  # false: joint angles and velocities (after the Stage A prefix) read 0
    interoception: bool = True  # false: heartbeat, breathing, stomach, fatigue and breath reserve read 0
    voice_breath: bool = True  # false: vocalising costs no breath


class BodyCfg(_M):
    """Which body the world builds (bridge/bodies/<name>.json) and the infant body's parameters."""

    name: Literal["stage_a", "infant"] = "stage_a"
    stage: Literal["B", "C"] = "B"  # infant: unlocked stage (C = rolling and crawling); see brain/stages.py
    posture: Literal["sit", "supine"] = "sit"  # at birth
    senses: SensesCfg = Field(default_factory=SensesCfg)
    fovea_fov_deg: float = 30.0
    periph_fov_deg: float = 120.0
    periph_downsample: int = 2  # periphery rendered at image_size / this, then upscaled
    joint_tau: float = 0.12  # s, first-order joint response to its target
    joint_max_speed: float = 5.0  # rad/s
    fatigue_rate: float = 0.004  # muscle fatigue per rad of joint travel
    fatigue_recovery: float = 1.0 / 60.0  # per s at rest
    falls: bool = True  # an unbalanced sitting infant topples over
    fall_pain: float = 0.6  # pain at the largest impact (scaled by impact speed)
    fall_damage: float = 0.04  # damage at the largest impact; it heals, never permanent
    balance_margin: float = 0.55  # sitting tips over when the lean exceeds this
    breath_cost: float = 0.2  # breath reserve per syllable
    breath_refill: float = 0.15  # per s, scaled by breathing rate
    arousal_tau: float = 8.0  # s, autonomic arousal decay (gentle touch: 3x faster)
    stomach_empty_s: float = 300.0  # time for a full stomach to empty into energy
    caregiver_sit_up_s: float = 20.0  # an awake infant left lying is sat up again (Stage B only)
    caregiver_feed_every_s: float = 90.0  # the caregiver offers milk this often if hungry or thirsty
    caregiver_feed_below: float = 0.7  # ... i.e. if min(energy, hydration) is below this
    caregiver_mouth_feed_below: float = 0.25  # below this the milk is held to the mouth, not the cheek
    caregiver_retry_s: float = 15.0  # an offer that was not taken is repeated this soon
    milk_hydration: float = 0.3  # one feed (it also fills the stomach by 0.3, i.e. 0.24 energy)
    crawl_speed: float = 0.35  # m/s at full rhythmic drive (Stage C)


class WorldCfg(_M):
    backend: Literal["sim", "bridge"] = "sim"
    url: str = "ws://127.0.0.1:8770"
    dt: float = 0.25  # world seconds per control step
    size_m: float = 40.0
    image_size: int = 64
    depth: bool = False
    fov_deg: float = 90.0
    day_length_s: float = 1200.0
    weather: bool = True
    n_bushes: int = 4
    fruit_regrow_s: float = 120.0
    n_objects: int = 6
    caregiver: bool = True
    level: int = 0  # curriculum layout level
    start_phase: float = 0.3  # day phase at birth (0 = midnight, 0.5 = noon)
    # childhood with several bodies: step the worlds in worker processes ('process') or in turn
    parallel: Literal["serial", "process"] = "serial"
    workers: int = 0  # worker processes for 'process' (0 = min(bodies, CPU cores))
    body: BodyCfg = Field(default_factory=BodyCfg)


class PhysiologyCfg(_M):
    """Body physiology simulated in the world (rates per world-second)."""

    energy_decay: float = 1.0 / 900.0  # empty in ~15 world-min without food
    hydration_decay: float = 1.0 / 600.0
    fruit_energy: float = 0.25
    drink_hydration: float = 0.05  # per bite in water
    sleep_pressure_rise: float = 1.0 / 700.0
    sleep_pressure_fall: float = 1.0 / 120.0
    bed_sleep_bonus: float = 1.5
    temp_rate: float = 1.0 / 200.0
    damage_heal: float = 1.0 / 60.0
    min_sleep_s: float = 30.0
    # The body cannot fall asleep unless it is somewhat tired (Phase 1 fix: an untrained policy samples
    # 'sleep' about 5 % of steps, which used to put a newborn to sleep most of the time).
    min_sleep_pressure_to_sleep: float = 0.35
    # Mortality (see DECISIONS D-005)
    mortal: bool = True
    death_damage: float = 0.98  # damage at or above this ...
    death_hold_s: float = 5.0  # ... for this long kills the body
    starve_s: float = 240.0  # energy or hydration at zero this long kills the body


class ReflexToggles(_M):
    startle: bool = True
    pain_withdrawal: bool = True
    mouth: bool = True
    grasp: bool = True
    orienting: bool = True
    novelty: bool = True
    babbling: bool = True
    cry: bool = True
    sleep_need: bool = True
    # infant body (Stage B) priors; ignored by the Stage A body
    rooting: bool = True  # cheek touch -> turn the head toward it, open the mouth
    stepping: bool = False  # stub for Stage D: feet touch while upright -> alternating leg steps


class BrainstemCfg(_M):
    enabled: bool = True
    reflexes: ReflexToggles = Field(default_factory=ReflexToggles)
    beta_min: float = 0.0  # floor for ordinary reflexes
    beta_min_safety: float = 0.3  # floor for pain withdrawal and startle
    inhibition: bool = True  # if false, beta stays at 1 (no reflex inhibition)
    inhibition_eval_every: int = 50
    inhibition_horizon: int = 8
    competence_ema: float = 0.02
    # Per-reflex competence (Phase 1). A reflex is evaluated only on steps where it is active
    # (activation >= competence_active). The learned policy succeeds when either
    #   it does what the reflex does: its mean action is within competence_agree_tol of the reflex's
    #   proposal on every dimension the reflex drives (cry: it vocalises), or
    #   it is clearly better: over paired imagined rollouts, the lower confidence bound
    #   (competence_z) of learned-minus-reflex return exceeds competence_margin x return scale.
    # competence_r = EMA of success, counted above competence_chance and held at 0 until
    # competence_min_evals evaluations. beta_r = max(floor_r, 1 - competence_r).
    competence_active: float = 0.2
    competence_samples: int = 4
    competence_z: float = 1.64
    competence_margin: float = 0.05
    competence_agree_tol: float = 0.25
    competence_chance: float = 0.2
    competence_min_evals: int = 20
    per_reflex: bool = True  # false = one pooled competence for every reflex (pre-Phase-1 style, ablation)
    # babbling (Phase 4 fix, D-045): 'additive' = exploration noise added around the policy's action,
    # scaled by beta_babbling; 'replace' = the old blend, where babbling at beta 1 replaces the policy on
    # every dimension it covers (an untrained-looking policy then never acts on the body)
    babbling_mode: Literal["additive", "replace"] = "additive"
    babble_additive_scale: float = 0.5
    # Moro/startle habituation: each startle leaves a trace h that weakens the next one (activation 1 - h);
    # h decays with startle_habituation_tau_s. Off = every loud onset gives a full startle (old behaviour)
    startle_habituation: bool = True
    startle_habituation_step: float = 0.35
    startle_habituation_tau_s: float = 60.0
    babble_sigma: float = 0.6
    babble_theta: float = 0.15
    babble_vocal_p: float = 0.03
    sleep_force_at: float = 0.95
    startle_loudness: float = 0.6


class DrivesCfg(_M):
    enabled: bool = True
    # homeostatic weights / set points
    w_hunger: float = 1.0
    w_thirst: float = 1.0
    w_fatigue: float = 0.6
    w_temperature: float = 0.8
    w_pain: float = 2.0
    w_social: float = 0.4
    reward_scale: float = 50.0  # weight of the drive-reduction (difference) term
    level_weight: float = 0.5  # weight of the per-second deviation level term
    # hormone time constants (world seconds)
    arousal_tau: float = 8.0  # decay time constant of phasic arousal (world s)
    arousal_mode: Literal["phasic", "level"] = "phasic"  # "level" = the pre-Phase-1 dynamics (ablation)
    # Phase 1 rework: arousal responds to change, not level. Each input is compared with a slowly
    # adapting baseline (habituation); only the excess drives arousal. The agent's own voice is
    # discounted (efference copy), and a small tonic part follows homeostatic deviation.
    arousal_habituation_tau: float = 1.0  # habituation builds quickly ...
    arousal_recovery_tau: float = 30.0  # ... and recovers slowly (repeated sounds stop arousing)
    arousal_gain_sound: float = 1.0
    arousal_sound_onset: float = 0.35  # a sound must rise this much above its habituated level to arouse
    arousal_gain_pain: float = 1.0
    arousal_gain_surprise: float = 0.8
    arousal_tonic_deviation: float = 0.3
    self_voice_discount: float = 0.9
    stress_tau: float = 120.0
    stress_cap: float = 0.85
    curiosity_baseline: float = 0.5
    curiosity_tau: float = 60.0
    social_rise: float = 1.0 / 600.0
    social_fall_touch: float = 0.08
    social_fall_voice: float = 0.01
    mood_tau: float = 300.0


class NeuromodCfg(_M):
    enabled: bool = True
    k_dopamine: float = 1.0
    entropy_base: float = 3e-3
    entropy_arousal_gain: float = 2.0
    gamma_min: float = 0.95
    gamma_max: float = 0.995
    stress_curiosity_cut: float = 0.8
    social_reward_gain: float = 1.0


class VisionCfg(_M):
    """Vision quality gate (Phase 1, brain/vision_quality.py)."""

    enabled: bool = True  # label frames and log brightness; if false, nothing is labelled or excluded
    exclude_blank: bool = True  # keep blank_error frames out of world-model vision loss and replay starts
    dark_threshold: float = 40.0  # mean pixel value (0..255) below which a frame counts as dark
    blank_std: float = 1.0  # pixel std below which an awake, eyes-open frame is a blank_error
    day_light: float = 0.5  # world light level that counts as daytime (acceptance statistic only)


class ModelCfg(_M):
    d_token: int = 128
    vision_channels: int = 32
    embed: int = 256
    deter: int = 256
    stoch: int = 32
    hidden: int = 256
    kl_beta: float = 1.0
    free_nats: float = 1.0
    max_params_millions: float = 50.0


class WorkspaceCfg(_M):
    enabled: bool = True
    n_slots: int = 6
    heads: int = 4
    salience_bias: bool = True
    # Phase 1: slots collapsed onto the same attention pattern. Orthogonal slot-query init plus a
    # loss on the mean pairwise cosine similarity of the slots' attention maps keeps them apart.
    diversity_weight: float = 0.5
    ortho_init: bool = True
    query_scale: float = 1.0  # slot-query row norm / sqrt(d) with ortho_init (the old random init was ~0.1)


class CuriosityCfg(_M):
    enabled: bool = True
    ensemble: int = 4
    weight: float = 0.3
    progress_fast: float = 0.05
    progress_slow: float = 0.005


class TrainCfg(_M):
    enabled: bool = True
    lr_model: float = 3e-4
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    batch: int = 16
    seq_len: int = 32
    train_every: int = 8  # env steps (summed over bodies) per awake update
    warmup_steps: int = 500
    imag_horizon: int = 15
    lam: float = 0.95
    grad_clip: float = 100.0
    slow_critic_tau: float = 0.02
    device: str = "auto"


class MemoryCfg(_M):
    capacity: int = 100_000  # transitions per body stream (shared ring)
    prioritised: bool = True
    priority_alpha: float = 0.6
    retrieval: bool = True
    retrieval_k: int = 4
    index_every: int = 10  # store a latent key every N steps
    index_capacity: int = 20_000
    concepts: int = 32
    persist_chunk: int = 2048  # replay rows per file in the incremental checkpoint store


class ImaginationCfg(_M):
    enabled: bool = True
    salience_threshold: float = 0.2
    every: int = 40
    horizon: int = 15


class SleepCfg(_M):
    enabled: bool = True
    updates_per_tick: int = 4
    prune_fraction: float = 0.05
    dream_rollouts: int = 8


class GovernorCfg(_M):
    max_train_updates_per_s: float = 20.0
    max_replay_mb: float = 4000.0
    max_wall_hours: float | None = None
    vram_gb: float = 12.0
    throttle_sleep_s: float = 0.01


class StageCfg(_M):
    """One curriculum stage: world difficulty, caregiver scaffolding, and the gate to leave it.

    `gates` maps "benchmark.field" to a minimum value (booleans count as 0/1). A stage
    with no gates is the last one.
    """

    name: str
    level: int = 0
    feeds: bool = True  # caregiver feeds from its pocket when the infant cries
    demonstrates: bool = False  # caregiver walks to food and points at it when the infant is hungry
    gates: dict[str, float] = {}


def _default_stages() -> list[StageCfg]:
    return [
        StageCfg(name="nursery", level=0, feeds=True, demonstrates=False,
                 gates={"stability.passed": 1, "foraging.score": 0.25}),
        StageCfg(name="weaning", level=0, feeds=False, demonstrates=True,
                 gates={"stability.passed": 1, "foraging.score": 0.5}),
        StageCfg(name="yard", level=1, feeds=False, demonstrates=True,
                 gates={"stability.passed": 1, "foraging.score": 0.5, "memory_use.passed": 1}),
        StageCfg(name="wild", level=2, feeds=False, demonstrates=False),
    ]


class StagesCfg(_M):
    """Embodiment ladder gate (brain/stages.py): later body stages unlock when benchmarks pass."""

    enabled: bool = True
    eval_every_steps: int = 25_000
    episodes: int = 0  # 0 = the count in configs/benchmarks.yaml
    seed: int = 1000  # benchmark seeds (offset by the number of earlier evaluations)


class CurriculumCfg(_M):
    """Automatic curriculum: the world gets harder only when benchmark gates pass (never on a timer)."""

    enabled: bool = True
    check_every_steps: int = 20_000
    gate_seeds: list[int] = [0]  # benchmark replicates per gate check (cheap; the full suite uses 3)
    stages: list[StageCfg] = Field(default_factory=_default_stages)


class LanguageCfg(_M):
    """Grounded words and the inner voice (M12). Words are sound only (D-007)."""

    enabled: bool = True  # cross-modal contrast between what is heard and what is seen
    contrast_weight: float = 0.1
    temperature: float = 0.1
    proj_dim: int = 32
    loud_threshold: float = 0.15  # audio loudness that counts as "something was said"
    max_pairs: int = 64
    inner_voice: bool = True  # internal token stream fed to the workspace, never emitted
    inner_after_vocal: int = 50  # outward vocalisations before the inner voice starts
    inner_salience: float = 0.4


class SelfModelCfg(_M):
    """Layered self-model (M12): body and interoceptive prediction, autobiography, temperament."""

    enabled: bool = True
    every: int = 10  # steps between body/intero self-prediction measurements
    temperament_rate: float = 0.001  # EMA rate per step (slow-moving traits)
    episode_max_steps: int = 2400  # an episode also ends after this many steps


class AdapterCfg(_M):
    """Optional pretrained text adapter. OFF by default.

    Enabling it breaks the born-from-scratch premise for the human-facing
    display only; it must never feed decisions or learning.
    """

    enabled: bool = False
    lexicon: str = "configs/lexicon.yaml"  # human-written syllable-word glosses for display


class ObservatoryCfg(_M):
    """Read-only window into a life (Phase 3). Runs in its own process; the brain only publishes."""

    enabled: bool = True  # started by the CLI whenever the dashboard is on (or with force: true)
    force: bool = False  # also start it for headless runs
    host: str = "127.0.0.1"
    port: int = 8766
    record_every_s: float = 0.5  # wall seconds between state records (low rate, one-way)
    queue_size: int = 64  # records waiting for the observatory; when full, new records are dropped
    ghost: bool = True  # decode the world model's predicted frame (no RNG, no gradient) for the overlay
    storage_mb: float = 2000.0  # rolling cap on the timeline (oldest unbookmarked frames go first)
    thumb_quality: int = 70  # JPEG quality of stored eye frames
    max_view_px: int = 960  # largest rendered view side
    nice: int = 10  # CPU priority of the observatory process (higher = yields to the life); 0 = unchanged
    render_budget: float = 0.2  # rendering may use at most this fraction of one core; viewers then wait
    spectator_delay_s: float = 30.0  # the spectator page shows the life this many wall seconds late
    spectator_port: int | None = None  # a second server with only the spectator page (nothing else exposed)
    trail_records: int = 600  # path trail length (records)
    heat_cell_m: float = 1.0
    narrator: Literal["rule", "off"] = "rule"
    narrator_plugin: str | None = None  # "module:function" receiving only the event stream (e.g. an LLM)
    notify_desktop: bool = False  # notify-send for firsts and concerns
    discord_webhook: str | None = None  # off by default: the only outbound network the project allows here
    stress_threshold: float = 0.8
    stress_for_s: float = 60.0  # world seconds above the threshold before a concern is raised
    stuck_window_s: float = 60.0  # world seconds
    stuck_path_m: float = 2.0  # moved at least this far ...
    stuck_net_m: float = 0.3  # ... but ended up within this distance: a loop
    governor_pressure: float = 0.5
    gpu_mem_frac: float = 0.9  # of the 12 GB budget
    ram_avail_frac: float = 0.1
    bedtime_phase: tuple[float, float] = (0.72, 0.80)  # falling asleep in this day-phase window = before dark


class AttentionSchemaCfg(_M):
    """Attention schema (Phase 5): a model of the workspace's own attention that also steers it."""

    enabled: bool = True
    control_gain: float = 0.5  # weight of log(predicted attention) added to the workspace bias (0 = describe only)
    hidden: int = 128


class MetacogCfg(_M):
    """Metacognition (Phase 5): confidence that the next observation will be predicted well."""

    enabled: bool = True
    hidden: int = 128
    median_rate: float = 0.01  # step size of the running-median tracker of surprise (KL)
    calib_window: int = 4000  # (confidence, outcome) pairs kept for the calibration metric
    calib_bins: int = 10
    act_on_uncertainty: bool = True  # low confidence raises exploration noise (information seeking)
    explore_gain: float = 0.5  # exploration x (1 + explore_gain x (1 - confidence))
    call_caregiver: bool = True  # innate coupling in brainstem.py: long low confidence -> call "ma"
    call_below: float = 0.25  # confidence below this ...
    call_after_steps: int = 20  # ... for this many steps in a row ...
    call_cooldown_s: float = 30.0  # ... and no call in the last this many world seconds


class RealityCfg(_M):
    """Reality monitoring (Phase 5): is this content perceived now, recalled, or imagined?"""

    enabled: bool = True
    hidden: int = 128
    imagine_steps: int = 4  # imagined states are rolled forward this many steps from a perceived one
    samples: int = 64  # states per source per update


class SelfRepCfg(_M):
    """Higher-order self-representation (Phase 5): a 'self' token in the workspace built from the
    agent's own drives, mood and current dominant need, trained to predict how they change."""

    enabled: bool = True
    hidden: int = 64
    salience: float = 0.5  # fixed salience of the self token
    predict_weight: float = 1.0  # weight of the next-drives prediction loss


class AgencyCfg(_M):
    """Agency (Phase 5): an efference-copy forward model of the body's own movement."""

    enabled: bool = True
    hidden: int = 128
    err_scale: float = 0.05  # agency signal = exp(-error / err_scale)


class IgnitionCfg(_M):
    """Ignition monitor (Phase 5, measurement only): all-or-nothing workspace broadcast."""

    enabled: bool = True
    window: int = 2000  # steps of history for the bimodality and steepness statistics
    threshold: float = 0.5  # broadcast share of one token that counts as ignited
    min_gap_steps: int = 20  # at most one ignition event per body in this many steps
    log_events: bool = True


class MetaCfg(_M):
    """Phase 5 modules (see docs/indicators.md). They measure and use mechanisms that theories of
    consciousness discuss; they are indicators, never evidence that the agent is conscious."""

    lr: float = 3e-4
    attention_schema: AttentionSchemaCfg = Field(default_factory=AttentionSchemaCfg)
    metacog: MetacogCfg = Field(default_factory=MetacogCfg)
    reality: RealityCfg = Field(default_factory=RealityCfg)
    selfrep: SelfRepCfg = Field(default_factory=SelfRepCfg)
    agency: AgencyCfg = Field(default_factory=AgencyCfg)
    ignition: IgnitionCfg = Field(default_factory=IgnitionCfg)
    indicators_every_checkpoint: bool = True  # regenerate runs/<id>/indicators.{json,md} at each checkpoint


class Config(_M):
    run: RunCfg = Field(default_factory=RunCfg)
    world: WorldCfg = Field(default_factory=WorldCfg)
    physiology: PhysiologyCfg = Field(default_factory=PhysiologyCfg)
    brainstem: BrainstemCfg = Field(default_factory=BrainstemCfg)
    drives: DrivesCfg = Field(default_factory=DrivesCfg)
    neuromod: NeuromodCfg = Field(default_factory=NeuromodCfg)
    vision: VisionCfg = Field(default_factory=VisionCfg)
    model: ModelCfg = Field(default_factory=ModelCfg)
    workspace: WorkspaceCfg = Field(default_factory=WorkspaceCfg)
    curiosity: CuriosityCfg = Field(default_factory=CuriosityCfg)
    train: TrainCfg = Field(default_factory=TrainCfg)
    memory: MemoryCfg = Field(default_factory=MemoryCfg)
    imagination: ImaginationCfg = Field(default_factory=ImaginationCfg)
    sleep: SleepCfg = Field(default_factory=SleepCfg)
    governor: GovernorCfg = Field(default_factory=GovernorCfg)
    curriculum: CurriculumCfg = Field(default_factory=CurriculumCfg)
    stages: StagesCfg = Field(default_factory=StagesCfg)
    language: LanguageCfg = Field(default_factory=LanguageCfg)
    selfmodel: SelfModelCfg = Field(default_factory=SelfModelCfg)
    adapter: AdapterCfg = Field(default_factory=AdapterCfg)
    observatory: ObservatoryCfg = Field(default_factory=ObservatoryCfg)
    meta: MetaCfg = Field(default_factory=MetaCfg)


def _deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def set_path(d: dict, dotted: str, value: object) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load YAML config and apply `a.b.c=value` overrides (values parsed as YAML)."""
    data: dict = {}
    if path is not None:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        set_path(data, key.strip(), yaml.safe_load(raw))
    return Config.model_validate(data)


def config_with(cfg: Config, **dotted: object) -> Config:
    """Return a copy of cfg with dotted-path overrides, e.g. config_with(c, **{'sleep.enabled': False})."""
    data = cfg.model_dump()
    for k, v in dotted.items():
        set_path(data, k, v)
    return Config.model_validate(data)
