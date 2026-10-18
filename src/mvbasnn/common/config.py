# everything imports DEFAULT from here
# [Mollard2026] PLoS CB e1014193, [Wagatsuma2022] fncom 988715, [Pooresmaeili2014] Curr Biol, [Hu2021] MS-ResNet
from __future__ import annotations

from dataclasses import dataclass, field


# curve-tracing task
@dataclass(frozen=True)
class TaskConfig:
    grid: int = 36  # [Mollard2026] 36x36, the geometry grid
    # 'oriented' = the invisible curve: each cell an elem_px x elem_px oriented texel, energy matched so
    # only an oriented filter finds the figure (Lamme 1995). compute grid is then grid*elem_px
    render: str = "luminance"  # 'luminance' | 'oriented'
    elem_px: int = 5
    # 180 grid needs ~8x the native unroll to hit the exact fixed point
    oriented_settle_tmax: int = 240
    curriculum_min_len: int = 3  # [Mollard2026] lengths 3..7
    curriculum_max_len: int = 7
    gen_len: int = 30  # [Mollard2026] fifteen curves of 30 px
    gen_n: int = 15
    n_test_trials: int = 500  # binomial SE ~1.6% at p=.85
    # wide -> narrow, px. [Pooresmaeili2014] 0.15-1.8 deg gaps, 18-90 deg; px mapping made up
    bottleneck_gaps_px: tuple = (5, 3, 1)
    bottleneck_angle_deg_range: tuple = (18.0, 90.0)


# ff scale-selection group, Eqs 1-3
@dataclass(frozen=True)
class ScaleConfig:
    scales: tuple = (1, 2)               # two finest of Mollard's four
    channels: tuple = (1, 6)  # [Mollard2026] C_1=1, C_2=6
    ff_feature_maps: int = 20  # Eq.2
    sigma_threshold: float = 0.7  # Eq.3
    kernels: tuple = (1, 3)  # K = 3^(L-1)
    resolutions: tuple = (36, 12)  # native only, the ff takes H_l from the input: (180, 60) under 'oriented'


# loop dynamics, Eqs 5-11
@dataclass(frozen=True)
class LoopConfig:
    t_max: int = 30  # [Mollard2026] "the same or after 30 timesteps"
    fixed_point_atol: float = 0.0  # "the same" read as exact
    gate_gain: float = 100.0  # Eq.8
    theta_clip_max: float = 1.0  # Eq.5
    fb_stride: int = 3
    h_stride: int = 1
    li0_kernel: int = 3  # single centre nonzero, non-mixing


@dataclass(frozen=True)
class TrainConfig:
    convergence_acc: float = 0.85  # [Mollard2026] 85% criterion
    mollard_trials_ref: int = 23200  # avg trials per net in Mollard 2026, reference only
    n_seeds: int = 5
    ff_pretrain_n: int = 50000  # [Mollard2026] p.10
    ff_pretrain_epochs: int = 80
    adam_lr: float = 1e-3
    budget_overrun_factor: float = 5.0  # flag a run past ~5x the reference without 85%


# accuracy, not AMI
@dataclass(frozen=True)
class MetricConfig:
    accuracy_threshold: float = 0.85
    lat_frac_primary: float = 0.90  # lat90, [Mollard2026] Fig 3C/D
    lat_frac_crosscheck: float = 0.33  # lat33, [Pooresmaeili2014], cross-check only
    wilson_z: float = 1.959963984540054
    # [Pooresmaeili2014] per-shift latency in ms, diagnostic only
    pooresmaeili_ms_per_shift: float = 49.0
    pooresmaeili_ci_ms: tuple = (38.0, 60.0)
    pooresmaeili_tc_ms: float = 118.0


# ms-resnet substrate, [Hu2021] Table VII
@dataclass(frozen=True)
class SubstrateConfig:
    v_th: float = 0.5
    v_reset: float = 0.0
    tau_mem: float = 0.25  # == snntorch beta
    t_sub: int = 6  # rate readout window
    arctan_a: float = 1.0  # surrogate slope
    t_loop_min: int = 4  # ~50 ms per rf, 4-6 traversals (Pooresmaeili)


# border-ownership 3-lif microcircuit, [Wagatsuma2022]. one pair of BOS neurons, V2/V4
@dataclass(frozen=True)
class WagatsumaConfig:
    # Table 1
    tau_m_bos_ms: float = 10.5
    tau_m_som_ms: float = 11.8
    tau_m_vip_ms: float = 10.9
    c_m_pf: float = 200.0
    e_l_mv: float = -70.0
    v_thr_mv: float = -50.0
    v_reset_mv: float = -60.0
    refrac_bos_ms: float = 2.0
    refrac_som_ms: float = 1.0
    refrac_vip_ms: float = 1.0
    # ampa, Eqs 4-5: I = w g (V - V_E) s(t)
    v_e_mv: float = 0.0
    g_ampa_ns: float = 0.64
    w_ampa: float = 70.0
    tau_syn_ampa_ms: float = 5.4
    syn_delay_ms: float = 2.0  # BOS and external input
    syn_delay_inh_ms: float = 1.0  # SOM/VIP, p.6
    v_i_mv: float = -70.0  # Eqs 6-7
    tau_syn_input_ms: float = 2.0  # Eqs 8-9
    dt_ms: float = 0.1
    # synchrony metric, Eqs 10-14
    w_d_ms: float = 250.0
    binsize_ms: float = 1.0
    sync_T_loose_ms: float = 40.0  # Eq.13
    sync_smooth_sigma_ms: float = 4.0  # Eq.12
    discard_ms: float = 1000.0  # first 1 s dropped, bins 1000..201000
    trial_len_ms: float = 200000.0  # the "2" normalizer in Eq.11
    rk4: bool = True  # euler overshoots the fixed point onto a saturated or silent branch here

    # Table 2, g (nS), w, tau_decay (ms). BOS->SOM ampa; SOM->BOS, VIP->SOM inhibitory
    g_bos_to_som_ns: float = 0.64  # == Eq.4 g_BOS
    w_bos_to_som: float = 70.0
    tau_bos_to_som_ms: float = 5.4
    g_som_to_bos_ns: float = 1.40
    w_som_to_bos: float = 788.0
    tau_som_to_bos_ms: float = 13.1
    g_vip_to_som_ns: float = 1.80
    w_vip_to_som: float = 612.0
    tau_vip_to_som_ms: float = 13.1
    # external inputs, nu in Hz
    g_ff_to_bos_ns: float = 0.104
    w_ff_to_bos: float = 36.4
    nu_ff_hz: float = 200.0
    g_bg_to_som_ns: float = 0.64
    w_bg_to_som: float = 14.0
    g_bg_to_vip_ns: float = 0.59
    w_bg_to_vip: float = 5.6
    nu_bg_hz: float = 100.0  # SOM and VIP
    g_fb_to_vip_ns: float = 0.59
    w_fb_to_vip: float = 22.4
    tau_ext_decay_ms: float = 2.0  # all external synapses
    # G-cell rates by condition, p.6
    nu_g_unbound_ignored_hz: float = 100.0
    nu_g_bound_ignored_hz: float = 220.0
    nu_g_bound_attended_hz: float = 270.0


@dataclass(frozen=True)
class PilotConfig:
    task: TaskConfig = field(default_factory=TaskConfig)
    scale: ScaleConfig = field(default_factory=ScaleConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    metric: MetricConfig = field(default_factory=MetricConfig)
    substrate: SubstrateConfig = field(default_factory=SubstrateConfig)
    mvw: WagatsumaConfig = field(default_factory=WagatsumaConfig)


DEFAULT = PilotConfig()
