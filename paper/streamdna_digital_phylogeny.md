# StreamDNA: Zero-Retrain Scaling, Scaffold Removal, and Six-Stage Physical Digital Phylogeny from a 1-KB Two-Cell Genome

**Full Standalone Paper — `EdwardOptimization/streamdna`**  
**Author**: Edward (`EdwardOptimization@gmail.com`) · **Date**: December 2026

> **Part of the 4-Repository Research Program:**
> - **Flagship Umbrella Paper**: [`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up)
> - **Embodied Phylogeny Paper (This Paper)**: [`streamdna`](https://github.com/EdwardOptimization/streamdna)
> - **Language Technical Report**: [`bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm)
> - **3D Body & Speech Technical Report**: [`basic-mind`](https://github.com/EdwardOptimization/basic-mind)

---

## Abstract

Biological nervous systems compress developmental and synaptic plasticity rules into a compact immutable genome while learning $10^{14}$ adult connections online during a lifetime without global backpropagation or discrete token Softmax. Yet most meta-learned local-plasticity systems either operate on fixed toy topologies or rely on hand-crafted macro-anatomical scaffolds, mode switches, and psychological proxy rewards. Across four audited generations of **`StreamDNA`** (`v7.1 → v8.0 → v9.0 → v9.1`, native C++17/CUDA, zero runtime `malloc`, unfiltered $n = 3$ outer evolutionary seeds, `ddof = 1`, IEEE-754 FP64 blind evaluation), we systematically strip away structural scaffolds while scaling runtime network capacity, ecological complexity, and genome capacity:

1. **`32×` Zero-Retrain Deployment Power Laws (`v7.1`, `2,560 B`)**: Freezing a 3-cell local rule evolved at `48D` and widening runtime layers `D = 64 → 2,048` yields monotonic power laws across `280D` vision (`74.5% → 100.0%`, $R^2 = 0.9994$) and distractor working memory (`58.3% → 93.1%`, $R^2 = 0.9804$), `3.26×` real C++ sparse speedup, and zero-shot 3D MuJoCo quadruped dynamics transfer (`VisR2 +0.701 → +0.861`), while honestly exposing a `D ≈ 1–2` delayed-attribution wall.
2. **Long-Delay Causal Attribution & Scaffold Ablation (`v8.0`, `4,096 B`)**: Adding DNA-learned local eligibility traces solves leak-free `D = 15` one-shot credit assignment (`77.5 ± 21.7%`, peak `98.8% → 0.0%` under reward reversal), and ablating *both* hardcoded `(1 - m)` consolidation and the separate `G_omega` motor gate (`Pure-2-Cell`) proves two homogeneous cells suffice (`62.5 ± 23.3%`, peak `95.0% → 3.1%`).
3. **Six-Stage Physical Digital Phylogeny (`v9.0 → v9.1`, `1,040–8,320 B`)**: Removing all neuron/layer indices, `(1 - m)`, pre×post products, and proxy rewards, an index-symmetric `Pure-2-Cell` graph ($C_\theta$ vertex + $L_\phi$ edge, mandatory 40-wire birth permutation, `18/18` adversarial Gate-0 checks, `15/15` mutation traps) evolves under one physical energy conservation law ($\max |E_{\text{err}}| \le 3.18\times 10^{-12}$) across tidepools (`S1`), $\tau \in [10, 200]$ poison & 4-quadrant visual XOR (`S2`), randomized injured bodies (`S3`), unbypassable rigid-body tool alcoves (`S4`: `+29.47` over `v9.0`, `ΔL_phi = +27.73`), surviving experienced elders (`S5`: `+2.10` to `+2.61` mean, `+6.03` peak over naive peers), and shared-air acoustics & uniform-fracture cooperation (`S6`), demonstrating demand-driven `1 → 2 → 4 → 8 KB` neutral gene duplication (`+9.66` on `S6`), `+26.24` metabolic hidden-interneuron utility, and zero-forgetting 6-biome retention.
4. **Zero-Retrain Cross-Universe Transfer Exam**: Dropped untouched into unseen **3D MuJoCo** (`Quad8-3D`, `Hand16-3D` with $N_{\text{bnd}} = 48$) and **16-D continuous audio-visual streams**, 2D-evolved `v9.1` champions transfer positive scalar-hormone error suppression to 3D physics (`S101 +66.60`, `+0.384 m`, amputation DiD `+1.08`; `Hand16` `4/4` `ΔL_phi > 0` up to `+57.37`) and `8.5×` OOD silence restraint, while cleanly falsifying zero-shot 16-D AV waveform prediction (`Q4 Cos = 0.000 ± 0.003`).

---

## 1. Mathematical Architecture: `StreamDNA v9` Pure-2-Cell Graph (`core/streamdna_v9.hpp`)

`StreamDNA v9` (`step() = 161` lines, frozen at Gate-0 sign-off `77a307d`/`0f93caf`) represents an organism's nervous system as a directed graph over a flat pre-allocated pool of $N_{\max}$ nodes ($N_{\max} \bmod 16 = 0$, strictly `0` runtime `malloc`), with $N_{\text{bnd}}$ boundary wires (sensory + motor, permuted at birth by $\Pi \in S_{N_{\text{bnd}}}$ after independent per-wire Receptor AGC) and $N_{\max} - N_{\text{bnd}}$ internal slots (`0` compute and `0` ATP while dormant).

- **Homogeneous Vertex Cell $C_\theta$ (`8 → H_c → 6`, SiLU hidden)**: Maps raw local state $\mathbf{x}_i^{(C)} = [u_i, I_i, x_i^{\text{ext}}, h_{i,t-1}, r_i, \Delta E_{\text{blood}}, E_{\text{blood}}, 1]^\top$ ($x_i^{\text{ext}} = 0$ for $i \ge N_{\text{bnd}}$) to leak $\lambda_i = \sigma(o_0)$, drive $d_i = o_1$, threshold $\theta_i = \mathrm{softplus}(o_2)$, UID-seeded counter noise $\sigma_i^{\text{n}} = 0.25\sigma(o_3)$, rate decay $\gamma_i = \sigma(o_4)$, and trophic mitosis/apoptosis signal $\tau_i^{\text{tr}} = o_5$, with dead-zone firing $h_i' = \mathrm{sign}(u_i')\tanh(|u_i'| - \theta_i)\mathbb{I}(|u_i'| > \theta_i)$ emitted directly on boundary wires (zero $G_\omega$).
- **Homogeneous Signed Edge Cell $L_\phi$ (`9 → H_l → 3`, SiLU hidden)**: Updates every awake edge $(j \to i)$ from raw $[h_{j,t-1}, h_i', u_i', I_i, W_{ij}, S_{1,ij}, S_{2,ij}, \Delta E_{\text{blood}}, 1]^\top \mapsto [0.10\tanh(p_0), 0.25\tanh(p_1), 0.25\tanh(p_2)]$ clamped to $[-4, 4]^3$ (zero `(1 - m)`, zero pre×post products).
- **Exact Zero-Shock Mitosis & Neutral Gene Duplication**: Newly awakened internal cells attach with outgoing weights $W_{\cdot,k} \equiv 0$ (`0.00e+00` motor shock, costing $c_{\text{mit}} = 6.0$ energy plus per-tick cell/spike/synapse ATP). Genome size is $|\Theta| = 4(14 H_c + 12 H_l)$ bytes (`H = 10 → 1,040 B`); `duplicate_2x` ($H \to 2H$) jitter-clones input rows and zeros new output columns, guaranteeing `0.00e+00` behavioral discontinuity across `1,040 → 2,080 → 4,160 → 8,320 B`.

---

## 2. Core Empirical Progression (`v7.1 → v8.0 → v9.1` & Cross-Universe Exam)

### 2.1 `v7.1` (`32×` Zero-Retrain Scaling) & `v8.0` (`Pure-2-Cell` Delayed Attribution)
- **`v7.1` (`2,560 B`, `D = 64 → 2,048`)**: `Vis_Base 74.5% → 100.0%` ($R^2 = 0.9994$, held-out MAE `0.004`), `WM_Dist 58.3% → 93.1%` ($R^2 = 0.9804$), `3.26×` C++ block-skipping wall-clock speedup, zero-shot 3D MuJoCo `VisR2 +0.701 → +0.861`, and honest `D ≈ 1–2` delayed-credit boundary (`results/22_v71_deployment_scaling/fig_v71_deployment_scaling.png`).
- **`v8.0` (`4,096 B`, Leak-Free `1-Shot D = 15`)**: `3-Cell` hits `77.5 ± 21.7%` (`S303` `98.8% → 0.0%` reversed, `0.0%` closed gate); `Pure-2-Cell` (`-DSD8_PURE_2CELL=1`) hits `62.5 ± 23.3%` (`S303` `95.0% → 3.1%` reversed), with honest `25–32%` multi-cue 35-distractor overwrite.

### 2.2 `v9.1` Six-Stage `Pure-2-Cell` Phylogeny (`n = 3` Unfiltered, `ddof = 1`, `64` Blind FP64 Worlds/Seed)

![StreamDNA v9.1 Six-Stage Phylogeny](../results/25_streamdna_v91_phylogeny/fig_v91_phylogeny_s1_to_s6.png)

| Stage | Lineages (`101/202/303`) | `v9.1` Fit (`v9.0`) | `[NO_PLAST]` | **Causal `ΔL_phi`** (`v9.0`) | `v9.1` Repro (`v9.0`) | `f/t` | `Awake` | `Stone / Spin / Const` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S1** Tidepool | `1KB / 1KB / 2KB` | **`-32.30 ± 18.23`** (`-35.21`) | `-52.37 ± 1.28` | **`+20.07 ± 16.96`** (`+20.77`) | **`0.50`** (`0.43`) | `1.18` | `42.5` | `-52.72 / -53.33 / -54.53` |
| **S2** XOR+Delay | `2KB / 1KB / 2KB` | **`-48.41 ± 6.13`** (`-48.82`) | `-58.86 ± 3.77` | **`+10.45 ± 9.45`** (`+10.65`) | **`0.26`** (`0.21`) | `1.23` | `40.2` | `-53.24 / -53.79 / -60.23` |
| **S3** Morph+Inj | `2KB / 1KB / 4KB` | **`-53.67 ± 7.56`** (`-56.71`) | `-58.41 ± 4.19` | **`+4.73 ± 3.53`** (`+0.43`) | **`0.15`** (`0.00`) | `1.02` | `41.4` | `-59.82 / -34.65 / -52.49` |
| **S4** Tools+Alcove | `2KB / 1KB / 4KB` | **`-27.40 ± 22.39`** (`-56.87`) | `-55.13 ± 10.17` | **`+27.73 ± 27.56`** (`+0.37`) | **`0.61`** (`0.00`) | `1.28` | `40.7` | `-60.73 / -58.73 / -55.01` |
| **S5** Elders | `2KB / 1KB / 4KB` | **`-49.29 ± 5.26`** (`-57.43`) | `-54.63 ± 2.50` | **`+5.34 ± 6.52`** (`+0.03`) | **`0.18`** (`0.00`) | `1.20` | `40.0` | `-58.28 / -51.25 / -47.31` |
| **S6** Coop+Wave | `2KB / 1KB / 8KB` | **`-49.45 ± 2.13`** (`-56.34`) | `-52.48 ± 3.31` | **`+3.03 ± 5.32`** (`-0.55`) | **`0.20`** (`0.00`) | `1.14` | `41.3` | `-57.86 / -44.11 / -51.10` |

- **Key Causal Findings**: (1) Metabolic hidden interneurons (`n64h8 − n48h0`) contribute **`+26.24` on S4** (`S202 1,040 B: -7.70` vs `-33.93`, `repro = 0.98`) and **`+7.56` on S3**; (2) Stage-5 matched 3-arm control confirms `Experienced Elders` beat `Naive Peers` (`+2.10` S5 champs, `+2.61` S6 champs; `S202 1 KB` **`+6.03` vs Naive / `+10.94` vs Absent**); (3) `S202` stays `1,040 B` across all 6 stages while `S303` completes `1 → 2 → 4 → 8 KB` (`8,320 B`) with **`+9.66` Stage-6 blind gain** (`-61.43 → -51.77`); (4) final Stage-6 champions beat `passive_stone` and `[NO_PLAST]` across **all 6 stages `S1..S6` simultaneously** (`ΔL_phi = +5.99, +8.15, +4.72, +15.77, +10.78, +3.03`).

### 2.3 Zero-Retrain Cross-Universe Transfer Exam (3D MuJoCo + Continuous AV)

![StreamDNA v9.1 Zero-Retrain Cross-Universe Exam](../results/25_streamdna_v91_phylogeny/fig_v91_cross_universe.png)

- **Exam A1 (Unseen 3D MuJoCo `Quad8-3D` + Tick-200 Limb Amputation, `N_bnd = 40`)**: `v91_s6_S101` (`+66.60`, `+0.384 m`, amputation healing DiD `upright +0.0488`, `post-score +1.08`) and `v91_s4_S202` (`+60.58`, `ΔL_phi = +12.57`) beat `Zero-Motor` & silent `Random Gen-0` (`+60.00`), and `3/3` S6 champions gain from hidden neurons (`n64h8 > n48h0`), while `S6 n=3` mean (`+55.64 ± 9.65`) honestly trails static `+60.00` due to slight backward drift on `S202/S303`.
- **Exam A2 (Unseen 3D MuJoCo `16-DoF Hand16-3D`, `N_bnd = 48`)**: Seamless `40 → 48` wire scaling (`100%` palm retention) and **`4/4` positive causal error suppression (`ΔL_phi > 0`, S6 mean `+22.69`, `S101 +57.37` cutting negative spin `3.5×`)**, without inventing positive `+z` finger-gait spinning above passive cradling (`+74.21`).
- **Exam B (Unseen 16-D Continuous Audio-Visual Stream, `N_bnd = 48`)**: `S202-S4` suppresses OOD silence RMS **`8.5×` (`0.118`)** with zero mode switches, while 16-D next-frame cosine stays at chance (`0.000 ± 0.003`, `R² < 0`)—cleanly proving that global scalar `blood_dE` transfers to 3D physical error suppression whereas high-dimensional sensory waveform prediction requires per-synapse local predictive residuals.
