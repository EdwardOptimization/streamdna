# StreamDNA · Minimal Unified Substrate for Embodied Intelligence

> **Three First Principles**
> 1. **Evolution discovers *developmental & local plasticity rules* (`1.29 KB` immutable unlabeled DNA), not static task weights.** What changes during life is the *entire growing network*, never the DNA.
> 2. **No brain / cerebellum split — and no text / LLM / Whisper / CPG crutches.** Auditory comprehension, multi-step silent reasoning, motor imitation, limb-severance self-healing, anti-forgetting consolidation, curiosity, counterfactual avoidance, and OOD silence all emerge from **one single unmodified local cortex** ([`core/unified_cortex.hpp`](core/unified_cortex.hpp), `v3.2`).
> 3. **If nature evolved this via physical selection, machines can evolve it orders of magnitude faster and scale capacity without retraining.**

![Demo 02: Zero-Text Real 16 kHz Voice-Embodied 3D MuJoCo Puppy](media/demo_voice_puppy.gif)

*Watch with synchronized real `16 kHz` Mandarin speech & brass bell audio: [`media/demo_voice_puppy.mp4`](media/demo_voice_puppy.mp4).*  
*Born completely blank on an unknown random 20-DoF actuator permutation with **zero text, zero Whisper, zero LLM, zero CPG, and zero backprop**, the exact same unmodified `1,292 B` `UnifiedCortex v3.2` obeys real `16 kHz` Mandarin commands (`坐下` `100%`, zero-CPG `跑步` `100%`, 4-paw `跳起来` `68.8%`, unseen speaker `100% / 93.8%`, OOD `苹果` `100%` silence) and solves **2-hop `铃声 → 坐下` (`87.5%` vs `0.0%` without inner loop, `u_think ≡ 0.0`)**.*

---

## Three Core Equations (`v3.2` · One Unlabeled Residual Local Cortex)

In **`v3.2` (`1,292 B = 323 float32`)**, all explicit control branches (`if(OOD)`, `if(listen)`, `if(think)`, `if(backtrack)`, `if(vel)`), external babbling/mirror/inhibition calls, and human-named cognitive modules are collapsed into **three strictly local equations** — running **100% unmodified** across both Demo 01 and Demo 02:

1. **Balanced Open-Set `SparseCortex`** — Homeostatic local centering `obs_mean[j]` + `S2-S2` low-pass proprioceptive envelope `body_slow` + zero-centered `256/256`-bucket octant spatial hash (`O(1)` up to `4,096+` columns at `7.4–15.6 μs` CPU FP64) with unnormalized radial gating $p_k = \frac{\exp(-\beta_k d_k^2)}{\varepsilon_0 + \sum_j \exp(-\beta_j d_j^2)}$ (no global Softmax).
2. **One Unlabeled Homogeneous Residual Micro-Circuit $M_\theta$ (`9 → 12 → 5 + skip`, `230` anonymous floats)** — Maps 9 permutation-invariant local physical observables to 5 continuous physical channels (`mental loop`, `motor thalamus`, `lateral inhibition`, `consolidation protection`, `epistemic salience`) evolved jointly from `mu = 0.0` with zero freezing.
3. **Unlabeled Odd Synaptic Plasticity Cell `b[0..55]` + Plastic Spinal Reflexes + Causally Exact Local NLMS Dual Mirror `(prev_u[t-1] → obs_raw[t])`** — Anti-latching dorsal motor consolidation + plastic proprioceptive/IMU reflexes + divisive-normalized cortical associative cleanup.

---

## Verified Flagship Results (Native C++17 FP64 & Real 3D MuJoCo)

### 1. Demo 01 · Stage-2 Unlabeled Unified Bridge (`3` Independent Evo Seeds × `32` FP64 Blind Seeds)
*Exact same unmodified [`core/unified_cortex.hpp`](core/unified_cortex.hpp) (`v3.2`, `1,292 B`), unknown random `8×8` orthogonal body per life, zero `if`-branches, zero named control modules, bit-exact `288/288` FP64 replay (`max_diff = 0.000e+00`):*

![Demo 01: Unified StreamDNA v3.2 Bridge Results](media/fig1_unified_bridge.png)

| Method (`3` Evo Seeds × `32` Blind FP64 Lives) | Motor Imit. | 2-Limb Heal (`F≡0N`) | Block-1 Retain | 1-Hop | 2-Hop | 3-Hop | UNSEEN 4-Hop | Silent Steps (`1h→3h→4h`, `u≡0`) | Counterf. Avoid | Curiosity (`y[4]`) | OOD Silence | Overall Fitness |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `A · System-1 Reactive` | `0.986` | `0.816` | `0.986` | `100%` | `0.0%` | `0.0%` | `0.0%` | `0.00 → 0.00 → 0.00` | `99.0%` | `97.3%` | `100%` | `9.717 ± 0.046` |
| `B · Split Frozen-Cerebellum` | `0.989` | `0.817` | `0.989` | `100%` | `7.3%` | `1.0%` | `0.0%` | `0.04 → 0.23 → 0.21` | `94.8%` | `95.5%` | `100%` | `9.438 ± 0.592` |
| `C · Online BP + EWC` (64-hid MLP) | `0.796` | `0.825` | **`0.391`** *(forgets)* | — | `21.9%` | `3.1%` | — | — | **`0.0%`** | — | — | — |
| **`D · Unified StreamDNA v3.2` (`1.29 KB`)** | **`0.963`** | **`0.777`** | **`0.958`** *(0 forgetting)* | **`100%`** | **`85.4%`** | **`67.7%`** | **`51.0%`** *(best `84.4%`)* | **`0.33 → 3.44 → 4.19`** *(all 3 seeds scale)* | **`76.0%`** *(seed303 `90.6%`)* | **`68.0%`** *(seed303 `78.9%`)* | **`97.9%`** *(2/3 `100%`)* | **`10.993 ± 0.782`** *(3/3 beats A & B)* |

> **Zero-Retrain Physical H3 Scaling**: Freezing the evolved `1.29 KB` DNA and scaling only `SparseCortex` capacity `cap = 8 → 32 → 128 → 512` lifts sequential 256-maneuver physical mastery from **`13.4 → 18.0 → 28.7 → 38.9/256`** (`3.1×` Online BP+EWC `12.4/256`, zero retraining) at **`13.5 μs`** CPU FP64 `p99` (`15.6 μs` at `4,096` columns).

---

### 2. Demo 02 · Zero-Text Voice-Embodied 3D MuJoCo Puppy (Unified Brain + Cerebellum)
*Proves that text, tokenizers, Whisper/ASR, and LLMs are **not** required for unified embodied intelligence. Evolved from `mu = 0.0` on pure random synthetic 20D vectors (**zero MuJoCo, zero Mandarin speech during evolution**), then transferred zero-shot to `16` blind randomly permuted 20-DoF real 3D MuJoCo quadruped lives ([protocol & Scheme A disclosure](demos/02_voice_embodied_puppy/README.md), [real-audio MP4](media/demo_voice_puppy.mp4)):*

![Demo 02: Zero-Text Voice-Embodied 3D MuJoCo Puppy](media/fig2_voice_puppy.png)

| Blind 3D MuJoCo Test (`plastic = False`, Zero Caregiver) | Unified v3.2 (`seed101`) | Independent `seed202` | Ablation: No Myelin | Ablation: System-1 (No Loop) |
|---|---:|---:|---:|---:|
| Real `16 kHz` Mandarin **`坐下` (Sit)** | **`100.0%`** (`-19.5°`) | **`100.0%`** | `100.0%` | `100.0%` |
| Real `16 kHz` Mandarin **`跑步` (Zero-CPG Trot)** | **`100.0%`** (`+0.22 m/s`) | **`100.0%`** | `100.0%` | `93.8%` |
| Real `16 kHz` Mandarin **`跳起来` (4-Paw Airborne Leap)** | **`68.8%`** (`paw +7.2 cm`) | `56.2%` (`+6.8 cm`) | `50.0%` | `56.2%` |
| **Unseen Speaker Voice (`变声`)** `坐下 / 跑步` | **`100.0% / 93.8%`** | **`100.0% / 100.0%`** | `100% / 94%` | `100% / 100%` |
| **2-Hop Brain+Cerebellum: ONLY `铃声` → Silent Recall → `坐下`** | **`87.5%`** (`st=0.9`, **`u_think ≡ 0.0`**) | **`81.2%`** (`u_think ≡ 0.0`) | `81.2%` | **`0.0%`** (`st=0.0`) |
| **Unseen OOD Speech (`苹果`, `天气不错`)** | **`100.0%`** (`max\|u\| = 0.000`) | **`100.0%`** | `100.0%` | `100.0%` |

---

### 3. Demo 03 · Conjecture C5 Proof: Visual Reading → Silent Subvocalization → 3D Action (`0 dB` Silence, Zero Re-Evolution!)
*Proves that written text is only a **discrete external medium**: reusing the **exact already-sealed `1,292 B` binary** from Demo 02 (zero re-evolution, zero OCR, zero VLM/CNN), the puppy's real MuJoCo `head_cam` reads physical 3D Chinese flashcards (`坐`, `跑`, `跳`, unseen tilted `坐`, OOD `猫`) in a `0 dB` silent room. During reading lessons, flashcards are paired ONLY with spoken words (zero physical action). At blind test time, seeing a card triggers covert silent inner speech (`max|u_think| ≡ 0.0`) inside the continuous internal simulator, driving all 3D actions ([protocol](demos/03_visual_reading_simulator/README.md), [PiP head_cam MP4](media/demo_visual_reading.mp4)):*

![Demo 03: Zero-OCR Silent-Room Visual Reading 3D Puppy](media/demo_visual_reading.gif)

![Demo 03 Flagship Figure](media/fig3_visual_reading.png)

| Blind `0 dB` Silent-Room Test (`16` Random 20-DoF Bodies) | Unified v3.2 (`1,292 B`, 0-Retrain) | Ablation: No Myelin | Ablation: System-1 (No Inner Simulator) |
|---|---:|---:|---:|
| Direct Spoken `"坐下"` (Blank Board, Illiterate Reflex) | **`100.0%`** | `100.0%` | **`100.0%`** |
| **0 dB · Sees `坐` Card → Silent Subvocal → 3D Sit** | **`81.2%`** (`u_think ≡ 0.0`) | `62.5%` | **`0.0%`** |
| **0 dB · Sees `跑` Card → Silent Subvocal → Zero-CPG Run** | **`87.5%`** (`+0.17 m/s`) | `75.0%` | **`0.0%`** |
| **0 dB · Sees `跳` Card → Silent Subvocal → 4-Paw Jump** | **`81.2%`** (`+5.8 cm`) | `56.2%` | **`0.0%`** |
| **0 dB · Sees UNSEEN Tilted `坐` Card → 3D Sit** | **`75.0%`** (`u_think ≡ 0.0`) | `62.5%` | **`0.0%`** |
| **0 dB · Sees UNSEEN OOD `猫` Card → Honest Silence** | **`100.0%`** (`max\|u\| = 0.000`) | `100.0%` | `100.0%` |

---

### 4. Demo 04 · Stage-2.5 Blade #1: Pure Zero-Crutch Evolved `160 B` Cell Replaces Hand-Written NLMS
*Following The Bitter Lesson, we strip the hand-written NLMS dual mirror equations (`err = y - pred`, `x * err`, global `1 / (eps + ||x||^2)`) and evolve a **100% naked `4 → 8 → 1` bias-free SiLU cell (`40 float32 = 160 B`)** from `mu = 0.0`—with **zero** activity gate, **zero** algebraic zero-centering trick, and **zero** synthetic regularizers ([protocol](demos/04_stage25_evolved_mirror/README.md)):*

![Demo 04: Stage-2.5 Blade #1 — Pure Zero-Crutch Evolved 160 B Synaptic Cell](media/fig4_stage25_mirror.png)

- **Self-Invented Synaptic Laws (`3/3` independent seeds beat `v3.2` NLMS overall: `+0.602 / +0.626 / +0.588` vs `+0.485`)**: All 3 seeds spontaneously invent Widrow-Hoff's Delta Rule, bilinear Hebbian sign, **red-descending outlier spike rejection** (`+0.328` vs NLMS **`-0.123`** on 6% `±3.0` spikes), exact zero-drift (`0.0e+00`), emergent silent-axon retention (`silent_pre = 0.0006`), and emergent zero crosstalk (`silent_post = 0.0001`). `seed=303` beats hand-written NLMS on **all 6/6 stresses simultaneously** (`+0.851 / +0.814 / +0.170 / +0.781 / +0.121 / +0.791`).
- **Zero-Re-Evolution Drop-In & Single `1,452 B` Zero-NLMS Phylogenetic Genome on Real 3D MuJoCo Demo 03 (`16` blind bodies, ZERO NLMS!)**:
  - Dropping `champ_mirror_pure_seed303.bin` (`160 B`) directly into the sealed `1,292 B` genome with zero re-evolution achieves `0 dB` Read `'坐'/'跑'/'跳'/Unseen = 43.8% / 62.5% / 100.0% / 37.5%` (`OOD 100%`, `u_think ≡ 0.0`).
  - Co-adapting the full **`1,452 B` (`363`-float) zero-NLMS genome** via 3-stage biological phylogeny (`champ_joint_1452b_seed303.bin`, all `363` floats unfrozen in Stage 3, zero MuJoCo/Mandarin/flashcards in evolution) **beats hand-written NLMS outright**: **`0 dB` Read `'坐'/'跑'/'跳'/Unseen = 100.0% / 75.0% / 87.5% / 100.0%` (`90.6%` mean vs NLMS `81.2%`!)**, Voice `100%`, OOD `100%`, `max|u_think| ≡ 0.0`, vs **`0.0%`** for zero-NLMS `System-1`.

---

### 5. Demo 05 · Stage-3A: Universal Isomorphic `StreamBlock` (`512 B` DNA — Zero RBF / Zero Octant Hash / Zero Hand-Split Zones)
*Demolishes flat Gaussian RBF columns, 8-bit octant hashing, hand-written `cleanup_manifold`, and hand-split cortical regions (`SlowIsoSheet` / modality slots), replacing them with **ONE stackable dot-product cortical sheet** ([`core/stream_block.hpp`](core/stream_block.hpp)) using continuous morphogen gradients $\alpha(c_i)$ (ZERO sign prior!), facilitating SST Martinotti divisive shunting, local PV divisive competition, and Rao-Ballard predictive coding updated exclusively by our evolved `160 B` SiLU cell ([protocol](demos/05_stage3a_isomorphic_streamblock/README.md)):*

![Demo 05: Stage-3A Universal Isomorphic StreamBlock](media/fig5_stage3a_streamblock.png)

| Blind FP64 Audit (`3` Evo Seeds × `32` Randomly Rotated 24D Worlds = `96` Lives) | 3.0s 4-Obj Stream | UNSEEN 4.5s Stream | UNSEEN `(Color, Shape)` | OOD Silence (0-RBF) | Silent Hops (`u_think ≡ 0.0`) | Emergent $\tau_{\max}/\tau_{\min}$ |
|---|---:|---:|---:|---:|---:|---:|
| **`Stage-3A Isomorphic StreamBlock` (`512 B`, `N=64`)** | **`91.3%`** | **`89.1%`** | **`90.8%`** | **`99.5%`** | `0.50` (`0.0e+00`) | **`652.9×`** *(mirror seeds!)* |
| Fair Ablation: `FlatTau` (no morphogen $\tau(c)$ slope) | `50.0%` | `50.0%` | `50.0%` | `100.0%` | `0.00` | `1.0×` |
| Fair Ablation: `System-1` Open-Loop (no silent critique) | `49.8%` | `49.8%` | `49.5%` | `99.5%` | `0.00` | `652.9×` |
| **Zero-Retrain Width Scaling (`N = 32 → 64 → 128`, frozen `512 B` DNA)** | **`83.8 → 92.4 → 98.4%`** | **`82.4 → 90.8 → 98.4%`** | **`80.2 → 93.7 → 97.9%`** | `100.0%` | `u_think ≡ 0.0` | `652.9×` |

> **Spontaneous Mirror-Image Symmetry Breaking (Zero Sign Prior Proof)**: Across independent evolutionary seeds initialized symmetrically at `mu = 0.0`, `seed=101` spontaneously evolved **slow-left → fast-right** (`c=0: 13,333 ms → c=1: 20 ms`), while `seed=202` and `seed=303` spontaneously evolved the exact mirror image **fast-left → slow-right** (`c=0: 20 ms → c=1: 13,333 ms`) — all 3/3 achieving `88–94%` (`98.4%` at `N=128`) and `98.4–100%` open-set OOD silence via pure Rao-Ballard predictive surprise (zero RBF).

---

### 6. Demo 06 · Stage-3B: Backprop-Free Depth Scaling Law on Raw Pixels (`768 B` Frozen DNA, `L = 1 → 2 → 4 → 6 → 8 → 12`)
*Demolishes hand-crafted 12D V1 edge frontends and proves a genuine **zero-retrain, backprop-free Depth Scaling Law** directly on **RAW `12×12×4` noisy, occluded, randomly orthogonally rotated 4D pixel images** ([`core/stream_block_2d.hpp`](core/stream_block_2d.hpp), [protocol](demos/06_stage3b_depth_scaling/README.md)). Every pixel column owns its own blank `4×4` sensory synapses learned locally in childhood via our zero-crutch `160 B` SiLU cell (ZERO CNN task-weight sharing, ZERO NLMS). Evolved ONLY at `L = 5, 6` on `d = 2..6`, then **frozen (`768 B`)** and extrapolated zero-retrain to `L = 1..12` on UNSEEN longer paths (`d = 8..11`):*

![Demo 06: Stage-3B Backprop-Free Depth Scaling Law](media/fig6_stage3b_depth_scaling.png)

| Blind FP64 Audit (`3` Evo Seeds × `32` Randomly-Rotated Raw-Pixel Worlds = `96` Lives) | 4-Shot Sample Eff. | Seen (`d=3..6`) | **UNSEEN Long (`d=8..11`)** |
|---|---:|---:|---:|
| **`StreamBlock2D` Zero-Retrain Depth Curve (`L = 1 → 2 → 4 → 6 → 8 → 12`, Frozen `768 B`)** | **`52.1 → 65.5 → 90.6 → 93.3 → 93.0 → 93.0%`** | **`50.0 → 57.9 → 83.9 → 90.1 → 89.9 → 89.8%`** | **`50.0 → 50.0 → 52.5 → 59.4 → 75.6 → 80.8%`** *(2/3 seeds `92.4–93.2%`!)* |
| Ablation: `No-Residual / No-Skip` (`L = 6 → 8 → 12`) | `91.0%` | `91.4%` | `66.9 → 67.0 → 66.8%` *(stalls dead past `L=6`)* |
| Ablation: `Flat Global L=1` (`4×` wider, `512` hidden neurons on 576px) | `53.7%` | `48.8%` | **`52.6%`** (`-28.2 pp`) |
| Ablation: `No-Local-Plasticity` (`L = 12`, frozen random `W_sens`) | `50.1%` | `50.0%` | **`49.3%`** (`-31.5 pp`) |
| Ablation: `Untrained Random Stack` (`L = 12`) | `50.6%` | `50.3%` | **`50.8%`** (`-30.0 pp`) |

---

### 7. Demo 07 · Stage-3C: Zero-Shot Real 3D MuJoCo Counterfactual Dream Mode (`512 B` DNA, `5 Hz` Sparse Cliff Canyon)
*Demolishes dense caregiver shaping (`Scheme A`), `50 Hz` immediate-error dependence, and NLMS/backprop on sparse delayed 3D physics ([`core/dream_cortex.hpp`](core/dream_cortex.hpp), [protocol](demos/07_stage3c_dream_mode/README.md)). Evolved **100% on fast synthetic random bodies (ZERO MuJoCo during evolution!)** with zero sign priors, the frozen `512 B` DNA learns its local forward world model `W_world` purely through self-supervised nursery babbling via our `160 B` SiLU cell `L_phi` (`WM R² = 0.89–0.92`), then silently simulates `H`-step counterfactual detours around a **Sealed Asymmetric Canyon Cul-de-Sac** in real 3D MuJoCo (`puppy_quad.xml`) at `5 Hz` while holding physical torques at **`max|u_think| === 0.000e+00 N·m`**:*

![Demo 07: Stage-3C Zero-Shot Real 3D MuJoCo Counterfactual Dream Mode](media/fig7_stage3c_dream_mode.png)

| Blind Zero-Shot Real 3D MuJoCo (`3` Seeds × `16` Lives = `48` Lives/Arm, `5 Hz`) | Pass Rate (`Mean ± Std`) | Cliff Rate | Fall Rate | `WM R²` | `max\|u_think\|` |
|---|---:|---:|---:|---:|---:|
| **`StreamDNA Dream Mode` Zero-Retrain Horizon (`H = 1 → 2 → 4 → 8`, Frozen `512 B`)** | **`12.5 → 35.4 → 37.5 → 77.1%`** *(±14.7%)* | **`83.3 → 16.7%`** | `2.1%` | **`0.894`** | **`0.000e+00`** |
| **Unseen `2.5×` Heavy `7.22 kg` 3D Puppy (`H = 8`, Frozen `512 B`, 0-Revo)** | **`88.9% ± 10.4%`** *(best `100%`)* | **`8.3%`** | **`0.0%`** | **`0.917`** | **`0.000e+00`** |
| Fair Evolved `No-Dream / Reactive 5 Hz (H = 0)` *(same `512 B`, `W_world`, sensor)* | **`8.3% ± 11.8%`** (`-68.8 pp`) | `20.8%` | `0.0%` | `0.987` | — |
| `No-World-Model` Ablation (`W_world ≡ 0` at `H = 8`) | **`0.0% ± 0.0%`** (`-77.1 pp`) | `54.2%` | `0.0%` | `0.000` | `0.000e+00` |

---

### 8. Demo 08 · Stage-4: Pure Bitter-Lesson Distributed Multi-Layer Online-Plastic Predictive Cortex (`256 B` DNA)
*Directly resolves the Stage-3B review critique (where upper layers shared frozen NCA weights): replaces frozen weight-sharing with **true multi-layer online-plastic hierarchical predictive coding** ([`core/stream_hierarchy.hpp`](core/stream_hierarchy.hpp), [protocol](demos/08_stage4_hierarchical_plasticity/README.md)) under strict **Option A** (zero spatial weight sharing across `25 → 9 → 1` `50%/66%` overlapping columns, zero weight transport between separate $W_{\text{bu}}$ and $W_{\text{td}}$, zero mode switches, zero `||x||` division, zero backprop/NLMS). Every layer grows its own distinct distributed abstractions (`Strokes → XOR-Parts → XOR-Objects`) online via the exact same shared `160 B` SiLU cell `L_phi`:*

![Demo 08: Stage-4 Pure Bitter-Lesson Distributed Multi-Layer Online-Plastic Predictive Cortex](media/fig8_stage4_hierarchical_plasticity.png)

| Blind FP64 Audit (`3` Seeds × `32` Rotated `12×12×4` Double-XOR Worlds = `96` Lives) | Base Retain (`O0–O5`) | 3-Shot Novel XOR (`O6–O7`) | 25% Whole-Quad Occlusion | Occluded `6×6` Pixel $R^2$ |
|---|---:|---:|---:|---:|
| **`Stage-4` Online Representation Depth (`L = 1 → 2 → 3`, Frozen `256 B` DNA)** | **`18.7 → 62.7 → 77.1%`** *(±2.1%)* | **`18.6 → 86.1 → 85.1%`** *(±2.7%)* | **`17.5 → 63.0 → 73.6%`** *(±1.1%)* | **`+0.031 → +0.653 → +0.768`** |
| **Head-to-Head: Sealed `Stage-3B Frozen NCA` (`L = 12`, `768 B`)** | **`16.7%`** (`-60.4 pp`) | **`0.0%`** (`-85.1 pp`) | **`12.5%`** (`-61.1 pp`) | **`0.000`** (`-0.768`) |
| Causal Ablation: `Frozen-L2` (middle-layer plasticity off) | `76.6%` | **`47.9%`** (`-37.2 pp`) | **`55.9%`** (`-17.7 pp`) | **`+0.031`** (`-0.737`) |
| Causal Ablation: `No-TopDown` ($\beta_{\text{td}} \equiv 0$) | `71.8%` | `86.1%` | **`50.3%`** (`-23.3 pp`) | **`+0.031`** (`-0.737`) |
| Causal Ablation: `Flat Wide L=1` (`4×` wider, `96h` global) | **`51.3%`** (`-25.8 pp`) | `68.9%` (`-16.2 pp`) | **`32.6%`** (`-41.0 pp`) | **`+0.028`** (`-0.740`) |
| Causal Ablation: `No-Plasticity` (all synapses frozen) | `13.7%` | `27.3%` | `15.9%` | `0.000` |

> **Emergent Unsupervised Hierarchy (`3 × 3` Black-Box Selectivity, ZERO Labels in Phase 1A)**: `L1 (25 cols)` decodes Strokes (`82.9%`) but not Objects (`34.4%`); `L2 (9 cols)` leaps to `89.1%` XOR-Parts (dropping to `68.3%` when L2 is frozen); `L3 (global)` reaches `88.7%` XOR-Objects and drives zero-weight-transport top-down pixel completion (`R² = +0.768`, Fig 8D).

---

## 10-Minute Quickstart & Bit-Exact Verification

```bash
# 0. Drop-in pure PyTorch reference (~160 lines core, zero C++ build, loads sealed 1,292 B binary in <1s):
python3 streamdna_minimal.py

# 1. Verify all 4 hard invariants + bit-exact FP64 replay of all 288 Demo 01 blind lives + H3 + BP-EWC + Demo 02 + SHA-256:
python3 audit/verify.py

# 2. Run the 16-blind-seed real 3D MuJoCo voice-embodied puppy benchmark (~25s on CPU):
python3 demos/02_voice_embodied_puppy/run_voice_puppy.py

# 3. Read the compiled 5-page arXiv-style Technical Report PDF:
#    paper/streamdna_tech_report.pdf  (source: paper/streamdna_tech_report.tex)
```

---

## Repository Map

| Path | Purpose |
|---|---|
| [`streamdna_minimal.py`](streamdna_minimal.py) | **Standalone pure-PyTorch reference** (~160 lines core, loads sealed `1,292 B` binary in `<1s`, zero C++ compile) |
| [`core/unified_cortex.hpp`](core/unified_cortex.hpp) | **Single header-only C++17/CUDA `UnifiedCortex v3.2`** (`1,292 B` unlabeled residual $M_\theta$, odd plasticity cell, causal NLMS dual mirror, divisive cleanup, balanced `SparseCortex`) |
| [`bilevel/pgpe_clipup.py`](bilevel/pgpe_clipup.py) | Four-Pillar Bilevel PGPE-ClipUp outer evolution engine |
| [`demos/01_unified_bridge/`](demos/01_unified_bridge/) | **Demo 01**: Stage-2 unified cognitive + motor bridge (`288/288` FP64 bit-exact, 1–4-hop silent planning, 2-limb self-healing, H3 scaling) |
| [`demos/02_voice_embodied_puppy/`](demos/02_voice_embodied_puppy/) | **Demo 02**: Zero-text real `16 kHz` Mandarin voice & brass-bell 2-hop 3D MuJoCo puppy (real-audio MP4/GIF, Fig 2) |
| [`demos/03_visual_reading_simulator/`](demos/03_visual_reading_simulator/) | **Demo 03 (C5 Proof)**: Zero-OCR `0 dB` silent-room 3D flashcard reading (`坐`/`跑`/`跳`/`猫`) via silent subvocalization (PiP MP4/GIF, Fig 3) |
| [`core/stream_block.hpp`](core/stream_block.hpp) | **Stage-3A universal stackable isomorphic `StreamBlock`** (`512 B` DNA, continuous morphogen $\tau(c)$, facilitating SST shunting, local PV competition, Rao-Ballard predictive coding via evolved `160 B` SiLU cell; zero RBF / zero octant hash / zero NLMS) |
| [`demos/04_stage25_evolved_mirror/`](demos/04_stage25_evolved_mirror/) | **Demo 04 (Stage-2.5 Blade #1)**: Pure zero-crutch evolved `160 B` local cell & single `1,452 B` zero-NLMS phylogenetic genome beating NLMS on real 3D reading (Fig 4) |
| [`core/stream_block_2d.hpp`](core/stream_block_2d.hpp) | **Stage-3B stackable 2D retinotopic `StreamBlock2D`** (`768 B` DNA, per-pixel local `160 B` SiLU sensory plasticity, unlabeled `13→8→4` SiLU cortical sheet, zero hand-crafted V1 / zero backprop) |
| [`demos/05_stage3a_isomorphic_streamblock/`](demos/05_stage3a_isomorphic_streamblock/) | **Demo 05 (Stage-3A)**: Universal isomorphic `StreamBlock` (`512 B` DNA, `91.3% / 89.1% / 90.8%` across 96 rotated 24D worlds, `98.4%` zero-retrain at `N=128`, spontaneous mirror-image `652.9×` $\tau(c)$ gradient, Fig 5) |
| [`demos/06_stage3b_depth_scaling/`](demos/06_stage3b_depth_scaling/) | **Demo 06 (Stage-3B)**: Backprop-free Depth Scaling Law on raw `12×12×4` noisy occluded pixels (`768 B` frozen DNA stacked `L=1→12`, 4-shot `52.1→93.0%`, UNSEEN long `50.0→80.8%`, `2/3` seeds `92.4–93.2%`, Fig 6) |
| [`core/dream_cortex.hpp`](core/dream_cortex.hpp) | **Stage-3C Counterfactual Dream Mode cortex** (`512 B` DNA, conserved `160 B` SiLU `L_phi` local world model + unlabeled bilaterally-invariant `10→6→3` SiLU recurrent Dream Critic `D_psi`, exact `u_think ≡ 0.0`) |
| [`demos/07_stage3c_dream_mode/`](demos/07_stage3c_dream_mode/) | **Demo 07 (Stage-3C)**: Zero-shot real 3D MuJoCo `5 Hz` sparse cliff-canyon navigation (ZERO MuJoCo during evo, ZERO Scheme A, ZERO NLMS: `H=1→8` `12.5→77.1%`, unseen `2.5×` heavy `7.2 kg` `88.9%` vs Fair `No-Dream` `8.3%` and `No-World-Model` `0.0%`, Fig 7) |
| [`core/stream_hierarchy.hpp`](core/stream_hierarchy.hpp) | **Stage-4 pure Bitter-Lesson multi-layer online-plastic predictive cortex** (`256 B` DNA, Option-A zero spatial weight sharing & zero weight transport across `25→9→1` overlapping columns, self-gating residual, continuous surprise-myelin, shared `160 B` SiLU `L_phi`) |
| [`demos/08_stage4_hierarchical_plasticity/`](demos/08_stage4_hierarchical_plasticity/) | **Demo 08 (Stage-4)**: Multi-layer online-plastic hierarchical representation learning (`L=1→2→3` Base `18.7→77.1%`, 3-Shot Novel XOR `18.6→85.1%`, 25% Quad Occlusion `17.5→73.6%`, pixel completion `R² = +0.768`, crushing Stage-3B Frozen NCA `0%` & Frozen-L2/No-TD/Flat-Wide, Fig 8) |
| [`audit/verify.py`](audit/verify.py) | Standalone C++17 FP64 bit-exact auditor & SHA-256 manifest checker |
| [`paper/streamdna_tech_report.pdf`](paper/streamdna_tech_report.pdf) | **Compiled arXiv-style Technical Report PDF** ([LaTeX source](paper/streamdna_tech_report.tex)) |
| [`CONJECTURE.md`](CONJECTURE.md) | Formal H1–H4 propositions & hard falsification criteria |
| [`JOURNEY.md`](JOURNEY.md) | Research thinking & counterexamples across the evolution of StreamDNA |
| [`PRIORS_LEDGER.md`](PRIORS_LEDGER.md) | Honest separation of `1,292 B` evolved DNA vs fixed structural primitives |
| [`docs/SCALE_OUT_GUIDE.md`](docs/SCALE_OUT_GUIDE.md) | 15–30 day blueprint for cluster scaling (64–1,024 GPUs) & 1 kHz robot deployment |
