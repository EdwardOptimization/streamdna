# StreamDNA (`v7.1` / `v8.0`) · Zero-Crutch Digital DNA for Scale-Ready Embodied Intelligence

> **Companion Public Repositories**
> - **Main Umbrella Paper (*Scaling Local Optimizers Up*, v0.4)**: [`EdwardOptimization/scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up)
> - **Language Wing (Continuous Bilevel Local-Plasticity LM)**: [`EdwardOptimization/bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm)
> - **Chronological Research Branches**: [`research/v7-scale-ready`](https://github.com/EdwardOptimization/streamdna/tree/research/v7-scale-ready) (`v3.2 → v7.1`), [`research/v8-grand-unification`](https://github.com/EdwardOptimization/streamdna/tree/research/v8-grand-unification) (`v8.0`) & [`JOURNEY.md`](JOURNEY.md)

**StreamDNA** tests a single first-principles hypothesis: **evolution searches for a tiny, immutable, unlabeled local plasticity & neural dynamics program (`2,560 B` in `v7.1`; `4,096 B` with symmetric local eligibility traces & Pure-2-Cell ablation in `v8.0`), not static task weights.** Born blank with zero backprop and strictly zero runtime heap allocation (`max_runtime_allocs = 0`), a single frozen genome deploys across arbitrary network widths (`D = 64 → 2048`, **32× widening with zero retraining**), arbitrary depths (`L = 2..32`), and arbitrary wire permutations (`0.00e+00` in IEEE FP64) with real hardware Block-Zero Skipping.

![StreamDNA v7.1 Zero-Retrain Ultra-Wide Deployment Scaling (D = 64 to 2048)](results/22_v71_deployment_scaling/fig_v71_deployment_scaling.png)

*Figure: Zero-retrain `32×` deployment width scaling (`D ∈ {64, 128, 256, 512, 1024, 2048}`, `n = 3` independent evolutionary seeds × `12` blind IEEE FP64 lives = `36` lives/width, unfiltered `ddof = 1`, `max_runtime_allocs = 0`) of frozen `2,560 B` `StreamDNA v7.1` across Gate-1 (`280D` hard continual & distractor working memory) and Gate-2 (Real 3D MuJoCo quadruped dynamics). Saturating power laws $y(D) = y_\infty - c D^{-\alpha}$ fit on `D ≤ 512` extrapolate to held-out `D ∈ {1024, 2048}` with aggregate **`MAE = 0.050`, `R² = 0.958`** ([JSON](results/22_v71_deployment_scaling/deployment_scaling_v71.json), [PDF](results/22_v71_deployment_scaling/fig_v71_deployment_scaling.pdf)).*

---

## 1. Architecture & Anti-Crutch Constitution (`core/streamdna_v7.hpp`)

Following *The Bitter Lesson*, `v7.1` removes all legacy scaffolding from earlier prototypes (`CEM` planners, `W_tr[9][9]` 2D advection grids, `V_eta` sidecars, episodic `W_ep`/`W_fam` ring buffers, `reset_state()`, modality-specific skins, and Layer-0 hallucination loopback) and unifies everything inside **one homogeneous, arbitrary-depth stack** ([`core/streamdna_v7.hpp`](core/streamdna_v7.hpp)):

- **Frozen `2,560 B` (`640 float32`) Zero-Prior Genome (`mu = 0.0`)**:
  - `C_theta` (`8 → 24 → 5`, `312` floats): local neuron cell governing membrane leak/timescale spectrum $\tau(c_t)$, drive, current-tick block competition thresholds (`rel_th`, `flr_th`), and exploration noise.
  - `L_phi` (`8 → 20 → 3`, `220` floats): universal local synaptic plasticity & `(1 - m)` metaplasticity cell shared across `W_td`, `W_bu`, and `W_val` with unified temporal prediction residual `err_pred` and NLMS step scaling.
  - `G_omega` (`6 → 14 → 1`, `98` floats): branchless continuous motor/output thalamus (`g_motor ∈ [0, 1]`).
- **Zero-Crutch Mechanical Enforcement ([`tests/test_anti_crutch.py`](tests/test_anti_crutch.py) — 7/7 PASS)**:
  1. Static red-line scan (`100%` pure GEMM, unified `err_pred`, `0` RNG branches, `0` runtime heap);
  2. Sensor noise-floor Lipschitz blast (`1e-5` / `1e-4` perturbation continuity);
  3. **Exact IEEE FP64 280-wire random permutation equivariance** (`max|do| = 0.00e+00`, `max|dh| = 0.00e+00`, `max|dg| = 0.00e+00` — zero implicit modality indices);
  4. Multi-scale active stability (`D0 = 36..1024, L = 3..6`) & **`0` runtime `malloc`** via C++17 `operator new` hook;
  5. Compact `Used`-only binary snapshot roundtrip bit-parity (`0.00e+00`);
  6. CUDA kernel warp-race & evolution fitness purity scan (external physical outcomes + unconditional ATP burn only);
  7. Repository secret & credential hygiene scan.

---

## 2. Flagship Results: `32×` Zero-Retrain Deployment Scaling (`D = 64 → 2048`)

All numbers below are **strictly deployment-only** (zero retraining of the `2,560 B` DNA, native C++17 IEEE FP64, `n = 3` independent seeds `101, 202, 303` × `12` blind lives = `36` lives/width, unfiltered `ddof = 1`, `max_runtime_allocs = 0` at every width; [script](demos/22_v71_deployment_scaling/run_deployment_scaling_sweep.py), [primary JSON `G1-r5`](results/22_v71_deployment_scaling/deployment_scaling_v71.json), [companion JSON `G1-r3`](results/22_v71_deployment_scaling/deployment_scaling_v71_g1r3.json)):

### A. Gate-1 (`280D` Hard Continual & Distractor Working Memory, `L3 {280, D, D}`, Frozen `G1-r5`)

| Width `D` | `Vis_B` | `Vis_N` | `Vis_O` (25% Occ) | `PostRd` (`±SD`) | `PostRd_Hard` (12-obj) | `WM_Dist` | `Act` | `ms/t` (Learn / Inf) | `Arena` | `Allocs` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `74.5%` | `72.2%` | `69.9%` | `11.1 ± 11.1%` | `3.7%` | `58.3%` | `59.2%` | `0.63` (`1.40 / 0.05`) | `730.5 KB` | `0` |
| `128` | `88.9%` | `80.6%` | `81.5%` | `28.7 ± 17.0%` | `16.7%` | `65.3%` | `54.8%` | `1.41` (`3.14 / 0.10`) | `1.65 MB` | `0` |
| `256` | `95.8%` | `88.9%` | `89.4%` | `61.1 ± 20.0%` | `26.9%` | `77.1%` | `52.2%` | `3.08` (`6.90 / 0.18`) | `4.27 MB` | `0` |
| `512` | `98.6%` | `97.2%` | `91.2%` | `69.4 ± 4.8%` | `53.7%` | `82.6%` | `50.3%` | `7.86` (`17.66 / 0.42`) | `12.51 MB` | `0` |
| `1024` | **`100.0%`** | **`100.0%`** | `94.4%` | **`73.1 ± 8.0%`** | **`64.8%`** | `86.8%` | `48.9%` | `21.95` (`49.46 / 1.05`) | `41.00 MB` | `0` |
| `2048` | **`100.0%`** | **`100.0%`** | **`97.7%`** | `64.8 ± 1.6%` | `58.3%` | **`93.1%`** | **`47.2%`** | `55.23` (`123.67 / 3.24`) | `145.97 MB` | **`0`** |

- **Power-Law Fidelity (`D ≤ 512 → 1024, 2048`)**:
  - `Vis_Base`: **`R²_full = 0.999`** (`α = 1.18`, extrap err `+0.001 / +0.008`);
  - `Vis_Occluded`: **`R²_full = 0.992`** (`α = 0.71`, extrap err `-0.011 / -0.035`; companion `G1-r3` reaches **`99.5%`** at `D = 2048`);
  - **`WM_Distractor`**: **`R²_full = 0.980`** (`y_∞ = 1.000, α = 0.44`, extrap `1024: 86.5% vs 86.8%`, `2048: 89.9% vs 93.1%`);
  - **`PostRd_Hard` (12-class opposite-sign continual overwrite)**: **`R²_full = 0.927`** (`3.7% → 64.8%` peak at `D=1024`).
- **Real Hardware Block-Zero Skipping (`3.26×` C++ Speedup)**: Widening `32×` causes `G1-r5` (`ATP = -5.0`) to self-sparsify monotonically (`Active: 59.2% → 47.2%`), running **`3.26×` faster** in real CPU FP64 wall-clock time at `D = 2048` than denser `G1-r3` (`55.2 ms/t` vs `180.3 ms/t`, pure inference **`3.24 ms/t`**).

### B. Gate-2 (Real 3D MuJoCo Quadruped `L2 {164, D}`, Zero-Shot Cross-Domain `G1-r5` & `Gate-2` Champion)

| Width `D` | `G1-r5` Zero-Shot `VisR2` | `G1-r5` `ValCorr` | `G1-r5` `ValR2` | `G1-r5` `Act` / `ms/t` | `G2-Champ` `ValR2` / `ValCorr` / `VisR2` | `Arena` | `Allocs` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `+0.701` | `+0.183` | `-0.819 ± 0.794` | `56.1%` / `0.64` | `-0.104 / +0.223 / +0.757` | `352 KB` | `0` |
| `128` | `+0.749` | `+0.183` | `-0.747 ± 0.565` | `53.7%` / `1.20` | `-0.050 / +0.306 / +0.782` | `688 KB` | `0` |
| `256` | `+0.780` | `+0.234` | `-0.642 ± 0.477` | `49.1%` / `2.31` | `-0.018 / +0.338 / +0.797` | `1.33 MB` | `0` |
| `512` | `+0.807` | `+0.322` | `-0.487 ± 0.390` | `46.6%` / `4.39` | `+0.005 / +0.384 / +0.806` | `2.64 MB` | `0` |
| `1024` | `+0.836` | `+0.417` | `-0.262 ± 0.233` | `43.8%` / `8.05` | `+0.027 / +0.434 / +0.809` | `5.26 MB` | `0` |
| `2048` | **`+0.861`** | **`+0.504`** | **`-0.122 ± 0.224`** | **`41.4%`** / `16.26` | **`+0.030 / +0.456 / +0.806`** | `10.50 MB` | **`0`** |

- Frozen `G1-r5` (evolved solely on 48D perception — zero MuJoCo, zero continuous control) scales cross-domain on Real 3D MuJoCo quadruped physics to **`VisR2 = +0.861` (`R²_full = 0.997`)** and **`ValCorr = +0.504`** while self-sparsifying (`Active: 56.1% → 41.4%`). Companion `G1-r3` crosses positive `ValR2` zero-shot (`-0.391 → +0.009`, `R²_full = 0.999`, `ValCorr → +0.520`, `R²_full = 0.996`).

---

## 3. Gate-1 Multi-Geometry Blind Audit (`108` FP64 Lives)

Full 3-seed × 12-life = `36` lives/geometry audit of frozen `G1-r5` (`2,560 B`, zero retraining from 48D → 280D multimodal vision + real 16 kHz Mandarin speech + motor; [`audit_v71_gate1_grand_slam.json`](results/19_streamdna_v7_gate1/audit_v71_gate1_grand_slam.json), `max_runtime_allocs = 0`, `max|u_sil| = 0.0`):

| Geometry (Zero-Retrain) | Vis (`Base / Nov / Occ`, `OccR²`) | Voice | Read | OOD | Post-Continual (`V / R`) | Seq (`R²`) | Native WM (`24 / 48 / Dist`) | Active |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `L3_Std  {280,128,128}` | `86.1 / 81.9 / 76.9% (+0.806)` | `85.2%` | **`83.3%`** | **`100.0%`** | `82.4 / 25.9%` | `100.0% (+0.974)` | `98.6 / 96.5 / 61.8%` | `56.6%` |
| `L3_Wide {280,256,256}` | **`95.8 / 95.8 / 89.4% (+0.816)`** | `82.4%` | **`82.4%`** | **`100.0%`** | **`85.2 / 60.2%`** | `100.0% (+0.984)` | **`100.0 / 97.9 / 70.8%`** | **`53.6%`** |
| `L4_Deep {280,128,128,128}` | `82.9 / 68.1* / 74.5% (+0.803)` | `79.6%` | **`81.5%`** | **`100.0%`** | `82.4 / 29.6%` | `100.0% (+0.974)` | `97.9 / 95.8 / 63.2%` | `57.3%` |

*\*Honest Depth-Transfer Disclosure*: While `L4_Deep` transfers Reading (`81.5%`), OOD (`100.0%`), Sequence (`100.0%`), and `WM_Dist` (`63.2%`) cleanly, 3-shot novel vision drops **`-13.9 pp`** relative to `L3_Std` (`68.1%` vs `81.9%`, and `-27.7 pp` vs `L3_Wide 95.8%`) due to deeper untrained bottom-up compression at `W = 128`.

---

## 4. Honest Architectural Boundaries of Frozen `v7.1` (Zero Crutches, Zero Audit Watering)

We rigorously tested the **exact same frozen `2,560 B` `v7.1` kernel** on Gate-2 and Gate-3 via both Stage-1 PyTorch BPTT (`Route B`, [`v7_torch_twin.py`](demos/20_streamdna_v7_gate2/v7_torch_twin.py) bit-exact `< 1e-12` parity) and Stage-2 CUDA PGPE (`Route A`), documenting two genuine, mathematically verified ceilings instead of smuggling back crutches:

1. **Gate-2 Closed-Loop 3D MuJoCo Canyon Avoidance (`Pass = 0.0%` on `9×9`, `2.8%` on unseen `13×13`, [`audit_v71_gate2.json`](results/20_streamdna_v7_gate2/audit_v71_gate2.json))**:
   - Even at `D = 2048` (`Pass = 0.0%`, `Prog = 25.2–32.1%`) and with Staged `B → A` reaching `+0.35..+0.48` centered 4-step visual motion `R²`, action-contrastive survival contrast `v_hat(+u) - v_hat(-u)` from identical canyon poses stays near chance (`corr = -0.032..+0.067`, `sign_acc = 51.6–52.3%`).
   - **Root Cause**: Steering around novel unseen cliffs requires a **bilinear / multiplicative interaction `v_t ⊗ u_t`** (spatial advection). Purely additive `W_bu @ [v_t, u_t]` learned locally over 384–1,200 play frames scales passive physical dynamics smoothly (`VisR2 → +0.861`, `ValCorr → +0.520`), but cannot efficiently express pixel×action conjunctions without a modality-free multiplicative dendritic gate.
2. **Gate-3 Long-Delay Causal Attribution (`D ≈ 1–2` distractor-flood horizon, [`audit_v71_gate3.json`](results/21_streamdna_v7_gate3/audit_v71_gate3.json))**:
   - Hardened `1-Shot` audit (`v_bad < mean(v_other) - 0.05`) + exact FP64 delay-horizon curve (`L3_Std {20,64,64}`, `40–45` lives/point):
     - `G1-r5` zero-shot: **`D1 = 57.8% → D2 = 27.8% → D3 = 24.4% → D5..24 = 21.7–25.6%`**
     - `G3` Curriculum Route-B BPTT (`S101`): **`D1 = 64.4% → D2 = 34.4% → D3 = 23.1% → D5..24 = 21.9–26.2%`**
   - **Root Cause**: `W_val` updates only from 1-tick-ago `h_prev[top]` (**zero synaptic eligibility trace `e_ij`**; `M` is metaplastic consolidation), while every distractor tick is `RMSNorm`-amplified to full `RMS = 1.0`. Solving `D = 15–24` without an episodic buffer requires a local 1-scalar biological eligibility trace `E` inside `L_phi`.

---

## 5. Milestone `v8.0` · Codex-Audited Long-Delay Causal Attribution & Pure-2-Cell Scaffold Removal (`4,096 B`)

Built directly from the honest architectural boundaries exposed by `v7.1`, **`StreamDNA v8.0`** ([`core/streamdna_v8.hpp`](core/streamdna_v8.hpp), `209`-line `step_stream()`, `4,096 B = 1,024 float32`) adds strictly local symmetric multi-timescale synaptic eligibility traces `(E_f, E_s)` with DNA-learned decay rates (zero hardcoded delay constants, zero episodic buffers, zero state rewind), upgrades the automated anti-crutch gate from `7/7` to **`10/10` hardened checks** ([`tests/test_anti_crutch_v8.py`](tests/test_anti_crutch_v8.py) under `python3 -O`, including all-wire sensory+motor permutation equivariance, `6/6` negative mutation fixtures, `1×` STE grad verification, `< 1e-12 @ 50t / < 1e-10 @ 250t` C++/Torch FP64 parity, and live behavioral negative controls), and evaluates a **Scaffold-Removal `Pure-2-Cell` control arm (`-DSD8_PURE_2CELL=1`)** that deletes BOTH hardcoded `(1 - m)` consolidation and separate `G_omega`.

### A. Leak-Free Gate-3 Blind FP64 Audit (`Staged B → A`, `n = 3` unfiltered `S101/202/303`, `ddof = 1`, `120` lives/geom, `0` runtime `malloc`)

Per-life randomized action order, unit-norm distractors, forward-only gated external motor output, and **all 4 negative controls** ([3-Cell JSON](results/23_streamdna_v8_gate3/audit_v8_3cell_gate3.json), [Pure-2-Cell JSON](results/23_streamdna_v8_gate3/audit_v8_2cell_gate3.json)):

| Arm | Geometry | `1-Shot D=15` (`S303` peak) | `Reward Removed` | `Reward Shuffled` | `Reward Reversed` | `Gate Closed` | `D15` / `D36` Multi-Cue (`S303`) | `Active` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3-Cell** (`4,096 B`) | `L3_Std {20,64,64}` | **75.4 ± 28.4%** (`98.8%`) | 44.8 ± 13.6% | 45.4 ± 9.7% | **12.7 ± 12.8%** (`0.0%`) | **0.0%** | 31.5% / 29.8% (`36.9% / 30.0%`) | 54.9% |
| **3-Cell** (`4,096 B`) | `L3_Wide {20,128,128}` | **77.5 ± 21.7%** (`96.2%`) | 41.9 ± 16.8% | 45.2 ± 9.7% | **10.8 ± 8.9%** (`1.2%`) | **0.0%** | 30.4% / 29.6% (`36.2% / 30.6%`) | 57.0% |
| **3-Cell** (`4,096 B`) | `L4_Deep {20,64,64,64}` | **75.4 ± 28.4%** (`98.8%`) | 45.0 ± 13.3% | 45.4 ± 9.7% | **12.3 ± 12.5%** (`0.0%`) | **0.0%** | 31.7% / 29.4% (`35.6% / 31.2%`) | 48.4% |
| **Pure-2-Cell** (`-DSD8_PURE_2CELL=1`) | `L3_Std {20,64,64}` | **59.6 ± 32.1%** (`95.0%`) | 38.1 ± 18.1% | 40.0 ± 15.5% | **21.5 ± 25.7%** (`3.1%`) | **0.0%** | 25.4% / 26.9% (`26.2% / 31.9%`) | **31.6%** |
| **Pure-2-Cell** (`-DSD8_PURE_2CELL=1`) | `L3_Wide {20,128,128}` | **62.5 ± 23.3%** (`89.4%`) | 41.5 ± 9.0% | 44.6 ± 6.7% | **26.2 ± 20.7%** (`6.2%`) | **0.0%** | 26.2% / 24.4% (`23.8% / 28.1%`) | **37.5%** |
| **Pure-2-Cell** (`-DSD8_PURE_2CELL=1`) | `L4_Deep {20,64,64,64}` | **61.7 ± 28.7%** (`94.4%`) | 38.1 ± 18.0% | 40.6 ± 11.5% | **19.8 ± 25.7%** (`3.1%`) | **0.0%** | 25.4% / 28.1% (`22.5% / 30.6%`) | **45.4%** |

### B. Gate-1 Preservation Blind FP64 Audit (Zero-Prior CUDA PGPE, `n = 3`, `108` lives, `0` runtime `malloc`)

([3-Cell JSON](results/23_streamdna_v8_gate1/audit_v8_3cell_gate1.json), [Pure-2-Cell JSON](results/23_streamdna_v8_gate1/audit_v8_2cell_gate1.json)):
- **3-Cell**: Scales cleanly from `L3_Std` (`Vis_N = 84.7%`, `Voice = 79.6%`, `Seq = 83.3%`, `WM_Dist = 47.2%`) to `L3_Wide` (`Vis_N = 86.1%`, `Voice = 82.4%`, `Post-V = 83.3%`, `Seq = 87.2%`, `WM_Dist = 49.3%`) and **`L4_Deep`** (`Vis_N = 81.9%`, slashing `v7.1`'s `-13.9 pp` depth drop to `-2.8 pp`, while lifting **`L4_Deep WM_Dist` to `61.1%`**).
- **Pure-2-Cell**: Confirms 2-cell viability (`Seq = 92.4%`, `Voice = 65.7%`, **`3×` sparser activity `13.9–20.5%`**), while trailing 3-Cell on `Vision` (`51–61%`) and `WM_Dist` (`20–25%`) under single-stage cold-start evolution.

### C. Honest `v8.0` Scientific Boundaries (Directly Motivating `v9` Phylogenetic Scaling)
1. **Multi-Cue Distractor Overwrite Spectrum (`D = 3..36`)**: Although `v8.0` decisively breaks `v7.1`'s `D ≈ 1–2` wall on leak-free `1-Shot D=15` (`77.5%` mean / `98.8%` peak 3-Cell; `62.5%` mean / `95.0%` peak Pure-2-Cell with clean `-65 pp` / `-42 pp` reward-reversal inversion), the multi-cue 35-distractor overwrite spectrum `D ∈ {3, 8, 15, 24, 36}` sits at **`25–32%`** (`S303` peak `36.9%` vs `25%` chance), showing that passive scalar EMA traces still suffer cross-cue interference without selective addressing.
2. **Cold-Start Variance Without `(1 - m)`**: Removing hardcoded `(1 - m)` and `G_omega` in `Pure-2-Cell` succeeds cleanly on strong seeds (`S303: 95.0%` 1-shot, `92.4%` Gate-1 `Seq`), but exhibits higher single-stage cold-start seed variance (`±23–32 pp` on Gate-3; lower cold-start Gate-1 vision and `Read = 14–21%` without hardcoded `err_g *`), directly motivating progressive phylogenetic ecological scaling (`v9`).

---

## 6. Quickstart & Reproducibility

```bash
# 1. Run BOTH automated anti-crutch gates (v7.1 7/7 PASS & v8.0 10/10 PASS on 3-Cell + Pure-2-Cell):
python3 -O tests/test_anti_crutch.py
python3 -O tests/test_anti_crutch_v8.py

# 2. Reproduce v8.0 Gate-3 (full delay spectrum + all 4 negative controls) & Gate-1 FP64 blind audits:
CUDA_VISIBLE_DEVICES="" python3 demos/23_streamdna_v8_core/audit_v8_gate3.py --seeds 101 202 303 --lives 40
CUDA_VISIBLE_DEVICES="" python3 demos/23_streamdna_v8_core/audit_v8_gate3.py --seeds 101 202 303 --lives 40 --pure-2cell
CUDA_VISIBLE_DEVICES="" python3 demos/23_streamdna_v8_core/audit_v8_gate1.py --seeds 101 202 303 --lives 12

# 3. Reproduce v7.1 Gate-1 Grand Slam & 32x Zero-Retrain Deployment Scaling Sweep (D = 64 -> 2048):
python3 demos/19_streamdna_v7_gate1/audit_v7_gate1.py
CUDA_VISIBLE_DEVICES="" python3 demos/22_v71_deployment_scaling/run_deployment_scaling_sweep.py
```

---

## 7. Historical Archive (`v3.2 → v8.0`) & Repository Map

All earlier scaffolded milestones — including `v3.2` zero-text 16 kHz Mandarin voice control ([`media/demo_voice_puppy.gif`](media/demo_voice_puppy.gif)), `0 dB` silent visual flashcard reading ([`media/demo_visual_reading.gif`](media/demo_visual_reading.gif)), `v6.1` `1,664 B` all-7-capability unified organism (`demos/17_streamdna_v61_grand_unified/`), and the technical report ([`paper/streamdna_tech_report.pdf`](paper/streamdna_tech_report.pdf)) — are preserved alongside `v7.1` and documented chronologically in [`JOURNEY.md`](JOURNEY.md) and [`PRIORS_LEDGER.md`](PRIORS_LEDGER.md).

| Directory | Contents |
| :--- | :--- |
| [`core/streamdna_v7.hpp`](core/streamdna_v7.hpp) | Sealed zero-crutch `v7.1` (`2,560 B`) homogeneous stack (single flat arena, `0` runtime `malloc`) |
| [`core/streamdna_v8.hpp`](core/streamdna_v8.hpp) | Codex-audited `v8.0` (`4,096 B`) symmetric local eligibility-trace core (`3-Cell` + `-DSD8_PURE_2CELL=1`) |
| [`tests/test_anti_crutch.py`](tests/test_anti_crutch.py) | `v7.1` 7-check destructive anti-crutch, FP64 permutation-equivariance, snapshot parity & hygiene gate |
| [`tests/test_anti_crutch_v8.py`](tests/test_anti_crutch_v8.py) | `v8.0` 10-check hardened Bitter-Lesson gate (all-wire equivariance, 6/6 mutation fixtures, `<1e-10` 250t parity) |
| [`demos/19_streamdna_v7_gate1/`](demos/19_streamdna_v7_gate1/) | Gate-1 `280D` multimodal continual learning, silent reading & working-memory evolution + FP64 audit |
| [`demos/20_streamdna_v7_gate2/`](demos/20_streamdna_v7_gate2/) | Bit-exact PyTorch twin (`v7_torch_twin.py`), Staged `B → A` Gate-2 pipeline & Real 3D MuJoCo FP64 audit |
| [`demos/21_streamdna_v7_gate3/`](demos/21_streamdna_v7_gate3/) | Staged `B → A` Gate-3 long-delay attribution pipeline & FP64 delay-horizon audit |
| [`demos/22_v71_deployment_scaling/`](demos/22_v71_deployment_scaling/) | `32×` Zero-Retrain Ultra-Wide Deployment Scaling Sweep (`D = 64 → 2048`) & power-law analysis |
| [`demos/23_streamdna_v8_core/`](demos/23_streamdna_v8_core/) | `v8.0` PyTorch twin (`v8_torch_twin.py`), leak-free Gate-3 Staged `B → A` & Gate-1 CUDA PGPE + FP64 audits |
| [`results/19..23_*/`](results/) | Sealed `v7.1` (`2,560 B`) & `v8.0` (`4,096 B`) `.bin` champions, complete per-seed FP64 JSON audits & figures |
