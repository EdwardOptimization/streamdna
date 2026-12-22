# Demo 04 · Stage-2.5 Blade #1: Pure Zero-Crutch Evolved 160 B Mirror Cell Replaces Hand-Written NLMS

> **Core Bitter-Lesson Question**
> Can evolution invent its own strictly local bidirectional sensorimotor mirror learning rule **from scratch (`mu = 0.0`)**—replacing the hand-written NLMS dual mirror equations (`err = y - pred`, `x * err`, global `1 / (eps + ||x||^2)`) inside `core/unified_cortex.hpp` with **ZERO human crutches**—and drop straight into our real 3D MuJoCo silent-room reading puppy (**Demo 03**) with **ZERO re-evolution** of the `1,292 B` genome?

**Yes.** A **100% naked `4 → 8 → 1` bias-free SiLU cell (`40 float32 = 160 B`)**:

$$\Delta w = 0.45 \cdot \tanh\!\left(\sum_{h=1}^{8} v_h\,\text{SiLU}\!\left(a_h x_{\text{pre}} + b_h y_{\text{post}} + c_h \hat{y}_{\text{pred}} + d_h \tfrac{w}{4}\right)\right)$$

with **ZERO** `err = y - pred`, **ZERO** `x * err`, **ZERO** global `||x||^2`, **ZERO** presynaptic activity gate (`tanh(4|x|)`), **ZERO** algebraic subtraction trick (`raw(x,y,yp,w) - raw(x,0,0,0)`), and **ZERO** synthetic regularizers spontaneously invents:

1. **Widrow-Hoff's Delta Rule** (`y_post - y_pred` zero-crossing) & **four-quadrant bilinear Hebbian sign**;
2. **A red-descending robust M-estimator (Tukey/Huber saturation)** that bends back down on sensor outlier spikes (`|y| > 1.5`) instead of exploding linearly like NLMS;
3. **Exact zero-drift (`L(0,0,0,0) = 0.000e+00`)**, **emergent silent-axon retention (`silent_pre = 0.0006`)**, and **emergent zero cross-modal hallucination (`silent_post = 0.0001`)** purely from survival across 800-tick unrefreshed multi-modal silence.

![Demo 04: Stage-2.5 Blade #1 — Pure Zero-Crutch Evolved 160 B Synaptic Cell](../../media/fig4_stage25_mirror.png)

---

## Proof 1 · 6-Stress FP64 Blind Mirror Benchmark (`32` Random Bodies × `6` Stresses)

Compared apples-to-apples against the exact sealed `UnifiedCortex v3.2` NLMS equation (`fwd_lr = 0.401`, `dorsal_lr = 0.131`), **3 out of 3 independent zero-crutch `160 B` evolutionary seeds beat hand-written NLMS overall**, and `seed=303` beats NLMS on **all 6 out of 6 stresses simultaneously**:

| Method (`32` Blind FP64 Bodies per Stress) | Clean 8D | Clean 20D | 6% `±3.0` Spikes (12D) | Mid-Life Rewire (12D) | 16D Spikes+Rewire | 800t Unrefreshed Sparse 20D | **Overall Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hand-Written NLMS (`UnifiedCortex v3.2`) | `+0.801` | `+0.770` | **`-0.123`** *(explodes)* | `+0.774` | **`-0.088`** *(explodes)* | `+0.778` | `+0.485` |
| Pure Zero-Crutch `160 B` (`seed=101`) | `+0.831` | `+0.798` | `+0.251` | `+0.778` | `+0.178` | `+0.773` | **`+0.602`** |
| Pure Zero-Crutch `160 B` (`seed=202`) | `+0.835` | `+0.795` | **`+0.328`** (`+0.451`) | `+0.769` | **`+0.294`** (`+0.382`) | `+0.737` | **`+0.626`** |
| Pure Zero-Crutch `160 B` (`seed=303`) | **`+0.851`** | **`+0.814`** | `+0.170` | **`+0.781`** | `+0.121` | **`+0.791`** | **`+0.588`** |

---

## Proof 2 & 3 · Real 3D MuJoCo Demo 03 (`16` Blind Bodies, ZERO NLMS!)

1. **Zero-Re-Evolution Drop-In** (`champ_mirror_pure_seed303.bin`, `160 B`, sealed `1,292 B` cortex untouched): drives all 4 reading tasks (`Sit 43.8%`, `Run 62.5%`, **`Jump 100.0%`**, `Unseen Sit 37.5%`, `OOD 100%`, `u_think ≡ 0.0`).
2. **3-Stage Phylogenetic Single `1,452 B` Zero-NLMS Unified Genome** (`champ_joint_1452b_seed303.bin` = `323` cortex + `40` naked SiLU cell, all `363` floats unfrozen in Stage-3 co-adaptation, zero MuJoCo / Mandarin / flashcards in evolution): **BEATS hand-written NLMS (`90.6%` vs `81.2%` mean reading!)**:

| Blind `0 dB` Silent-Room Test (`16` Random 20-DoF Bodies) | Hand-Written NLMS | Drop-In `160 B` (0-Retrain) | **Single `1,452 B` Zero-NLMS (`seed=303`)** | Zero-NLMS System-1 Ablation |
|---|---:|---:|---:|---:|
| Direct Spoken `"坐下"` (Blank Board) | `100.0%` | `75.0%` | **`100.0%`** | `100.0%` |
| **0 dB · Sees `坐` → Silent Subvocal → 3D Sit** | `81.2%` | `43.8%` | **`100.0%`** (`16/16`!) | **`0.0%`** |
| **0 dB · Sees `跑` → Silent Subvocal → Zero-CPG Run** | `87.5%` | `62.5%` | **`75.0%`** | **`0.0%`** |
| **0 dB · Sees `跳` → Silent Subvocal → 4-Paw Jump** | `81.2%` | **`100.0%`** | **`87.5%`** | **`0.0%`** |
| **0 dB · Sees UNSEEN Tilted `坐` → 3D Sit** | `75.0%` | `37.5%` | **`100.0%`** (`16/16`!) | **`0.0%`** |
| **Mean All 4 Silent-Room Reading Tasks** | `81.2%` | `60.9%` | **`90.6%`** (`+9.4 pp` over NLMS!) | **`0.0%`** |
| **0 dB · Sees OOD `猫` → Honest Calm Silence** | `100.0%` | `100.0%` | **`100.0%`** (`u_think ≡ 0.0`) | `100.0%` |

> **Phylogenetic Discovery & Honest Seed Variance**: Simultaneously evolving all `363` floats from `mu = 0.0` stalled at the `+1.83` OOD saddle, and mutating the `160 B` synaptic cell at embryonic cortex LR (`0.14`) erased its bilinear basin (`d_phi = 1.30`). Mirroring biological Hox-gene conservation (**Stage 1**: evolve `160 B` cell from `mu = 0.0`; **Stage 2**: conserve synaptic core while `323`-float cortex emerges from `mu = 0.0`; **Stage 3**: unfreeze all `363` floats for joint co-adaptation) broke all `3/3` seeds (`+10.84 / +9.18 / +11.69`, `d_phi = 0.11–0.20`), with `seed=303` (`silent_pre = 0.0011, silent_post = 0.0005`) beating hand-written NLMS on both the 6-stress mirror suite (`+0.524` vs `+0.485`) and Demo 03 (`90.6%` vs `81.2%`). All 3 seeds are reported transparently in [`results/04_stage25_evolved_mirror/joint_1452b_summary.json`](../../results/04_stage25_evolved_mirror/joint_1452b_summary.json).

---

## Reproducing Locally

```bash
# Run both FP64 Proof 1 (32 blind bodies x 6 stresses x 3 seeds) and Proof 2 (16 blind 3D MuJoCo lives):
python3 demos/04_stage25_evolved_mirror/run_stage25_benchmark.py

# Regenerate Figure 4:
python3 demos/04_stage25_evolved_mirror/plot_stage25_figure.py
```
