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

## Proof 2 · Zero-Re-Evolution Drop-In on Real 3D MuJoCo Demo 03 (`16` Blind Bodies, ZERO NLMS!)

Dropping `champ_mirror_pure_seed303.bin` (`160 B`) directly into `UnifiedCortex<20, 32>`—removing **every line of NLMS** with **zero re-evolution** of the sealed `1,292 B` genome—produces real `0 dB` silent-room 3D flashcard reading across all four tasks:

| Blind `0 dB` Silent-Room Test (`16` Random 20-DoF Bodies) | Hand-Written NLMS | **Stage-2.5 Zero-NLMS Pure `160 B` (`seed=303`)** | Zero-NLMS System-1 Ablation (No Loop) |
|---|---:|---:|---:|
| Direct Spoken `"坐下"` (Blank Board) | `100.0%` | `75.0%` | `75.0%` |
| **0 dB · Sees `坐` → Silent Subvocal → 3D Sit** | `81.2%` | **`43.8%`** (`u_think ≡ 0.0`) | **`0.0%`** |
| **0 dB · Sees `跑` → Silent Subvocal → Zero-CPG Run** | `87.5%` | **`62.5%`** (`u_think ≡ 0.0`) | **`0.0%`** |
| **0 dB · Sees `跳` → Silent Subvocal → 4-Paw Jump** | `81.2%` | **`100.0%`** (`16/16`!) | **`0.0%`** |
| **0 dB · Sees UNSEEN Tilted `坐` → 3D Sit** | `75.0%` | **`37.5%`** (`u_think ≡ 0.0`) | **`0.0%`** |
| **0 dB · Sees OOD `猫` → Honest Calm Silence** | `100.0%` | **`100.0%`** | `100.0%` |

> **Honest Seed-Variance Note**: Without co-evolving the `1,292 B` cortex alongside the `160 B` cell, zero-re-evolution drop-in into the 32D Demo 03 pipeline is sensitive to how close the evolved cell's silent decay sits to zero (`seed=303` evolved `silent_pre = 0.0006, silent_post = 0.0001` and drives all 4 reading tasks including `100%` Read-Jump; `seed=101` (`silent_pre = 0.0061`) reaches `43.8%` Read-Jump; `seed=202` (`silent_pre = 0.0020`) reaches `18.8%` Read-Sit). All 3 seeds are reported transparently in [`results/04_stage25_evolved_mirror/summary.json`](../../results/04_stage25_evolved_mirror/summary.json).

---

## Reproducing Locally

```bash
# Run both FP64 Proof 1 (32 blind bodies x 6 stresses x 3 seeds) and Proof 2 (16 blind 3D MuJoCo lives):
python3 demos/04_stage25_evolved_mirror/run_stage25_benchmark.py

# Regenerate Figure 4:
python3 demos/04_stage25_evolved_mirror/plot_stage25_figure.py
```
