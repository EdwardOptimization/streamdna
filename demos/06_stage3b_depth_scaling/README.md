# Demo 06 · Stage-3B: Backprop-Free Depth Scaling Law on Raw Pixels (`768 B` DNA)

> **What This Demo Demolishes (The Bitter Lesson — Stage-3B)**
> - **ZERO hand-crafted 12D V1 oriented-edge / STRF frontends** → feeds **RAW `12×12×4` (`576`-dim) noisy, occluded, randomly orthogonally rotated 4D pixel images** directly into stacked cortical sheets!
> - **ZERO backpropagation, ZERO autograd, ZERO weight transport**
> - **ZERO CNN task-weight sharing across pixels** → every pixel column `(y, x)` owns its own local blank `4×4` sensory synapses `W_sens(y, x)` learned strictly locally in childhood via our pure zero-crutch evolved `160 B` SiLU synaptic cell `L_phi` (ZERO NLMS!).
> - **ZERO hand-coded path tracing or contour integration** → ONE unlabeled `13 → 8 → 4` SiLU local cortical microcircuit `F_psi` (evolved from `mu = 0.0` with ZERO sign priors, total immutable DNA = **`768 B = 192 float32`**) is evolved ONLY at `L = 5, 6` on short/medium paths (`d = 2..6`), then **FROZEN completely (ZERO retraining!)** and stacked to **`L = 1 → 2 → 4 → 6 → 8 → 12`** on **UNSEEN longer paths (`d = 8..11`)**!

![Stage-3B Flagship Figure](../../media/fig6_stage3b_depth_scaling.png)

---

## 1. Architecture: Stackable 2D Retinotopic `StreamBlock2D` ([`core/stream_block_2d.hpp`](../../core/stream_block_2d.hpp))

1. **Per-Pixel Local Sensory Plasticity (`W_sens[12][12][4][4]`, ZERO Weight Sharing, ZERO NLMS)**:
   Each blind world draws a brand-new random `4×4` orthogonal 4D spectrum `Q4` (Path, Start Cue A, Target Cue B, Distractor Clutter — zero fixed colors!). During childhood calibration, every pixel column adapts its own `4×4` synapses using **only** our conserved `160 B` naked SiLU cell `L_phi` from Stage-2.5.
2. **Stacked `L` Identical Unlabeled Cortical Sheets (`768 B` Frozen DNA)**:
   Every layer $\ell = 1 \dots L$ applies the exact same unlabeled `13 → 8 → 4` SiLU microcircuit $F_\psi$ to 12 strictly local inputs (`h_self[4]`, isotropic 4-neighbor dendritic pool `h_nbr[4]`, bottom-up thalamic `s0[4]`, plus bias `1.0`), with a single clean cortical residual `h_next = tanh(step_scale * ((gamma_res + skip_self) * h_self + skip_nbr * h_nbr + W2 * SiLU(W1 * obs)))`.
3. **Few-Shot Local Linear Readout (ZERO Backprop)**:
   Only 9 pooled top-layer features (`max_pool(4) + mean_pool(4) + bias`) feed a 1-layer local online delta readout evaluated at **4-shot** (sample efficiency: just 2 positive + 2 negative scenes!) and **16-shot**.

---

## 2. Audited FP64 Zero-Retrain Depth Scaling Results (`3` Evo Seeds × `32` Blind Worlds = `96` Lives)

*Evolved ONLY at `L = 5, 6` on `d = 2..6`, then FROZEN (`768 B`) and tested zero-retrain across `L = 1..12` on `32` blind randomly-rotated noisy (`sigma=0.16`) + `8%`-occluded raw-pixel worlds:*

| Depth `L` *(Frozen `768 B` DNA, 0-Retrain)* | 4-Shot Sample Eff. | Seen (`d=3..6`) | **UNSEEN Long (`d=8..11`)** | `seed=101` Long | `seed=202` Long | `seed=303` Long | Ablation: `No-Skip` Long |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L = 1` | `52.1%` | `50.0%` | `50.0%` | `50.0%` | `50.0%` | `50.0%` | `50.2%` |
| `L = 2` | `65.5%` | `57.9%` | `50.0%` | `50.0%` | `50.0%` | `50.0%` | `53.9%` |
| `L = 4` | `90.6%` | `83.9%` | `52.5%` | `50.5%` | `56.4%` | `50.5%` | `62.2%` |
| `L = 6` *(evolved depth)* | **`93.3%`** | **`90.1%`** | `59.4%` | `60.9%` | `56.8%` | `60.5%` | `66.9%` *(stalls here!)* |
| `L = 8` *(zero-retrain extrapolation!)* | `93.0%` | `89.9%` | **`75.6%`** | **`86.3%`** | `56.8%` | **`83.6%`** | `67.0%` *(0 gain)* |
| **`L = 12` *(2× zero-retrain extrapolation!)*** | **`93.0%`** | **`89.8%`** | **`80.8%`** | **`93.2%`** | `56.8%` | **`92.4%`** | `66.8%` *(0 gain)* |

### Causal Ablation Breakdown at `L = 12`

| Method (`32` Blind Randomly-Rotated Raw-Pixel Worlds) | 4-Shot | Seen (`d=3..6`) | **UNSEEN Long (`d=8..11`)** |
|---|---:|---:|---:|
| **`Stage-3B StreamBlock2D` (`L=12`, Frozen `768 B`, 3-seed mean)** | **`93.0%`** | **`89.8%`** | **`80.8%`** *(2/3 seeds `92.4–93.2%`)* |
| Ablation 1: `No-Residual / No-Skip` (`L=12`, pure feedforward chain) | `91.0%` | `91.4%` | `66.8%` *(flatlines past `L=6`)* |
| Ablation 2: `Flat Global L=1` (`4×` wider, `512` hidden neurons on raw 576px) | `53.7%` | `48.8%` | **`52.6%`** (`-28.2 pp`) |
| Ablation 3: `No-Local-Plasticity` (`L=12`, frozen random `W_sens`) | `50.1%` | `50.0%` | **`49.3%`** (`-31.5 pp`) |
| Ablation 4: `Untrained Random Stack` (`L=12`, random `F_psi`) | `50.6%` | `50.3%` | **`50.8%`** (`-30.0 pp`) |

> **Honest Seed Variance Disclosure**: All `3/3` independent seeds are reported without cherry-picking. `seed=101` (`93.2%`) and `seed=303` (`92.4%`) discover clean recursive contour-propagation fixed points that extrapolate monotonically to `L=12` (`+32 pp` past evolved `L=6`), while `seed=202` settles in a shorter-range `d=2..4` local basin (`76.3%` Seen, `56.8%` Long). Even including `seed=202`, the 3-seed mean shows a **`+40.9 pp`** 4-shot gain, **`+30.8 pp`** zero-retrain long-path gain (`L=1→12`), and **`+14.0 pp` to `+31.5 pp`** advantage over every ablation.

---

## 3. Reproduce Locally (CPU FP64, ~3.5 seconds)

```bash
python3 demos/06_stage3b_depth_scaling/run_stage3b_benchmark.py
python3 demos/06_stage3b_depth_scaling/plot_stage3b_figure.py
```
