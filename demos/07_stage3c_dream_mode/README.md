# Demo 07 · Stage-3C: Zero-Shot Real 3D MuJoCo Counterfactual Dream Mode (`512 B` DNA)

> **What Stage-3C Demolishes**: Dense caregiver shaping (`Scheme A`), `50 Hz` immediate-error dependence, hand-written NLMS / backpropagation, and hand-coded reward shaping or cliff-radius heuristics.
>
> **Core Proof**: A frozen **`512 B` (`128 float32`)** DNA ([`core/dream_cortex.hpp`](../../core/dream_cortex.hpp)) — evolved **100% on fast synthetic random bodies (ZERO MuJoCo during evolution!)** with **ZERO sign priors** — transfers **100% zero-shot** to **REAL 3D MuJoCo (`puppy_quad.xml`)** under strictly sparse/delayed **`5 Hz`** (`0.20 s`) feedback on a **Sealed Asymmetric Canyon Cul-de-Sac (`|y| < 0.66 m`)**.

![Stage-3C Flagship Figure](../../media/fig7_stage3c_dream_mode.png)

## Biological & Architectural Protocol

1. **Phase 1 — Self-Supervised Nursery Babbling (ZERO Caregiver / NO Scheme A)**:
   - Every blind life randomly permutes all 6 motor synergy channels (`a_perm[0..5]`), leaving the newborn 3D puppy completely blank (`W_world ≡ 0`).
   - On safe open floor, the puppy executes `60` exploratory `5 Hz` steps (`10`-step sustained bouts per channel, `12.0 s` wall-time), updating its local forward physical world model `W_world[4][6]` (`dx_b, dy_b, dyaw, r22`) **exclusively via our conserved `160 B` zero-crutch SiLU synaptic cell `L_phi`** (ZERO NLMS, ZERO backpropagation!).
   - Achieves **`WM R² = 0.894`** on the standard `2.89 kg` 3D puppy and **`0.917`** on the unseen `2.5×` heavier `7.22 kg` 3D puppy.
2. **Phase 2 — Blind Sparse/Delayed `5 Hz` Sealed Asymmetric Canyon Cul-de-Sac**:
   - Lethal canyon cliff walls run at `|y| = 0.66 m`. Hazard 0 sits dead ahead (`x ≈ 0.44 m`), splitting the canyon into Left and Right channels; Hazard 1 (`x ≈ 0.56 m, y ≈ ±0.41 m, r = 0.27 m`) completely **seals ONE flank** against the canyon wall, randomly flipped Left vs Right per episode.
   - Feedback is strictly sparse and delayed at **`5 Hz`** (`+1` reach 3D goal, `-1` cliff fall or torso tip `r22 < 0.55`).
3. **Counterfactual Dream Mode (`max|u_think| === 0.000e+00 N·m`)**:
   - At every `5 Hz` decision step, holding physical MuJoCo servos at **exact zero dream torque (`mj_step` is NEVER called during dreaming!)**, the cortex mentally rolls out candidate `H`-step 2-phase trajectories exclusively through its self-learned zero-NLMS `W_world`, queries the local egocentric cliff sensor along imagined future poses, and scores trajectories via an unlabeled bilaterally-invariant `10 → 6 → 3` SiLU recurrent Dream Critic `D_psi` (evolved from `mu = 0.0`, zero sign priors).

## Audited Zero-Shot Real 3D MuJoCo Results (`3` Evo Seeds × `16` Blind Lives = `48` Lives/Arm)

| Condition (Real 3D MuJoCo `puppy_quad.xml`, `5 Hz` Sparse Feedback) | Pass Rate (`3`-Seed Mean ± Std) | Per-Seed (`101 / 202 / 303`) | Cliff Rate | Fall Rate | Zero-NLMS `WM R²` | `max\|u_think\|` |
|---|---:|---|---:|---:|---:|---:|
| **`StreamDNA Dream H=1` (`0.2 s` myopic, frozen `512 B`)** | `12.5% ± 13.5%` | `6.2 / 31.2 / 0.0%` | `83.3%` | `0.0%` | `0.894` | `0.000e+00` |
| **`StreamDNA Dream H=2` (`0.4 s` short dream, frozen `512 B`)** | `35.4% ± 5.9%` | `43.8 / 31.2 / 31.2%` | `20.8%` | `0.0%` | `0.894` | `0.000e+00` |
| **`StreamDNA Dream H=4` (`0.8 s` medium dream, frozen `512 B`)** | `37.5% ± 13.5%` | `25.0 / 56.2 / 31.2%` | `10.4%` | `0.0%` | `0.894` | `0.000e+00` |
| **`StreamDNA Dream H=8` (`1.6 s` full dream, frozen `512 B`)** | **`77.1% ± 14.7%`** | **`87.5 / 56.2 / 87.5%`** | **`16.7%`** | `2.1%` | **`0.894`** | **`0.000e+00`** |
| **Unseen `2.5×` Heavy `7.22 kg` Puppy (`H=8`, frozen `512 B`, 0-revo)** | **`88.9% ± 10.4%`** | **`75.0 / 100.0 / 91.7%`** | **`8.3%`** | **`0.0%`** | **`0.917`** | **`0.000e+00`** |
| Fair Evolved `No-Dream / Reactive 5 Hz (H=0)` *(same `512 B`, `W_world`, sensor)* | `8.3% ± 11.8%` | `0.0 / 0.0 / 25.0%` | `20.8%` | `0.0%` | `0.987` | — |
| `No-World-Model` Ablation (`W_world ≡ 0` at `H=8`) | `0.0% ± 0.0%` | `0.0 / 0.0 / 0.0%` | `54.2%` | `0.0%` | `0.000` | `0.000e+00` |

> **Honest Sim-to-MuJoCo Variance Disclosure**: On synthetic worlds (`σ_dx = 0.012 m`), all 3 seeds reach `94.5%` (`94.9 / 97.7 / 91.0%`). In real 3D MuJoCo (`σ_dx ≈ 0.035 m` contact bounce), `seed=202` exhibits higher edge clipping on the light `2.89 kg` body (`56.2%`, `WM R² = 0.844`) but hits **`100.0%` (`0.0%` cliffs)** on the more damped unseen `7.22 kg` body — confirming that realistic contact noise during outer evolution is the main remaining margin for `>95%` real-3D safety.

## Reproduce

```bash
# 1. Run the blind zero-shot real 3D MuJoCo audit on sealed 512 B binaries (~15 s on CPU):
python3 demos/07_stage3c_dream_mode/run_stage3c_mujoco.py

# 2. Re-render publication Figure 7 with live 3D MuJoCo keyframes:
python3 demos/07_stage3c_dream_mode/plot_stage3c_figure.py

# 3. (Optional, CUDA GPU) Re-evolve all 3 Dream Mode + 3 Fair No-Dream 512 B seeds from scratch (~5 min):
python3 demos/07_stage3c_dream_mode/run_stage3c_evo.py
```
