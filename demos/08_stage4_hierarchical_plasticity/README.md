# Demo 08 · Stage-4: Pure Bitter-Lesson Distributed Multi-Layer Online-Plastic Predictive Cortex (`256 B` DNA)

> **Direct Response to the Stage-3B Review Critique**: Stage-3B (`StreamBlock2D`, `768 B`) proved a backprop-free Depth Scaling Law on raw pixels, but its upper layers shared **frozen** NCA weights (`F_psi`), meaning middle layers could not grow *new* online intermediate abstractions ("Strokes → Parts → Objects") within a single lifetime.
>
> **Stage-4 (`core/stream_hierarchy.hpp`, `256 B = 64 float32`)** replaces frozen weight-sharing with **true multi-layer online-plastic hierarchical predictive coding** — strictly obeying **Option A** (zero spatial weight sharing across retinotopic columns, zero weight transport between $W_{\text{bu}}^{(\ell)}$ and $W_{\text{td}}^{(\ell)}$) and **zero Bitter-Lesson crutches**.

![Stage-4 Flagship Figure](../../media/fig8_stage4_hierarchical_plasticity.png)

---

## 1. Pure Bitter-Lesson Architecture (`256 B` DNA, 4 Pure Equations)

Every design choice in [`core/stream_hierarchy.hpp`](../../core/stream_hierarchy.hpp) was audited against The Bitter Lesson:

- **ZERO phase/mode switches (`if(recruit_novel)`)**: Only continuous local surprise × myelin homeostasis (`1 - m_prot * myelin`) running identically on every tick of life.
- **ZERO task-aligned receptive fields**: `50% / 66%` overlapping retinotopic columns (`25` `4×4` stride-2 L1 columns → `9` `2×2` stride-1 L2 columns → `1` global L3 sheet on `12×12×4` pixels; zero border alignment to `3×3` strokes or `6×6` parts!).
- **ZERO spatial weight sharing (Option A) & ZERO weight transport**: Every column owns its own independent blank feedforward ($W_{\text{bu}}$) and feedback ($W_{\text{td}}$) synapses initialized to `0.0`. Both are updated purely by the exact same local `160 B` (`40`-float) SiLU cell $L_\phi$ driven by the local residual — spontaneously aligning $W_{\text{bu}} \to W_{\text{td}}^T$ without ever transposing a matrix!
- **ZERO `x_prec` / `td_conf` sigmoid patches & ZERO `||x||` normalization**: Replaced by a single smooth self-gating residual $e = x - \frac{\|x\|}{\varepsilon + \|x\|} W_{\text{td}} h$, giving exact Rao-Ballard explaining-away on visible patches while naturally preventing self-cancellation on missing/occluded patches.
- **ZERO depth-specific choreography**: One uniform `T`-tick parallel recurrent loop valid for ANY depth `L`, with true distributed multi-neuron PV lateral competition (`active_frac = 7.1%` at `L=3`, NOT 1-hot lookup!).

---

## 2. Adversarial Compositional Double-XOR Benchmark

Each blind lifetime spawns a brand-new randomly orthogonally rotated `4D` pixel world (`12×12×4`) where:
1. **Strokes (`S`)** live on `3×3` motifs (`4` patterns),
2. **Parts (`P`)** are non-linear **XOR** combinations of 4 strokes on `6×6` quadrants (impossible for any single linear stroke detector to decode without nonlinear part composition),
3. **Objects (`O0..O7`)** are non-linear **XOR** combinations of 4 parts across the `12×12` canvas (`O0..O5` learned in Phase 1A with **ZERO labels**; `O6..O7` introduced as **3-shot novel XOR objects** in Phase 1B).

---

## 3. Audited Blind FP64 Results (`3` Evo Seeds × `32` Blind Worlds = `96` Lives/Arm)

| Arm (`3` Independent Seeds × `32` Blind Rotated `12×12×4` Worlds) | Base Retain (`O0–O5`) | 3-Shot Novel XOR (`O6–O7`) | 25% Whole-Quad Occlusion | Occluded `6×6` Pixel $R^2$ | Active Frac |
|---|---:|---:|---:|---:|---:|
| **`Stage-4 L = 1`** (`25` overlapping plastic cols, frozen `256 B`) | `18.7% ± 0.4%` | `18.6% ± 1.9%` | `17.5% ± 0.1%` | `+0.031` | `35.2%` |
| **`Stage-4 L = 2`** (`+9` overlapping plastic cols, frozen `256 B`) | `62.7% ± 1.6%` | **`86.1% ± 0.9%`** | `63.0% ± 1.0%` | `+0.653` | `11.6%` |
| **`Stage-4 L = 3` (Full Bidirectional PC, Frozen `256 B` DNA)** | **`77.1% ± 2.1%`** | **`85.1% ± 2.7%`** | **`73.6% ± 1.1%`** | **`+0.768 ± 0.005`** | `7.1%` |
| **Head-to-Head: Sealed `Stage-3B Frozen NCA` (`L=12`, `768 B`)** | **`16.7%`** (`-60.4 pp`) | **`0.0%`** (`-85.1 pp`) | **`12.5%`** (`-61.1 pp`) | **`0.000`** | `100%` |
| Causal Ablation: `Frozen-L2` (middle layer frozen) | `76.6%` | **`47.9%`** (`-37.2 pp`) | **`55.9%`** (`-17.7 pp`) | **`+0.031`** (`-0.737`) | `7.3%` |
| Causal Ablation: `No-TopDown` ($\beta_{\text{td}} \equiv 0$) | `71.8%` | `86.1%` | **`50.3%`** (`-23.3 pp`) | **`+0.031`** (`-0.737`) | `6.2%` |
| Causal Ablation: `Flat Wide L=1` (`4×` wider, `96h` global) | **`51.3%`** (`-25.8 pp`) | `68.9%` (`-16.2 pp`) | **`32.6%`** (`-41.0 pp`) | **`+0.028`** (`-0.740`) | `6.3%` |
| Causal Ablation: `No-Plasticity` (all synapses frozen) | `13.7%` | `27.3%` | `15.9%` | `0.000` | `6.1%` |

**Emergent Black-Box `3 × 3` Layer Selectivity Matrix (ZERO labels during Phase 1A!)**:
- **L1 (`25` cols)**: Stroke **`82.9%`**, Part `82.9%`, Object `34.4%`
- **L2 (`9` cols)**: Stroke `89.1%`, **XOR-Part `89.1%`** (drops to `68.3%` when L2 is frozen!), Object `70.9%`
- **L3 (`global`)**: Stroke `91.7%`, Part `91.6%`, **XOR-Object `88.7%`**

---

## 4. Reproducing the Audit & Figure

```bash
# Run full 3-seed × 32-world native C++17 FP64 blind audit (~8s on CPU):
python3 demos/08_stage4_hierarchical_plasticity/run_stage4_benchmark.py

# Regenerate Figure 8 (media/fig8_stage4_hierarchical_plasticity.png):
python3 demos/08_stage4_hierarchical_plasticity/plot_stage4_figure.py
```
