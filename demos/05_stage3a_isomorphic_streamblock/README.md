# Demo 05 · Stage-3A: Universal Isomorphic `StreamBlock` (`512 B` DNA)

> **What This Demo Demolishes (The Bitter Lesson — Stage-3A)**
> - **ZERO Gaussian RBF prototype columns**
> - **ZERO 8-bit octant spatial hash & ZERO hand-written `cleanup_manifold`**
> - **ZERO hand-split cortical regions** (NO `SlowIsoSheet`, NO `l1_col / l1_shp / l1_aud` modality slots)
> - **ZERO hand-written NLMS** (local predictive coding `W_pred` is updated exclusively by our pure zero-crutch evolved `160 B` naked SiLU cell `L_phi`)
> - **ZERO sign priors** on morphogen timescale or projection gradients — independent seeds spontaneously break symmetry into **exact left/right mirror-image cortical orientations**!

![Stage-3A Flagship Figure](../../media/fig5_stage3a_streamblock.png)

---

## 1. Biological Architecture: ONE Stackable Isomorphic Cortical Sheet ([`core/stream_block.hpp`](../../core/stream_block.hpp))

All computation runs inside **one** regular, GPU-friendly dot-product cortical sheet `StreamBlock<D_IN, MAX_N>` governed by `128 float32` (`512 B`) immutable DNA:

1. **Continuous Morphogen Gradients along Anatomical Coordinate $c_i \in [0, 1]$ (ZERO Sign Prior)**:
   $$\alpha(c_i) = \text{clip}\!\left(\sigma(a_0 + a_1 c_i + a_2 c_i^2),\; 0.0015,\; 0.98\right)$$
   alongside continuous embryonic motor/striatal projection envelopes $m_{\text{out}}(c_i)$ and $m_{\text{crit}}(c_i)$ (Murray et al., *Nature Neurosci.* 2014; cortical Emx2/Pax6 gradients).
2. **Facilitating SST Martinotti Interneuron Divisive Input Shunting**:
   $$b_{\text{eff}}(i) = \frac{\beta_{\text{in}}}{1 + g_{\text{shunt}}\, s_{\text{SST}}(i)}, \qquad s_{\text{SST}}(i) \leftarrow 0.8\,s_{\text{SST}}(i) + 0.2\,\bar{|v|}_{\text{loc}}(i)$$
   An empty sheet accepts fresh cues at full amplitude; once a slow dendritic plateau forms, local facilitating SST shunting protects working memory across `3.0s–4.5s` of complete silence **and** across rapid 4-object streams, while the fast sensory pole clears completely within `160 ms` (8 ticks).
3. **Local PV Interneuron Divisive Competition (Dot-Product, Zero RBF)**:
   Local 1D Gaussian neighborhood pooling scales proportionally with width `N`, preserving zero-retrain width invariance (`N = 32 → 64 → 128`).
4. **Rao-Ballard Local Predictive Coding (`W_pred` via Evolved `160 B` SiLU Cell) + Unlabeled Loop/Motor Gate $M_\psi$**:
   Local predictive residual $e = x - W_{\text{pred}}(h \odot m_{\text{out}})$ feeds normalized surprise $\|e\|/\|x\|$ into $M_\psi$, enabling `99.5%` open-set OOD silence **with zero RBF columns** while also supplying the stackable residual interface for Stage-3B depth scaling.

---

## 2. Hard Falsification Task & 2-Stage Phylogenetic Evolution

Each born-blank life lives inside a **brand-new randomly orthogonally rotated 24D world** (random 24×24 Householder orthogonal basis `Q`, random 6-way action permutation — zero fixed modality channels):
- **Phase 1 (Childhood)**: Local predictive coding + direct reflex imprinting on isolated colors and shapes.
- **Phase 2 (Sparse Delayed-Silence Rule Learning)**: Rule cue (`ctx_0` or `ctx_1`) → **`3.0s` (150 ticks) of complete silence** → composite `(Color, Shape)` object → **ONLY sparse `+1 / -1` scalar outcome** on the Basal Ganglia 3-factor critic (zero dense demo).
- **Blind Audit (`plastic = False`, 32 blind randomly rotated 24D worlds × 3 independent evo seeds = 96 lives)**:
  1. **`3.0s` Silence + 4-Object Rapid Stream** (`Obj 1 → 160ms → Obj 2 → 160ms → Obj 3 → 160ms → Obj 4`, no reset!)
  2. **UNSEEN `4.5s` (225t) Longer Silence + 4-Object Rapid Stream**
  3. **UNSEEN Zero-Shot `(Color, Shape)` Compositional 3-Object Stream** (3 held-out pairs never seen together during childhood or Phase 2!)
  4. **Unseen Orthogonal OOD Silence** (`max|u| < 0.08`)
- **2-Stage Biological Phylogeny (`run_stage3a_evo.py`)**: Conserves our naturally-evolved zero-crutch `160 B` synaptic organelle (`champ_mirror_pure_seed303.bin` from Stage-2.5) during Stage-1 emergence (131k zero-mean symmetric Cambrian founder screen + top-25% elite PGPE), then unfreezes **all `128` floats (`512 B`)** under lethal-OOD ecological survival pressure for joint co-adaptation. Both `Isomorphic` and `FlatTau` (`alpha_1 = alpha_2 = 0`) receive the exact same protocol, seeds, and budget.

---

## 3. Audited FP64 Results (`3` Evo Seeds × `32` Blind Worlds = `96` Lives)

| Method (`N = 64` neurons, `512 B` DNA) | 3.0s 4-Obj Stream | UNSEEN 4.5s Stream | UNSEEN `(Color, Shape)` | OOD Silence (0-RBF) | Silent Hops (`u_think ≡ 0.0`) | Emergent $\tau_{\max}/\tau_{\min}$ |
|---|---:|---:|---:|---:|---:|---:|
| **Isomorphic `seed=101`** *(mirror: slow-left → fast-right!)* | **`90.4%`** | **`87.7%`** | **`90.1%`** | **`100.0%`** | `0.46` (`0.0e+00`) | **`652.9×`** (`20→13333 ms`) |
| **Isomorphic `seed=202`** *(fast-left → slow-right)* | **`92.4%`** | **`90.8%`** | **`93.7%`** | **`100.0%`** | `0.53` (`0.0e+00`) | **`652.9×`** (`20→13333 ms`) |
| **Isomorphic `seed=303`** *(fast-left → slow-right)* | **`91.2%`** | **`88.7%`** | **`88.5%`** | **`98.4%`** | `0.51` (`0.0e+00`) | **`652.9×`** (`20→13333 ms`) |
| **3-Seed Mean: Stage-3A Isomorphic `StreamBlock`** | **`91.3%`** | **`89.1%`** | **`90.8%`** | **`99.5%`** | **`0.50` (`0.0e+00`)** | **`652.9×`** |
| Fair Ablation: `FlatTau` (no morphogen $\tau(c)$ slope) | `50.0%` | `50.0%` | `50.0%` | `100.0%` | `0.00` | `1.0×` |
| Fair Ablation: `System-1` Open-Loop (no silent critique) | `49.8%` | `49.8%` | `49.5%` | `99.5%` | `0.00` | `652.9×` |

### Zero-Retrain Width Scaling on Frozen `512 B` DNA (`seed=202`, `32` Blind Worlds)

| Sheet Width `N` (Exact Same Frozen `512 B` DNA) | 3.0s 4-Obj Stream | UNSEEN 4.5s Stream | UNSEEN `(Color, Shape)` | Predictive Coding $R^2$ |
|---|---:|---:|---:|---:|
| `N = 32` neurons | `83.8%` | `82.4%` | `80.2%` | `0.525` |
| `N = 64` neurons *(evolved width)* | `92.4%` | `90.8%` | `93.7%` | `0.620` |
| **`N = 128` neurons *(2× zero-retrain!)*** | **`98.4%`** | **`98.4%`** | **`97.9%`** | **`0.647`** |

---

## 4. Reproduce Locally (CPU FP64, ~2 seconds)

```bash
python3 demos/05_stage3a_isomorphic_streamblock/run_stage3a_benchmark.py
python3 demos/05_stage3a_isomorphic_streamblock/plot_stage3a_figure.py
```
