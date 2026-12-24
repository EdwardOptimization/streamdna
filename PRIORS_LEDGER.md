# Honest Description-Length & Inductive-Bias Ledger

> **Why this file exists**
> Claiming "a 1.29 KB brain" without disclosing the fixed dynamical interpreter that runs those bytes is scientifically dishonest. Every bit of evolved DNA and every structural primitive in `core/unified_cortex.hpp` (`v3.2`, Stage 2) is itemized here.

---

## 1. Evolved Digital DNA (`1,292 bytes` = `323 × float32`, Stage-2 Unlabeled Residual Cortex `v3.2`)

All 323 scalars are evolved jointly from `mu = 0.0` via Four-Pillar Bilevel PGPE-ClipUp with **zero pre-loaded base, zero frozen genes, zero external mode switches, zero `if(listen)/if(think)/if(OOD)/if(backtrack)` branches, and zero human-named cognitive control modules**:

| Gene Indices | Count | Bytes (FP32) | Role in `core/unified_cortex.hpp` |
|---|---:|---:|---|
| `0..55` | 56 | 224 B | **Unlabeled** odd recurrent local plasticity cell (`b[0..59]`, skipping `52..55`), adaptive exploration & biological time constants |
| `56..67` | 12 | 48 B | Local 2-state E/I microcolumn recurrent weights (`W[2][2]`, `U[2][3]`, `alpha[2]`) |
| `68..92` | 25 | 100 B | Minimal physical time/gain/mirror scalars (`lr_V`, `gamma_V`, `eps0`, `theta_grow`, `myelin_rate`, `loop_inhib`, `inner_gain`, `fwd_lr`, `vel_damp`, `beta_scale`, `bt_inhib_gain`, `bt_pain_lr`, `inhib_decay`, `bt_ctx_gain`, `babble_supp`, `dorsal_lr/gain/decay`, `consol_lr`, `echo_in`, `motor_gain`, `babble_amp`, `col_out_gain`, `cleanup_sharp`, `tau_env`) |
| `93..322` | 230 | 920 B | **Unlabeled homogeneous residual micro-circuit $M_\theta$ (`9 → 12 → 5 + linear skip`)**: replaces ALL human-named `bg_go`, `bg_loop`, `myelin_thresh`, `bt_slope`, and `cur_w_*` curiosity formulas — evolution self-organizes functional roles across 5 physical channels (`mental loop`, `motor thalamus`, `lateral inhibition`, `consolidation protection`, `epistemic salience`) |
| **Total** | **323** | **1,292 B** | **Complete Stage-2 unlabeled developmental & plasticity genome ($O(1)$ vs body DoF & cortex cap)** |

---

## 2. Fixed Structural Primitives in the Substrate (`core/unified_cortex.hpp` v3.2)

The following biological/geometric inductive biases are **built into the substrate interpreter** and are **NOT** counted inside the 1,292 bytes:

1. **Canonical permutation-equivariant pooling**: Sorting actuator responses, exploration states, and forward-model inner products guarantees exact channel-order invariance (`<= 8.6e-16` in FP64) without anatomical indices.
2. **Smooth odd & thresholded nonlinearities**: `soft(x) = x / sqrt(1 + x^2)`, `gate(x) = 0.5 + 0.5 tanh(x)`, `relu_tanh(x) = max(0, tanh(x))`, and `symlog(x) = sign(x) log(1 + |x|)`.
3. **Homeostatic self-centering, proprioceptive gait envelope & balanced `SparseCortex` O(1) octant hashing**: Local running mean `obs_mean[j]` centers sensory streams around `0.0`; `body_slow` (`tau_env`) filters periodic gait ripples before routing; an 8-bit zero-centered octant hash populates `256/256` buckets uniformly (`8.9–18.5 μs` CPU FP64 at `4,096` columns).
4. **Coarse-to-fine multi-scale bandwidth**: Newly recruited columns sharpen smoothly as `initial * (1 + beta_scale * log1p(k))`, eliminating any privileged hardcoded trunk slot.
5. **Divisive-normalized cortical associative cleanup**: Quadratic angular attraction `exp(-cleanup_sharp * (1 - cos)^2)` with semi-saturation `nr = sqrt(||rx||^2 + 0.05)` gives gain/volume-invariant mental recall without amplifying zero OOD noise.
6. **Causally exact local NLMS dual sensorimotor mirror `(prev_u[t-1] → obs_raw[t])` + plastic spinal reflexes**: Spontaneous free-play motor babbling inside `step()` and active imitation continuously update `dorsal_W` and `fwd_W` weighted by smooth velocity stability `exp(-vel_damp * vel2 / n_act)` with anti-latching `target_u = echo_drive * g.motor_gain * u_dorsal`, while plastic `c.prop` and `c.body_syn[D_BODY]` spinal weights adapt locally via `g.change()` with zero external labels and zero external calls.
7. **Multiplicative ATP metabolic accounting**: Active firing (`col`) + synaptic remodeling (`40 * remodel`) + exploratory torque/dither (`12 * dither`), fed only to the **outer** evolutionary fitness denominator.

---

## 3. Current Scope & Roadmap to Stage 3

- **Demo 01 (`demos/01_unified_bridge/`)**: Verified across `3` independent evolutionary seeds × `32` FP64 blind lives (`288/288` bit-exact replay) + zero-retrain H3 scaling (`cap = 8 → 512`, `3.1×` Online BP+EWC) + `4,096`-col `7.5–11.5 μs` CPU FP64 latency.
- **Demo 02 (`demos/02_voice_embodied_puppy/`)**: Verified zero-shot transfer of `2` independent `1,292 B` genomes (zero MuJoCo & zero Mandarin in evolution) to real `16 kHz` Mandarin voice & brass-bell 2-hop 3D MuJoCo quadruped control (`100%` Sit, `100%` zero-CPG Run, `68.8%` 4-paw Jump, `87.5%` / `81.2%` `Bell → Sit` vs `0.0%` System-1, `u_think ≡ 0.0`).
- **Demo 03 (`demos/03_visual_reading_simulator/`, Conjecture C5)**: Zero-re-evolution transfer of sealed `1,292 B` DNA to real 3D MuJoCo `head_cam` flashcard reading (`0 dB` silence: `81.2% / 87.5% / 81.2%`, unseen tilted `75.0%`, OOD `100%`, `u_think ≡ 0.0` vs `0.0%` System-1).
- **Demo 04 (`demos/04_stage25_evolved_mirror/`, Stage-2.5 Blade #1)**: Replaces primitive #6 (hand-written NLMS dual mirror equations) with a **100% naked `4 → 8 → 1` bias-free SiLU cell (`40 float32 = 160 B`)** evolved from `mu = 0.0` with zero crutches (`3/3` seeds beat `v3.2` NLMS overall; 3-stage phylogenetic `1,452 B` zero-NLMS genome `champ_joint_1452b_seed303.bin` hits `90.6%` mean 0 dB real 3D reading vs NLMS `81.2%`, `u_think ≡ 0.0` vs `0.0%` System-1).
- **Demo 05 (`demos/05_stage3a_isomorphic_streamblock/`, Stage-3A)**: Replaces primitives #3, #4, #5, and #6 (flat Gaussian RBF columns, 8-bit octant hashing, hand-written `cleanup_manifold`, hand-split cortical regions, and NLMS) with **ONE universal stackable dot-product cortical sheet (`core/stream_block.hpp`, `512 B` DNA)** combining continuous morphogen gradients (zero sign prior → spontaneous mirror-image `652.9×` $\tau(c)$ symmetry breaking!), facilitating SST Martinotti shunting, local PV divisive competition, and Rao-Ballard predictive coding via our evolved `160 B` SiLU cell (`91.3% / 89.1% / 90.8%` across 96 blind rotated 24D worlds, `99.5%` 0-RBF OOD silence, `98.4%` zero-retrain at `N=128`, vs `50.0%` `FlatTau` and `49.8%` `System-1`).
- **Demo 06 (`demos/06_stage3b_depth_scaling/`, Stage-3B)**: Demolishes hand-crafted 12D V1 edge frontends; feeds **raw `12×12×4` noisy occluded randomly-rotated pixels** into stacked identical `StreamBlock2D` layers (`core/stream_block_2d.hpp`, `768 B` frozen DNA; per-pixel local `160 B` SiLU sensory plasticity with zero CNN task-weight sharing). Evolved only at `L=5,6` on `d=2..6`, zero-retrain depth scaling `L=1→12` lifts 4-shot sample efficiency `52.1% → 93.0%` and UNSEEN long-path (`d=8..11`) accuracy `50.0% → 80.8%` (`2/3` seeds `92.4–93.2%`), crushing `No-Skip` (`66.8%` flatline past `L=6`), `Flat Global L=1` (`52.6%`), `No-Plasticity` (`49.3%`), and `Untrained Stack` (`50.8%`).
- **Standalone Reference & Technical Report**: Pure-PyTorch [`streamdna_minimal.py`](streamdna_minimal.py) (~160 lines core, loads sealed `1,292 B` binary in `<1s`) and arXiv-style [`paper/streamdna_tech_report.pdf`](paper/streamdna_tech_report.pdf) with full Conjecture-to-Evidence Ledger (Table 3).
- **Stage 3C (Demo 07, `demos/07_stage3c_dream_mode/`)**: Closes **Wall 1** (sparse/delayed `5 Hz` 3D MuJoCo physics without dense caregiver shaping / Scheme A or NLMS) via Counterfactual Dream Mode (`core/dream_cortex.hpp`, `512 B` frozen DNA, evolved 100% on synthetic random bodies -> 100% zero-shot transfer to real 3D MuJoCo `puppy_quad.xml`). Local self-supervised `160 B` SiLU nursery babbling (`WM R² = 0.89–0.92`) + silent `H`-step mental rollout (`max|u_think| === 0.000e+00 N·m`) yields monotonic zero-retrain dream horizon scaling `H = 1 → 2 → 4 → 8`: **`12.5% → 35.4% → 37.5% → 77.1%`** (`88.9%` on unseen `2.5×` heavier `7.22 kg` puppy with zero re-evolution!), crushing Fair Evolved `No-Dream H=0` (`8.3%`, **`+68.8 pp`**) and `No-World-Model` (`0.0%`, **`+77.1 pp`**).
- **Stage 4 (Demo 08, `demos/08_stage4_hierarchical_plasticity/`)**: Resolves the Stage-3B review critique (frozen weight-sharing NCA) with **true multi-layer online-plastic hierarchical predictive coding** (`core/stream_hierarchy.hpp`, `256 B` frozen DNA = `64 float32`) under strict **Option A** (zero spatial weight sharing across `50%/66%` overlapping `25 → 9 → 1` columns, zero weight transport between physically separate $W_{\text{bu}}$ and $W_{\text{td}}$, zero mode switches, zero `||x||` division, zero backprop/NLMS). Online representation depth scaling `L = 1 → 2 → 3` lifts Base Retain **`18.7% → 62.7% → 77.1%`**, 3-Shot Novel XOR **`18.6% → 86.1% → 85.1%`**, 25% Whole-Quadrant Occlusion **`17.5% → 63.0% → 73.6%`**, and zero-weight-transport top-down occluded `6×6` pixel completion **`R² = +0.031 → +0.653 → +0.768`**, crushing sealed Stage-3B Frozen NCA (`16.7% / 0.0% / 12.5%`), `Frozen-L2` (`47.9%` novel, `R²=+0.031`), `No-TopDown` (`50.3%` occ, `R²=+0.031`), and `Flat Wide L=1` (`51.3% / 32.6%`).
