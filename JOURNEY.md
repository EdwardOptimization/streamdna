# Research Journey: How Seven Hard Counterexamples Forced One Unified Architecture

> **Why we keep the full exploration history**
> Final code shows *what works*; the chain of falsifications shows *why every alternative broke*. Every milestone below is preserved verbatim with SHA-256 checksums and native FP64 replay audits in the companion exploration archive (`basic_mind`).

---

## Turning Point 1 · Abandoning Static Weights for Compact Learning Rules
*Archive anchors: `59P` (27 B INT8 DNA) & `90P–92P` (9 scalars / 36 B zero-freeze lifelong learner)*

- **Initial hypothesis**: Can a frozen, tiny digital genome make an agent learn *faster* as we scale its runtime capacity (H3), without retraining the genome?
- **What worked**:
  - In `59P`, gradient meta-training + algebraic contraction compressed a shared local plasticity rule to **27 bytes (INT8)** that generalized zero-shot to `6.4×` input dimension (`D=20 → 128`) and unseen Boolean families (`C1/C2/C3`), monotonically cutting sample complexity as width scaled `N=16 → 1024`.
  - In `90P–92P`, a **9-scalar (36 B)** zero-backprop, zero-replay, strictly local `O(N)` self-growing learner beat static random centers (`+0.156 / +0.230`, `95%` hit rate vs `52.5%–57.5%`) and crushed online `EWC` and `4N`-wide `BP` on truly unseen `SO(3)` physics dynamics (`H8/H9`).
- **Hard counterexample that forced a pivot**:
  - In `92P`, blank newly spawned experts (`delta=0, v=0`) at `N=1024` suffered a **first-40-step cold-start dilution penalty (`−0.166`)** on `Rot48` that cancelled out their late-stage superiority (`+0.094`), and flat single-layer experts hit a capacity interference ceiling.
  - Meanwhile, pure open-ended ecological evolution (`61E–64P`) repeatedly collapsed into **passive blind-foraging attractors** even when a strong reproductive solution was proven to exist.
- **Lesson**: Evolution needs clean, multiplicative **Four-Pillar Bilevel pressures** (Supervised × Imitation × Anti-Forgetting × Anti-Memorization), and the inner substrate must organize sensory-motor manifolds geometrically rather than relying on flat blank tables.

---

## Turning Point 2 · Unifying Motor Control and Knowledge into One Continuous Manifold ($\rho$)
*Archive anchors: `s15r1–s15r9b` & `av1–av2d` (living embodied stream)*

- **Key insight**: There is no fundamental mathematical boundary between "cerebellar motor control" and "cortical knowledge/language." Both are continuous trajectories governed by **manifold matching ($\rho$)**, local microcolumn recruitment, local synaptic consolidation, and metabolic cost.
- **Proof of concept**: Using the exact same bias-free odd recurrent plasticity cell (`b[0..59]`, `W[2][2]`, `U[2][3]`, `alpha[2]`, zero channel indices, `< 1e-15` permutation invariance), one line controlled real MuJoCo multi-legged robots (`Quad8 / Crawler6 / unseen Hex12`) while the twin line acquired continuous audiovisual concepts and zero-tokenizer two-agent speech (`85.9%`).

---

## Turning Point 3 · Metabolic Pressure (ATP) Breaks the Rote-Memorization Ceiling
*Archive anchor: `AV-2e` (`328 B` dual-pathway cortex)*

- **Counterexample**: Without metabolic pressure, an unconstrained network simply spawns one microcolumn per example (`15.6` columns, `ATP = 0.306`) and hits a hard nearest-neighbor rote memorization ceiling (`0.548` on unseen `4×4` compositions, theoretical ceiling `0.63`).
- **Breakthrough**: Adding **multiplicative ATP pressure** (`col + 40·remodel + 12·dither`) into the outer evolutionary denominator forced the `328 B` genome (`D_ATP_Dual`) to cut active columns by **`2.8×` (`15.6 → 5.5`)** and slash runtime ATP by **`−48.1%`**, while **smashing through the rote ceiling to `0.781` zero-shot compositional generalization** (`p_Holm = 1.21e-8`) and `90.6%` honest OOD silence.
- **Lesson**: Energy cost is not an engineering nuisance; **internal metabolic compression × external OOD testing** is what forces true compositional generalization instead of lookup tables.

---

## Turning Point 4 · Dense Softmax/Lateral Dilution Forces `SparseCortex` Phase Transition
*Archive anchors: `AV-4` (dense dilution反例) → `AV-5b` (`33×` sparse phase transition)*

- **Counterexample (`AV-4`)**: When scaling a dense all-to-all microcolumn cortex on 64 nonlinear glyphs from `cap = 32` to `cap = 64/128`, performance **degraded** (`27.7 → 24.3 / 64`) because global denominator accumulation and shared dendritic noise diluted local matches.
- **Breakthrough (`AV-5b`)**: Replacing dense scan with an **`O(1)` octant spatial bucket index (`SparseCortex`)** caused a dramatic phase transition on a 512-concept single-pass lifelong stream: mastery jumped **`33×`** (`3.7 → 122.3 / 512`, `A` arm `65.9 → 174.6 / 512`), while full `cap = 4,096` tick latency stayed locked at **`4.9–15 μs`** (`> 1,300×` faster than 50 Hz real-time).
- **Lesson**: At large scale, **local spatial sparsity is not an approximation to dense routing — it is mathematically superior to dense routing** for lifelong non-interference.

---

## Turning Point 5 · Why Pure Scalar Perturbation Fails on 24-DoF Hands — And How Local Mirrors Solve It
*Archive anchors: `S2-I2` → `S2-H0b` (24-DoF DexHand honest negative) vs `AV-8` (10-muscle real Klatt vocal tract)*

- **Two decisive physical counterexamples**:
  1. In **`S2-I2`** (MuJoCo locomotion), `LocalGate` significantly boosted post-injury imitation (`+0.22–0.25` cosine, `p ~ 1e-6`), but the 3-axis velocity task never starved capacity (recruiting at most `10` columns), leaving `M=16` and `M=32` bit-identical (`0` scaling gain).
  2. In **`S2-H0b`** (16–24 DoF Dexterous Hand × 6D twist), fixing recruitment unlocked `64` columns in open-loop checks, yet pure scalar node-perturbation RL under truncated `max(0, cos)` fitness collapsed to **1 active column** and **`0%` directional pass rate** on blind test!
- **The twin breakthrough (`AV-8`, same day!)**: On a **10-muscle real `16 kHz` Klatt vocal tract** with random `10×10` orthogonal throat rotations and 24-band Mel cochlea, adding a **self-supervised local dorsal sensorimotor mirror** (learned online from spontaneous babbling via local NLMS, zero labels) + **dynamic multi-state E/I columns** jumped pure-vision 6-syllable recognition to **`100.0%`**, consonant-onset recognition to **`100.0%`**, and unseen `Consonant × Vowel` zero-shot echo to **`0.955`** (`0.942` on real 16 kHz waveform, `0.0000` OOD silence).
- **Lesson**: Scalar blind exploration cannot break high-DoF credit assignment alone; **spontaneous babbling → local sensorimotor mirror** is the missing bridge that unlocks high-DoF continuous control without backpropagation.

---

## Turning Point 6 · Why "Brain + Cerebellum" Joint Evolution Failed — And How PGPE-ClipUp Unblocked It
*Archive anchors: `AV-6b` (naked Adam collapse) → `AV-6d` & `AV-7` (zero-freeze joint co-evolution)*

- **Counterexample (`AV-6b`)**: Attempting to co-evolve low-level sensorimotor stability and high-level System-2 multi-step reasoning from `0.0` initially failed, tempting the standard conclusion that you *must* pre-train and freeze the cerebellum first.
- **Root-cause diagnosis**: The failure was **not** architectural incompatibility — it was an outer-optimizer bug: running coordinate-wise Adam with fixed isotropic step size on an underdetermined population (`pop = 64 < dim = 97`) slammed steep low-level plasticity valleys with `±lr` noise.
- **Breakthrough (`AV-6d` & `AV-7`)**: Switching to **PGPE-ClipUp** (`pop = 192 ≈ 2d` antithetic pairs + per-dimension adaptive $\sigma_i$ + Euclidean trust-region momentum) + **multiplicative developmental gating** (base sensorimotor competence naturally gates high-level fitness) let all `388–400 B` co-evolve from pure `0.0` with **zero freezing**:
  - `AV-6d`: `1/2/3-hop` **`100%`**, unseen **`4-hop` `75.0%`** (emergent adaptive silent steps `2.00 → 2.63 → 2.97`, `think_max_u ≡ 0.0`), 4-slot relational WM **`89.8%`**, counterfactual silent avoidance **`84.4%`**.
  - `AV-7`: Unified all primitives + $\rho$-curiosity (`100%` coverage) + `cap=4,096` `SparseCortex` (`4.9 μs`) + live `128×128` RGB & `16 kHz` WAV carrier (`p99 = 0.26 ms`).
- **Bonus honest discovery (`AV-7`)**: When validation only tested `1..3-hop`, ATP greediness could select a fixed 2-step halting shortcut (dropping unseen `4-hop` to `0%`) — proving that outer evolution must include broad horizon diversity to prevent greedy halting shortcuts.

---

## Turning Point 7 · Zero-Switch Constant-Rate Multimodal Cortex & Solving the High-DoF Forward Bottleneck
*Archive anchors: `Omni-1` (`448 B` zero-switch 50 Hz) & `S2-S0` (32-regime MuJoCo honest negative) → `streamdna` UnifiedCortex v2*

- **`Omni-1` breakthrough + exact diagnosis**: Removing **all** external mode booleans (`has_vis / has_echo / is_onset / silent_think`) and stacking a homogeneous `OmniSheetL1` (shared across 24×24 RGB vision and 24-Mel hearing) broke 9-pixel 2D translation invariance (**`37.5% → 90.6%`**, `p_Holm = 1.12e-8`), reached **`100.0%` OOD silence**, and jumped `256`-concept lifelong mastery from **`0.0 → 160.0 / 256`** when scaling `SparseCortex` zero-retrain from `W = 32 → 4,096` (`5.4 μs`). Simultaneously, `Omni-1` pinpointed why silent multi-hop chains stalled on 10-muscle vocal tracts (`0.00` hops): the `M_FWD` RBF forward bank suffers the **curse of dimensionality in 8D–10D motor space**.
- **`S2-S0` confirmation**: Even under signed-velocity scoring and 32 real MuJoCo slope×heading survival regimes, pure scalar perturbation without a local sensorimotor mirror again collapsed to `1` column across `M = 4..64`.
- **Full Convergence in This MVP (`core/unified_cortex.hpp` v2)**: We unified **both** lessons directly into a single `448 B` zero-switch header:
  1. **Zero external mode switches** (`step(cue, demo, obs, body, m_pos, m_vel, noise, plastic, out_u)`),
  2. **Symmetric dual local NLMS sensorimotor mirrors** — inverse `dorsal_W[N_ACT][D_CUE]` (for high-DoF motor imitation & injury recovery) paired with forward `fwd_W[D_CUE][N_ACT]` (solving the 8D/10D RBF curse of dimensionality for autonomous multi-step silent rollout `u ≡ 0`),
  3. **Tested across 3 independent evolutionary seeds** against both **split-frozen brain/cerebellum** and **online BP+EWC** baselines in [`demos/01_unified_bridge/`](demos/01_unified_bridge/).

---

### Turn 8 · `v2.1` De-Crutching: Removing All Six Remaining Branches & Catching Two Hidden Bugs (`10.7 → 211.0 / 256` Physical Scaling)
- **What we challenged**: Even after `v1` (`448 B`) removed external mode switches, inspecting `core/unified_cortex.hpp` and `bridge_env.hpp` exposed **six remaining engineering crutches**: (1) explicit `if (OOD)`, (2) explicit `if (auto_listen) return 0`, (3) explicit `if (should_think)` / `if (pain > thresh)` / `bool has_inhib`, (4) hardcoded `0.45` centering, `0.55` octant hash threshold, `if (vel2 < 0.20)`, and `cooldown = 12`, (5) environment-driven babbling & direct external `update_dorsal_mirror()`/`update_forward_model()` calls, and (6) environment-driven pokes to `brain.inhib_u` in Phase 4.
- **Two buried bugs exposed by removing those crutches**:
  1. The hardcoded `0.55` hash split caused `transduce_cue(cue) >= 0.59` on *every* dimension, cramming all 256 random H3 skills into bucket `255` and artificially capping v1 H3 at `9.2/256`. Replacing it with homeostatic local `obs_mean[j]` + zero-centered octant hashing (`f[j] >= 0`) populated **`256/256` buckets** and skyrocketed zero-retrain physical H3 scaling to **`10.7 → 35.1 → 115.5 → 211.0 / 256`** (`16.8×` Online BP+EWC, `16.0 μs` p99)!
  2. Updating `fwd_W` / `dorsal_W` with `(out_u[t], obs_raw[t])` paired each bout's brand-new random action with the *previous* bout's settled observation at maximum weight `w_steady = 1.0`. Switching to causally exact `(prev_u[t-1] → obs_raw[t])` lifted motor imitation to `0.952`, 2-limb healing to `0.815`, anti-forgetting retention to `0.952` (zero forgetting), and zero-poke counterfactual avoidance to **`96.9% ± 0.0%`** across all 3 seeds — while emerging `0.00e+00` listening silence and `100%` OOD silence with zero `if` branches.
- **Honest remaining gap**: Removing `if (should_think)` in favor of a single linear 9-weight `bg_loop` neuron lowered 3-hop planning from `42.7%` (`v1`) to `0.0%` (`hop2 = 35.4%`, up to `46.9%`; `unseen 4-hop = 8.3%`, up to `15.6%`), mirroring `Omni-2` and setting a crisp empirical target for **Stage 2 (unlabeled multi-layer local micro-circuit DNA)**.

---

### Turn 9 · Campaign A (`v3.1` Stage 2): Unlabeled Residual Micro-Circuit $M_\theta$ + Divisive Cleanup + Pattern-Collision Fix
- **What we challenged**: Replacing human-named control modules (`bg_go`, `bg_loop`, `myelin_thresh`, `bt_slope`, `cur_w_*`) with **one unlabeled homogeneous `9 → 12 → 5 + skip` residual micro-circuit $M_\theta$** (`1,292 B = 323 float32`) so functional compartmentalization emerges from `mu = 0.0` rather than human annotations — while restoring multi-hop silent planning without ANY `if(think)` branch.
- **Three precise scientific discoveries along the way**:
  1. **2nd-order hidden-layer saddle point**: In a pure 2-layer MLP without skip connections, the hidden layer saturates on `(cue_mag, demo_mag, preview_act, pain)` during primary maturation (Gen 0–65), blocking `next_act` from reaching `y[0]` upon wake-up. Adding an unlabeled linear residual skip `W_s · s` eliminates the saddle.
  2. **Gain-invariant divisive associative cleanup**: Linear `fwd_W` predicted the right direction (`cos = 0.955`) at ~65% amplitude; Euclidean cleanup snapped only 34% of the way. Quadratic angular divisive normalization (`exp(-cleanup_sharp * (1 - cos)^2)` with semi-saturation `+0.05`) raised intermediate `cos(cl)` to `0.987–0.998` and separated intermediate vs terminal `next_act` by **32–51×** without amplifying OOD noise.
  3. **Hidden `pat[4]` / `pat[6]` peak-pair collision**: A 2-second existence test exposed that `make_pattern(4)` (`(4, 6)`) and `make_pattern(6)` (`(6, 4)`) collided (`cos = +0.85`), causing terminal 1-hop `pat[4]` to falsely look like Phase-2 cue `pat[6]`! Eliminating the peak-pair collision immediately turned silent planning into a clean `+1.2` fitness gradient.
- **Audited `v3.1` Result**: All 3 independent evolutionary seeds of `D_Unified_StreamDNA` (`10.195 ± 0.556`, up to `10.806`) outperformed all 3 seeds of `A_System1` (`9.636 ± 0.027`) and `B_Split` (`9.121 ± 0.054`) as well as `Online BP+EWC` (`retention = 0.391`, `backtrack = 0.0%`, `H3 = 12.4/256`). Emergent zero-torque silent planning (`st_1h = 0.00 → st_3h = 0.66 → st_4h = 0.67`, `think_max_u ≡ 0.0`, `seed 101`: `50.0%` 2-hop / `34.4%` 3-hop / `12.5%` unseen 4-hop), `0.983` motor imitation, `0.983` zero-forgetting retention, `96.9%` backtrack, `100%` OOD silence, `0.00e+00` listening silence, and up to `106.2/256` H3 physical scaling all co-emerged in ONE single unlabeled core.

---

### Turn 10 · Campaign B — Real MuJoCo 4.2.0 Head-to-Head vs Strong PPO & SAC (`v3.2`)
- **Initial Counterexample (Positive-Feedback Motor Latching in 3D Physics)**: When we first connected `core/unified_cortex.hpp` (`v3.1`) directly to real MuJoCo 4.2.0 3D quadrupeds without changing a line, `target_u = u_plan` (which included `col_u` itself) created a positive-feedback loop that latched `col_u` to `±0.999` within 5 ticks, starving the synaptic weights `syn` to `0.000` (`healthy = 0.00 m/s`).
- **Universal Biological Fix (`v3.2`, still `1,292 B`)**: Decoupled `target_u = echo_drive * g.motor_gain * u_dorsal` (breaking self-latching), enabled plastic spinal reflexes (`c.prop` + `c.body_syn[D_BODY]`) via `s2i2`-aligned `g.change()`, and zero-floored `motor_gain`/`col_out_gain`.
- **Unexpected Double Win**: Not only did `v3.2` immediately unlock real MuJoCo 4.2.0 quadruped locomotion (`100%` upright survival, `100%` permutation invariance `S1: +0.08 m/s`, `F_sever ≡ 0.000e+00 N·m`), re-running Demo 03 with the **exact same unmodified `v3.2` core** caused multi-hop reasoning to **skyrocket** (`3/3` seeds solving zero-shot unseen 4-hop: `hop2 = 85.4%`, `hop3 = 67.7%`, **`hop4_unseen = 51.0%`**, best seed `84.4%`, emergent silent thinking `0.33 → 3.44 → 4.19`, `fitness = 10.993 ± 0.782` vs `A 9.717`, `B 9.438`, `288/288` FP64 bit-exact `max_diff = 0.000e+00`)!
- **Honest Campaign B Benchmark Findings (16 blind seeds × 6 stresses vs PPO 300k & SAC 90k)**:
  1. *Honest Wall #2 confirmation*: On clean static nominal terrain (`S0`), offline backprop `PPO-Frozen` (`1.12 m/s`) and `SAC-Frozen` (`0.69 m/s`) clearly outrun local-plasticity `StreamDNA-256B` (`0.18 m/s`).
  2. *Online Backprop Fine-Tuning Failure*: Turning on live gradients during 15s mid-run amputation (`PPO-OnlineFT`, `SAC-OnlineFT`) actively *worsens* 3-leg recovery (`PPO: 0.39 → 0.22 m/s`, `SAC: 0.16 → 0.02 m/s`) and causes forgetting on restoration.
  3. *Complementary Stress & Transfer Profile*: Under unmodeled wire permutation (`S1`), Sim-to-Real `40ms` delay+noise+`0.5×` friction (`S2`), `5 Hz` feedback decimation (`S3b`), and unseen `2.5×` heavier `7 kg` morphology (`S4`), static PPO/SAC trained on nominal 50 Hz conditions lose stability (`0–50%` upright or `≤0.00 m/s`), while `StreamDNA-256B` sustains **`88–100%` upright posture and modest positive crawl progress across all 6 stresses**.
  4. *Outer Evolution Scaling Gap (Wall #4)*: `80k` CPU lives (`v3.2`) already discovers `95–100%` upright survival and wire-permutation invariance, while `1.64M` GPU Warp lives (`256 B`, `20×` budget) delivers `2.6×` higher speed and generalizes positively to `5 Hz` and `7 kg` transfer — proving outer GPU scale is the primary lever.

---

## Turn 11 · Demo 02: Text Is Not Required — Unified Brain + Cerebellum on Real 16 kHz Mandarin Voice & 3D MuJoCo Puppy

- **Why we pivoted here**: Even after Stage-2 (`Demo 01`), a skeptic could still ask: *"Are you just a new motor controller, or does one 1.29 KB nervous system genuinely grow auditory comprehension and 3D whole-body motor control together — with zero text, zero Whisper, zero LLM, and zero CPG?"*
- **What we built ([`demos/02_voice_embodied_puppy/`](demos/02_voice_embodied_puppy/))**:
  - Kept [`core/unified_cortex.hpp`](core/unified_cortex.hpp) (`v3.2`, `1,292 B`) **100% unmodified** and evolved fresh `1,292 B` genomes from `mu = 0.0` on pure random synthetic 20D vectors on RTX PRO 6000 Blackwell (**zero MuJoCo, zero Mandarin speech during evolution**; multi-skill 9-column density + 4-phase cyclic gait + 2-phase ballistic jump + full-amplitude 2-hop recall + OOD silence).
  - Transferred zero-shot to a standing 3D MuJoCo quadruped puppy (`puppy_quad.xml`) born blank on `16` random 20-DoF actuator permutations (mixing 8 physical leg servos + 12 vocal-auditory channels), fed only raw `16 kHz` real Mandarin WAVs through a fixed, untrained 12D biological STRF cochlea.
- **Three counterexamples we hit & resolved honestly**:
  1. Single-syllable `"跑"` vs `"跳"` overlapped at `cos = 0.90` in coarse 4-band Mel → switched to natural 2–3 syllable dog commands (`坐下`, `跑步`, `跳起来`) + double-centered `4×3` STRF cochlea (`unseen` vs `train` `+0.98..+1.00`, OOD `苹果` `-0.14..+0.27`).
  2. Symmetrical 4-leg jump crouch/launch caused a forward CoM pitch somersault due to head mass → CoM-balanced front/back crouch & launch produced clean `paw +7.2 cm` four-paw airborne leaps with `R22 = 1.00` upright landings.
  3. Skipping body reset before acoustic-only Phase 4 (`bell → sit`) fed residual bent-leg proprioception into `fwd_W`, attenuating 2-hop recall → resetting standing posture + re-evolving with squared full-amplitude 2-hop reward lifted `Bell → Sit` from `0% → 87.5%`!
- **Headline 16-blind-seed MuJoCo proof (`champ_voice_puppy_v2_seed101.bin` & independent `seed202.bin`, `1,292 B`)**:
  - **`坐下` (Sit)**: **`100.0%`** (`-19.5°`) | **`跑步` (Zero-CPG Trot)**: **`100.0%`** (`+0.22 m/s`) | **`跳起来` (4-Paw Leap)**: **`68.8%`** (`paw +7.2 cm`) | **Unseen Speaker**: **`100% / 93.8%`** | **OOD (`苹果`/`天气不错`)**: **`100.0%`** (`max|u| = 0.000`).
  - **2-Hop Brain+Cerebellum Proof (`ONLY 铃声 → 3D 坐下`, zero physical bell-sit training)**: **`87.5%`** (replicated **`81.2%`** on `seed202`; `st = 0.9`, **`max|u_think| ≡ 0.0e+00`**) vs **`0.0%`** for `System-1` without the inner loop — captured with synchronized real `16 kHz` Mandarin speech & brass bell audio in [`media/demo_voice_puppy.mp4`](media/demo_voice_puppy.mp4) and [`media/fig2_voice_puppy.png`](media/fig2_voice_puppy.png).

---

## Turn 12 · Demo 03 (Conjecture C5 Proof): Visual Reading → Silent Subvocalization → 3D Physical Action (Zero Re-Evolution!)

- **The Conjecture (C5)**: Written text is only a discrete external medium; reading works because visual perception triggers **covert silent inner speech ("默念", `u_think ≡ 0.0`)** inside the continuous internal cortical simulator.
- **Zero-Re-Evolution Stress Test ([`demos/03_visual_reading_simulator/`](demos/03_visual_reading_simulator/))**:
  - Took the **exact already-sealed `1,292 B` binary** from Demo 02 (`champ_voice_puppy_v2_seed101.bin`, never saw a pixel or character in evolution!) and instantiated `UnifiedCortex<20, 32, 0>` (12D fixed untrained biological V1 oriented-edge retina from a real MuJoCo `head_cam` + 12D STRF cochlea + 8D proprioception; 20D randomly permuted limb+vocal muscles).
  - Phase 1–3: Illiterate puppy learns Sit / Run / Jump from `16 kHz` speech alone (blank easel). Phase 4: Reading lessons pair physical 3D Chinese flashcards (`坐`, `跑`, `跳`) ONLY with speech sounds (zero physical action during reading!).
- **Headline 16-blind-seed `0 dB` silent-room proof**:
  - **Unified v3.2 (`1,292 B`)**: Direct voice `"坐下"` `100.0%` | Read `坐` **`81.2%`** | Read `跑` **`87.5%`** (`+0.17 m/s`) | Read `跳` **`81.2%`** (`+5.8 cm`) | Unseen tilted/blurred `坐` **`75.0%`** | OOD `猫` **`100.0%`** (`max|u|=0.000`) | **`max|u_think| ≡ 0.0e+00`** | `11.0` SparseCortex cols.
  - **Ablation `NoMyelin`**: drops on all 4 reading tests (`62.5% / 75.0% / 56.2% / 62.5%`).
  - **Ablation `System-1` (no inner simulator)**: direct voice `"坐下"` stays **`100.0%`**, while **all 4 visual reading tests collapse to `0.0% / 0.0% / 0.0% / 0.0%`** — black-and-white causal proof of C5 ([PiP video](media/demo_visual_reading.mp4), [Fig 3](media/fig3_visual_reading.png)).

---

### Turn 13 · Stage-2.5 Blade #1 — Catching Our Own Crutches & Letting Evolution Invent Its Own Mirror Law (`160 B`, Zero NLMS)
- **Trigger**: After Demo 03 closed Conjecture C5, we aimed directly at **The Bitter Lesson** (Wall 3 / Conjecture C7): removing the hand-written NLMS dual mirror equations (`err = y - pred`, `x * err`, global `1 / (eps + ||x||^2)`) from `UnifiedCortex` and letting outer evolution discover a strictly local `40`-float (`160 B`) synaptic cell $L_\phi(x_{\text{pre}}, y_{\text{post}}, \hat{y}_{\text{pred}}, w)$ from `mu = 0.0`.
- **Two Crucial Scientific Lessons Learned Live**:
  1. *Why bias-free `SiLU` beats `tanh`*: Bias-free `tanh` is strictly odd (zero quadratic term), so it cannot construct the bilinear product $x \cdot (y - \hat{y})$. Bias-free `SiLU(z) = z \sigma(z)` has exact `SiLU(0) = 0` **plus** a strong $\frac{1}{4} z^2$ even component, letting just 4 hidden units form $f(x+e) - f(x-e)$ natively.
  2. *Catching & deleting human crutches*: When our first naked cell failed Demo 03 drop-in due to silent-modality forgetting, we briefly added two architectural shortcuts (`tanh(4|x_pre|)` gating and `- raw(x, 0, 0, 0)` subtraction)—and immediately stopped and deleted both crutches. The real root cause was in the **environment**, not the naked cell: our initial sparse-modal world gave a `140`-tick vocal refresh right after limbs-only practice, hiding silent decay from selection! Removing the refresh (800 ticks of unrefreshed silence + 350 ticks total idle silence + `±3.0` spikes) and adding cosine cooling to outer PGPE caused **3 out of 3 independent `160 B` naked cells** to break through the zero-crutch phase transition on their own.
- **Outcome (`Demo 04`)**:
  - **Proof 1 (6-stress FP64 benchmark vs `v3.2` NLMS)**: All `3/3` zero-crutch seeds beat NLMS overall (`+0.602 / +0.626 / +0.588` vs `+0.485`), crush NLMS on `6% ±3.0` outlier spikes (`+0.328` vs **`-0.123`**) via a **self-invented red-descending Tukey/Huber M-estimator**, and `seed=303` beats NLMS on **all 6/6 stresses simultaneously** while spontaneously evolving `zero_drift = 0.0e+00`, `silent_pre = 0.0006`, and `silent_post = 0.0001`.
  - **Proof 2 (Zero-NLMS drop-in on real 3D MuJoCo Demo 03, ZERO re-evolution)**: Dropping `seed=303` (`160 B`) directly into `UnifiedCortex` with zero NLMS drives real `0 dB` silent-room reading across all four tasks (`Sit 43.8%`, `Run 62.5%`, **`Jump 100.0%`**, `Unseen Sit 37.5%`, `OOD Cat 100%`, `max|u_think| ≡ 0.0`) vs `0.0%` for zero-NLMS `System-1`.
  - **Proof 3 (3-Stage Phylogenetic Single `1,452 B` Zero-NLMS Unified Genome — Beating Hand-Written NLMS!)**: Evolving all `363` floats simultaneously from `mu = 0.0` stalled at `+1.83` (9× gradient dilution), and mutating the `160 B` synaptic core at full embryonic cortex LR (`0.14`) drifted it out of its bilinear basin (`d_phi = 1.30`). Mirroring biological Hox-gene conservation (**Stage 1**: `160 B` synaptic cell from `mu=0`; **Stage 2**: conserve synaptic core while `323`-float cortex emerges from `mu=0`; **Stage 3**: unfreeze all `363` floats for gentle co-adaptation) broke all `3/3` seeds (`+10.84 / +9.18 / +11.69`, `d_phi = 0.11–0.20`). On Demo 03 (`16` blind 3D bodies, zero NLMS), `champ_joint_1452b_seed303.bin` hits **`100.0%` Voice, `100.0%` Read `'坐'`, `75.0%` Zero-CPG Read `'跑'`, `87.5%` Read `'跳'`, `100.0%` Unseen Tilted `'坐'` (`90.6%` mean vs NLMS `81.2%`!), `100.0%` OOD `'猫'`, `u_think ≡ 0.0`**, vs `0.0%` for zero-NLMS `System-1` ([Fig 4](media/fig4_stage25_mirror.png), [Demo 04 README](demos/04_stage25_evolved_mirror/README.md)).

---

### Turn 14 · Stage-3A — Demolishing Flat RBF Columns, Octant Hashing & Hand-Split Cortical Zones (`512 B` Isomorphic `StreamBlock`)
- **Trigger**: To break the flat single-layer RBF/octant-hash ceiling (Wall 3 / Pillar 1) and prepare a universal stackable cortical primitive for Stage-3B depth scaling, we built [`core/stream_block.hpp`](core/stream_block.hpp) (`512 B = 128 float32`): **one homogeneous dot-product cortical sheet** with continuous morphogen coordinate $c_i \in [0, 1]$, zero RBF, zero octant hash, zero `cleanup_manifold`, zero hand-split cortical regions (`SlowIsoSheet`), and zero NLMS.
- **Four Crucial Biological Counterexamples Diagnosed & Solved Live**:
  1. *Leaky starvation vs real RC current injection*: Standard `v = (1-a)*v + a*drive` starved slow neurons by `33.8×` on brief 4-tick cues; switching to biological RC membrane integration `v = (1-a)*v + b_eff * drive` fixed slow cue loading immediately.
  2. *Distractor overwrite vs facilitating SST Martinotti interneurons*: Instantaneous `v^2` shunting throttled the cue on tick 2 and collapsed after 150 ticks of decay (`cos(hc_0, hc_1) = 0.849`). Replacing it with slow-onset facilitating SST amplitude tracking (`s_sst = 0.8*s_sst + 0.2*e_loc`, `b_eff = beta / (1 + g_shunt * s_sst)`) dropped `cos(hc_0, hc_1)` to `0.218`, shielding slow plateaus across `4.5s` silence AND 4-object streams while letting the fast sensory pole clear in `160 ms`.
  3. *Domino veto extinction & the all-slow shortcut*: A 2-object test let evolution cheat with a uniform slow sheet (`tau_ratio = 2.9×`), allowing `FlatTau` to score `+9.0`. Upgrading to a realistic **4-object rapid sequential stream (`Obj 1 → 160ms → Obj 2 → 160ms → Obj 3 → 160ms → Obj 4`)** after `3.0s` / unseen `4.5s` silence mathematically sealed `FlatTau` at `50.0%` while forcing `Isomorphic` to evolve a crisp **`652.9×`** fast-to-slow gradient!
  4. *2-Stage ecological survival (`Stage 1` permissive niche → `Stage 2` lethal-OOD selection)*: Under additive fitness, `seed=303` reached `91.6%` accuracy with `sk11` saturated in `tanh` (`OOD = 0.0%`). Adding Stage-2 lethal-OOD survival pressure (conserving `L_phi` during gate adaptation before full 128-float unfreeze) flipped `seed=303` to `98.4%` OOD silence in 20 generations without any sign prior.
- **Audited `Demo 05` Outcome (`3` independent evo seeds × `32` blind randomly orthogonally rotated 24D worlds = `96` lives)**:
  - **Spontaneous Mirror-Image Symmetry Breaking**: `seed=101` evolved **slow-left → fast-right** (`13,333 → 20 ms`), while `seed=202` and `seed=303` evolved **fast-left → slow-right** (`20 → 13,333 ms`), proving 100% zero sign prior!
  - **3-Seed Mean (`N=64`, `512 B` DNA)**: **`3.0s = 91.3%`**, **UNSEEN `4.5s = 89.1%`**, **UNSEEN `(Color, Shape) = 90.8%`**, **0-RBF OOD Silence = `99.5%`**, `max|u_think| ≡ 0.0e+00`, `tau_ratio = 652.9×` — crushing fair `FlatTau` (**`50.0%`**, **`+41.3 pp`**) and `System-1` (**`49.8%`**, **`+41.5 pp`**).
  - **Zero-Retrain Width Scaling (`N = 32 → 64 → 128`, frozen `512 B` DNA)**: **`83.8% → 92.4% → 98.4%`** (`3.0s`), **`82.4% → 90.8% → 98.4%`** (unseen `4.5s`), **`80.2% → 93.7% → 97.9%`** (unseen composition) ([Fig 5](media/fig5_stage3a_streamblock.png), [Demo 05 README](demos/05_stage3a_isomorphic_streamblock/README.md)).

---

### Turn 15 · Stage-3B — Demolishing Hand-Crafted V1 Frontends & Proving a Backprop-Free Depth Scaling Law (`L = 1 → 12`, `768 B` Frozen DNA)
- **Trigger**: Directly answering *"How does a biological backprop-free Depth Scaling Law arise?"*, we demolished the hand-crafted 12D V1 edge filter and fed **raw `12×12×4` noisy, occluded, randomly orthogonally rotated 4D pixel images** into stacked identical `StreamBlock2D` sheets ([`core/stream_block_2d.hpp`](core/stream_block_2d.hpp), `768 B` DNA).
- **Three Counterexamples That Forced the Real Biological Architecture**:
  1. *Unsupervised Hebbian depth collapse*: Stacking bottom-up Hebbian sheets without homeostatic centering collapsed monotonically (`32.6% → 19.1% → 8.3%`), reproducing the classic depth-collapse trap.
  2. *Global MLP compositional overfitting*: Unstructured all-to-all MLPs on raw `16×16` pixels entangled left/right halves and failed connectedness (`52.6%`, Minsky & Papert 1969 barrier).
  3. *Stepping-stone developmental curriculum & double-`tanh` lock*: Starting evolution directly on `d=3..6` with `h_0=0` left `100%` of initial genomes at `50%` chance (zero gradient). Giving Layer 0 biological thalamic input (`h_0=s0`), developmental length stepping stones (`d=2..6`), `L=5,6` anti-oscillation diversity, and a clean single-`tanh` residual unlocked clean zero-retrain depth extrapolation.
- **Audited `Demo 06` Outcome (`3` independent evo seeds × `32` blind randomly-rotated raw-pixel worlds = `96` lives)**:
  - Evolved ONLY at `L = 5, 6` on `d = 2..6`, then **frozen (`768 B`)** and stacked zero-retrain across `L = 1 → 2 → 4 → 6 → 8 → 12`:
    - **4-Shot Sample Efficiency**: **`52.1% → 65.5% → 90.6% → 93.3% → 93.0% → 93.0%`** (`+40.9 pp`).
    - **Seen (`d=3..6`)**: **`50.0% → 57.9% → 83.9% → 90.1% → 89.9% → 89.8%`**.
    - **UNSEEN Long Paths (`d=8..11`, ~2× longer than evolution!)**: **`50.0% → 50.0% → 52.5% → 59.4% → 75.6% → 80.8%`** (`seed=101: 93.2%`, `seed=303: 92.4%`, `seed=202: 56.8%` disclosed transparently).
  - **Causal Ablations at `L = 12`**: `No-Residual / No-Skip` flatlines completely past `L=6` (`66.9% → 67.0% → 66.8%`, `-14.0 pp`), `Flat Global L=1 (512h)` fails at `52.6%` (`-28.2 pp`), `No-Plasticity` collapses to `49.3%`, and `Untrained Stack` stays at `50.8%` ([Fig 6](media/fig6_stage3b_depth_scaling.png), [Demo 06 README](demos/06_stage3b_depth_scaling/README.md)).

### Phase 9: Stage-3C — Zero-Shot Real 3D MuJoCo Counterfactual Dream Mode (`512 B` DNA, `5 Hz` Sparse Cliff Canyon)
- **Trigger**: Directly attacking **Wall 1** (earlier `5 Hz` real 3D MuJoCo feedback collapsed to `0%`, and Demos 02–03 relied on dense caregiver shaping / Scheme A), we asked whether a `512 B` zero-NLMS genome ([`core/dream_cortex.hpp`](core/dream_cortex.hpp)) can solve **sparse/delayed `5 Hz` 3D MuJoCo cliff-canyon navigation ZERO-SHOT** purely by self-supervised local world-model learning (`160 B` SiLU `L_phi`) + silent counterfactual mental simulation (`max|u_think| === 0.000e+00 N·m`).
- **Three Counterexamples Caught & Fixed Along the Way**:
  1. *Open 2-circle Braitenberg cheat*: On an unbounded 2-circle arena, our fair `No-Dream (H=0)` ablation cheated at `98%` via reactive wall-following around the outside of the hazards. Adding lethal canyon cliff walls (`|y| = 0.66 m`) and sealing one flank into a true delayed cul-de-sac dropped fair `No-Dream` from `98%` to `8.3%`.
  2. *Signed-lateral `50%` symmetry trap*: Passing signed `(gy_e, hy_e)` into scalar state critic `D_psi` let random initialization lock into an instant left/right preference (`50.0%` exact across 3/3 seeds). Switching `D_psi` state evaluation to bilaterally mirror-invariant `(|gy_e|, |hy_e|)` (still zero sign priors, `mu = 0.0`) immediately shattered the `50%` saddle to `94.5%` across 3/3 seeds on 128 unseen synthetic worlds.
  3. *Real 3D MuJoCo momentum contamination in nursery babbling*: Switching motor synergies every `0.20 s` during Phase 1 nursery babbling inherited residual momentum from the preceding action (flipping the apparent yaw sign of `curve_R` from `-8.6°` to `+1.6°` and cutting zero-shot pass rate to `25%`). Switching Phase 1 to natural `10`-step sustained nursery bouts per channel lifted `WM R²` to `0.89–0.92` and immediately vaulted zero-shot real 3D MuJoCo pass rate to **`77.1%`** (`87.5%` on 2/3 seeds) and **`88.9%`** on the unseen `2.5×` heavier `7.22 kg` body!
- **Audited `Demo 07` Outcome (`3` independent evo seeds × `16` blind real 3D MuJoCo lives = `48` lives/arm, ZERO MuJoCo in evolution)**:
  - **Zero-Retrain Dream Horizon Scaling (`H = 1 → 2 → 4 → 8`, frozen `512 B` DNA)**: **`12.5% → 35.4% → 37.5% → 77.1%`** (`seed=101: 87.5%`, `seed=202: 56.2%`, `seed=303: 87.5%`), cliff rate dropping `83.3% → 16.7%`, `max|u_think| === 0.000e+00 N·m`.
  - **Unseen `2.5×` Heavy `7.22 kg` 3D Puppy (`H=8`, frozen `512 B`, 0-revo)**: **`88.9% ± 10.4%`** (`75.0 / 100.0 / 91.7%`, **`0.0%` falls**, `WM R² = 0.917`).
  - **Causal Ablations**: Crushes Fair Evolved `No-Dream / Reactive 5 Hz (H=0)` (`8.3%`, **`+68.8 pp`**) and `No-World-Model` (`0.0%`, **`+77.1 pp`**) ([Fig 7](media/fig7_stage3c_dream_mode.png), [Demo 07 README](demos/07_stage3c_dream_mode/README.md)).

### Phase 10: Stage-4 — Bitter-Lesson Self-Audit & Pure Option-A Distributed Multi-Layer Online-Plastic Predictive Cortex (`256 B` DNA)
- **Trigger**: An external review rightly pointed out that Stage-3B (`StreamBlock2D`) shared **frozen** NCA weights across layers `1..12` (water-wave BFS propagation), rather than growing distinct **online-plastic** intermediate representations (`Strokes → Parts → Objects`) per layer within a single lifetime.
- **Bitter-Lesson Self-Audit (4 Crutches Caught & Deleted Before Running Evolution)**:
  1. Deleted `if(recruit_novel)` phase/mode switch → replaced by continuous local surprise × myelin homeostasis (`1 - m_prot * myelin`) running identically on every tick.
  2. Deleted hand-written `x_prec` / `td_conf` sigmoid patches & global `||x||` division → replaced by one smooth self-gating residual $e = x - \frac{\|x\|}{\varepsilon + \|x\|} W_{\text{td}} h$ (exact Rao-Ballard explaining-away on visible patches, automatic zero self-cancellation on missing/occluded patches!).
  3. Deleted depth-specific `if(depth==2/3)` choreography and strict 1-hot lookup → replaced by one uniform `T`-tick parallel recurrent loop valid for ANY depth `L`, with true distributed multi-neuron PV lateral competition (`active_frac = 7.1%` at `L=3`) and additive top-down bias `+beta_td * h_td`.
  4. Deleted task-aligned non-overlapping `4×4 / 8×8` blocks → replaced by `50%/66%` overlapping retinotopic columns (`25 → 9 → 1` on `12×12×4`) under strict **Option A** (zero spatial weight sharing, zero weight transport between separate $W_{\text{bu}}$ and $W_{\text{td}}$, both aligned purely by the identical local residual inside the shared `160 B` SiLU cell `L_phi`).
- **Audited `Demo 08` Outcome (`3` independent seeds × `32` blind randomly-rotated `12×12×4` Double-XOR worlds = `96` lives/arm)**:
  - **Online Representation Depth Scaling (`L = 1 → 2 → 3`, frozen `256 B` DNA)**: Base Retain **`18.7% → 62.7% → 77.1% ± 2.1%`**, 3-Shot Novel XOR **`18.6% → 86.1% → 85.1% ± 2.7%`**, 25% Whole-Quadrant Occlusion **`17.5% → 63.0% → 73.6% ± 1.1%`**, and zero-weight-transport top-down `6×6` pixel completion **`R² = +0.031 → +0.653 → +0.768`**.
  - **Direct Head-to-Head vs Sealed Stage-3B Frozen NCA (`768 B`, `L=12`)**: Stage-3B Frozen NCA fails completely (`16.7% / 0.0% / 12.5%`, `R² = 0.000`); Stage-4 wins by **`+60.4 / +85.1 / +61.1 pp`** with `3×` smaller DNA!
  - **Causal Ablations & Emergent `3×3` Selectivity**: `Frozen-L2` collapses novel 3-shot by `-37.2 pp` (`47.9%`) and pixel `R²` to `+0.031`; `No-TopDown` collapses occlusion by `-23.3 pp` (`50.3%`) and pixel `R²` to `+0.031`; `Flat Wide L=1 (4×, 96h)` trails by `-25.8 / -41.0 pp` (`51.3% / 32.6%`); black-box linear probes (with ZERO labels during Phase 1A!) confirm emergent cortical hierarchy (`L1` Stroke `82.9%` / Obj `34.4%` → `L2` Part `89.1%` → `L3` Obj `88.7%`) ([Fig 8](media/fig8_stage4_hierarchical_plasticity.png), [Demo 08 README](demos/08_stage4_hierarchical_plasticity/README.md)).

### Phase 11: Stage-4 Grand-Unified `StreamBrain v4.0` (`512 B` DNA) — Triumph on Pillars 1–4, Honest Failure on Frozen `D_psi`, & Birth of Zero-Crutch `v5.0`
- **Goal**: Collapse all separate stage primitives into **ONE single `StreamBrain v4.0`** (`core/stream_brain.hpp`, `512 B` DNA, 3-stage phylogeny on RTX 5090, ZERO MuJoCo & ZERO Mandarin in evolution) running all 5 pillars inside **ONE living brain per blind real 3D MuJoCo lifetime** (`3` seeds × `12` lives = `36` lives/arm).
- **Verified Triumphs (Real 3D MuJoCo + Native C++17 FP64 Audit)**:
  - **Pillar 1 (Hierarchical Vision)**: `Base = 100.0%`, `3-Shot Novel XOR = 100.0%`, `25% Quad Occlusion = 98.1%`, top-down pixel `R² = +0.82` (collapsing to `+0.16` under `No-TopDown` and `Frozen-L2`).
  - **Pillar 2 (Direct Real `16 kHz` Mandarin Voice → Real 3D MuJoCo Sit/Run/Jump)**: **`98.1%`** via top-down muscle completion on Layer 0 (collapsing to **`0.0%`** under `No-TopDown` and `Frozen-L2`!).
  - **Pillar 3 (`0 dB` 2-Hop Silent Visual Reading → Real 3D MuJoCo + OOD Silence)**: **`97.2%`** (`max|u_think| === 0.0e+00`, collapsing to **`1.9%`** under `System-1` and **`0.0%`** under `No-TopDown`), with **`100.0%`** open-set OOD silence!
  - **Pillar 4 (`4`-Object Rapid Stream Working Memory across `3.0 s` & UNSEEN `4.5 s` Silence)**: **`98.3% / 98.3%`** vs `FlatTau = 60.1% / 62.2%` (`+38 pp`).
  - **Unified Top-Down 3D Physics World Model**: **`Real 3D MuJoCo WM R² = +0.870`** (**`+0.874`** on unseen `2.5×` heavier puppy!) with ZERO separate `W_world` matrix (collapsing to **`+0.00`** under `No-TopDown` and `Frozen-L2`!).
- **Honest Failure & Crucial Scientific Diagnosis**:
  - Despite `PhysR2 = +0.874`, the frozen 56-float `D_psi` canyon critic achieved `41–66%` on synthetic canyons (after getting trapped in a spin-in-place cowardice saddle during Stage-2) and collapsed to **`5.6%`** on real 3D MuJoCo canyon transfer.
  - Furthermore, a rigorous **Bitter-Lesson & Scaling-Up Self-Audit** exposed 6 remaining crutches in `v4.0`: (1) hand-written synapse-local myelin formula `my_k*|w|/(0.15+|w|)`, (2) `A×A` discrete action enumeration + human-coded 2D `cos/sin` kinematics + `sense_local_cliff` + frozen `D_psi`, (3) static 4-slot modality split + hardcoded 2-hop audio self-feedback + `if(r_ood)` branch, and (4) `wm_u`/`W_l23_l5` WM sidecar + external `W_vis_cls` classifier.
- **Immediate Breakthrough for `v5.0` (10-Second Local Feasibility Oracle)**:
  - Replacing `cos/sin` + `sense_local_cliff` + `A×A` + `D_psi` with **Option-A local `5×5` advection-residual predictive columns** (CFL-safe local optical flow learned purely by `160 B` `L_phi`!) + **Layer-0 bodily pain wire `p_t`** + **$O(K \cdot H)$ continuous trajectory sampling** immediately achieved **`Unseen Canyon 1-Step Optical-Flow R² = +0.992`** and zero-retrain continuous dream horizon scaling **`H = 1 → 2 → 4: 0.0% → 37.5% → 81.2%`** BEFORE ANY EVOLUTION!
  - Meanwhile, `main` was cleanly restored to `62eff2e` (the minimal MVP) while all intermediate research steps remain preserved on `research/stage2.5-to-stage4`.

### Phase 12: Zero-Crutch, Scale-Ready `StreamDNA v5.0` (`384 B = 96 float32` DNA) — All 6 Scaling Upgrades Verified on Real 3D MuJoCo
- **Trigger**: Following our Bitter-Lesson & Scaling-Up audit of `v4.0` (and its honest `5.6%` frozen `D_psi` canyon failure), we demolished all 6 remaining crutches in one unified core ([`core/streamdna.hpp`](core/streamdna.hpp), `384 B = 96 float32`):
  1. **Evolved 2-output `224 B` synaptic cell `L_phi2(x, y, yh, w, m) → (dw, dm)`** from `mu = 0.0` (7.2 s on RTX 5090; `Clean=+0.956, Spike=+0.930, RetA=+0.846, FrshC=+0.978`), deleting ALL hand-written myelin/EWC formulas.
  2. **Pure sensory-latent continuous dreaming**: Option-A local `5×5` advection-residual columns (CFL-safe local optical flow) + two-wire Layer-0 bodily homeostasis (`pain` & `comfort`, fixing the 1-wire safe-floor consolidation interference!) + $O(K \cdot H)$ continuous trajectory sampling (`ZERO cos/sin`, `ZERO sense_local_cliff`, `ZERO A×A`, `ZERO D_psi`).
  3. **Modality-free universal Layer-0 self-feedback** + **branchless `relu_tanh` OOD motor thalamus** (`ZERO if(r_ood)`, `ZERO` hardcoded `"aud"` / 2-hop).
  4. **Sheet-local PV competition (`radius = 8`) along `L3`'s morphogen axis** (`ZERO W_l23_l5` sidecar, `ZERO W_vis_cls` inside brain).
- **Audited Blind FP64 + Real 3D MuJoCo Results (`3` seeds × `12` full lives = `36` lives/arm, sparse `2.5 Hz` continuous differential quadruped gait)**:
  - **P1–P4 + Optical Flow**: `Vis = 100.0 / 98.6 / 100.0%` (`Occ R² = +0.89` vs `No-TD/Frozen-L2 +0.11`), `Voice→3D = 100.0%` (vs `0.0%`), `Modality-Free 0 dB Read→3D = 97.2%` (vs `System-1 30.6%`, `No-TD 0.0%`), `Branchless Exact-0 OOD = 99.1%`, `Local-PV WM 3.0s/4.5s = 97.9%/97.6%` (with exact mirror-image `X`-crossing symmetry breaking: `seed202 624×` fast→slow vs `seed303 423×` slow→fast!), `Real 3D Optical-Flow R² = +0.973` (`+0.987` on unseen `2.5×` heavier `12.02 kg` puppy!).
  - **P5 (Real 3D Continuous Dreaming, `max|u_think| === 0.0e+00`)**: Zero-retrain continuous dream horizon scaling **`H = 1 → 2 → 4: 8.3% → 27.8% → 50.0%`** (seed 303 `66.7%`) and **unseen `2.5×` heavier `12.02 kg` 3D puppy `50.0%`** (`0.0%` falls), vs **`0.0%`** for `No-Dream H=0` and **`0.0%`** for `No-WM` ([Fig 10](media/fig10_streamdna_v5.png), [Demo 10 README](demos/10_streamdna_v5_zero_crutch/README.md)).

---

### Phase 6 · StreamDNA v6.1 Grand Unification — Radical Bitter-Lesson Edition (`1,664 B = 1.625 KB`)

After exposing two subtle anti-scaling bugs in `v5.0` (nonzero drift of `L_phi2` at `e = 0` under 1,000+ steps of play, and Goodhart cliff-skirting from `dream_pain_th` deadzones) and watching three hand-designed dense latent world models fail (`0%` on 3D MuJoCo), we systematically removed every remaining hand-crafted heuristic across five milestones and unified everything into **ONE single immutable `1,664 B` (`416 float32`) digital DNA** ([`core/streamdna_v61.hpp`](core/streamdna_v61.hpp)):

1. **Hybrid Outer Meta-Optimization (`#1`, Demo 11)**: 5-arm controlled comparison (`Pure A`, `Pure B 1-Stage`, `Pure B 2-Stage`, `Hybrid B → A`, `Hybrid A → B`) proved **`Staged (conserved 256 B Homeostatic NMDA L_phi3) + Route B → Route A`**: `5×` faster search, `6`-step real-3D `R² = +0.906`, and exact `W_val = -2.50` across `1,500+` steps without drift (while `1-Stage E2E` lost continual learning and `A → B` collapsed closed-loop survival).
2. **Zero-Urgency Long-Horizon Thinking (`#4`, Demo 12)**: Rejected built-in impatience/urgency timers (which risk suppressing long-horizon planning via impulsive trial-and-error), deleted the ungrounded `v_lat` shortcut, projected continuous muscles onto the natural unit ball `||u|| ≤ 1`, and scaled continuous 3-knot S-curve lookahead to `H = 8–10`. On real 3D MuJoCo (36 lives/row), `K = 16 → 64 → 128` drove cliff crashes monotonically down **`19.4% → 11.1% → 2.8%`** and lifted unseen `2.5×` Heavy (`12.0 kg`) transfer to **`69.4%` (`[66.7 / 75.0 / 66.7]`)**.
3. **Radical Bitter-Lesson Value Cell `V_eta` (`v6.1`, Demo 16)**: Deleted ALL hand-written trajectory value formulas (`gamma`, `prog_w`, `pain_w`, `pow(p, exp)`, `term_w`, `maxp_w`, 2-tier switch) and replaced them with ONE **`168 B` (`4 → 6 → 3`) grounded recursive value cell `V_eta`** reading ONLY Layer-0 bodily homeostasis `(W_val[0] * p_t, W_val[1] * (g_t - g_0))`. Trained in `~6s/seed` purely on physical survival outcomes, `V_eta` spontaneously discovered absorbing-cliff truncation (`safe_detour +10.50 / +10.32 ≫ cliff_cut +7.85 / +5.78`, `stand_still = 0.000`) and beat hand-written `v6.0` on every real 3D MuJoCo row (`Play=1200: 50.0–61.1%`, `13×13 ALL-3: 47.2%` with `Clf = 5.6%`, `Heavy 2.5×: 61.1%`).
4. **Silicon 3-Tier Capacity & Adult Brain Cloning (`#2`, Demo 14)**: Contiguous pre-allocated cortical pool (`Reserved = 192 ≥ Used = 48 ≫ Active ≈ 6–7`, `3.2–3.7%` active) with **`max_runtime_allocs = 0`** verified via C++17 `operator new` hook. Compact `Used`-only binary snapshots (`554–562 KB` vs `921–929 KB` Reserved) clone instantly to Twin bodies (`Vis = 100%`, `OOD = 100%`, `WM = 99.3%`), re-adapt online to radically rotated `2.5×` Heavy bodies with **`0.00%` adult cognitive forgetting**, and expand continually from `8 → 16` unseen categories (`Used: 48 → 96`, `Old = 94.8%`, `New = 87.5%`).
5. **Level-3 Reverse-Replay Causal Attribution (`#5`, Demo 15)**: Fixed `B = 32` episodic ring buffer + evolved CA3 local backward sharp-wave ripple cell `R_psi` + evolved 3-factor local synaptic cell `L_phi_3f` (`512 B`, ZERO hand-coded debugger, `max|u_replay| === 0.0`). On 120 blind FP64 lives/arm: **`D = 15: 100.0%`**, **unseen `D = 24: 92.9%`**, **2-Event distant cause (`t=0`) vs closer spurious distractor (`t=9`): `100.0%`**, and **1-Shot `D = 15` avoidance: `100.0%`** — vs **`24.8–27.5%`** (`1-Shot: 0.4–2.5%`) for `No-Replay`, `Forward`, and `Shuffled` ablations.

- **Single-Organism All-7-Capability Blind Audit ([Demo 17](demos/17_streamdna_v61_grand_unified/pack_and_audit_v61.py), `36` lives, `1,664 B` DNA, strictly zero backprop & zero runtime `malloc`)**:
  - `max_runtime_allocs = 0`, `max|u_think| = 0.0e+00`, `max|u_replay| = 0.0e+00`
  - **P1 Vision**: `100.0% / 100.0% / 100.0%` (`OccR² = +0.831`)
  - **P2–P3 Voice / 2-Cycle Silent Reading / Exact-0 OOD**: `99.1% / 98.1% / 100.0%`
  - **P4 Morphogen Working Memory (`3.0s / Unseen 4.5s`)**: `99.3% / 98.6%`
  - **P5 Zero-Formula `168 B V_eta` 3D MuJoCo**: `9×9 Pass = 58.3%`, `13×13 ALL-3 Pass = 47.2%` (`Clf = 5.6%`)
  - **P6 Silicon 3-Tier Cloning**: `Reserved=192 ≥ Used=48→93 ≫ Active=6.2 (3.2%)`, `Snap = 561.8 KB vs 929.0 KB`, Post-Heavy Adult Cognitive Retention `Voi=99.1% / Rd=98.1% / OOD=100.0% / WM=99.3%` *(note: high adult `M_tr` myelination after `1,200` play steps slows full muscle-rotation re-adaptation to `19.4%` at 640 steps vs `41.7%` after 640 adult steps — an honest biological plasticity-stability trade-off)*
  - **P7 Level-3 Reverse-Replay**: `D=15: 100.0%`, `Unseen D=24: 93.8%` (vs `Forward 22.2%`, `No-Replay 28.5%`)

- **Honest Open Frontiers (NOT Yet Demonstrated)**:
  - High-dimensional natural RGB-D video streams & open-vocabulary semantics (currently tested on structured 8×8×4 compositional vision and 9×9 / 13×13 egocentric height/goal sheets);
  - Scaling `Reserved` capacity to `10k–1M` cortical columns with GPU/multi-core sparse block dispatch;
  - Dynamic moving obstacles, external task-DDL sensory channels, and multi-agent competitive/cooperative 3D worlds to drive open-world Bitter-Lesson scaling.

---

### Phase 13 · StreamDNA v7.0 — Zero-Crutch Homogeneous Stack, Hardened Anti-Crutch Gate & Honest Gate-1 Pareto Audit (`1,152 B = 288 float32`)

- **Trigger**: A deep Bitter-Lesson review of `v6.1` exposed that despite passing all 7 demos, `v6.1` relied on four separate hand-engineered cortical skins (`Sensory / Temporal / Episodic / Cognitive`), `CEM` planning, `W_tr[9][9]`, `W_ep`, `W_fam`, `u_mem`, `W_rec`, `2D advection`, and `reset_state()`. We demolished ALL legacy scaffolding and rebuilt ONE minimal, arbitrary-depth (`L = 2..32`), arbitrary-width homogeneous stack ([`core/streamdna_v7.hpp`](core/streamdna_v7.hpp)) governed by ONE immutable `1,152 B` (`288 float32`) pure zero-prior (`mu = 0.0`) genome (`C_theta 8→10→5`, `L_phi 8→10→3`, `G_omega 6→6→1`):
  - **Single Flat Arena (`0` runtime `malloc`)**, textbook Transformer `RMSNorm(W_bu @ src_lo)`, directed temporal `W_td` (`t-1 → t`) vs instant `W_bu`, unified `err_pred` + `L_phi` + NLMS across `W_td / W_bu / W_val`, smooth cortical-column / MoE block-level routing (`S_b - (rel_th * S_max + flr_th)`), grounded `valence + v_hat`, and compact `Used`-only cloning.
- **Hardened Engineering Constitution & Automated 7-Check Destructive Gate**:
  - Created [`AGENTS.md`](AGENTS.md) locking in 6 `core/` red lines (GEMM purity, single error source, zero RNG branching, One-Patch Stop Rule, autonomous `core/` bugfix/subtraction-only freeze) + Section 2.5 Evolution Fitness Purity (external observable outcomes only, unconditional additive physical ATP burn `-c * act_frac`, zero internal `x_hat` peeking, zero `syn_gate` coupling hacks).
  - Created [`tests/test_anti_crutch.py`](tests/test_anti_crutch.py) mechanically verifying all 7 checks in ~3 s (static red-line scan, `1e-5/1e-4` sensor noise-floor Lipschitz blast, exact IEEE FP64 280-wire random permutation equivariance `< 1e-11`, `D0=36..1024 / L=3..6` multi-scale stability & `0` malloc, bit-exact `0.00e+00` snapshot roundtrip parity, CUDA warp-race + fitness purity scan, and repo secret hygiene scan).
- **Zero-Retrain `48D → 280D` Gate-1 Blind FP64 Audit Across 19 Controlled Runs (`G1-r1 .. G1-r19`, 36 lives/geom × 3 geometries `L3_Std / L3_Wide / L4_Deep`, `max_runtime_allocs = 0`, `max|u_sil| = 0.0`)**:
  - Every single Gate-1 capability was proven individually inside the **EXACT SAME frozen `1,152 B` zero-crutch `core/streamdna_v7.hpp`**:
    - Vision (`Base / Novel / 25%-Occluded`): up to **`99.1% / 100.0% / 93.5%`** (`OccR² = +0.696`, `G1-r15 / r17`),
    - Real 16 kHz Mandarin Voice & Post-Continual Voice: up to **`87.0% / 87.0%`** (`0%` forgetting, `G1-r17`),
    - Continuous Silent Reading & Post-Continual Reading: up to **`42.6% / 32.4%`** (`G1-r17`),
    - Exact-0 OOD Silence (`max|u_sil| = 0.0`): **`100.0%` across 108/108 lives** (`G1-r14 / r15 / r16 / r18 / r19`),
    - Directed Sequence (`A→B→C→D`): **`100.0%` (`R² = +0.998`)**,
    - Native Working Memory (`ZERO u_mem / ZERO W_rec`): Pure Silence `24t / Unseen 48t = 99.3% / 99.3%` (`G1-r15`), Mid-Delay Distractor **`34.0%`** 3-seed avg (**`96% / 83% / 88%`** on `G1-r18 S101`!),
    - True Hardware Block Sparsity & Compact Cloning: **`Active = 48.2%–49.9%`**, **`Used = 72.0%–74.7%`** (`S303 = 61%`, `Snap = 3.15–3.26 MB` vs `Arena = 4.37 MB`, **25%–28% real snapshot compression**), with monotonic zero-retrain width scaling verified across **`128 → 256 → 512`**.
  - **Honest Proven Pareto Wall on Frozen `1,152 B` `v7.0` (`G1-r17` vs `G1-r19` vs `G1-r18`, `pop = 512`, `gens = 1000–1200`, `B ∈ {8, 16}`, `65×` energy ratio, anti-correlated speech, 6-obj harsh orthogonal conflict, `-2.5 * act_frac` physical ATP burn)**:
    - `G1-r17` (`ood=6.0`, `L3_Wide`): `Vis=98.1/94.4/93.5%`, `Voice=87.0%`, `Read=42.6%`, `Post(V/R)=87.0%/32.4%`, `WM_Dist=31.9%`, `Used=72.0%`, `Active=53.1%`, **but `OOD=0.0%`**.
    - `G1-r19` (`ood=10.0`, `L3_Wide`): `Vis=88.4/84.7/78.2%`, `OOD=100.0%`, `Seq=100.0% (+0.998)`, `Used=74.7% (S303=61%)`, `Active=49.9%`, **but `Voice=38.0%`, `Read=21.3%`, `Post(R)=0.0%`, `WM_Dist=12.5%`**.
    - `G1-r18` (`ood=14.0`, `L3_Std/Wide/Deep`): `OOD=100.0%`, `Seq=100.0%`, `WM24/48=85%/87%`, `WM_Dist=31.2–34.0% (S101=96%/83%/88%)`, `Used=82.7%`, `Active=59.4%`, **but `Voice=33.3%`, `Read=20.4%`, `Post(R)=0.0%`**.
  - **3-Second Trace Root-Cause Diagnosis (Why Gate 1 Paused Before Gate 2 per `AGENTS.md` Section 4)**:
    1. Across all 19 runs, `L_phi` consolidation trace `M_td` (`m`) never attenuated overwrites on `W_td` (`hebb(m=1) == +1.00 == hebb(m=0)`), so 6 opposite-sign continual visual objects (`Q4_B`) overwrote `Q4_A`'s `W_td[Vis]`, inverting `r0(POST_RD) = 0.93..1.14 > r0(OOD) = 0.74` (making it information-theoretically impossible for scalar `r0` in `G_omega` to accept `POST_RD` and reject `OOD` simultaneously).
    2. Ultra-sticky slow working memory (`WM_Dist = 96%`) bled across `gap(2)` from 8-tick visual `Read` into the subsequent `Voice run` query (`r0: 0.182 → 0.688`).
    3. Breaking this Pareto wall cleanly requires a user-approved `core/` paradigm upgrade (e.g., scaling DNA capacity `1.1 KB → 2–4 KB` + genuine metaplasticity `(1 - m)` consolidation + removing the leftover two-stream `0.5 * inv_img` factor) rather than hacks; strictly honoring `AGENTS.md`, Gate-1 work was archived cleanly to `research/v7-scale-ready` without advancing prematurely to Gate 2 or modifying `main`.

---

### Phase 14 · StreamDNA v7.1 (`2,560 B = 640 float32`) — Gate-1 Grand Slam Across All 3 Unseen 280D Geometries & Bitter-Lesson A/B Proofs

- **User-Approved Paradigm Upgrade (`v7.0 → v7.1`, strictly passing `7/7` `tests/test_anti_crutch.py`)**:
  1. Scaled zero-prior micro-circuit DNA capacity `1,152 B → 2,560 B` (`C_theta 8→24→5`, `L_phi 8→20→3`, `G_omega 6→14→1`, pure `mu = 0.0`);
  2. Added true metaplastic consolidation `(1 - m)` directly into `L_phi` (`m ∈ [0, 0.96]`) so consolidated weights resist harsh orthogonal continual overwrites;
  3. **Pure Subtraction**: deleted the legacy two-stream `0.5 * inv_img` split AND deleted Layer-0 hallucination loopback (`x0_bu[i] = m_i * x0_ext[i]`), eliminating `5.2×` visual hallucination drowning of 16D voice and letting ALL imagination, Silent Reading, Occlusion Completion, and Closed-Eye Working Memory emerge 100% natively inside the cortical stack (`L1 ↔ L2 ↔ ... ↔ L_top`).
- **Controlled Head-to-Head A/B (`v7.1 2,560 B` vs `v7.2 u_rms + beta_in 2,816 B`, identical `S101`, `pop=768`, `gens=1200`, 12 blind FP64 lives × 3 geometries)**:
  - `v7.1` decisively beat `v7.2` on every cognitive and scaling axis (`L3_Std`: `Read 72.2% vs 38.9%`, `Vis_Occ 97.2% vs 83.3%`, `WM_Dist 79.2% vs 68.8%`; `L4_Deep`: `Read 83.3% vs 44.4%`, `WM_Dist 81.2% vs 62.5%`, `Vis_Occ 88.9% vs 70.8%`) — proving `v7.1`'s simpler kernel already possesses the required physics (rejected `v7.2` per Bitter Lesson).
- **Physical Metabolic Scarcity Sweep (`G1-r3 ATP=-2.5` vs `G1-r4 ATP=-8.0` vs `G1-r5 ATP=-5.0`, ZERO `core/` changes)**:
  - `ATP = -2.5` (`4.5%` budget): strong cognition (`WM_Dist = 74–79%`, `Read = 72–83%`) but dense `Active = 96%`.
  - `ATP = -8.0` (`14.3%` budget): `Read = 94.4–97.2%`, `Voice = 94.4–97.2%`, `Active = 33–40%`, but forced strict `1-of-8` WTA (`pair cos = 0.0`), leaving zero spare blocks for fast-sensory + slow-WM co-activity (`WM_Dist = 0%` on 280D).
  - **`ATP = -5.0` (`~9%` budget, `G1-r5`) — Exact Physical Goldilocks Point**: keeps `2–4` co-active columns (`Active = 53.6–57.3%`, ~2× real hardware Block-Zero Skipping) while unlocking simultaneous Silent Reading, Continual Retention, Distractor-Resistant WM, and Zero-Retrain Width/Depth Scaling!
- **Full 3-Seed Zero-Retrain Blind IEEE FP64 Audit (`G1-r5`, `3` seeds × `12` lives = `36` lives/geom = `108` lives, `max_runtime_allocs = 0`, `max|u_sil| = 0.0e+00`, [`results/19_streamdna_v7_gate1/audit_v71_gate1_grand_slam.json`](results/19_streamdna_v7_gate1/audit_v71_gate1_grand_slam.json))**:
  - **`L3_Std {280,128,128}`**: `Vis = 86.1/81.9/76.9% (OccR²=+0.806)` | `Voice = 85.2%` | **`Read = 83.3%`** | **`OOD = 100.0%`** | `Twin0Shot(V/R) = 77.8/83.3%` | `PostContinual(V/R) = 82.4/25.9%` | **`Seq = 100.0% (+0.974)`** | **`NativeWM(24/48/Dist) = 98.6/96.5/61.8%`** | **`Active = 56.6%`**.
  - **`L3_Wide {280,256,256}` (Zero-Retrain Width Scaling)**: **`Vis = 95.8/95.8/89.4% (OccR²=+0.816)`** | `Voice = 82.4%` | **`Read = 82.4%`** | **`OOD = 100.0%`** | **`PostContinual(V/R) = 85.2/60.2%`** (`S101: 97.2/88.9%`!) | **`Seq = 100.0% (+0.984)`** | **`NativeWM(24/48/Dist) = 100.0/97.9/70.8%`** (`S101: 83.3%`, `S202: 81.2%`) | **`Active = 53.6%`**.
  - **`L4_Deep {280,128,128,128}` (Zero-Retrain Depth Scaling)**: `Vis = 82.9/68.1/74.5% (OccR²=+0.803)` | `Voice = 79.6%` | **`Read = 81.5%`** | **`OOD = 100.0%`** | `PostContinual(V/R) = 82.4/29.6%` | **`Seq = 100.0% (+0.974)`** | **`NativeWM(24/48/Dist) = 97.9/95.8/63.2%`** | **`Active = 57.3%`**.
- **Verified Demo-11 Staged `Route B → Route A` Pipeline Extended to Frozen `v7.1`**:
  - Built bit-exact PyTorch differentiable twin [`v7_torch_twin.py`](demos/20_streamdna_v7_gate2/v7_torch_twin.py) (verified `< 1e-12` IEEE FP64 parity: `max|do| = 1.19e-13` against C++17 `core/streamdna_v7.hpp`) plus Stage-1 BPTT & Stage-2 CUDA PGPE (`--staged-b2a`) pipelines for Gate-2 (zero-CEM MuJoCo) and Gate-3 (zero-`W_ep` long-delay attribution).

---

### Phase 15 · Honest Frozen-`v7.1` Boundary Audit on Gate-2 (Zero-CEM Real 3D MuJoCo) & Gate-3 (Zero-`W_ep` Long-Delay Attribution)

Strictly obeying [`AGENTS.md`](AGENTS.md) (**ZERO `core/streamdna_v7.hpp` crutches, ZERO CEM/`W_tr`/`V_eta`/`W_ep`/`W_fam`, ZERO audit watering, `7/7` `tests/test_anti_crutch.py` green**), we subjected the exact same frozen `2,560 B` `StreamDNA v7.1` architecture to both Stage-1 PyTorch BPTT (`Route B`) and Stage-2 CUDA PGPE (`Route A`, plus Pure-A controls) across dual RTX 5090 GPUs, followed by local IEEE FP64 blind audits. Both gates hit clean, mathematically verified **architectural ceilings** (not optimization bugs):

#### Gate-2 (Zero-CEM Continuous Visual Dreaming & Real 3D MuJoCo Canyon, [`results/20_streamdna_v7_gate2/audit_v71_gate2.json`](results/20_streamdna_v7_gate2/audit_v71_gate2.json))
- **Key Diagnostic Discoveries**:
  1. **Uncentered `R²` Mirage Exposed & Fixed**: Static identity copy (`x_hat = v_0`) and constant `v_hat` cheated uncentered `R²` up to `+0.78 / +0.90` with zero steering ability. Replacing with opposite-action `(+u vs -u)` centered motion delta (`v_4 - v_0` via dedicated `v0_buf`) and variance-centered `ValR2` eliminated all false positives.
  2. **Depth/Width Compression vs. Bilinear `v ⊗ u` Ceiling**: Cross-validated ridge probing revealed `x0 CV-R² = +0.973` vs `L3 [164,96,96] h_top CV-R² = -0.284`, jumping to `+0.476 (+0.77 corr)` online on wider `L2 [164,256]` (`OLS(h_top) = +0.754` at `W=512`). However, action-contrastive probing from identical canyon poses proved that `L2 [164,256]`'s `+0.77` correlation was pose-autocorrelation while **action-conditioned contrast `v_hat(+u) - v_hat(-u)` sat at chance (`corr = -0.032..+0.067, sign_acc = 51.6–52.3%`)**.
  3. **Dual-Method `L2 [164,256]` Proof (`S101/S202/S303`)**: Staged `B → A` achieved genuine positive 4-step centered visual motion `R2_4s = +0.35..+0.48`, yet action-contrastive `ValR2` remained `-0.17..-0.34` (Pure-A: `Pass=0%` across all 3 seeds).
  4. **Real 3D MuJoCo FP64 Blind Audit (`3` seeds × `12` lives = `36` lives/row, `L=2 W=256`, `max|u_sil| = 0.0e+00`)**:
     - `H=0 Reactive`: `Pass=0.0% (Clf=100.0%)` | `Play=288/640/1200 (H=6, K=16)`: `Pass=0.0% (Clf=97.2–100.0%)` | `Think K=4/24/48`: `Pass=0.0% (Clf=94.4–100.0%)` | `Unseen 13×13 (D0=340)`: `Pass=2.8% [0.0/8.3/0.0]` | `Unseen Heavy 2.5× (12 kg)`: `Pass=0.0% (Clf=94.4%)`.
- **Physical Root Cause**: Predicting whether `+u` vs `-u` steers into a novel canyon cliff requires a **bilinear / multiplicative interaction `v_t ⊗ u_t`** (spatial advection). Unstructured additive `W_bu @ [v_t, u_t]` trained only via local Hebbian `err_pred` over 384–1,200 play frames cannot learn dense pixel×action conjunctions without either multiplicative gating or a vastly larger play/parameter regime.

#### Gate-3 (Zero-`W_ep` Long-Delay Causal Attribution, [`results/21_streamdna_v7_gate3/audit_v71_gate3.json`](results/21_streamdna_v7_gate3/audit_v71_gate3.json))
- **Key Diagnostic Discoveries**:
  1. **Hardened `1-Shot` Audit**: Fixed a constant-negative exploit (`v_bad < -0.02` + 75% random tie-break) by requiring `v_bad < mean(v_other) - 0.05` in both evolution and FP64 audit.
  2. **Exact IEEE FP64 Delay-Horizon Decay Curve (`L3_Std {20,64,64}`, `40–45` lives per `D`, `max|u_sil| = 0.0e+00`)**:
     - `G1-r5` (3 seeds zero-shot): **`D1 = 57.8%` → `D2 = 27.8%` → `D3 = 24.4%` → `D5..24 = 21.7–25.6%`** (25% chance).
     - `G3 Curriculum Route-B BPTT` (`D=1..3 → 2..6 → 5..11 → 9..16`, alive `Act=78–87%`, `S101`): **`D1 = 64.4%` → `D2 = 34.4%` → `D3 = 23.1%` → `D5..24 = 21.9–26.2%`**.
  3. **3-Geometry Blind FP64 Audit (`L3_Std / L3_Wide / L4_Deep`, 120 lives/geom for `G1-r5`, 40 lives/geom for `G3-RouteB`)**:
     - `G1-r5`: `D=15: 21.2–25.6%`, `Unseen D=24: 23.8–26.0%`, `2-Event: 23.8–25.8%`, `1-Shot: 11.5–17.7%`, `Act=61.3–68.9%`.
     - `G3-RouteB S101`: `D=15: 26.2–28.7%`, `Unseen D=24: 23.8–31.2%`, `2-Event: 18.1–23.1%`, `1-Shot: 1.2–14.4%`, `Act=78.5–86.8%`.
- **Physical Root Cause**: In frozen `v7.1`, `W_val` updates purely from 1-tick-ago `h_prev[top]` (**zero synaptic eligibility trace `e_ij`**; `M` is metaplastic consolidation, not an activity trace), while every distractor tick `t = 1..D-1` is `RMSNorm`-amplified to full `RMS = 1.0`. Without an eligibility trace or layer-level write-gate, a 1-tick cue cannot survive `14–23` consecutive full-strength distractors (`23:1` distractor-to-cue energy ratio).

#### Clean Bitter-Lesson Candidates for User-Approved `v7.2+` (Zero `core/` Edits Made Without Approval)
1. **For Gate-3**: Add ONE minimal local **synaptic eligibility trace `E`** (a 1-scalar decaying pre×post tag already native to biological 3-factor STDP, updated locally inside `L_phi` with zero episodic buffer or reverse-replay scaffold!).
2. **For Gate-2**: Add ONE general, modality-free **multiplicative / bilinear dendritic interaction** (e.g., `u_next` receiving gated `bu * td` or SwiGLU-style paired channels inside the same homogeneous `StreamLayer`, zero 2D grid / `W_tr` / CEM assumptions!).

---

### Milestone `v8.0` · Codex-Audited Symmetric Local Eligibility Traces & `Pure-2-Cell` Scaffold Removal (`4,096 B`)

- **Core & Gate Hardening (`core/streamdna_v8.hpp`, `tests/test_anti_crutch_v8.py`)**:
  - Added symmetric local per-synapse multi-timescale eligibility traces `(E_f, E_s)` with DNA-learned decays (zero hardcoded delay constants, zero manual multiplicative feature products, zero state-rewind, `209`-line `step_stream()`, `0` runtime `malloc`).
  - Passed independent Codex Gate-0 adversarial audit and hardened `10/10` automated gate under `python3 -O` on BOTH **3-Cell** and **Pure-2-Cell (`-DSD8_PURE_2CELL=1`, removing BOTH hardcoded `(1 - m)` and separate `G_omega`)**, with `6/6` negative mutation fixtures caught, `1×` STE gradient verification (`0.9975`), and `< 1e-12 @ 50t / < 1e-10 @ 250t` C++/Torch FP64 numerical agreement.
- **Leak-Free Gate-3 Blind FP64 Audit (`Staged B → A`, `n = 3` unfiltered `S101/202/303`, `ddof = 1`, `120` lives/geom, [`audit_v8_3cell_gate3.json`](results/23_streamdna_v8_gate3/audit_v8_3cell_gate3.json), [`audit_v8_2cell_gate3.json`](results/23_streamdna_v8_gate3/audit_v8_2cell_gate3.json))**:
  - **3-Cell (`4,096 B`)**: `1-Shot D=15` **`75.4 ± 28.4%`** (`L3_Std`, `S303 = 98.8%`) / **`77.5 ± 21.7%`** (`L3_Wide`, `S303 = 96.2%`) / **`75.4 ± 28.4%`** (`L4_Deep`, `S303 = 98.8%`). Negative controls confirm genuine causal reward attribution: `Reward Reversed` inverts to **`10.8–12.7%`** (`S303: 0.0%`, `-65 pp` swing), `Reward Removed / Shuffled` collapse to `41.9–45.4%`, and internal `Gate Closed` hits **`0.0%`**.
  - **`Pure-2-Cell` (`-DSD8_PURE_2CELL=1`)**: `1-Shot D=15` **`59.6 ± 32.1%`** (`L3_Std`, `S303 = 95.0%`) / **`62.5 ± 23.3%`** (`L3_Wide`, `S303 = 89.4%`) / **`61.7 ± 28.7%`** (`L4_Deep`, `S303 = 94.4%`), with `Reward Reversed` inverting to **`19.8–26.2%`** (`S303: 3.1%`), `Gate Closed = 0.0%`, and sparser activity (`31.6–45.4%` vs `48.4–57.0%`).
  - **Honest Boundary #1 (Multi-Cue Overwrite Spectrum `D = 3..36`)**: Across 35 unit-norm distractors and multiple simultaneous cues, `D = 3..36` sits at `25–32%` (`3-Cell S303` peak `36.9%` at `D=15`, `31.2%` at `D=36` vs `25%` chance), proving passive scalar EMA traces still suffer cross-cue interference without selective addressing.
- **Gate-1 Preservation Blind FP64 Audit (Zero-Prior CUDA PGPE, `n = 3`, `108` lives, [`audit_v8_3cell_gate1.json`](results/23_streamdna_v8_gate1/audit_v8_3cell_gate1.json), [`audit_v8_2cell_gate1.json`](results/23_streamdna_v8_gate1/audit_v8_2cell_gate1.json))**:
  - **3-Cell**: Clean width scaling (`L3_Std → L3_Wide`: `Vis_N 84.7% → 86.1%`, `Voice 79.6% → 82.4%`, `Seq 83.3% → 87.2%`) and major depth-transfer improvement on **`L4_Deep`** (`Vis_N = 81.9%`, shrinking `v7.1`'s `-13.9 pp` drop to `-2.8 pp`, and boosting **`L4_Deep WM_Dist` to `61.1%`**).
  - **Honest Boundary #2 (`Pure-2-Cell` Cold-Start Variance)**: `Pure-2-Cell` proves viability (`Seq = 92.4%`, `Voice = 65.7%`, `3×` sparser `Act = 13.9–20.5%`), but removing `(1 - m)` increases single-stage cold-start variance (`Vis = 51–61%`, `WM_Dist = 20–25%`), directly motivating progressive phylogenetic ecological scaling (`v9`).

