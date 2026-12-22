# 15–30 Day Scale-Out Guide for Compute Clusters & Embodied Robotics Teams

This MVP proves the **unified local plasticity mechanism** on a single GPU in minutes. Below is the exact engineering blueprint to scale `core/unified_cortex.hpp` on multi-node GPU clusters and physical robots within 15–30 days.

---

## 1. Plugging In Real High-Bandwidth Perception (Vision / Tactile / Audio)

`UnifiedCortex<N_ACT, D_CUE, D_BODY, K_MAX>` operates on continuous, non-negative/bounded manifold streams (`D_CUE`, `D_BODY`) with **zero tokenizers and zero channel labels**:

- **Vision (RGB / Depth)**: Pass raw camera frames through any frozen, lightweight, fast feature extractor (e.g., DINOv2-small patch pooling, foveal Gabor/color-spatial pyramid, or tactile taxel pooling) projected to `D_CUE = 32..128` continuous channels. Keep the encoder frozen or updated locally; let `UnifiedCortex` own all online binding, memory, and control.
- **Tactile & Proprioception**: Feed joint positions, velocities, torques, and contact arrays directly into `m_pos`, `m_vel`, and `body_raw`. Because actuator pooling uses canonical sorted reduction, **re-wiring motors, swapping end-effectors, or losing sensors requires zero retraining**.
- **Real-Time Audio / Speech**: Feed 16 kHz Mel/STRF filterbank energies directly into `cue_raw` / `obs_raw` (as validated with zero text/ASR in `demos/02_voice_embodied_puppy/`).

---

## 2. Real-Robot Control Loop (50–1,000 Hz Deployment)

- **Latency headroom**: `UnifiedCortex v3.2` executes a full `4,096`-column `SparseCortex` step in **`~7–18 μs` on a single CPU thread (FP64)** — over **50× faster than a 1 kHz real-time robot control loop** and requiring **zero GPU at deployment** (deployable directly on an industrial MCU / Jetson / x86 real-time kernel).
- **Safe online learning on hardware**:
  1. Start every new robot/morphology with a **30–60 s low-torque spontaneous babbling phase** to self-organize the local forward model (`fwd_W`) and local dorsal NLMS mirror (`dorsal_W`).
  2. Enforce torque/velocity clamps and a hard safety supervisor outside `out_u`; during emergent silent rollout (`go_motor == 0`), `out_u` is exact `0.000e+00` via `relu_tanh` gating so multi-step planning never leaks micro-twitches to physical motors.
  3. Trigger `record_contradiction(obs, pain)` directly from hardware torque-limit / collision / slip sensors to unlock one-shot counterfactual avoidance on future cycles.

---

## 3. Scaling Outer Four-Pillar Bilevel Evolution Across 64–1,024 GPUs

`bilevel/pgpe_clipup.py` is **embarrassingly parallel across population members and worlds**:

| Scale Axis | MVP (1× GPU, ~14 min) | Cluster Scale (64–512× H100/B200, 1–2 weeks) |
|---|---|---|
| Population (`pop_size`) | `256` antithetic pairs | `2,048 – 16,384` pairs across multi-node MPI/Ray |
| Worlds / Gen | `8` randomized orthogonal bodies | `64 – 256` randomized MuJoCo / IsaacLab / Genesis morphologies |
| Horizon & Depth | `1–3-hop` (test `4-hop`), `16–128` skills | Variable `1–8-hop` tasks + real human demonstration libraries |
| Runtime `SparseCortex` `cap` | `48` (evo) → `512 / 4,096` (zero-retrain eval) | `256` (evo) → `65,536+` (16-bit LSH buckets, `< 20 μs`) |

### Key Scaling Rules Learned From Our Counterexamples
1. **Never drop `pop_size < 2 × dim`** when using PGPE-ClipUp (prevents coordinate noise from destroying low-level motor stability).
2. **Always keep multiplicative developmental gating** (`dev_gate(supervise) × (imitation + retention + ood_cognition) / (1 + λ·ATP)`) so evolution cannot game a single pillar.
3. **Randomize horizon depth and morphology aggressively** in the outer loop to prevent ATP greediness from collapsing adaptive halting into a fixed step count.
4. **Always pair local babbling mirrors with high-DoF bodies** — pure scalar node perturbation stalls above ~12 DoF without a local sensorimotor mirror.
