# Demo 02: Zero-Text Voice-Embodied 3D MuJoCo Puppy (Unified Brain + Cerebellum)

> **Core Proof:** Text, tokenizers, Whisper/ASR, and LLMs are **not** required for unified embodied intelligence.  
> **One** unmodified `1,292 B` `core/unified_cortex.hpp` (`v3.2`, 3 equations, zero `if`-switches, zero separate brain/cerebellum) grows both **auditory comprehension** and **3D whole-body motor control** together from a single blank nervous system.

![Demo 02 Real-Audio 3D Puppy Preview](../../media/demo_voice_puppy.gif)

Watch the full video **with synchronized real 16 kHz Mandarin voice & brass bell audio**: [media/demo_voice_puppy.mp4](../../media/demo_voice_puppy.mp4)

![Demo 02 Flagship Figure](../../media/fig2_voice_puppy.png)

---

## 1. Protocol & Strict Anti-Cheating Guarantees

1. **Zero MuJoCo & Zero Mandarin in Outer Evolution**: All 3 independent `1,292 B` genomes (`champ_voice_puppy_v2_seed101.bin`, etc.) were evolved from `mu = 0.0` on **pure random synthetic 20D vectors** and random orthogonal/permuted bodies (`evolve_unit_amp_dna.cu`). The evolved DNA never saw MuJoCo physics or Mandarin audio before blind evaluation.
2. **Born Completely Blank on an Unknown Body**: Every blind life starts with `0` SparseCortex columns, `0` motor/synaptic weights, and an unknown **random 20-DoF actuator permutation** mixing 8 real MuJoCo quadruped leg servos and 12 vocal-auditory channels.
3. **Zero Text / Zero Whisper / Zero LLM / Zero CPG / Zero Backprop**:
   - Raw `16 kHz` real Mandarin WAV files (`坐下`, `跑步`, `跳起来`, unseen pitch/tempo-shifted speaker voice, unseen OOD words `苹果` & `天气不错`, plus a brass double-bell `bell.wav`) pass through a **fixed, untrained 12D biological STRF cochlea** (4 log-Mel bands × 3 temporal thirds).
   - No ASR, no text labels, no class IDs, no external gait oscillator/CPG, and no backpropagation ever enter the cortex.
4. **Honest Disclosure (Scheme A — Natural Newborn-Puppy Caregiver Shaping)**:
   - Like teaching a real newborn puppy, training uses 5 continuous lifetime phases with **zero backprop**:
     - **Phase 0**: Spontaneous free-play babbling (self-calibrates unknown permuted limbs & vocal-auditory mirror).
     - **Phase 1**: Hear raw `16 kHz` `"坐下"` while caregiver kinesthetically demonstrates sitting → online practice from internal echo.
     - **Phase 2**: Hear raw `16 kHz` `"跑步"` → learn 4 closed-loop proprioceptive stride transitions (zero external clock!).
     - **Phase 3**: Hear raw `16 kHz` `"跳起来"` → learn 2 closed-loop ballistic jump phases (crouch → 4-paw launch).
     - **Phase 4**: Pure acoustic-to-acoustic pairing: `"铃声"` (`bell.wav`) → `"坐下"` (**zero physical sitting during pairing!**).
   - At **blind test time**, the caregiver disappears (`plastic = False`) and the puppy receives **only raw `16 kHz` audio + live joint proprioception**.

---

## 2. Blind 3D MuJoCo Results (16 Random 20-DoF Permutations)

| Blind 3D MuJoCo Test (`plastic = False`, Zero Caregiver) | Unified StreamDNA v3.2 (`1,292 B`) | Ablation: No Myelin | Ablation: System-1 (No Inner Loop) |
|---|---:|---:|---:|
| Real `16 kHz` Mandarin **`坐下` (Sit)** | **`100.0%`** (`-19.5°`) | `100.0%` (`-19.3°`) | `100.0%` (`-19.1°`) |
| Real `16 kHz` Mandarin **`跑步` (Zero-CPG Trot)** | **`100.0%`** (`+0.22 m/s`) | `100.0%` (`+0.22 m/s`) | `93.8%` (`+0.21 m/s`) |
| Real `16 kHz` Mandarin **`跳起来` (4-Paw Airborne Leap)** | **`68.8%`** (`paw +7.2 cm`) | `50.0%` (`paw +7.0 cm`) | `56.2%` (`paw +7.3 cm`) |
| **Unseen Speaker Voice (`变声`)** `坐下 / 跑步` | **`100.0% / 93.8%`** | `100.0% / 93.8%` | `100.0% / 100.0%` |
| **2-Hop Brain+Cerebellum: ONLY `铃声` → Silent Recall → `坐下`** | **`87.5%`** (`st=0.9`, **`u_think ≡ 0.0`**) | `81.2%` (`st=0.9`) | **`0.0%`** (`st=0.0`) |
| **Unseen OOD Speech (`苹果`, `天气不错`)** | **`100.0%`** (`max|u| = 0.000`) | `100.0%` | `100.0%` |
| Active SparseCortex Columns (Auto-Recruited) | `9.0` | `9.0` | `9.0` |

**Why this proves Brain + Cerebellum unification (not just a motor controller):**
When the puppy hears **only the brass bell** (`bell.wav`) — a sound never physically paired with sitting — the exact same `1,292 B` unlabeled micro-circuit $M_\theta$ holds physical actuators at **strict zero torque (`max |u_think| ≡ 0.0e+00`)**, silently recalls the acoustic representation of `"坐下"` inside working memory, and then fires the physical quadruped sitting synergy on **`87.5%`** of blind permuted bodies. Disabling the inner recurrence (`System-1`) leaves direct voice-to-motor reflexes intact (`100%` sit, `93.8%` run) while collapsing `Bell → Sit` from **`87.5%` → `0.0%`**.

---

## 3. Reproduce in 1 Minute

```bash
# 1. Generate the 9 real 16 kHz Mandarin & brass bell WAV files (already cached in audio/)
python3 demos/02_voice_embodied_puppy/generate_audio.py

# 2. Run the full 16-blind-seed x 3-arm real 3D MuJoCo benchmark (~25s on CPU)
python3 demos/02_voice_embodied_puppy/run_voice_puppy.py

# 3. Render synchronized real-audio 3D MuJoCo video, GIF, and 4-panel figure (~25s)
MUJOCO_GL=egl python3 demos/02_voice_embodied_puppy/render_voice_puppy_video.py
python3 demos/02_voice_embodied_puppy/plot_voice_puppy_figure.py

# (Optional) Re-evolve fresh 1,292 B genomes from mu=0.0 (CUDA GPU or OpenMP CPU)
python3 demos/02_voice_embodied_puppy/evolve_puppy_dna.py
```
