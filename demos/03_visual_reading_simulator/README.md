# Demo 03: Visual Reading → Covert Silent Subvocalization → 3D Action (Conjecture C5 Proof)

> **Core Proof (Conjecture C5):** Written text is a **discrete external medium**, not the computational engine of intelligence.  
> When a literate nervous system sees a character (`坐`, `跑`, `跳`), reading works ONLY because visual perception triggers **covert silent inner speech ("默念", `max|u_think| ≡ 0.0`)** inside the continuous internal cortical simulator — which then drives 3D physical action.

![Demo 03: Zero-OCR 0 dB Silent-Room Visual Reading 3D Puppy](../../media/demo_visual_reading.gif)

Watch the full video (with live PiP puppy `head_cam` eye view): [`media/demo_visual_reading.mp4`](../../media/demo_visual_reading.mp4)

![Demo 03 Flagship Figure](../../media/fig3_visual_reading.png)

---

## 1. Zero Re-Evolution & Strict Anti-Cheating Protocol

1. **ZERO Re-Evolution of the Sealed `1,292 B` DNA**: Uses the **exact unmodified `core/unified_cortex.hpp` (`v3.2`)** AND the **exact already-sealed `1,292 B` binary** from Demo 02 ([`champ_voice_puppy_v2_seed101.bin`](../../results/02_voice_embodied_puppy/champ_voice_puppy_v2_seed101.bin)) — which never saw a single camera pixel, Chinese character, MuJoCo physics frame, or Mandarin utterance during evolution!
2. **Real 3D MuJoCo Signboard + Real Ego-Centric `head_cam` RGB**: Physical flashcards (`坐`, `跑`, `跳`, unseen tilted/blurred `坐`, unseen OOD `猫`, blank easel) stand on a 3D wooden easel inside MuJoCo. The puppy sees them strictly through a forehead camera (`head_cam`, `96×96` RGB) feeding a **fixed, untrained 12D biological V1 oriented-edge retina** (**zero OCR, zero CNN, zero VLM, zero text tokens**).
3. **One Unified 32D Continuous Sensory Manifold + 20D Randomly Permuted Muscles**:
   - Sensory (`32D`): `12D` V1 Retina + `12D` STRF Cochlea + `8D` Muscle-Spindle Proprioception.
   - Actuators (`20D`): `8` real MuJoCo limb servos + `12` vocal-tract muscles, **randomly permuted per blind life**.
4. **Authentic Literacy Development (ZERO Physical Action During Reading Lessons)**:
   - **Phase 0**: Spontaneous limb + vocal babbling (blank easel, silent room).
   - **Phase 1–3 (Illiterate Puppy)**: Learns 3D **Sit**, **Zero-CPG Run**, and **4-Paw Jump** purely from raw `16 kHz` speech (blank easel).
   - **Phase 4 (Reading Lessons)**: Sees real 3D flashcards (`坐`, `跑`, `跳`) paired **only** with speech sounds (`坐下`, `跑步`, `跳起来`) — **zero physical sitting, running, or jumping during reading lessons!**

---

## 2. Blind `0 dB` Silent-Room Results (16 Random 20-DoF Permutations)

| Blind Test (`plastic = False`, `0 dB` Audio Silence for Reading) | Unified StreamDNA v3.2 (`1,292 B`) | Ablation: No Myelin | Ablation: System-1 (No Inner Simulator) |
|---|---:|---:|---:|
| Direct Voice `"坐下"` (Blank Board, Illiterate Reflex) | **`100.0%`** | `100.0%` | **`100.0%`** |
| **0 dB Silence · Read `坐` Card → Silent Subvocal → 3D Sit** | **`81.2%`** (`st=0.9`, **`u_think ≡ 0.0`**) | `62.5%` | **`0.0%`** (`st=0.0`) |
| **0 dB Silence · Read `跑` Card → Silent Subvocal → Zero-CPG Run** | **`87.5%`** (`+0.17 m/s`, `u_think ≡ 0.0`) | `75.0%` | **`0.0%`** (`st=0.0`) |
| **0 dB Silence · Read `跳` Card → Silent Subvocal → 4-Paw Jump** | **`81.2%`** (`+5.8 cm`, `u_think ≡ 0.0`) | `56.2%` | **`0.0%`** (`st=0.0`) |
| **0 dB Silence · Read UNSEEN Tilted/Blurred `坐` Card → 3D Sit** | **`75.0%`** (`u_think ≡ 0.0`) | `62.5%` | **`0.0%`** (`st=0.0`) |
| **0 dB Silence · Read UNSEEN OOD `猫` Card → Honest Silence** | **`100.0%`** (`max\|u\| = 0.000`) | `100.0%` | `100.0%` |
| Active SparseCortex Columns (Auto-Recruited) | `11.0` | `11.0` | `11.0` |

**Causal Proof of Conjecture C5**: Disabling the internal cortical simulator (`System-1`) leaves direct spoken `"坐下"` completely intact (`100.0%`), yet collapses **every single visual reading test (`坐`, `跑`, `跳`, `Unseen 坐`) from `75%–87.5%` down to `0.0%`**. Meanwhile disabling myelin protection drops all four reading tests by `12.5–25.0` percentage points under 11-column cross-modal continual learning.

---

## 3. Reproduce in 1 Minute

```bash
# 1. Run the 16-blind-seed x 3-arm 0 dB silent-room 3D MuJoCo reading benchmark (~30s)
MUJOCO_GL=egl python3 demos/03_visual_reading_simulator/run_visual_reading.py

# 2. Render PiP head_cam 3D video, GIF, and 4-panel figure (~25s)
MUJOCO_GL=egl python3 demos/03_visual_reading_simulator/render_reading_video.py
MUJOCO_GL=egl python3 demos/03_visual_reading_simulator/plot_reading_figure.py
```
