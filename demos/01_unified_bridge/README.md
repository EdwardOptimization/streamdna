# Demo 01 · Stage-2 Unlabeled Unified Embodied Bridge (`v3.2`, `1,292 B`, 3 Independent Seeds)

Proves in one self-contained C++17/CUDA benchmark that **a single `1,292 B` immutable DNA (`323 float32`, featuring one unlabeled `9 → 12 → 5 + skip` residual micro-circuit $M_\theta$)** co-evolved from `0.0` with **zero freezing, zero `if`-branches, zero named cognitive modules, and zero external babbling/mirror/inhibition calls** simultaneously achieves across `3` independent evolutionary seeds × `32` blind FP64 lives (`288/288` bit-exact replay):
- **`0.963`** motor imitation, **`0.777`** live 2-limb powerless self-healing (`F ≡ 0 N`), **`0.958`** zero-forgetting Block-1 retention
- **`100%` 1-hop / `85.4%` 2-hop / `67.7%` 3-hop / `51.0%` UNSEEN 4-hop** (best `84.4%`) with monotonic emergent zero-torque silent steps (`0.33 → 3.44 → 4.19`, `max|think_u| ≡ 0.0e+00`)
- **`76.0%`** counterfactual pain avoidance (`seed303: 90.6%`), **`68.0%`** epistemic curiosity (`y[4]`), **`97.9%`** OOD silence, and **`3.1×`** better zero-retrain H3 lifelong scaling (`38.9` vs `12.4/256`) than Online BP+EWC — beating BOTH `A_System1_Reactive` and `B_Split_FrozenCerebellum` on `3/3` independent seeds (`10.993 ± 0.782`).

- `bridge_env.hpp` — Shared GPU/CPU 8-DoF coupled physics + collision-free 5-phase embodied/cognitive evaluator (strictly via `step()`)
- `train_bridge_gpu.cu` — CUDA batch evaluator (`-arch=sm_89` / Blackwell compatible)
- `eval_bridge_cpu.cpp` — Native OpenMP C++17 FP64 blind evaluator + 256-maneuver H3 sweep + Online BP+EWC baseline
- `run_bridge_gpu.py` — Full 3-seed Four-Pillar Bilevel PGPE-ClipUp runner with zero-sign-prior developmental wake-up
- `plot_hero_figures.py` — Generates `media/fig1_unified_bridge.png`
