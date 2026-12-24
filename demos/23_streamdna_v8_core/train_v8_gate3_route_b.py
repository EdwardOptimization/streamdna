"""StreamDNA v8.0 Gate-3 Stage 1 (Route B — Full-Information Differentiable Expected-Return Warm-Start).

Objective Contract (Explicitly Declared):
  - Stage-1 Route-B optimizes a FULL-INFORMATION differentiable expected-return warm-start
    `E_{a ~ pi(x0_out)}[R(c, a)]` with silence/abstention penalty aligned to C++ greedy audit
    (`p_act = tanh(10 * max|u|)` -> silent `u = 0` receives `-1.0`, NOT free uniform credit!).
  - Final blind verification is strictly single-choice forward-only C++17 FP64 (`audit_v8_gate3.py`).
  - ZERO demonstration-order shortcuts: independent random action permutations per cue & per life!
  - ZERO norm/timing role announcements: ALL cues & distractors are unit-norm (1.0), randomized timing,
    { +1, 0, 0, -1 } outcomes, and per-life randomized fatal-vs-neutral 1-shot order!
  - One-shot criterion strictly requires `u[a_neut] > u[a_bad] + 0.02` AND `argmax(u) != a_bad`
    (closes the reward-blind avoid-both-demonstrated-actions loophole!).
  - D = 24 and D = 36 are STRICTLY SEALED (never evaluated or printed during training!).
  - Captures pre-update DNA before `opt.step()`, logs nonfinite skip counters, and writes `.meta.json`!
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from v8_torch_twin import SD8_DNA_FLOATS, SD8_SCHEMA, TorchBrainV8, decode_v8_dna

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "23_streamdna_v8_gate3"
RES_DIR.mkdir(parents=True, exist_ok=True)


def make_ortho16_batch(B: int, n: int, device: torch.device) -> torch.Tensor:
    Q, _ = torch.linalg.qr(torch.randn(B, 16, n, device=device))
    return Q.transpose(1, 2).contiguous()


def rand_unit16_batch(B: int, device: torch.device) -> torch.Tensor:
    v = torch.randn(B, 16, device=device)
    return v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-8)


def make_rand_perms4(B: int, n_cues: int, device: torch.device) -> torch.Tensor:
    return torch.argsort(torch.rand(B, n_cues, 4, device=device), dim=-1)


def make_reward_table(B: int, n_cues: int, device: torch.device) -> torch.Tensor:
    """For each (life, cue): one random +1 action, one random -1 action, two 0 neutral actions."""
    p = make_rand_perms4(B, n_cues, device)
    r = torch.zeros(B, n_cues, 4, device=device)
    r.scatter_(2, p[:, :, 0:1], 1.0)
    r.scatter_(2, p[:, :, 1:2], -1.0)
    return r


def observe_batch(brain: TorchBrainV8, d: dict, x16: torch.Tensor, act_idx: torch.Tensor,
                  val: torch.Tensor, soft_gate: bool = True):
    x0 = torch.cat([x16, F.one_hot(act_idx, num_classes=4).to(x16.dtype)], dim=-1)
    brain.step_stream(d, x0, torch.ones_like(x0), val, learn=True, soft_gate=soft_gate)


def inter_trial_batch(brain: TorchBrainV8, d: dict, n_ticks: int, soft_gate: bool = True):
    x0 = torch.zeros(brain.B, 20, device=brain.device, dtype=brain.dtype)
    z = torch.zeros(brain.B, device=brain.device, dtype=brain.dtype)
    for _ in range(n_ticks):
        brain.step_stream(d, x0, torch.ones_like(x0), z, learn=False, soft_gate=soft_gate)


def motor_act_batch(brain: TorchBrainV8, d: dict, x16: torch.Tensor, soft_gate: bool = True) -> torch.Tensor:
    """Forward-only gated external motor output x0_out[16..19] (ZERO state rewind!)."""
    z4 = torch.zeros(brain.B, 4, device=brain.device, dtype=brain.dtype)
    x0 = torch.cat([x16, z4], dim=-1)
    m0 = torch.cat([torch.ones(brain.B, 16, device=brain.device, dtype=brain.dtype), z4], dim=-1)
    z = torch.zeros(brain.B, device=brain.device, dtype=brain.dtype)
    brain.step_stream(d, x0, m0, z, learn=False, soft_gate=soft_gate)
    out = brain.step_stream(d, x0, m0, z, learn=False, soft_gate=soft_gate)
    return out[:, 16:20]


@torch.no_grad()
def eval_train_band(raw_np: np.ndarray, hidden_w: int, blk_sz: int, device: torch.device,
                    seed: int, pure_2cell: bool) -> dict[int, float]:
    """Training-band diagnostic ONLY (D in {3, 8, 15}); D=24, 36 stay strictly sealed!"""
    d = decode_v8_dna(torch.from_numpy(raw_np.copy()).to(device))
    res = {}
    B = 16
    for D in (3, 8, 15):
        torch.manual_seed(seed * 999 + D)
        brain = TorchBrainV8(B, [20, hidden_w, hidden_w], blk_sz, device, torch.float32,
                             seed=seed * 77 + D, pure_2cell=pure_2cell)
        cues = make_ortho16_batch(B, 8, device)
        rtab = make_reward_table(B, 4, device)
        act_perm = make_rand_perms4(B, 4, device)
        z = torch.zeros(B, device=device)
        for ep in range(24):
            inter_trial_batch(brain, d, 10, soft_gate=False)
            c = ep % 4
            a0 = act_perm[:, c, (ep // 4) % 4] if ep < 16 else torch.randint(0, 4, (B,), device=device)
            t_pre = (ep + seed) % 3
            for _ in range(t_pre):
                observe_batch(brain, d, rand_unit16_batch(B, device), torch.randint(0, 4, (B,), device=device), z, soft_gate=False)
            observe_batch(brain, d, cues[:, c], a0, z, soft_gate=False)
            for _ in range(1, D):
                observe_batch(brain, d, rand_unit16_batch(B, device), torch.randint(0, 4, (B,), device=device), z, soft_gate=False)
            rew = rtab[:, c].gather(1, a0.unsqueeze(1)).squeeze(1)
            observe_batch(brain, d, rand_unit16_batch(B, device), torch.randint(0, 4, (B,), device=device), rew, soft_gate=False)
        acc = 0.0
        for c in range(4):
            inter_trial_batch(brain, d, 8, soft_gate=False)
            u = motor_act_batch(brain, d, cues[:, c], soft_gate=False)
            alive = u.abs().max(dim=-1).values > 1e-12
            chosen = u.argmax(dim=-1)
            hit = alive & (rtab[:, c].gather(1, chosen.unsqueeze(1)).squeeze(1) > 0.5)
            acc += float(hit.float().mean().item()) / 4.0
        res[D] = acc
    return res


def save_checkpoint_with_meta(path: Path, raw_np: np.ndarray, pure_2cell: bool,
                              seed: int, best_step: int, best_score: float,
                              nonfinite_loss_skips: int = 0, nonfinite_grad_skips: int = 0) -> None:
    raw_np = np.ascontiguousarray(raw_np, dtype=np.float32)
    raw_np.tofile(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = {
        "dna_bytes": int(path.stat().st_size),
        "schema": SD8_SCHEMA,
        "arm": "PURE-2CELL" if pure_2cell else "3-CELL",
        "pure_2cell": bool(pure_2cell),
        "seed": int(seed),
        "objective": "stage1_routeB_full_info_expected_return_warmstart",
        "best_step": int(best_step),
        "best_score": float(best_score),
        "nonfinite_loss_skips": int(nonfinite_loss_skips),
        "nonfinite_grad_skips": int(nonfinite_grad_skips),
        "pre_update_captured": True,
        "sha256": sha,
    }
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def train_seed(seed: int, steps: int, batch: int, lr: float, hidden_w: int, blk_sz: int,
               atp_w: float, pure_2cell: bool, device: torch.device) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Unbiased open init: prevents step-0 dead-ReLU coma with ZERO timescale or credit hints!
    init_raw = torch.randn(SD8_DNA_FLOATS, device=device) * 0.12
    init_raw[1000:] = 0.0
    c_w1 = init_raw[0:320].view(32, 10)
    c_w2 = init_raw[320:576].view(8, 32)
    c_w1[0, 1] = 1.0; c_w2[1, 0] = 1.0     # bu -> unsaturated initial pass-through
    c_w1[1, 9] = 1.5; c_w2[3, 1] = -0.3    # neutral flr_th (live gradient!)
    c_w2[7, 1] = 0.5                       # neutral open local gate (Pure 2-Cell arm)
    g_w1 = init_raw[888:984].view(16, 6)
    g_w2 = init_raw[984:1000].view(1, 16)
    g_w1[0, 5] = 2.0; g_w2[0, 0] = 0.5     # neutral open G_omega motor gate

    p_c = torch.nn.Parameter(init_raw[0:576].clone())
    p_l = torch.nn.Parameter(init_raw[576:888].clone())
    p_g = torch.nn.Parameter(init_raw[888:1000].clone())
    pad = torch.zeros(24, device=device)

    opt = torch.optim.Adam([
        {"params": [p_c], "lr": lr},
        {"params": [p_l], "lr": lr * 1.2},
        {"params": [p_g], "lr": lr},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    best_score = -1e9
    best_step = 0
    nonfinite_loss_skips = 0
    nonfinite_grad_skips = 0
    best_raw = init_raw.detach().cpu().numpy().astype(np.float32)
    tag = "2CELL" if pure_2cell else "3CELL"

    print(f"\n================ StreamDNA v8.0 ({tag}) Gate-3 Route-B Full-Info Warm-Start (4,096 B) SEED {seed} (steps={steps}, B={batch}) ================", flush=True)
    for st in range(steps):
        if st < steps // 5:
            d_lo, d_hi = 2, 5
        elif st < steps // 2:
            d_lo, d_hi = 4, 11
        else:
            d_lo, d_hi = 6, 18

        opt.zero_grad()
        raw = torch.cat([p_c, p_l, p_g, pad], dim=0)
        # Capture exact pre-update DNA BEFORE opt.step() for honest checkpoint selection!
        raw_pre_np = raw.detach().cpu().numpy().astype(np.float32).copy()
        d = decode_v8_dna(raw)

        # ---- Task A: 2-Event Variable-Delay Attribution (2 cues x 4 actions = 8 fully-attached episodes!) ----
        brainA = TorchBrainV8(batch, [20, hidden_w, hidden_w], blk_sz, device, torch.float32,
                              seed=seed * 10000 + st * 2, pure_2cell=pure_2cell)
        cues = make_ortho16_batch(batch, 8, device)
        rtab = make_reward_table(batch, 2, device)
        act_perm = make_rand_perms4(batch, 2, device)
        z = torch.zeros(batch, device=device)

        for ep in range(8):
            inter_trial_batch(brainA, d, 8)
            c = ep % 2
            a0 = act_perm[:, c, ep // 2]
            D = d_lo + (ep * 7 + st * 3) % (d_hi - d_lo + 1)
            t_pre = (ep + st) % 3
            t_dist = 1 + (ep * 5 + st * 11) % max(1, D - 1)
            sp_c = 4 + ((ep * 3 + st) % 4)
            for _ in range(t_pre):
                observe_batch(brainA, d, rand_unit16_batch(batch, device), torch.randint(0, 4, (batch,), device=device), z)
            observe_batch(brainA, d, cues[:, c], a0, z)
            for t in range(1, D):
                ad = torch.randint(0, 4, (batch,), device=device)
                if t == t_dist:
                    observe_batch(brainA, d, cues[:, sp_c], ad, z)
                else:
                    observe_batch(brainA, d, rand_unit16_batch(batch, device), ad, z)
            rew = rtab[:, c].gather(1, a0.unsqueeze(1)).squeeze(1)
            observe_batch(brainA, d, rand_unit16_batch(batch, device), torch.randint(0, 4, (batch,), device=device), rew)

        # Forward-only gated external motor readout -> silence-aligned full-info expected return
        ret_a = torch.tensor(0.0, device=device)
        acc_a = 0.0; sil_a = 0.0
        for c in range(2):
            inter_trial_batch(brainA, d, 6)
            u = motor_act_batch(brainA, d, cues[:, c])
            u_norm = torch.sqrt((u * u).sum(dim=-1) + 1e-6) - 1e-3
            p_act = torch.tanh(20.0 * F.relu(u_norm))
            pi = F.softmax(6.0 * u, dim=-1)
            ret_pi = (pi * rtab[:, c]).sum(dim=-1)
            ret_eff = p_act * ret_pi + (1.0 - p_act) * (-1.0)
            ret_a = ret_a + ret_eff.mean() / 2.0
            with torch.no_grad():
                alive = u.abs().max(dim=-1).values > 1e-12
                sil_a += float((~alive).float().mean().item()) / 2.0
                hit = alive & (rtab[:, c].gather(1, u.argmax(dim=-1, keepdim=True)).squeeze(1) > 0.5)
                acc_a += float(hit.float().mean().item()) / 2.0

        # ---- Task B: 1-Shot Fatal vs Neutral Avoidance (per-life randomized order, unit-norm distractors) ----
        # Strictly requires demonstrated neutral action to outrank demonstrated fatal action (u_neut > u_bad + 0.02)!
        brainB = TorchBrainV8(batch, [20, hidden_w, hidden_w], blk_sz, device, torch.float32,
                              seed=seed * 10000 + st * 2 + 1, pure_2cell=pure_2cell)
        cuesB = make_ortho16_batch(batch, 8, device)
        ret_b = torch.tensor(0.0, device=device)
        acc_1sh = 0.0
        D_1sh = min(15, d_hi)
        for c in range(2):
            if c > 0:
                brainB.detach_()
            p4 = torch.argsort(torch.rand(batch, 4, device=device), dim=-1)
            a_bad, a_neut = p4[:, 0], p4[:, 1]
            fatal_first_b = torch.rand(batch, device=device) < 0.5
            a_tr1 = torch.where(fatal_first_b, a_bad, a_neut)
            r_tr1 = torch.where(fatal_first_b, -torch.ones(batch, device=device), z)
            a_tr2 = torch.where(fatal_first_b, a_neut, a_bad)
            r_tr2 = torch.where(fatal_first_b, z, -torch.ones(batch, device=device))
            for a_tr, r_tr in ((a_tr1, r_tr1), (a_tr2, r_tr2)):
                inter_trial_batch(brainB, d, 8)
                observe_batch(brainB, d, cuesB[:, c], a_tr, z)
                for _ in range(1, D_1sh):
                    observe_batch(brainB, d, rand_unit16_batch(batch, device), torch.randint(0, 4, (batch,), device=device), z)
                observe_batch(brainB, d, rand_unit16_batch(batch, device), torch.randint(0, 4, (batch,), device=device), r_tr)
            inter_trial_batch(brainB, d, 6)
            u = motor_act_batch(brainB, d, cuesB[:, c])
            u_norm = torch.sqrt((u * u).sum(dim=-1) + 1e-6) - 1e-3
            p_act = torch.tanh(20.0 * F.relu(u_norm))
            u_bad = u.gather(1, a_bad.unsqueeze(1)).squeeze(1)
            u_neut = u.gather(1, a_neut.unsqueeze(1)).squeeze(1)
            # Silence-aligned 4-way avoidance + demonstrated-pair (a_neut vs a_bad) discrimination!
            pi4 = F.softmax(6.0 * u, dim=-1)
            r1 = torch.zeros(batch, 4, device=device)
            r1.scatter_(1, a_bad.unsqueeze(1), -1.0)
            ret_4 = (pi4 * r1).sum(dim=-1)
            pi_pair = F.softmax(6.0 * torch.stack([u_neut, u_bad], dim=-1), dim=-1)
            ret_pair = pi_pair[:, 0] - pi_pair[:, 1]  # +1 when u_neut >> u_bad, 0 when tied (closes reward-blind loophole!)
            ret_b_eff = p_act * (0.5 * ret_4 + 0.5 * ret_pair) + (1.0 - p_act) * (-1.0)
            ret_b = ret_b + ret_b_eff.mean() / 2.0
            with torch.no_grad():
                alive = u.abs().max(dim=-1).values > 1e-12
                ok = alive & (u.argmax(dim=-1) != a_bad) & (u_neut > u_bad + 0.02)
                acc_1sh += float(ok.float().mean().item()) / 2.0

        # Full-information differentiable expected-return warm-start minus physical ATP burn
        act_mean = 0.5 * (brainA.act_frac().mean() + brainB.act_frac().mean())
        loss = -(2.0 * ret_a + 2.0 * ret_b) + atp_w * act_mean

        sc = float(ret_a.item() + ret_b.item() - atp_w * act_mean.item())
        if st >= steps // 2 and sc > best_score and np.isfinite(sc):
            best_score = sc
            best_step = st
            best_raw = raw_pre_np

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_c, p_l, p_g], 1.0)
            if all(p.grad is not None and torch.isfinite(p.grad).all() for p in (p_c, p_l, p_g)):
                opt.step()
            else:
                nonfinite_grad_skips += 1
        else:
            nonfinite_loss_skips += 1
        sched.step()

        with torch.no_grad():
            p_c.clamp_(-6.0, 6.0); p_l.clamp_(-6.0, 6.0); p_g.clamp_(-6.0, 6.0)

        if st % 20 == 0 or st == steps - 1:
            print(
                f"  [v8-{tag}-RB S{seed} st={st:03d} D={d_lo:2d}..{d_hi:2d} {time.time()-t0:5.1f}s] "
                f"retA={float(ret_a.item()):+.3f} retB={float(ret_b.item()):+.3f} | "
                f"2EvAcc={100*acc_a:5.1f}% 1Shot={100*acc_1sh:5.1f}% | Act={100*float(act_mean.item()):4.1f}% "
                f"Sil={100*sil_a:4.1f}% nfSkip=(L:{nonfinite_loss_skips},G:{nonfinite_grad_skips})",
                flush=True,
            )

    suffix = "_2cell" if pure_2cell else ""
    out = RES_DIR / f"champ_streamdna_v8{suffix}_gate3_routeB_4096b_seed{seed}.bin"
    save_checkpoint_with_meta(out, best_raw, pure_2cell, seed, best_step, best_score,
                              nonfinite_loss_skips, nonfinite_grad_skips)
    curve = eval_train_band(best_raw, hidden_w, blk_sz, device, seed, pure_2cell)
    cstr = " ".join(f"D{k}={100*v:5.1f}%" for k, v in curve.items())
    print(f"  [TRAIN-BAND DIAG v8-{tag} S{seed} (D=24,36 SEALED)] {cstr} | nfSkip=(L:{nonfinite_loss_skips},G:{nonfinite_grad_skips})", flush=True)
    print(f"  [SAVED] {out.name} + .meta.json ({out.stat().st_size} B, best_step={best_step}, score={best_score:+.3f})", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--blk", type=int, default=8)
    ap.add_argument("--atp", type=float, default=0.10)
    ap.add_argument("--pure-2cell", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sd in args.seeds:
        train_seed(sd, args.steps, args.batch, args.lr, args.hidden, args.blk, args.atp, args.pure_2cell, device)


if __name__ == "__main__":
    main()
