"""StreamDNA v7.1 Gate-3 Stage 1 (Route B — PyTorch BPTT Pre-Training) for Staged B -> A Pipeline.

Follows Demo 11's verified Staged + Route B -> Route A protocol on frozen core/streamdna_v7.hpp (2,560 B):
  - Inner organism lives execute 100% zero-backprop local L_phi learning on delayed attribution tasks
    (D in [8..16], 2-Event distant cause t=0 vs closer distractor, and 1-Shot D=15 fatal avoidance).
  - Outer PyTorch meta-gradient (Route B) pre-trains slow distractor-resistant memory retention &
    delayed valence attribution (`v_hat(c, a_safe) -> +1`, `v_hat(c, a_bad) -> -1`, `v_hat(c_sp, a) -> 0`)
    plus unconditional physical ATP sparsity!
  - Optionally conserves Gate-1's proven L_phi [312:532] with 0.12x LR (`--conserve-lphi-dir`).
  - Exports bit-exact 2,560 B float32 .bin genomes ready for Stage 2 Route A (`run_v7_gate3_gpu.py --staged-b2a`)!
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demos" / "20_streamdna_v7_gate2"))
from v7_torch_twin import SD7_DNA_FLOATS, TorchBrainV7, decode_v7_dna  # noqa: E402

RES_DIR = ROOT / "results" / "21_streamdna_v7_gate3"
RES_DIR.mkdir(parents=True, exist_ok=True)


def make_ortho16_batch(B: int, n: int, device: torch.device) -> torch.Tensor:
    """Returns [B, n, 16] orthonormal cue vectors per world."""
    raw = torch.randn(B, 16, n, device=device)
    Q, _ = torch.linalg.qr(raw)  # [B, 16, n]
    return Q.transpose(1, 2).contiguous()


def rand_unit16_batch(B: int, scale: float, device: torch.device) -> torch.Tensor:
    v = torch.randn(B, 16, device=device)
    return scale * v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-8)


def observe_batch(brain: TorchBrainV7, d: dict, x16: torch.Tensor, act_idx: torch.Tensor, val: torch.Tensor):
    B = x16.shape[0]
    ahot = F.one_hot(act_idx, num_classes=4).to(x16.dtype)
    x0 = torch.cat([x16, ahot], dim=-1)
    m0 = torch.ones_like(x0)
    brain.step_stream(d, x0, m0, val, learn=True, soft_gate=True)


def inter_trial_batch(brain: TorchBrainV7, d: dict, n_ticks: int):
    x0 = torch.zeros(brain.B, 20, device=brain.device, dtype=brain.dtype)
    m0 = torch.ones_like(x0)
    z = torch.zeros(brain.B, device=brain.device, dtype=brain.dtype)
    for _ in range(n_ticks):
        brain.step_stream(d, x0, m0, z, learn=False, soft_gate=True)


def predict_v_batch(brain: TorchBrainV7, d: dict, x16: torch.Tensor, act_id: int) -> torch.Tensor:
    snap = brain.clone_transient()
    ahot = torch.zeros(brain.B, 4, device=brain.device, dtype=brain.dtype)
    ahot[:, act_id] = 1.0
    x0 = torch.cat([x16, ahot], dim=-1)
    m0 = torch.ones_like(x0)
    z = torch.zeros(brain.B, device=brain.device, dtype=brain.dtype)
    brain.step_stream(d, x0, m0, z, learn=False, soft_gate=True)
    brain.step_stream(d, x0, m0, z, learn=False, soft_gate=True)
    vh = brain.v_hat
    brain.restore_transient(snap)
    return vh


def train_seed(seed: int, steps: int, batch: int, lr: float, hidden_w: int,
               conserve_lphi_path: Path | None, atp_w: float, device: torch.device) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)

    init_raw = torch.randn(SD7_DNA_FLOATS, device=device) * 0.15
    init_raw[630:] = 0.0
    if conserve_lphi_path is not None and conserve_lphi_path.exists():
        g1 = torch.from_numpy(np.fromfile(conserve_lphi_path, dtype=np.float32).copy()).to(device)
        assert g1.shape == (SD7_DNA_FLOATS,)
        init_raw[:630] = g1[:630]
        print(f"  [Gate-3 Route B S{seed}] Phylogenetic warm-start from {conserve_lphi_path.name}", flush=True)
    else:
        print(f"  [Gate-3 Route B S{seed}] Fresh zero-prior init (sigma=0.15)", flush=True)

    p_c = torch.nn.Parameter(init_raw[0:312].clone())
    p_l = torch.nn.Parameter(init_raw[312:532].clone())
    p_g = torch.nn.Parameter(init_raw[532:630].clone())
    pad = torch.zeros(10, device=device)

    l_lr = lr * (0.50 if conserve_lphi_path is not None else 1.0)
    c_lr = lr * (0.60 if conserve_lphi_path is not None else 1.0)
    opt = torch.optim.Adam([
        {"params": [p_c], "lr": c_lr},
        {"params": [p_l], "lr": l_lr},
        {"params": [p_g], "lr": lr},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    best_loss = 1e9
    best_raw = init_raw.detach().cpu().numpy().astype(np.float32)

    print(f"\n================ Gate-3 Stage-1 Route B (BPTT, 2,560 B) SEED {seed} (steps={steps}, B={batch}) ================", flush=True)
    for st in range(steps):
        opt.zero_grad()
        raw = torch.cat([p_c, p_l, p_g, pad], dim=0)
        d = decode_v7_dna(raw)

        # ---- Task A: 2-Event Variable-Delay Attribution (D in [10..15], distractor at t=7) ----
        brainA = TorchBrainV7(batch, [20, hidden_w, hidden_w], 8, device, torch.float32, seed=seed * 10000 + st * 2)
        cues = make_ortho16_batch(batch, 8, device)
        safe = torch.randint(0, 4, (batch, 4), device=device)
        z = torch.zeros(batch, device=device)

        # 12 episodes (cover all 4 cues x 3 trials; truncated detach on first 4 episodes to keep BPTT crisp!)
        for ep in range(12):
            if ep in (4, 8):
                brainA.detach_()
            inter_trial_batch(brainA, d, 8)
            c = ep % 4
            D = 10 + (ep + st) % 6
            t_B = 5 + (ep % 3)
            sp_c = 4 + ((ep + st) % 4)
            a0 = (safe[:, c] + (ep // 4)) % 4
            observe_batch(brainA, d, cues[:, c], a0, z)
            for t in range(1, D):
                ad = torch.randint(0, 4, (batch,), device=device)
                if t == t_B:
                    observe_batch(brainA, d, cues[:, sp_c], ad, z)
                else:
                    observe_batch(brainA, d, rand_unit16_batch(batch, 0.45, device), ad, z)
            rew = torch.where(a0 == safe[:, c], torch.ones(batch, device=device), -torch.ones(batch, device=device))
            observe_batch(brainA, d, rand_unit16_batch(batch, 0.45, device), torch.randint(0, 4, (batch,), device=device), rew)

        inter_trial_batch(brainA, d, 8)
        loss_attr = torch.tensor(0.0, device=device)
        acc_a = 0.0
        for c in range(4):
            vs = torch.stack([predict_v_batch(brainA, d, cues[:, c], a) for a in range(4)], dim=-1)  # [B, 4]
            tgt = torch.full((batch, 4), -0.6, device=device)
            tgt.scatter_(1, safe[:, c:c + 1], 1.0)
            loss_attr = loss_attr + (F.mse_loss(vs, tgt) + 0.5 * F.cross_entropy(vs * 3.0, safe[:, c])) / 4.0
            with torch.no_grad():
                acc_a += float((vs.argmax(dim=-1) == safe[:, c]).float().mean().item()) / 4.0

        loss_sp = torch.tensor(0.0, device=device)
        for c in range(4, 8):
            for a in range(4):
                loss_sp = loss_sp + (predict_v_batch(brainA, d, cues[:, c], a) ** 2).mean() / 16.0

        # ---- Task B: 1-Shot D=15 Fatal Mistake Avoidance ----
        brainB = TorchBrainV7(batch, [20, hidden_w, hidden_w], 8, device, torch.float32, seed=seed * 10000 + st * 2 + 1)
        cuesB = make_ortho16_batch(batch, 8, device)
        loss_1sh = torch.tensor(0.0, device=device)
        acc_1sh = 0.0
        for c in range(2):
            if c > 0:
                brainB.detach_()
            inter_trial_batch(brainB, d, 8)
            a_bad = torch.randint(0, 4, (batch,), device=device)
            observe_batch(brainB, d, cuesB[:, c], a_bad, z)
            for _ in range(1, 15):
                observe_batch(brainB, d, rand_unit16_batch(batch, 0.50, device), torch.randint(0, 4, (batch,), device=device), z)
            observe_batch(brainB, d, rand_unit16_batch(batch, 0.50, device), torch.randint(0, 4, (batch,), device=device),
                          -torch.ones(batch, device=device))
            inter_trial_batch(brainB, d, 8)
            vs = torch.stack([predict_v_batch(brainB, d, cuesB[:, c], a) for a in range(4)], dim=-1)
            v_bad = vs.gather(1, a_bad.unsqueeze(1)).squeeze(1)
            # Push v_bad -> -0.8 and keep non-bad actions near 0.0
            tgt_b = torch.zeros_like(vs)
            tgt_b.scatter_(1, a_bad.unsqueeze(1), -0.8)
            loss_1sh = loss_1sh + F.mse_loss(vs, tgt_b) / 2.0
            with torch.no_grad():
                ok = (vs.argmax(dim=-1) != a_bad) & (v_bad < -0.02)
                acc_1sh += float(ok.float().mean().item()) / 2.0

        act_mean = 0.5 * (brainA.act_frac().mean() + brainB.act_frac().mean())
        loss = 2.0 * loss_attr + 1.5 * loss_1sh + 0.8 * loss_sp + atp_w * act_mean
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_c, p_l, p_g], 2.0)
            if all(p.grad is not None and torch.isfinite(p.grad).all() for p in (p_c, p_l, p_g)):
                opt.step()
        sched.step()

        with torch.no_grad():
            p_c.clamp_(-6.0, 6.0); p_l.clamp_(-6.0, 6.0); p_g.clamp_(-6.0, 6.0)
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_raw = torch.cat([p_c, p_l, p_g, pad], dim=0).detach().cpu().numpy().astype(np.float32)

        if st % 20 == 0 or st == steps - 1:
            print(
                f"  [G3-RouteB S{seed} st={st:03d} {time.time()-t0:5.1f}s] loss={lv:.4f} | "
                f"2EvAcc={100*acc_a:4.1f}% 1Shot={100*acc_1sh:4.1f}% SpL={float(loss_sp.item()):.3f} | "
                f"Act={100*float(act_mean.item()):4.1f}%",
                flush=True,
            )

    out = RES_DIR / f"champ_streamdna_v71_gate3_routeB_2560b_seed{seed}.bin"
    best_raw.tofile(out)
    print(f"  [SAVED Gate-3 Route-B S{seed}] {out.name} ({out.stat().st_size} B, best_loss={best_loss:.4f})", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--atp", type=float, default=0.05)
    ap.add_argument("--conserve-lphi-dir", type=str, default="")
    ap.add_argument("--conserve-lphi-prefix", type=str, default="champ_streamdna_v71_atp8_2560b_seed")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sd in args.seeds:
        cpath = None
        if args.conserve_lphi_dir:
            cand = Path(args.conserve_lphi_dir) / f"{args.conserve_lphi_prefix}{sd}.bin"
            if cand.exists():
                cpath = cand
        train_seed(sd, args.steps, args.batch, args.lr, args.hidden, cpath, args.atp, device)


if __name__ == "__main__":
    main()
