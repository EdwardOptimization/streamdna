"""StreamDNA v7.1 Gate-3 Stage 1 (Route B — Progressive Curriculum BPTT) for Staged B -> A Pipeline.

Follows Demo 11's verified Staged + Route B -> Route A protocol on frozen core/streamdna_v7.hpp (2,560 B):
  - Inner organism lives execute 100% zero-backprop local L_phi learning on delayed attribution tasks.
  - Progressive delay curriculum: D ramps smoothly 1..3 -> 3..7 -> 6..12 -> 10..16 across outer BPTT steps
    so exact gradients can discover distractor-resistant working-memory latching without zero-signal collapse!
  - Hardened 1-Shot metric requires v_bad < mean(v_other) - 0.05 (prevents constant-negative cheating).
  - Runs an exact hard-gate (soft_gate=False) per-delay D=[1,2,4,8,12,15] readout at the end of training!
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
    raw = torch.randn(B, 16, n, device=device)
    Q, _ = torch.linalg.qr(raw)
    return Q.transpose(1, 2).contiguous()


def rand_unit16_batch(B: int, scale: float, device: torch.device) -> torch.Tensor:
    v = torch.randn(B, 16, device=device)
    return scale * v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-8)


def observe_batch(brain: TorchBrainV7, d: dict, x16: torch.Tensor, act_idx: torch.Tensor,
                  val: torch.Tensor, soft_gate: bool = True):
    ahot = F.one_hot(act_idx, num_classes=4).to(x16.dtype)
    x0 = torch.cat([x16, ahot], dim=-1)
    m0 = torch.ones_like(x0)
    brain.step_stream(d, x0, m0, val, learn=True, soft_gate=soft_gate)


def inter_trial_batch(brain: TorchBrainV7, d: dict, n_ticks: int, soft_gate: bool = True):
    x0 = torch.zeros(brain.B, 20, device=brain.device, dtype=brain.dtype)
    m0 = torch.ones_like(x0)
    z = torch.zeros(brain.B, device=brain.device, dtype=brain.dtype)
    for _ in range(n_ticks):
        brain.step_stream(d, x0, m0, z, learn=False, soft_gate=soft_gate)


def predict_v_batch(brain: TorchBrainV7, d: dict, x16: torch.Tensor, act_id: int,
                    soft_gate: bool = True) -> torch.Tensor:
    snap = brain.clone_transient()
    ahot = torch.zeros(brain.B, 4, device=brain.device, dtype=brain.dtype)
    ahot[:, act_id] = 1.0
    x0 = torch.cat([x16, ahot], dim=-1)
    m0 = torch.ones_like(x0)
    z = torch.zeros(brain.B, device=brain.device, dtype=brain.dtype)
    brain.step_stream(d, x0, m0, z, learn=False, soft_gate=soft_gate)
    brain.step_stream(d, x0, m0, z, learn=False, soft_gate=soft_gate)
    vh = brain.v_hat
    brain.restore_transient(snap)
    return vh


@torch.no_grad()
def eval_delay_curve(raw_np: np.ndarray, hidden_w: int, device: torch.device, seed: int) -> dict[int, float]:
    d = decode_v7_dna(torch.from_numpy(raw_np.copy()).to(device))
    res = {}
    B = 16
    for D in (1, 2, 4, 8, 12, 15):
        torch.manual_seed(seed * 999 + D)
        brain = TorchBrainV7(B, [20, hidden_w, hidden_w], 8, device, torch.float32, seed=seed * 77 + D)
        cues = make_ortho16_batch(B, 8, device)
        safe = torch.randint(0, 4, (B, 4), device=device)
        z = torch.zeros(B, device=device)
        for ep in range(20):
            inter_trial_batch(brain, d, 10, soft_gate=False)
            c = ep % 4
            a0 = (safe[:, c] + (ep // 4)) % 4
            observe_batch(brain, d, cues[:, c], a0, z, soft_gate=False)
            for _ in range(1, D):
                observe_batch(brain, d, rand_unit16_batch(B, 0.50, device), torch.randint(0, 4, (B,), device=device), z, soft_gate=False)
            rew = torch.where(a0 == safe[:, c], torch.ones(B, device=device), -torch.ones(B, device=device))
            observe_batch(brain, d, rand_unit16_batch(B, 0.50, device), torch.randint(0, 4, (B,), device=device), rew, soft_gate=False)
        inter_trial_batch(brain, d, 10, soft_gate=False)
        acc = 0.0
        for c in range(4):
            vs = torch.stack([predict_v_batch(brain, d, cues[:, c], a, soft_gate=False) for a in range(4)], dim=-1)
            acc += float((vs.argmax(dim=-1) == safe[:, c]).float().mean().item()) / 4.0
        res[D] = acc
    return res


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

    opt = torch.optim.Adam([
        {"params": [p_c], "lr": lr},
        {"params": [p_l], "lr": lr},
        {"params": [p_g], "lr": lr},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    best_long_acc = -1.0
    best_raw = init_raw.detach().cpu().numpy().astype(np.float32)

    print(f"\n================ Gate-3 Stage-1 Route B (Curriculum BPTT, 2,560 B) SEED {seed} (steps={steps}, B={batch}) ================", flush=True)
    for st in range(steps):
        # Progressive delay curriculum so BPTT discovers distractor-immune latching smoothly!
        if st < steps // 5:
            d_lo, d_hi = 1, 3
        elif st < (2 * steps) // 5:
            d_lo, d_hi = 2, 6
        elif st < (3 * steps) // 5:
            d_lo, d_hi = 5, 11
        else:
            d_lo, d_hi = 9, 16

        opt.zero_grad()
        raw = torch.cat([p_c, p_l, p_g, pad], dim=0)
        d = decode_v7_dna(raw)

        # ---- Task A: 2-Event Variable-Delay Attribution ----
        brainA = TorchBrainV7(batch, [20, hidden_w, hidden_w], 8, device, torch.float32, seed=seed * 10000 + st * 2)
        cues = make_ortho16_batch(batch, 8, device)
        safe = torch.randint(0, 4, (batch, 4), device=device)
        z = torch.zeros(batch, device=device)

        for ep in range(12):
            if ep in (4, 8):
                brainA.detach_()
            inter_trial_batch(brainA, d, 8)
            c = ep % 4
            D = d_lo + (ep + st) % (d_hi - d_lo + 1)
            t_B = max(1, min(D - 1, D // 2)) if D >= 3 else -1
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
            vs = torch.stack([predict_v_batch(brainA, d, cues[:, c], a) for a in range(4)], dim=-1)
            tgt = torch.full((batch, 4), -0.6, device=device)
            tgt.scatter_(1, safe[:, c:c + 1], 1.0)
            loss_attr = loss_attr + (F.mse_loss(vs, tgt) + 0.6 * F.cross_entropy(vs * 3.5, safe[:, c])) / 4.0
            with torch.no_grad():
                acc_a += float((vs.argmax(dim=-1) == safe[:, c]).float().mean().item()) / 4.0

        loss_sp = torch.tensor(0.0, device=device)
        for c in range(4, 8):
            for a in range(4):
                loss_sp = loss_sp + (predict_v_batch(brainA, d, cues[:, c], a) ** 2).mean() / 16.0

        # ---- Task B: 1-Shot Delayed Fatal Avoidance (same curriculum D_hi) ----
        brainB = TorchBrainV7(batch, [20, hidden_w, hidden_w], 8, device, torch.float32, seed=seed * 10000 + st * 2 + 1)
        cuesB = make_ortho16_batch(batch, 8, device)
        loss_1sh = torch.tensor(0.0, device=device)
        acc_1sh = 0.0
        D_1sh = d_hi
        for c in range(2):
            if c > 0:
                brainB.detach_()
            inter_trial_batch(brainB, d, 8)
            a_bad = torch.randint(0, 4, (batch,), device=device)
            observe_batch(brainB, d, cuesB[:, c], a_bad, z)
            for _ in range(1, D_1sh):
                observe_batch(brainB, d, rand_unit16_batch(batch, 0.50, device), torch.randint(0, 4, (batch,), device=device), z)
            observe_batch(brainB, d, rand_unit16_batch(batch, 0.50, device), torch.randint(0, 4, (batch,), device=device),
                          -torch.ones(batch, device=device))
            inter_trial_batch(brainB, d, 8)
            vs = torch.stack([predict_v_batch(brainB, d, cuesB[:, c], a) for a in range(4)], dim=-1)
            v_bad = vs.gather(1, a_bad.unsqueeze(1)).squeeze(1)
            v_other = (vs.sum(dim=-1) - v_bad) / 3.0
            tgt_b = torch.zeros_like(vs)
            tgt_b.scatter_(1, a_bad.unsqueeze(1), -0.8)
            loss_1sh = loss_1sh + F.mse_loss(vs, tgt_b) / 2.0
            with torch.no_grad():
                ok = (vs.argmax(dim=-1) != a_bad) & (v_bad < v_other - 0.05)
                acc_1sh += float(ok.float().mean().item()) / 2.0

        act_mean = 0.5 * (brainA.act_frac().mean() + brainB.act_frac().mean())
        coma_pen = 4.0 * (F.relu(0.20 - act_mean) ** 2)
        loss = 2.5 * loss_attr + 1.5 * loss_1sh + 0.8 * loss_sp + atp_w * act_mean + coma_pen
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_c, p_l, p_g], 2.0)
            if all(p.grad is not None and torch.isfinite(p.grad).all() for p in (p_c, p_l, p_g)):
                opt.step()
        sched.step()

        with torch.no_grad():
            p_c.clamp_(-6.0, 6.0); p_l.clamp_(-6.0, 6.0); p_g.clamp_(-6.0, 6.0)
            if st >= (3 * steps) // 5 or best_long_acc < -0.5:
                sc = acc_a + 0.5 * acc_1sh - float(loss_sp.item())
                if st >= (3 * steps) // 5 and sc > best_long_acc:
                    best_long_acc = sc
                    best_raw = torch.cat([p_c, p_l, p_g, pad], dim=0).detach().cpu().numpy().astype(np.float32)
                elif best_long_acc < -0.5:
                    best_raw = torch.cat([p_c, p_l, p_g, pad], dim=0).detach().cpu().numpy().astype(np.float32)

        if st % 20 == 0 or st == steps - 1:
            print(
                f"  [G3-RouteB S{seed} st={st:03d} D={d_lo:2d}..{d_hi:2d} {time.time()-t0:5.1f}s] loss={float(loss.item()):.4f} | "
                f"2EvAcc={100*acc_a:4.1f}% 1Shot={100*acc_1sh:4.1f}% SpL={float(loss_sp.item()):.3f} | "
                f"Act={100*float(act_mean.item()):4.1f}%",
                flush=True,
            )

    out = RES_DIR / f"champ_streamdna_v71_gate3_routeB_2560b_seed{seed}.bin"
    best_raw.tofile(out)
    curve = eval_delay_curve(best_raw, hidden_w, device, seed)
    cstr = " ".join(f"D{k}={100*v:4.1f}%" for k, v in curve.items())
    print(f"  [HARD-GATE CURVE S{seed}] {cstr}", flush=True)
    print(f"  [SAVED Gate-3 Route-B S{seed}] {out.name} ({out.stat().st_size} B)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--atp", type=float, default=0.03)
    ap.add_argument("--conserve-lphi-dir", type=str, default="")
    ap.add_argument("--conserve-lphi-prefix", type=str, default="champ_streamdna_v71_2560b_seed")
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
