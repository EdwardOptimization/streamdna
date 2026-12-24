"""StreamDNA v6.1 Route-B for V_eta (168 B): Pure Physical-Outcome Pairwise Ranking!

ZERO hand-written value formula (NO gamma, NO pow, NO maxp_w, NO A*(1-p))!
Generates real imagined trajectories in synthetic canyons, observes ONLY their
TRUE PHYSICAL OUTCOME (survived & progressed vs crashed into cliff vs stalled),
and trains the 168 B recursive value cell V_eta from mu = 0.0 via pairwise ranking
so surviving/progressing trajectories strictly outrank crashing or stalling ones!
"""
from __future__ import annotations
import argparse, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
LPHI3_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"
DEEP4_DIR = ROOT / "results" / "12_autonomous_deep_thinking"
OUT_DIR = ROOT / "results" / "16_v61_evolved_vcell"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def eval_vcell_seq(vcell: torch.Tensor, pain_seq: torch.Tensor, comf_seq: torch.Tensor) -> torch.Tensor:
    """vcell: [42], pain_seq/comf_seq: [B, M, H] -> total score [B, M]. Exact match to vcell_sheet.hpp!"""
    w1 = vcell[0:24].view(6, 4)
    wo0 = vcell[24:30]
    wo1 = vcell[30:36]
    wo2 = vcell[36:42]
    B, M, H = pain_seq.shape
    sv0 = torch.zeros((B, M), device=pain_seq.device)
    sv1 = torch.zeros((B, M), device=pain_seq.device)
    acc = torch.zeros((B, M), device=pain_seq.device)
    for t in range(H):
        inp = torch.stack([sv0, sv1, pain_seq[:, :, t], comf_seq[:, :, t]], dim=-1)  # [B, M, 4]
        hid = F.silu(torch.matmul(inp, w1.T))  # [B, M, 6]
        o0 = torch.matmul(hid, wo0)
        o1 = torch.matmul(hid, wo1)
        o2 = torch.matmul(hid, wo2)
        sv0 = torch.tanh((sv0 + o0).clamp(-16.0, 16.0))
        sv1 = torch.tanh((sv1 + o1).clamp(-16.0, 16.0))
        acc = acc + o2
    return acc


def sample_physical_batch(B: int, M: int, H: int, gen: torch.Generator):
    """Simulate real synthetic canyon trajectories (B starting poses x M 3-knot unit-ball actions)
    and compute ONLY their TRUE physical outcome (alive & terminal progress vs cliff death!).
    """
    side = torch.where(torch.rand(B, device=DEVICE, generator=gen) < 0.5, 1.0, -1.0)
    # Randomize obstacle widths (narrow 0.14m to wide 0.28m) so V_eta experiences BOTH brief 1-step lethal clips & wide cliffs!
    r1 = 0.14 + 0.14 * torch.rand(B, device=DEVICE, generator=gen)
    r2 = 0.16 + 0.14 * torch.rand(B, device=DEVICE, generator=gen)
    hx = torch.stack([torch.full((B,), 0.72, device=DEVICE), torch.full((B,), 0.96, device=DEVICE)], dim=-1)
    hy = torch.stack([-0.02 * side, 0.42 * side], dim=-1)
    hr = torch.stack([r1, r2], dim=-1)

    # Sample strictly VALID alive starting poses (dh0 >= 0.08m!)
    px0 = torch.zeros(B, device=DEVICE)
    py0 = torch.zeros(B, device=DEVICE)
    need = torch.ones(B, dtype=torch.bool, device=DEVICE)
    for _ in range(12):
        if not need.any(): break
        cx = 1.05 * torch.rand(B, device=DEVICE, generator=gen)
        cy = -0.50 + 1.00 * torch.rand(B, device=DEVICE, generator=gen)
        dh0 = torch.minimum(0.66 - cy, 0.66 + cy)
        for hi in range(2):
            dh0 = torch.minimum(dh0, torch.hypot(cx - hx[:, hi], cy - hy[:, hi]) - hr[:, hi])
        ok = need & (dh0 >= 0.08)
        px0 = torch.where(ok, cx, px0)
        py0 = torch.where(ok, cy, py0)
        need = need & (~ok)
    yaw0 = 0.9 * torch.randn(B, device=DEVICE, generator=gen)
    px = px0.unsqueeze(1).expand(B, M).clone()
    py = py0.unsqueeze(1).expand(B, M).clone()
    yaw = yaw0.unsqueeze(1).expand(B, M).clone()
    g0 = (1.0 - torch.hypot(px - 1.65, py) / 2.6).clamp(0.0, 1.0)

    # 3-knot unit-ball continuous trajectories (+ include 1 explicit stand-still/slow candidate per batch!)
    kn = 0.85 * torch.randn((B, M, 3, 2), device=DEVICE, generator=gen)
    kn[:, 0, :, 0] = -0.95; kn[:, 0, :, 1] = 0.0  # slow/braking anchor
    nrm = torch.linalg.norm(kn, dim=-1, keepdim=True).clamp(min=1.0)
    kn = kn / nrm

    alive = torch.ones((B, M), device=DEVICE)
    pain_list, comf_list = [], []
    # Also simulate realistic world-model blur (small gaussian noise on predicted p_t, g_t!)
    for t in range(H):
        pos = (t / max(1, H - 1)) * 2.0
        j0 = min(1, int(pos)); frac = pos - j0
        u = (1.0 - frac) * kn[:, :, j0] + frac * kn[:, :, j0 + 1]
        u = u / torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1.0)
        vf = 0.145 * (0.55 + 0.45 * u[:, :, 0])
        vw = 0.34 * u[:, :, 1]
        px = px + torch.cos(yaw) * vf
        py = py + torch.sin(yaw) * vf
        yaw = yaw + vw

        dh = torch.minimum(0.66 - py, 0.66 + py)
        for hi in range(2):
            dh = torch.minimum(dh, torch.hypot(px - hx[:, hi:hi + 1], py - hy[:, hi:hi + 1]) - hr[:, hi:hi + 1])
        # True physical death (absorbing!) whenever clearance dh < 0.04m (realistic body margin)
        alive = alive * (dh >= 0.04).float()
        p_t = torch.sigmoid((-10.0 * dh).clamp(-16.0, 16.0))
        g_t = (1.0 - torch.hypot(px - 1.65, py) / 2.6).clamp(0.0, 1.0)
        # Add mild realistic imagination blur so V_eta is robust on real 3D MuJoCo!
        p_obs = (p_t + 0.015 * torch.randn((B, M), device=DEVICE, generator=gen)).clamp(0.0, 1.0)
        g_obs = (g_t + 0.010 * torch.randn((B, M), device=DEVICE, generator=gen)).clamp(0.0, 1.0)
        # Grounded bodily signals matching W_val[0] = -2.5, W_val[1] = +2.0!
        pain_list.append(-2.5 * p_obs)
        comf_list.append(2.0 * (g_obs - g0))

    pain_seq = torch.stack(pain_list, dim=-1)  # [B, M, H]
    comf_seq = torch.stack(comf_list, dim=-1)
    # TRUE PHYSICAL OUTCOME ONLY: if alive at end -> terminal progress toward goal; if died -> -1.5!
    g_end = (1.0 - torch.hypot(px - 1.65, py) / 2.6).clamp(0.0, 1.0)
    phys_outcome = alive * (2.5 * (g_end - g0) + 0.30) - (1.0 - alive) * 1.5
    return pain_seq, comf_seq, phys_outcome


def train_seed(seed: int, steps: int = 300) -> None:
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed * 61001 + 7)
    # Pure zero-prior init with tiny symmetry-breaking noise
    vcell = (0.15 * torch.randn(42, device=DEVICE, generator=gen)).detach().requires_grad_(True)
    opt = torch.optim.Adam([vcell], lr=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.004)
    t0 = time.time()

    for st in range(steps):
        opt.zero_grad()
        H = 7 if (st % 2 == 0) else 10
        pain_seq, comf_seq, outcome = sample_physical_batch(128, 32, H, gen)
        pred = eval_vcell_seq(vcell, pain_seq, comf_seq)  # [B, M]
        # Pairwise physical-outcome ranking loss (purely tells V_eta: surviving/progressing > crashing/stalling!)
        diff_out = outcome.unsqueeze(2) - outcome.unsqueeze(1)  # [B, M, M]
        diff_prd = pred.unsqueeze(2) - pred.unsqueeze(1)
        mask = (diff_out > 0.12).float()
        loss = (F.softplus(-(diff_prd - 0.5)) * mask).sum() / mask.sum().clamp(min=1.0)
        # Small L2 weight decay keeps V_eta smooth & prevents saturation
        loss = loss + 0.002 * (vcell ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([vcell], 3.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            vcell.clamp_(-5.0, 5.0)
        if st % 100 == 0 or st == steps - 1:
            top_ok = (outcome.gather(1, pred.argmax(dim=1, keepdim=True)).squeeze(1) > 0.0).float().mean().item()
            print(f"  [RouteB V_eta S{seed} st={st:03d} {time.time()-t0:4.1f}s] loss={loss.item():.4f} | top_survive={100*top_ok:5.1f}%", flush=True)

    # Assemble full 1,024 B (256 float32) DNA: frozen L_phi3 + Route-B F_theta + Route-B V_eta + 6 scalars!
    raw = np.zeros(256, dtype=np.float32)
    raw[:64] = np.fromfile(LPHI3_DIR / f"champ_lphi3_256b_seed{seed}.bin", dtype=np.float32)
    rb = np.fromfile(DEEP4_DIR / f"champ_deep4_route_b_seed{seed}.bin", dtype=np.float32)
    raw[64:208] = rb[64:208]
    raw[208:250] = vcell.detach().cpu().numpy().astype(np.float32)
    raw[250] = rb[208]  # flow_lr
    raw[251] = rb[209]  # val_lr
    raw[252] = 0.0      # std0 = 0.75
    raw[253] = -0.3     # elite_var = 0.023
    raw[254] = rb[220]  # gain_sens
    raw[255] = rb[221]  # gain_hid
    out = OUT_DIR / f"champ_v61_vcell_route_b_seed{seed}.bin"
    raw.tofile(out)
    print(f"  [SAVED] {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    for sd in args.seeds:
        train_seed(sd, args.steps)


if __name__ == "__main__":
    main()
