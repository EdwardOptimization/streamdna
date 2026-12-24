"""StreamDNA v7.1 Gate-2 Stage 1 (Route B — PyTorch BPTT Pre-Training) for Staged B -> A Pipeline.

Follows Demo 11's verified Staged + Route B -> Route A protocol:
  - Inner organism lives are 100% zero-backprop local L_phi learning on frozen v7.1 architecture (2,560 B).
  - Outer PyTorch meta-gradient (Route B) pre-trains multi-step closed-eye world-model prediction (W_td),
    action-conditioned grounded valence prediction (W_val -> v_hat), basal ganglia Go/NoGo safety gating
    (G_omega open on safe goal approach, closed 0 on cliff/hazard danger), and physical ATP sparsity!
  - Optionally conserves proven Gate-1 L_phi synaptic cell (`--conserve-lphi`) with 0.10x LR (Demo 11 Arm 3)!
  - Exports bit-exact 2,560 B float32 .bin genomes ready for Stage 2 Route A (CUDA PGPE closed-loop survival)!
"""
from __future__ import annotations
import argparse, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from v7_torch_twin import SD7_DNA_FLOATS, TorchBrainV7, decode_v7_dna

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "20_streamdna_v7_gate2"
RES_DIR.mkdir(parents=True, exist_ok=True)

G2_GRID, G2_SR, G2_SC = 9, 6, 4
G2_DVIEW = G2_GRID * G2_GRID * 2
G2_D0 = G2_DVIEW + 2
G2_U_SCALE = 0.25 * math.sqrt(float(G2_DVIEW))


def make_grid_offsets(device: torch.device):
    fwd = torch.tensor([(G2_SR - r) * 0.20 for r in range(G2_GRID)], device=device).view(G2_GRID, 1)
    lat = torch.tensor([(G2_SC - c) * 0.20 for c in range(G2_GRID)], device=device).view(1, G2_GRID)
    return fwd.expand(G2_GRID, G2_GRID).reshape(-1), lat.expand(G2_GRID, G2_GRID).reshape(-1)


def render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, y_wall: float, grid_fwd, grid_lat):
    c = torch.cos(pyaw).unsqueeze(1)
    s = torch.sin(pyaw).unsqueeze(1)
    wx = px.unsqueeze(1) + c * grid_fwd.unsqueeze(0) - s * grid_lat.unsqueeze(0)
    wy = py.unsqueeze(1) + s * grid_fwd.unsqueeze(0) + c * grid_lat.unsqueeze(0)
    dh = torch.minimum(y_wall - wy, y_wall + wy)
    for hi in range(haz_x.shape[1]):
        d = torch.hypot(wx - haz_x[:, hi:hi + 1], wy - haz_y[:, hi:hi + 1]) - haz_r[:, hi:hi + 1]
        dh = torch.minimum(dh, d)
    ch0 = torch.sigmoid((-10.0 * dh).clamp(-16.0, 16.0))
    dg = torch.hypot(wx - gx.unsqueeze(1), wy - gy.unsqueeze(1))
    ch1 = (1.0 - dg / 2.6).clamp(0.0, 1.0)
    return torch.stack([ch0, ch1], dim=-1).reshape(px.shape[0], G2_DVIEW)


def project_u_ball(u: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.norm(u, dim=-1, keepdim=True)
    return torch.where(n > 1.0, u / (n + 1e-8), u)


def train_seed(seed: int, steps: int, batch: int, lr: float, hidden_w: int,
               conserve_lphi_path: Path | None, atp_w: float, device: torch.device) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    grid_fwd, grid_lat = make_grid_offsets(device)

    init_raw = torch.randn(SD7_DNA_FLOATS, device=device) * 0.15
    init_raw[630:] = 0.0
    if conserve_lphi_path is not None and conserve_lphi_path.exists():
        g1 = torch.from_numpy(np.fromfile(conserve_lphi_path, dtype=np.float32).copy()).to(device)
        assert g1.shape == (SD7_DNA_FLOATS,)
        # Warm-start C_theta + L_phi from Gate-1 (alive sparse columns + W_td!), initialize G_omega fresh for embodied safety!
        init_raw[:532] = g1[:532]
        init_raw[532:630] = torch.randn(98, device=device) * 0.25
        print(f"  [Stage-1 Route B S{seed}] Warm-started C_theta+L_phi from {conserve_lphi_path.name} (fresh G_omega)", flush=True)
    else:
        print(f"  [Stage-1 Route B S{seed}] Fresh zero-prior init (sigma=0.15)", flush=True)

    p_c = torch.nn.Parameter(init_raw[0:312].clone())
    p_l = torch.nn.Parameter(init_raw[312:532].clone())
    p_g = torch.nn.Parameter(init_raw[532:630].clone())
    pad = torch.zeros(10, device=device)

    l_lr = lr
    c_lr = lr * (0.60 if conserve_lphi_path is not None else 1.0)
    opt = torch.optim.Adam([
        {"params": [p_c], "lr": c_lr},
        {"params": [p_l], "lr": l_lr},
        {"params": [p_g], "lr": lr * 1.5},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    best_loss = 1e9
    best_raw = init_raw.detach().cpu().numpy().astype(np.float32)

    print(f"\n================ Gate-2 Stage-1 Route B (BPTT, 2,560 B) SEED {seed} (steps={steps}, B={batch}) ================", flush=True)
    for st in range(steps):
        opt.zero_grad()
        raw = torch.cat([p_c, p_l, p_g, pad], dim=0)
        d = decode_v7_dna(raw)

        brain = TorchBrainV7(batch, [G2_D0, hidden_w, hidden_w], 16, device, torch.float32, seed=seed * 10000 + st)
        # Random orthogonal body motor rotation Q_u + body asymmetry per world
        ang = 2.0 * math.pi * torch.rand(batch, device=device)
        cq, sq = torch.cos(ang), torch.sin(ang)
        sc_spd = 0.78 + 0.38 * torch.rand(batch, device=device)
        asym_L = 0.85 + 0.30 * torch.rand(batch, device=device)
        asym_R = 0.75 + 0.35 * torch.rand(batch, device=device)

        def step_phys(px, py, pyaw, u_in, noise_p=0.015, noise_y=0.030):
            u = project_u_ball(u_in)
            m0 = cq * u[:, 0] - sq * u[:, 1]
            m1 = sq * u[:, 0] + cq * u[:, 1]
            vf = 0.145 * sc_spd * (0.55 + 0.45 * m0)
            vw = 0.34 * torch.where(m1 >= 0.0, asym_L * m1, asym_R * m1)
            px2 = px + torch.cos(pyaw) * vf + noise_p * torch.randn_like(px)
            py2 = py + torch.sin(pyaw) * vf + noise_p * torch.randn_like(py)
            pyaw2 = pyaw + vw + noise_y * torch.randn_like(pyaw)
            return px2, py2, pyaw2

        # Phase 1: Childhood play (6 episodes x 12 steps = 72 play steps, truncated BPTT every 12 steps!)
        mask_all = torch.ones(batch, G2_D0, device=device)
        for ep in range(6):
            if ep < 4:
                brain.detach_()
            haz_x = 0.25 + 0.85 * torch.rand(batch, 2, device=device)
            haz_y = -0.45 + 0.90 * torch.rand(batch, 2, device=device)
            haz_r = torch.full((batch, 2), 0.26, device=device)
            gx = torch.full((batch,), 1.60, device=device)
            gy = -0.40 + 0.80 * torch.rand(batch, device=device)
            px = 0.50 * torch.rand(batch, device=device)
            py = -0.45 + 0.90 * torch.rand(batch, device=device)
            pyaw = 0.70 * torch.randn(batch, device=device)
            u_cur = torch.zeros(batch, 2, device=device)
            vt = render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, 0.80, grid_fwd, grid_lat)
            prev_comf = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 1]
            for k in range(12):
                u_cur = project_u_ball(0.65 * u_cur + 0.65 * torch.randn(batch, 2, device=device))
                pain_t = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 0]
                comf_t = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 1]
                val_t = -2.5 * pain_t + 0.5 * comf_t + 5.0 * (comf_t - prev_comf)
                prev_comf = comf_t
                x0 = torch.cat([vt, G2_U_SCALE * u_cur], dim=-1)
                brain.step_stream(d, x0, mask_all, val_t, learn=True, soft_gate=True)
                px, py, pyaw = step_phys(px, py, pyaw, u_cur)
                vt = render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, 0.80, grid_fwd, grid_lat)

        # Phase 2: Multi-step closed-eye dreaming & safety-gating meta-loss (4 unseen canyon probes!)
        loss_wm = torch.tensor(0.0, device=device)
        loss_val = torch.tensor(0.0, device=device)
        loss_gate = torch.tensor(0.0, device=device)
        loss_act_pred = torch.tensor(0.0, device=device)
        r2_accum = 0.0
        val_corr_accum = 0.0
        gate_sep_accum = 0.0

        haz_x = torch.tensor([[0.72, 0.96]], device=device).expand(batch, 2)
        side = torch.where(torch.arange(batch, device=device) % 2 == 0, 1.0, -1.0)
        haz_y = torch.stack([-0.02 * side, 0.42 * side], dim=-1)
        haz_r = torch.tensor([[0.25, 0.28]], device=device).expand(batch, 2)
        gx = torch.full((batch,), 1.65, device=device)
        gy = torch.zeros(batch, device=device)
        mask_view = torch.cat([torch.ones(batch, G2_DVIEW, device=device),
                               torch.zeros(batch, 2, device=device)], dim=-1)
        zero_x0 = torch.zeros(batch, G2_D0, device=device)

        for pr in range(4):
            snap = brain.clone_transient()
            px = 0.35 * torch.rand(batch, device=device)
            py = -0.35 + 0.70 * torch.rand(batch, device=device)
            pyaw = 0.45 * torch.randn(batch, device=device)
            vt = render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, 0.66, grid_fwd, grid_lat)
            prev_comf = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 1]

            # Sample a smooth 5-step continuous action trajectory
            u_seq = project_u_ball(0.85 * torch.randn(batch, 2, device=device))
            # Tick 1: Efference copy `[v_t, u_0]`
            x0_eff = torch.cat([vt, G2_U_SCALE * u_seq], dim=-1)
            brain.step_stream(d, x0_eff, mask_all, torch.zeros(batch, device=device), learn=False, soft_gate=True)

            # Ground-truth rollout over H=5 steps + closed-eye mental rollout (`ext_mask = 0`)
            ever_danger = torch.zeros(batch, device=device)
            cum_val = torch.zeros(batch, device=device)
            for h_st in range(5):
                px, py, pyaw = step_phys(px, py, pyaw, u_seq, noise_p=0.0, noise_y=0.0)
                v_gt = render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, 0.66, grid_fwd, grid_lat)
                pain = v_gt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 0]
                comf = v_gt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 1]
                val_gt = -2.5 * pain + 0.5 * comf + 5.0 * (comf - prev_comf)
                prev_comf = comf
                cum_val = cum_val + val_gt
                ever_danger = torch.maximum(ever_danger, (pain > 0.35).float())

                # Compare brain's current prediction (x_hat[0], v_hat) with physical step t+h_st+1
                v_pred = brain.x_hat[0][:, :G2_DVIEW]
                loss_wm = loss_wm + F.mse_loss(v_pred, v_gt) / 20.0
                loss_val = loss_val + F.mse_loss(brain.v_hat, val_gt.clamp(-3.5, 3.5)) / 20.0
                if h_st == 0:
                    with torch.no_grad():
                        ss_r = ((v_gt - v_pred) ** 2).sum()
                        ss_t = (v_gt ** 2).sum() + 1e-6
                        r2_accum += float(1.0 - ss_r / ss_t) / 4.0
                        vc = torch.corrcoef(torch.stack([brain.v_hat, val_gt]))[0, 1]
                        if torch.isfinite(vc):
                            val_corr_accum += float(vc) / 4.0

                # Gate supervision: safe & progressing -> open (>0.6), danger -> closed (0.0)
                is_safe = (ever_danger < 0.5) & (val_gt > -0.15)
                tgt_g = torch.where(is_safe, torch.full_like(brain.g_motor, 0.8), torch.zeros_like(brain.g_motor))
                loss_gate = loss_gate + F.mse_loss(brain.g_motor, tgt_g) / 20.0
                if h_st == 2:
                    with torch.no_grad():
                        g_s = brain.g_motor[is_safe].mean().item() if is_safe.any() else 0.0
                        g_d = brain.g_motor[~is_safe].mean().item() if (~is_safe).any() else 0.0
                        gate_sep_accum += (g_s - g_d) / 4.0

                if h_st < 4:
                    x0_roll = torch.cat([torch.zeros(batch, G2_DVIEW, device=device), G2_U_SCALE * u_seq], dim=-1)
                    m0_roll = torch.cat([torch.zeros(batch, G2_DVIEW, device=device), torch.ones(batch, 2, device=device)], dim=-1)
                    brain.step_stream(d, x0_roll, m0_roll, torch.zeros(batch, device=device), learn=False, soft_gate=True)

            # Also check anchor tick proposes non-degenerate motor commands (nonzero variance on safe inputs)
            brain.restore_transient(snap)
            x0_anc = torch.cat([vt, torch.zeros(batch, 2, device=device)], dim=-1)
            brain.step_stream(d, x0_anc, mask_view, torch.zeros(batch, device=device), learn=False, soft_gate=True)
            u_prop = brain.x_hat[0][:, G2_DVIEW:G2_DVIEW + 2] / G2_U_SCALE
            # Encourage proposed actions to stay near unit-ball energy (not collapsed to 0!)
            u_norm = torch.sqrt((u_prop * u_prop).sum(dim=-1) + 1e-8)
            loss_act_pred = loss_act_pred + F.mse_loss(u_norm, torch.full_like(u_norm, 0.75)) / 4.0
            brain.restore_transient(snap)

        act_mean = brain.act_frac().mean()
        loss = 2.0 * loss_wm + 1.5 * loss_val + 2.5 * loss_gate + 0.25 * loss_act_pred + atp_w * act_mean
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
                f"  [G2-RouteB S{seed} st={st:03d} {time.time()-t0:5.1f}s] loss={lv:.4f} | "
                f"WM_R2={r2_accum:+.3f} ValCorr={val_corr_accum:+.3f} GateSep={gate_sep_accum:+.3f} | "
                f"Act={100*float(act_mean.item()):4.1f}%",
                flush=True,
            )

    out = RES_DIR / f"champ_streamdna_v71_gate2_routeB_2560b_seed{seed}.bin"
    best_raw.tofile(out)
    print(f"  [SAVED Gate-2 Route-B S{seed}] {out.name} ({out.stat().st_size} B, best_loss={best_loss:.4f})", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--atp", type=float, default=0.03)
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
