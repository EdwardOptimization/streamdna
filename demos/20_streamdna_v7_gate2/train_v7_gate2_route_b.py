"""StreamDNA v7.1 Gate-2 Stage 1 (Route B — PyTorch BPTT Pre-Training) for Staged B -> A Pipeline.

Follows Demo 11's verified Staged + Route B -> Route A protocol on frozen core/streamdna_v7.hpp (2,560 B):
  - Inner organism lives are 100% zero-backprop local L_phi learning on frozen v7.1 architecture (2,560 B).
  - Exact 100% alignment with Stage-2 CUDA (`evolve_v7_gate2.cu`) & FP64 MuJoCo audit (`audit_v7_gate2.py`):
    * Autoregressive imagination feeding `[clamp(x_hat[0], 0, 1), u_scale * u]` over H=4 steps;
    * Exact time-aligned bodily valence `val_t = -2.5 * pain + 2.0 * comf + 2.5 * (comf - prev_comf)`;
    * Contrastive opposite-action `(+u vs -u)` pairs from identical unseen canyon poses so static copy
      (`x_hat = v_0`) and constant `v_hat` CANNOT cheat!
    * Direct G_omega safety separation (open on safe goal-approaching trajectories, hard-0 on imminent cliff/hazard).
  - Exports bit-exact 2,560 B float32 .bin genomes ready for Stage 2 Route A (`run_v7_gate2_gpu.py --staged-b2a`)!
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


def train_seed(seed: int, steps: int, batch: int, lr: float, hidden_w: int, n_layers: int,
               conserve_lphi_path: Path | None, atp_w: float, device: torch.device) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    grid_fwd, grid_lat = make_grid_offsets(device)

    init_raw = torch.randn(SD7_DNA_FLOATS, device=device) * 0.15
    init_raw[630:] = 0.0
    if conserve_lphi_path is not None and conserve_lphi_path.exists():
        g1 = torch.from_numpy(np.fromfile(conserve_lphi_path, dtype=np.float32).copy()).to(device)
        assert g1.shape == (SD7_DNA_FLOATS,)
        # Warm-start alive C_theta + L_phi from Gate-1; init G_omega slightly open so gradients flow from step 0!
        init_raw[:532] = g1[:532]
        gw = torch.randn(98, device=device) * 0.20
        gw[5::6] = 0.8   # bias weight on G_omega input 5 (=1.0)
        gw[84:98] = 0.25 # positive output weights -> g_motor starts ~0.4 (non-zero ReLU-tanh grad!)
        init_raw[532:630] = gw
        print(f"  [Stage-1 Route B S{seed}] Alive warm-start C_theta+L_phi from {conserve_lphi_path.name} (open G_omega, L={n_layers} W={hidden_w})", flush=True)
    else:
        print(f"  [Stage-1 Route B S{seed}] Pure zero-prior fresh init (sigma=0.15, L={n_layers} W={hidden_w})", flush=True)

    p_c = torch.nn.Parameter(init_raw[0:312].clone())
    p_l = torch.nn.Parameter(init_raw[312:532].clone())
    p_g = torch.nn.Parameter(init_raw[532:630].clone())
    pad = torch.zeros(10, device=device)

    opt = torch.optim.Adam([
        {"params": [p_c], "lr": lr},
        {"params": [p_l], "lr": lr},
        {"params": [p_g], "lr": lr * 1.5},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    best_score = -1e9
    best_raw = init_raw.detach().cpu().numpy().astype(np.float32)

    dims = [G2_D0] + [hidden_w] * (n_layers - 1)
    print(f"\n================ Gate-2 Stage-1 Route B v2 (Autoregressive Contrastive BPTT, 2,560 B) SEED {seed} (steps={steps}, B={batch}, dims={dims}) ================", flush=True)
    for st in range(steps):
        opt.zero_grad()
        raw = torch.cat([p_c, p_l, p_g, pad], dim=0)
        d = decode_v7_dna(raw)

        brain = TorchBrainV7(batch, dims, 16, device, torch.float32, seed=seed * 10000 + st)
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

        # Phase 1: Self-supervised childhood play (10 episodes x 14 steps = 140 steps, truncated BPTT on last 3 eps!)
        mask_all = torch.ones(batch, G2_D0, device=device)
        for ep in range(10):
            if ep < 7:
                brain.detach_()
            haz_x = 0.35 + 1.00 * torch.rand(batch, 2, device=device)
            haz_y = -0.50 + 1.00 * torch.rand(batch, 2, device=device)
            haz_r = torch.full((batch, 2), 0.24, device=device)
            gx = torch.full((batch,), 1.60, device=device)
            gy = -0.40 + 0.80 * torch.rand(batch, device=device)
            px = 0.25 * torch.rand(batch, device=device)
            py = -0.40 + 0.80 * torch.rand(batch, device=device)
            pyaw = 0.70 * torch.randn(batch, device=device)
            u_cur = torch.zeros(batch, 2, device=device)
            vt = render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, 0.80, grid_fwd, grid_lat)
            prev_comf = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 1]
            for _ in range(14):
                u_cur = project_u_ball(0.65 * u_cur + 0.65 * torch.randn(batch, 2, device=device))
                pain_t = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 0]
                comf_t = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 1]
                val_t = -2.5 * pain_t + 2.0 * comf_t + 2.5 * (comf_t - prev_comf)
                prev_comf = comf_t
                x0 = torch.cat([vt, G2_U_SCALE * u_cur], dim=-1)
                brain.step_stream(d, x0, mask_all, val_t, learn=True, soft_gate=True)
                px, py, pyaw = step_phys(px, py, pyaw, u_cur)
                vt = render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, 0.80, grid_fwd, grid_lat)

        # Phase 2: Contrastive opposite-action (+u vs -u) 4-step autoregressive dreaming on unseen canyon!
        haz_x = torch.tensor([[0.72, 0.96]], device=device).expand(batch, 2)
        side = torch.where(torch.arange(batch, device=device) % 2 == 0, 1.0, -1.0)
        haz_y = torch.stack([-0.02 * side, 0.42 * side], dim=-1)
        haz_r = torch.tensor([[0.25, 0.28]], device=device).expand(batch, 2)
        gx = torch.full((batch,), 1.65, device=device)
        gy = torch.zeros(batch, device=device)

        loss_wm = torch.tensor(0.0, device=device)
        loss_val = torch.tensor(0.0, device=device)
        loss_diff = torch.tensor(0.0, device=device)
        loss_gate = torch.tensor(0.0, device=device)
        s4r, s4m = 0.0, 1e-6
        vg_list, vp_list, dg_list, dp_list = [], [], [], []
        gate_sep_acc = 0.0
        snap0 = brain.clone_transient()

        for pair in range(2):
            px0 = 0.35 + 0.30 * torch.rand(batch, device=device)
            py0 = -0.35 + 0.70 * torch.rand(batch, device=device)
            yaw0 = 0.35 * torch.randn(batch, device=device)
            u_base = project_u_ball(0.85 * torch.randn(batch, 2, device=device))

            pair_vpred, pair_vgt = [], []
            for sgn in (+1.0, -1.0):
                brain.restore_transient(snap0)
                ut = sgn * u_base
                px, py, pyaw = px0.clone(), py0.clone(), yaw0.clone()
                vt = render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, 0.66, grid_fwd, grid_lat)
                v0 = vt.clone()
                prev_c = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 1]
                ever_danger = torch.zeros(batch, device=device)
                cum_vp = torch.zeros(batch, device=device)
                cum_vg = torch.zeros(batch, device=device)

                for h in range(4):
                    inp_v = vt if h == 0 else brain.x_hat[0][:, :G2_DVIEW].clamp(0.0, 1.0)
                    x0_in = torch.cat([inp_v, G2_U_SCALE * ut], dim=-1)
                    brain.step_stream(d, x0_in, mask_all, torch.zeros(batch, device=device), learn=False, soft_gate=True)

                    px, py, pyaw = step_phys(px, py, pyaw, ut, noise_p=0.0, noise_y=0.0)
                    vt = render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, 0.66, grid_fwd, grid_lat)
                    pain = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 0]
                    comf = vt[:, (G2_SR * G2_GRID + G2_SC) * 2 + 1]
                    val_gt = (-2.5 * pain + 2.0 * comf + 2.5 * (comf - prev_c)).clamp(-3.5, 3.5)
                    prev_c = comf
                    ever_danger = torch.maximum(ever_danger, (pain > 0.35).float())

                    v_pred = brain.x_hat[0][:, :G2_DVIEW]
                    loss_wm = loss_wm + F.mse_loss(v_pred, vt) / 16.0
                    loss_val = loss_val + F.mse_loss(brain.v_hat, val_gt) / 16.0
                    cum_vp = cum_vp + brain.v_hat
                    cum_vg = cum_vg + val_gt

                    is_safe = (ever_danger < 0.5) & (val_gt > 0.0)
                    tgt_g = torch.where(is_safe, torch.full_like(brain.g_motor, 0.85), torch.zeros_like(brain.g_motor))
                    loss_gate = loss_gate + F.mse_loss(brain.g_motor, tgt_g) / 16.0

                    with torch.no_grad():
                        vg_list.append(val_gt.detach().cpu().numpy())
                        vp_list.append(brain.v_hat.detach().cpu().numpy())
                        if h == 3:
                            pr = v_pred.clamp(0.0, 1.0)
                            s4r += float(((vt - pr) ** 2).sum().item())
                            s4m += float(((vt - v0) ** 2).sum().item())
                            g_s = brain.g_motor[is_safe].mean().item() if is_safe.any() else 0.0
                            g_d = brain.g_motor[~is_safe].mean().item() if (~is_safe).any() else 0.0
                            gate_sep_acc += (g_s - g_d) / 4.0

                pair_vpred.append(cum_vp)
                pair_vgt.append(cum_vg)

            # Action-contrastive difference loss: explicitly forces v_hat(+u) - v_hat(-u) == val(+u) - val(-u)!
            loss_diff = loss_diff + F.mse_loss(pair_vpred[0] - pair_vpred[1], pair_vgt[0] - pair_vgt[1]) / 32.0
            with torch.no_grad():
                dg_list.append((pair_vgt[0] - pair_vgt[1]).detach().cpu().numpy())
                dp_list.append((pair_vpred[0] - pair_vpred[1]).detach().cpu().numpy())

        act_mean = brain.act_frac().mean()
        coma_pen = 4.0 * (F.relu(0.20 - act_mean) ** 2)
        loss = 2.0 * loss_wm + 2.5 * loss_val + 2.5 * loss_diff + 2.0 * loss_gate + atp_w * act_mean + coma_pen
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_c, p_l, p_g], 2.0)
            if all(p.grad is not None and torch.isfinite(p.grad).all() for p in (p_c, p_l, p_g)):
                opt.step()
        sched.step()

        with torch.no_grad():
            p_c.clamp_(-6.0, 6.0); p_l.clamp_(-6.0, 6.0); p_g.clamp_(-6.0, 6.0)
            vg = np.concatenate(vg_list); vp = np.concatenate(vp_list)
            dg = np.concatenate(dg_list); dp = np.concatenate(dp_list)
            vr2 = float(1.0 - np.mean((vg - vp) ** 2) / (np.var(vg) + 1e-8))
            vcorr = float(np.corrcoef(vg, vp)[0, 1]) if np.std(vp) > 1e-6 else 0.0
            dv_corr = float(np.corrcoef(dg, dp)[0, 1]) if np.std(dp) > 1e-6 else 0.0
            dv_sign = float(np.mean((dg * dp) > 0.0))
            mr2 = float(1.0 - s4r / (s4m + 1e-6))
            score = vr2 + dv_corr + mr2 + gate_sep_acc
            if score > best_score:
                best_score = score
                best_raw = torch.cat([p_c, p_l, p_g, pad], dim=0).detach().cpu().numpy().astype(np.float32)

        if st % 20 == 0 or st == steps - 1:
            print(
                f"  [G2-RouteB2 S{seed} st={st:03d} {time.time()-t0:5.1f}s] loss={float(loss.item()):.4f} | "
                f"MotR2_4s={mr2:+.3f} ValR2={vr2:+.3f} (c={vcorr:+.2f}) dV(c={dv_corr:+.2f},sgn={100*dv_sign:4.1f}%) GateSep={gate_sep_acc:+.3f} | "
                f"Act={100*float(act_mean.item()):4.1f}%",
                flush=True,
            )

    out = RES_DIR / f"champ_streamdna_v71_gate2_routeB_2560b_seed{seed}.bin"
    best_raw.tofile(out)
    print(f"  [SAVED Gate-2 Route-B2 S{seed}] {out.name} ({out.stat().st_size} B, best_score={best_score:+.3f})", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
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
        train_seed(sd, args.steps, args.batch, args.lr, args.hidden, args.layers, cpath, args.atp, device)


if __name__ == "__main__":
    main()
