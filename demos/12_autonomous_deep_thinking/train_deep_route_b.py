"""#4 Route B (2-Stage, Frozen L_phi3): Sharpen F_theta out to 10-Step Autoregressive Horizon!

Conserves the 256 B Homeostatic NMDA L_phi3 (`phi[0..63]`, strictly frozen so universal
synaptic generality never drifts!) and trains `F_theta` (`[64..207]`) + scalars (`[208..223]`)
on unit-ball childhood play + 1/4/8/10-step autoregressive rollout fidelity!
"""
from __future__ import annotations
import argparse, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
LPHI3_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"
OUT_DIR = ROOT / "results" / "12_autonomous_deep_thinking"
OUT_DIR.mkdir(parents=True, exist_ok=True)

H_GRID, W_GRID, R_NB = 9, 9, 2
SELF_R, SELF_C = 6, 4
NB = (2 * R_NB + 1) * (2 * R_NB + 1) - 1
TR_IN = NB * 3
C_SENS, C_HID, C_TOT = 2, 4, 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_nb_r, _nb_c = [], []
for r in range(H_GRID):
    for c in range(W_GRID):
        rrs, ccs = [], []
        for dr in range(-R_NB, R_NB + 1):
            rr = max(0, min(H_GRID - 1, r + dr))
            for dc in range(-R_NB, R_NB + 1):
                if dr == 0 and dc == 0: continue
                cc = max(0, min(W_GRID - 1, c + dc))
                rrs.append(rr); ccs.append(cc)
        _nb_r.append(rrs); _nb_c.append(ccs)
NB_IDX = torch.tensor([[_nb_r[p][k] * W_GRID + _nb_c[p][k] for k in range(NB)] for p in range(81)],
                      dtype=torch.long, device=DEVICE)

_lap_idx, _lap_msk = [], []
for r in range(H_GRID):
    for c in range(W_GRID):
        idxs, msks = [], []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0: continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < H_GRID and 0 <= cc < W_GRID:
                    idxs.append(rr * W_GRID + cc); msks.append(1.0)
                else:
                    idxs.append(r * W_GRID + c); msks.append(0.0)
        _lap_idx.append(idxs); _lap_msk.append(msks)
LAP_IDX = torch.tensor(_lap_idx, dtype=torch.long, device=DEVICE)
LAP_MSK = torch.tensor(_lap_msk, dtype=torch.float32, device=DEVICE)
LAP_CNT = LAP_MSK.sum(dim=-1, keepdim=True).clamp(min=1.0)

_fwd = torch.tensor([(SELF_R - r) * 0.20 for r in range(H_GRID)], device=DEVICE).view(H_GRID, 1)
_lat = torch.tensor([(SELF_C - c) * 0.20 for c in range(W_GRID)], device=DEVICE).view(1, W_GRID)
GRID_FWD = _fwd.expand(H_GRID, W_GRID).reshape(-1)
GRID_LAT = _lat.expand(H_GRID, W_GRID).reshape(-1)


def project_u_ball(u: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1.0)
    return u / n


def decode_dna(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    u01 = lambda idx: 0.5 + 0.5 * torch.tanh(raw[idx])
    return {
        "phi_w1": raw[0:40].view(8, 5),
        "phi_o0": raw[40:48],
        "phi_o1": raw[48:56],
        "phi_o2": raw[56:64],
        "fc_w1": raw[64:160].view(8, 12),
        "fc_w2": raw[160:208].view(6, 8),
        "flow_lr": 0.10 + 0.45 * u01(208),
        "val_lr": 0.08 + 0.32 * u01(209),
        "gain_sens": 0.35 * u01(220),
        "gain_hid": 0.15 + 0.75 * u01(221),
    }


def eval_synapse3(d, x, y, yp, w, m):
    e = y - yp
    s = torch.stack([x, e, yp, 0.25 * w, m], dim=-1)
    a = F.silu(torch.matmul(s, d["phi_w1"].T))
    o0 = torch.matmul(a, d["phi_o0"])
    o1 = torch.matmul(a, d["phi_o1"])
    o2 = torch.matmul(a, d["phi_o2"])
    pre_g = torch.tanh(2.0 * x.abs().clamp(max=8.0))
    err_g = torch.tanh(2.0 * e.clamp(-8.0, 8.0))
    dw = 0.45 * pre_g * err_g * torch.tanh(o0.clamp(-16.0, 16.0)) - 0.012 * pre_g * torch.sigmoid(o2.clamp(-16.0, 16.0)) * w
    dm = 0.15 * pre_g * torch.tanh(o1.clamp(-16.0, 16.0))
    return dw, dm


def render_ego_batch(px, py, pyaw, gx, gy, haz_x, haz_y, haz_r, y_wall: float):
    c = torch.cos(pyaw).unsqueeze(1); s = torch.sin(pyaw).unsqueeze(1)
    wx = px.unsqueeze(1) + c * GRID_FWD.unsqueeze(0) - s * GRID_LAT.unsqueeze(0)
    wy = py.unsqueeze(1) + s * GRID_FWD.unsqueeze(0) + c * GRID_LAT.unsqueeze(0)
    dh = torch.minimum(y_wall - wy, y_wall + wy)
    for hi in range(haz_x.shape[1]):
        dh = torch.minimum(dh, torch.hypot(wx - haz_x[:, hi:hi + 1], wy - haz_y[:, hi:hi + 1]) - haz_r[:, hi:hi + 1])
    ch0 = torch.sigmoid((-10.0 * dh).clamp(-16.0, 16.0))
    ch1 = (1.0 - torch.hypot(wx - gx.unsqueeze(1), wy - gy.unsqueeze(1)) / 2.6).clamp(0.0, 1.0)
    return torch.stack([ch0, ch1], dim=-1)


def learn_play_step_batch(d, W_tr, M_tr, W_val, M_val, vt, u, vtp1, pw, cw):
    B = vt.shape[0]
    u = project_u_ball(u)
    for ch in range(2):
        vc = vt[:, :, ch]
        diff = vc[:, NB_IDX] - vc.unsqueeze(-1)
        feat = torch.stack([diff, diff * u[:, 0].view(B, 1, 1), diff * u[:, 1].view(B, 1, 1)], dim=-1).reshape(B, 81, TR_IN)
        fn2 = (feat * feat).sum(dim=-1, keepdim=True)
        sc = d["flow_lr"] / (1.0 + 0.5 * fn2)
        pred_d = (W_tr * feat).sum(dim=-1, keepdim=True)
        tgt_d = (vtp1[:, :, ch] - vc).unsqueeze(-1)
        act = (feat.abs() > 1e-5).float()
        dw, dm = eval_synapse3(d, feat, tgt_d.expand_as(feat), pred_d.expand_as(feat), W_tr, M_tr)
        W_tr = (W_tr + act * sc * dw).clamp(-2.0, 2.0)
        M_tr = (M_tr + act * dm).clamp(0.0, 1.0)
    sp = vtp1[:, SELF_R * W_GRID + SELF_C, :]
    tgts = torch.stack([pw, cw], dim=-1)
    dwv, dmv = eval_synapse3(d, sp, tgts, W_val * sp, W_val, M_val)
    act_v = (sp.abs() > 0.08).float()
    W_val = (W_val + act_v * d["val_lr"] * dwv).clamp(-6.0, 6.0)
    M_val = (M_val + act_v * dmv).clamp(0.0, 1.0)
    return W_tr, M_tr, W_val, M_val


def apply_fcell_batch(d, z_in, update_sens: bool):
    z_nb = z_in[..., LAP_IDX, :]
    lap = ((z_nb - z_in.unsqueeze(-2)) * LAP_MSK.unsqueeze(-1)).sum(dim=-2) / LAP_CNT
    inp = torch.cat([z_in, lap], dim=-1)
    dz = torch.matmul(F.silu(torch.matmul(inp, d["fc_w1"].T)), d["fc_w2"].T)
    zs = (z_in[..., :C_SENS] + d["gain_sens"] * torch.tanh(dz[..., :C_SENS].clamp(-16.0, 16.0))).clamp(0.0, 1.0) if update_sens else z_in[..., :C_SENS]
    zh = torch.tanh((z_in[..., C_SENS:] + d["gain_hid"] * dz[..., C_SENS:]).clamp(-16.0, 16.0))
    return torch.cat([zs, zh], dim=-1)


def imagine_step_batch(d, W_tr, z_cur, u):
    u = project_u_ball(u)
    W3 = W_tr.view(W_tr.shape[0], 81, NB, 3)
    k_nb = W3[..., 0] + W3[..., 1] * u[:, 0].view(-1, 1, 1) + W3[..., 2] * u[:, 1].view(-1, 1, 1)
    ds = (k_nb.unsqueeze(-1) * (z_cur[:, NB_IDX, :] - z_cur.unsqueeze(2))).sum(dim=2)
    za = torch.cat([(z_cur[..., :C_SENS] + ds[..., :C_SENS]).clamp(0.0, 1.0),
                    (z_cur[..., C_SENS:] + ds[..., C_SENS:]).clamp(-2.0, 2.0)], dim=-1)
    return apply_fcell_batch(d, za, update_sens=True)


def run_step(raw: torch.Tensor, B: int, n_play: int, rng_gen: torch.Generator):
    d = decode_dna(raw)
    ang = 2.0 * math.pi * torch.rand(B, device=DEVICE, generator=rng_gen)
    cq, sq = torch.cos(ang), torch.sin(ang)
    sc_spd = 0.78 + 0.38 * torch.rand(B, device=DEVICE, generator=rng_gen)
    asym_L = 0.85 + 0.30 * torch.rand(B, device=DEVICE, generator=rng_gen)
    asym_R = 0.75 + 0.35 * torch.rand(B, device=DEVICE, generator=rng_gen)

    def phys(px, py, pyaw, u, noise=1.0):
        u = project_u_ball(u)
        m0 = cq * u[:, 0] - sq * u[:, 1]
        m1 = sq * u[:, 0] + cq * u[:, 1]
        vf = 0.145 * sc_spd * (0.55 + 0.45 * m0)
        vw = 0.34 * torch.where(m1 >= 0, asym_L * m1, asym_R * m1)
        nx = px + torch.cos(pyaw) * vf
        ny = py + torch.sin(pyaw) * vf
        nyw = pyaw + vw
        if noise > 0:
            nx = nx + 0.015 * noise * torch.randn(B, device=DEVICE, generator=rng_gen)
            ny = ny + 0.015 * noise * torch.randn(B, device=DEVICE, generator=rng_gen)
            nyw = nyw + 0.030 * noise * torch.randn(B, device=DEVICE, generator=rng_gen)
        return nx, ny, nyw

    W_tr = torch.zeros((B, 81, TR_IN), device=DEVICE)
    M_tr = torch.zeros((B, 81, TR_IN), device=DEVICE)
    W_val = torch.zeros((B, 2), device=DEVICE)
    M_val = torch.zeros((B, 2), device=DEVICE)

    # Childhood play (no grad through frozen L_phi3; flow_lr tuned via last 16 steps!)
    n_ep = n_play // 16
    for ep in range(n_ep):
        hx = 0.4 + 1.0 * torch.rand((B, 2), device=DEVICE, generator=rng_gen)
        hy = -0.5 + 1.0 * torch.rand((B, 2), device=DEVICE, generator=rng_gen)
        hr = torch.full((B, 2), 0.22, device=DEVICE)
        gx = torch.full((B,), 1.6, device=DEVICE)
        gy = -0.4 + 0.8 * torch.rand(B, device=DEVICE, generator=rng_gen)
        px = torch.zeros(B, device=DEVICE)
        py = -0.3 + 0.6 * torch.rand(B, device=DEVICE, generator=rng_gen)
        pyaw = 0.7 * torch.randn(B, device=DEVICE, generator=rng_gen)
        with_grad = (ep == n_ep - 1)
        if not with_grad:
            with torch.no_grad():
                for _ in range(16):
                    vt = render_ego_batch(px, py, pyaw, gx, gy, hx, hy, hr, 0.80)
                    u = project_u_ball(0.80 * torch.randn((B, 2), device=DEVICE, generator=rng_gen))
                    px, py, pyaw = phys(px, py, pyaw, u, 1.0)
                    vtp1 = render_ego_batch(px, py, pyaw, gx, gy, hx, hy, hr, 0.80)
                    sp = vtp1[:, SELF_R * W_GRID + SELF_C, :]
                    W_tr, M_tr, W_val, M_val = learn_play_step_batch(d, W_tr, M_tr, W_val, M_val, vt, u, vtp1, -2.5 * sp[:, 0], 2.0 * sp[:, 1])
        else:
            for _ in range(16):
                vt = render_ego_batch(px, py, pyaw, gx, gy, hx, hy, hr, 0.80)
                u = project_u_ball(0.80 * torch.randn((B, 2), device=DEVICE, generator=rng_gen))
                px, py, pyaw = phys(px, py, pyaw, u, 1.0)
                vtp1 = render_ego_batch(px, py, pyaw, gx, gy, hx, hy, hr, 0.80)
                sp = vtp1[:, SELF_R * W_GRID + SELF_C, :]
                W_tr, M_tr, W_val, M_val = learn_play_step_batch(d, W_tr, M_tr, W_val, M_val, vt, u, vtp1, -2.5 * sp[:, 0], 2.0 * sp[:, 1])

    # 10-step autoregressive rollout fidelity on unseen canyon (smooth S-curve + random action sequences!)
    side = torch.where(torch.rand(B, device=DEVICE, generator=rng_gen) < 0.5, 1.0, -1.0)
    hx = torch.stack([torch.full((B,), 0.72, device=DEVICE), torch.full((B,), 0.96, device=DEVICE)], dim=-1)
    hy = torch.stack([-0.02 * side, 0.42 * side], dim=-1)
    hr = torch.stack([torch.full((B,), 0.25, device=DEVICE), torch.full((B,), 0.28, device=DEVICE)], dim=-1)
    gx = torch.full((B,), 1.65, device=DEVICE); gy = torch.zeros(B, device=DEVICE)

    inner_mask = torch.zeros((9, 9), dtype=torch.bool, device=DEVICE)
    inner_mask[1:8, 1:8] = True
    inner_idx = inner_mask.reshape(-1)
    self_idx = SELF_R * W_GRID + SELF_C

    loss_tot = torch.tensor(0.0, device=DEVICE)
    r2_log = {}
    for traj in range(2):
        px = 0.25 * torch.rand(B, device=DEVICE, generator=rng_gen)
        py = -0.25 + 0.50 * torch.rand(B, device=DEVICE, generator=rng_gen)
        pyaw = 0.30 * torch.randn(B, device=DEVICE, generator=rng_gen)
        v0 = render_ego_batch(px, py, pyaw, gx, gy, hx, hy, hr, 0.66)
        z = apply_fcell_batch(d, torch.cat([v0, torch.zeros((B, 81, C_HID), device=DEVICE)], dim=-1), update_sens=False)

        # Smooth 3-knot spline actions (matching real 10-step S-curve planning distribution!)
        knots = project_u_ball(0.85 * torch.randn((B, 3, 2), device=DEVICE, generator=rng_gen))
        for k in range(10):
            if traj == 0:
                pos = (k / 9.0) * 2.0
                j0 = min(1, int(pos)); frac = pos - j0
                u = project_u_ball((1.0 - frac) * knots[:, j0] + frac * knots[:, j0 + 1])
            else:
                u = project_u_ball(0.70 * torch.randn((B, 2), device=DEVICE, generator=rng_gen))
            px, py, pyaw = phys(px, py, pyaw, u, 0.0)
            gt = render_ego_batch(px, py, pyaw, gx, gy, hx, hy, hr, 0.66)
            z = imagine_step_batch(d, W_tr, z, u)
            gt_i = gt[:, inner_idx, :]; pr_i = z[:, inner_idx, :2]
            mse_i = ((gt_i - pr_i) ** 2).mean()
            # Extra weight on robot's own bodily self-pixel (pain & comfort readout!)
            mse_self = ((gt[:, self_idx, :] - z[:, self_idx, :2]) ** 2).mean()
            w_step = 1.0 + 0.25 * k  # emphasize long-horizon sharpness (steps 6..10)!
            loss_tot = loss_tot + w_step * (mse_i + 1.5 * mse_self)
            if traj == 0 and k in (0, 3, 7, 9):
                r2 = 1.0 - ((gt_i - pr_i) ** 2).sum() / (gt_i ** 2).sum().clamp(min=1e-6)
                r2_log[k + 1] = float(r2.detach())

    return loss_tot / 20.0, r2_log


def train_seed(seed: int, steps: int, B: int):
    torch.manual_seed(seed)
    raw = torch.zeros(224, device=DEVICE)
    lphi3 = np.fromfile(LPHI3_DIR / f"champ_lphi3_256b_seed{seed}.bin", dtype=np.float32)
    raw[:64] = torch.from_numpy(lphi3).to(DEVICE)
    rng_init = np.random.default_rng(seed + 888)
    raw[64:208] = torch.from_numpy((0.15 * rng_init.standard_normal(144)).astype(np.float32)).to(DEVICE)
    # Sensible neutral starting scalars for long-horizon planning
    raw[210] = 0.8   # dream_gamma ~ 0.96
    raw[214] = 0.6   # dream_term_w ~ 6.0
    raw[217] = 0.5   # dream_maxp_w ~ 8.0
    raw = raw.detach().requires_grad_(True)

    opt = torch.optim.Adam([raw], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.003)
    rng_gen = torch.Generator(device=DEVICE).manual_seed(seed * 10007 + 42)
    t0 = time.time()
    print(f"\n=== [#4 Route-B 10-Step Sharpening] SEED {seed} (steps={steps}, B={B}) ===", flush=True)
    for st in range(steps):
        opt.zero_grad()
        n_play = 384 if (st % 2 == 0) else 640
        loss, r2 = run_step(raw, B, n_play, rng_gen)
        loss.backward()
        # STRICTLY freeze conserved Stage-1 256 B L_phi3!
        raw.grad[:64].zero_()
        torch.nn.utils.clip_grad_norm_([raw], 2.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            raw.clamp_(-6.0, 6.0)
        if st % 20 == 0 or st == steps - 1:
            print(f"  [S{seed} st={st:03d} {time.time()-t0:5.1f}s] loss={loss.item():.4f} | "
                  f"R2(1/4/8/10s)={r2[1]:+.3f}/{r2[4]:+.3f}/{r2[8]:+.3f}/{r2[10]:+.3f}", flush=True)

    out = OUT_DIR / f"champ_deep4_route_b_seed{seed}.bin"
    raw.detach().cpu().numpy().astype(np.float32).tofile(out)
    print(f"  [SAVED] {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--batch", type=int, default=24)
    args = ap.parse_args()
    for sd in args.seeds:
        train_seed(sd, args.steps, args.batch)


if __name__ == "__main__":
    main()
