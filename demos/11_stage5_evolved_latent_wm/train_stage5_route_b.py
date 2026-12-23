"""Stage-5 Route B: Outer PyTorch Truncated Meta-Gradient Search for 896 B DNA (224 float32).

Exports bit-exact `float32[224]` `.bin` genomes compatible with `stage5_latent_sheet.hpp`!
Inner organism lives are 100% zero-backprop local `L_phi3` learning; outer meta-gradient
is ONLY the phylogenetic search engine (analogous to evolution), tested across:
  - Arm 2: Pure Route B, 1-Stage End-to-End (from raw = 0.0 — NO stage separation!)
  - Arm 3: Pure Route B, 2-Stage (conserves Stage-1 256 B L_phi3, trains F_theta + scalars!)
  - Arm 5: Hybrid A -> B (initializes from Arm 1 PGPE checkpoint, fine-tunes with Route B!)
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

H_GRID, W_GRID, R_NB = 9, 9, 2
SELF_R, SELF_C = 6, 4
NB = (2 * R_NB + 1) * (2 * R_NB + 1) - 1  # 24
TR_IN = NB * 3  # 72
C_SENS, C_HID, C_TOT = 2, 4, 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Precompute exact 5x5 (radius 2) clamped neighbor index table matching stage5_latent_sheet.hpp!
_nb_r, _nb_c = [], []
for r in range(H_GRID):
    for c in range(W_GRID):
        rrs, ccs = [], []
        for dr in range(-R_NB, R_NB + 1):
            rr = max(0, min(H_GRID - 1, r + dr))
            for dc in range(-R_NB, R_NB + 1):
                if dr == 0 and dc == 0:
                    continue
                cc = max(0, min(W_GRID - 1, c + dc))
                rrs.append(rr)
                ccs.append(cc)
        _nb_r.append(rrs)
        _nb_c.append(ccs)
NB_IDX = torch.tensor(
    [[_nb_r[p][k] * W_GRID + _nb_c[p][k] for k in range(NB)] for p in range(H_GRID * W_GRID)],
    dtype=torch.long, device=DEVICE,
)  # [81, 24]

# Precompute 3x3 neighbor index table & valid mask for exact Laplacian matching apply_fcell_sheet!
_lap_idx, _lap_msk = [], []
for r in range(H_GRID):
    for c in range(W_GRID):
        idxs, msks = [], []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < H_GRID and 0 <= cc < W_GRID:
                    idxs.append(rr * W_GRID + cc)
                    msks.append(1.0)
                else:
                    idxs.append(r * W_GRID + c)
                    msks.append(0.0)
        _lap_idx.append(idxs)
        _lap_msk.append(msks)
LAP_IDX = torch.tensor(_lap_idx, dtype=torch.long, device=DEVICE)          # [81, 8]
LAP_MSK = torch.tensor(_lap_msk, dtype=torch.float32, device=DEVICE)       # [81, 8]
LAP_CNT = LAP_MSK.sum(dim=-1, keepdim=True).clamp(min=1.0)                 # [81, 1]

# Precompute egocentric grid offsets (fwd, lat) for vectorized GPU rendering
_fwd = torch.tensor([(SELF_R - r) * 0.20 for r in range(H_GRID)], device=DEVICE).view(H_GRID, 1)
_lat = torch.tensor([(SELF_C - c) * 0.20 for c in range(W_GRID)], device=DEVICE).view(1, W_GRID)
GRID_FWD = _fwd.expand(H_GRID, W_GRID).reshape(-1)  # [81]
GRID_LAT = _lat.expand(H_GRID, W_GRID).reshape(-1)  # [81]


def decode_dna(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    sym = lambda idx, sc: sc * torch.tanh(raw[idx])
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
        "dream_gamma": 0.78 + 0.21 * u01(210),
        "dream_prog_w": 0.50 + 5.00 * u01(211),
        "dream_pain_w": 0.50 + 9.50 * u01(212),
        "dream_pain_exp": 1.00 + 2.00 * u01(213),
        "dream_term_w": 0.20 + 4.00 * u01(214),
        "dream_std0": 0.45 + 0.55 * u01(215),
        "dream_elite_var": 0.005 + 0.045 * u01(216),
        "v_lat": torch.stack([sym(217 + k, 2.5) for k in range(C_HID)]),
        "gain_sens": 0.35 * u01(221),
        "gain_hid": 0.15 + 0.75 * u01(222),
    }


def eval_synapse3(d: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor,
                  yp: torch.Tensor, w: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e = y - yp
    # Broadcast shapes cleanly; stack on last dim -> [..., 5]
    s = torch.stack([x, e, yp, 0.25 * w, m], dim=-1)
    a = F.silu(torch.matmul(s, d["phi_w1"].T))  # [..., 8]
    o0 = torch.matmul(a, d["phi_o0"])
    o1 = torch.matmul(a, d["phi_o1"])
    o2 = torch.matmul(a, d["phi_o2"])
    pre_g = torch.tanh(2.0 * x.abs().clamp(max=8.0))
    err_g = torch.tanh(2.0 * e.clamp(-8.0, 8.0))
    dw_err = 0.45 * pre_g * err_g * torch.tanh(o0.clamp(-16.0, 16.0))
    dw_hom = -0.012 * pre_g * torch.sigmoid(o2.clamp(-16.0, 16.0)) * w
    dm = 0.15 * pre_g * torch.tanh(o1.clamp(-16.0, 16.0))
    return dw_err + dw_hom, dm


def render_ego_batch(px: torch.Tensor, py: torch.Tensor, pyaw: torch.Tensor,
                     gx: torch.Tensor, gy: torch.Tensor,
                     haz_x: torch.Tensor, haz_y: torch.Tensor, haz_r: torch.Tensor,
                     y_wall: float) -> torch.Tensor:
    """Vectorized ego retina renderer: returns [B, 81, 2]."""
    c = torch.cos(pyaw).unsqueeze(1)  # [B, 1]
    s = torch.sin(pyaw).unsqueeze(1)
    wx = px.unsqueeze(1) + c * GRID_FWD.unsqueeze(0) - s * GRID_LAT.unsqueeze(0)
    wy = py.unsqueeze(1) + s * GRID_FWD.unsqueeze(0) + c * GRID_LAT.unsqueeze(0)
    dh = torch.minimum(y_wall - wy, y_wall + wy)
    for hi in range(haz_x.shape[1]):
        d = torch.hypot(wx - haz_x[:, hi:hi + 1], wy - haz_y[:, hi:hi + 1]) - haz_r[:, hi:hi + 1]
        dh = torch.minimum(dh, d)
    ch0 = torch.sigmoid((-10.0 * dh).clamp(-16.0, 16.0))
    dg = torch.hypot(wx - gx.unsqueeze(1), wy - gy.unsqueeze(1))
    ch1 = (1.0 - dg / 2.6).clamp(0.0, 1.0)
    return torch.stack([ch0, ch1], dim=-1)


def learn_play_step_batch(d: dict[str, torch.Tensor], W_tr: torch.Tensor, M_tr: torch.Tensor,
                          W_val: torch.Tensor, M_val: torch.Tensor,
                          vt: torch.Tensor, u: torch.Tensor, vtp1: torch.Tensor,
                          pw: torch.Tensor, cw: torch.Tensor):
    """Exact bit-equivalent vectorized version of Stage5SheetOrg::learn_play_step.
    vt, vtp1: [B, 81, 2], u: [B, 2], W_tr/M_tr: [B, 81, 72], W_val/M_val: [B, 2].
    """
    B = vt.shape[0]
    for ch in range(2):
        vc = vt[:, :, ch]                  # [B, 81]
        vnb = vc[:, NB_IDX]                # [B, 81, 24]
        diff = vnb - vc.unsqueeze(-1)      # [B, 81, 24]
        f0 = diff
        f1 = diff * u[:, 0].view(B, 1, 1)
        f2 = diff * u[:, 1].view(B, 1, 1)
        feat = torch.stack([f0, f1, f2], dim=-1).reshape(B, 81, TR_IN)
        fn2 = (feat * feat).sum(dim=-1, keepdim=True)
        sc = d["flow_lr"] / (1.0 + 0.5 * fn2)
        pred_d = (W_tr * feat).sum(dim=-1, keepdim=True)            # [B, 81, 1]
        tgt_d = (vtp1[:, :, ch] - vc).unsqueeze(-1)                 # [B, 81, 1]
        active = (feat.abs() > 1e-5).float()
        dw, dm = eval_synapse3(d, feat, tgt_d.expand_as(feat), pred_d.expand_as(feat), W_tr, M_tr)
        W_tr = (W_tr + active * sc * dw).clamp(-2.0, 2.0)
        M_tr = (M_tr + active * dm).clamp(0.0, 1.0)

    self_idx = SELF_R * W_GRID + SELF_C
    sp = vtp1[:, self_idx, :]  # [B, 2]
    tgts = torch.stack([pw, cw], dim=-1)
    pr = W_val * sp
    act_v = (sp.abs() > 0.08).float()
    dwv, dmv = eval_synapse3(d, sp, tgts, pr, W_val, M_val)
    W_val = (W_val + act_v * d["val_lr"] * dwv).clamp(-6.0, 6.0)
    M_val = (M_val + act_v * dmv).clamp(0.0, 1.0)
    return W_tr, M_tr, W_val, M_val


def apply_fcell_batch(d: dict[str, torch.Tensor], z_in: torch.Tensor, update_sens: bool) -> torch.Tensor:
    """z_in: [..., 81, 6] -> exact Stage5SheetOrg::apply_fcell_sheet."""
    # Gather 3x3 neighbors: z_nb [..., 81, 8, 6]
    z_nb = z_in[..., LAP_IDX, :]
    diff_nb = (z_nb - z_in.unsqueeze(-2)) * LAP_MSK.unsqueeze(-1)
    lap = diff_nb.sum(dim=-2) / LAP_CNT  # [..., 81, 6]
    inp = torch.cat([z_in, lap], dim=-1)  # [..., 81, 12]
    hid = F.silu(torch.matmul(inp, d["fc_w1"].T))  # [..., 81, 8]
    dz = torch.matmul(hid, d["fc_w2"].T)           # [..., 81, 6]
    if update_sens:
        zs = (z_in[..., :C_SENS] + d["gain_sens"] * torch.tanh(dz[..., :C_SENS].clamp(-16.0, 16.0))).clamp(0.0, 1.0)
    else:
        zs = z_in[..., :C_SENS]
    zh = torch.tanh((z_in[..., C_SENS:] + d["gain_hid"] * dz[..., C_SENS:]).clamp(-16.0, 16.0))
    return torch.cat([zs, zh], dim=-1)


def encode_init_batch(d: dict[str, torch.Tensor], cur_view: torch.Tensor) -> torch.Tensor:
    """cur_view: [..., 81, 2] -> z0: [..., 81, 6]."""
    zeros_h = torch.zeros((*cur_view.shape[:-1], C_HID), dtype=cur_view.dtype, device=cur_view.device)
    return apply_fcell_batch(d, torch.cat([cur_view, zeros_h], dim=-1), update_sens=False)


def imagine_step_batch(d: dict[str, torch.Tensor], W_tr: torch.Tensor,
                       z_cur: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """W_tr: [B, 81, 72] (or [B, 1, 81, 72]), z_cur: [B, (M), 81, 6], u: [B, (M), 2]."""
    has_m = (z_cur.ndim == 4)
    if not has_m:
        W3 = W_tr.view(W_tr.shape[0], 81, NB, 3)
        k_nb = W3[..., 0] + W3[..., 1] * u[:, 0].view(-1, 1, 1) + W3[..., 2] * u[:, 1].view(-1, 1, 1)  # [B, 81, 24]
        z_nb = z_cur[:, NB_IDX, :]  # [B, 81, 24, 6]
        ds = (k_nb.unsqueeze(-1) * (z_nb - z_cur.unsqueeze(2))).sum(dim=2)
    else:
        B, M = z_cur.shape[0], z_cur.shape[1]
        W3 = W_tr.view(B, 1, 81, NB, 3)
        k_nb = W3[..., 0] + W3[..., 1] * u[..., 0].view(B, M, 1, 1) + W3[..., 2] * u[..., 1].view(B, M, 1, 1)
        z_nb = z_cur[:, :, NB_IDX, :]  # [B, M, 81, 24, 6]
        ds = (k_nb.unsqueeze(-1) * (z_nb - z_cur.unsqueeze(3))).sum(dim=3)
    za_s = (z_cur[..., :C_SENS] + ds[..., :C_SENS]).clamp(0.0, 1.0)
    za_h = (z_cur[..., C_SENS:] + ds[..., C_SENS:]).clamp(-2.0, 2.0)
    return apply_fcell_batch(d, torch.cat([za_s, za_h], dim=-1), update_sens=True)


def run_meta_step(raw: torch.Tensor, B: int, n_play: int, trunc_play: int,
                  freeze_lphi3: bool, rng_gen: torch.Generator) -> tuple[torch.Tensor, dict[str, float]]:
    d = decode_dna(raw)

    # Random blind synthetic body per world (ZERO MuJoCo!)
    ang = 2.0 * math.pi * torch.rand(B, device=DEVICE, generator=rng_gen)
    cq, sq = torch.cos(ang), torch.sin(ang)
    sc_spd = 0.78 + 0.38 * torch.rand(B, device=DEVICE, generator=rng_gen)
    asym_L = 0.85 + 0.30 * torch.rand(B, device=DEVICE, generator=rng_gen)
    asym_R = 0.75 + 0.35 * torch.rand(B, device=DEVICE, generator=rng_gen)

    def phys_step(px, py, pyaw, u, noise_sc=1.0):
        m0 = cq * u[..., 0] - sq * u[..., 1]
        m1 = sq * u[..., 0] + cq * u[..., 1]
        vf = (0.145 * sc_spd).view(-1, *([1] * (u.ndim - 2))) * (0.55 + 0.45 * m0)
        al = asym_L.view(-1, *([1] * (u.ndim - 2)))
        ar = asym_R.view(-1, *([1] * (u.ndim - 2)))
        vw = 0.34 * torch.where(m1 >= 0, al * m1, ar * m1)
        nx = px + torch.cos(pyaw) * vf
        ny = py + torch.sin(pyaw) * vf
        nyw = pyaw + vw
        if noise_sc > 0.0:
            nx = nx + 0.015 * noise_sc * torch.randn(nx.shape, device=DEVICE, generator=rng_gen)
            ny = ny + 0.015 * noise_sc * torch.randn(ny.shape, device=DEVICE, generator=rng_gen)
            nyw = nyw + 0.030 * noise_sc * torch.randn(nyw.shape, device=DEVICE, generator=rng_gen)
        return nx, ny, nyw

    W_tr = torch.zeros((B, 81, TR_IN), device=DEVICE)
    M_tr = torch.zeros((B, 81, TR_IN), device=DEVICE)
    W_val = torch.zeros((B, 2), device=DEVICE)
    M_val = torch.zeros((B, 2), device=DEVICE)

    # Phase 1: Childhood play (ZERO canyon seen!). Truncated BPTT on last `trunc_play` steps if !freeze_lphi3!
    n_eps = n_play // 16
    self_idx = SELF_R * W_GRID + SELF_C
    step_i = 0
    for _ in range(n_eps):
        hx = 0.4 + 1.0 * torch.rand((B, 2), device=DEVICE, generator=rng_gen)
        hy = -0.5 + 1.0 * torch.rand((B, 2), device=DEVICE, generator=rng_gen)
        hr = torch.full((B, 2), 0.22, device=DEVICE)
        gx = torch.full((B,), 1.60, device=DEVICE)
        gy = -0.4 + 0.8 * torch.rand(B, device=DEVICE, generator=rng_gen)
        px = torch.zeros(B, device=DEVICE)
        py = -0.3 + 0.6 * torch.rand(B, device=DEVICE, generator=rng_gen)
        pyaw = 0.7 * torch.randn(B, device=DEVICE, generator=rng_gen)
        for _ in range(16):
            vt = render_ego_batch(px, py, pyaw, gx, gy, hx, hy, hr, 0.80)
            u = (0.80 * torch.randn((B, 2), device=DEVICE, generator=rng_gen)).clamp(-1.0, 1.0)
            px, py, pyaw = phys_step(px, py, pyaw, u, noise_sc=1.0)
            vtp1 = render_ego_batch(px, py, pyaw, gx, gy, hx, hy, hr, 0.80)
            sp = vtp1[:, self_idx, :]
            pw, cw = -2.5 * sp[:, 0], 2.0 * sp[:, 1]
            need_grad = (not freeze_lphi3) and (step_i >= n_play - trunc_play)
            if not need_grad:
                with torch.no_grad():
                    W_tr, M_tr, W_val, M_val = learn_play_step_batch(d, W_tr, M_tr, W_val, M_val, vt, u, vtp1, pw, cw)
            else:
                if step_i == n_play - trunc_play:
                    W_tr, M_tr, W_val, M_val = W_tr.detach(), M_tr.detach(), W_val.detach(), M_val.detach()
                W_tr, M_tr, W_val, M_val = learn_play_step_batch(d, W_tr, M_tr, W_val, M_val, vt, u, vtp1, pw, cw)
            step_i += 1

    # Loss 1: Multi-step Autoregressive World-Model Fidelity (1s, 2s, 4s, 6s) on unseen canyon!
    side = torch.where(torch.rand(B, device=DEVICE, generator=rng_gen) > 0.5, 1.0, -1.0)
    chx = torch.stack([torch.full((B,), 0.72, device=DEVICE), torch.full((B,), 0.96, device=DEVICE)], dim=1)
    chy = torch.stack([-0.02 * side, 0.42 * side], dim=1)
    chr_ = torch.stack([torch.full((B,), 0.25, device=DEVICE), torch.full((B,), 0.28, device=DEVICE)], dim=1)
    gx_c = torch.full((B,), 1.65, device=DEVICE)
    gy_c = torch.zeros(B, device=DEVICE)

    px = 0.5 * torch.rand(B, device=DEVICE, generator=rng_gen)
    py = -0.3 + 0.6 * torch.rand(B, device=DEVICE, generator=rng_gen)
    pyaw = 0.4 * torch.randn(B, device=DEVICE, generator=rng_gen)
    v0 = render_ego_batch(px, py, pyaw, gx_c, gy_c, chx, chy, chr_, 0.66)
    zc = encode_init_batch(d, v0)

    inner_mask = torch.zeros((H_GRID, W_GRID), dtype=torch.bool, device=DEVICE)
    inner_mask[1:-1, 1:-1] = True
    inner_flat = inner_mask.reshape(-1)

    loss_wm = torch.tensor(0.0, device=DEVICE)
    r2_log = {}
    step_weights = [1.0, 1.0, 1.5, 2.0, 2.0, 3.0]
    for k in range(6):
        u = (0.70 * torch.randn((B, 2), device=DEVICE, generator=rng_gen)).clamp(-1.0, 1.0)
        px, py, pyaw = phys_step(px, py, pyaw, u, noise_sc=0.0)
        gt = render_ego_batch(px, py, pyaw, gx_c, gy_c, chx, chy, chr_, 0.66)
        zc = imagine_step_batch(d, W_tr, zc, u)
        g_in = gt[:, inner_flat, :]
        p_in = zc[:, inner_flat, :C_SENS]
        mse = ((g_in - p_in) ** 2).mean()
        # Extra emphasis on self-patch accuracy so planning readout stays razor-sharp!
        mse_self = ((gt[:, self_idx, :] - zc[:, self_idx, :C_SENS]) ** 2).mean()
        loss_wm = loss_wm + step_weights[k] * (mse + 1.5 * mse_self)
        if k in (0, 3, 5):
            with torch.no_grad():
                r2_log[k + 1] = float(1.0 - ((g_in - p_in) ** 2).sum() / ((g_in ** 2).sum() + 1e-8))

    # Loss 2: Differentiable 6-step Trajectory Ranking Loss (ListNet / InfoNCE) on unseen canyon!
    # Directly aligns brain's imagined dream score (F_theta + v_lat + dream_* scalars) with TRUE
    # physical 6-step survival & detour progress across M = 24 continuous 2-knot trajectories!
    M_CAND = 24
    # Sample diverse canyon decision states (entry, mid-canyon detour, near-hazard)
    px0 = 0.85 * torch.rand(B, device=DEVICE, generator=rng_gen)
    py0 = -0.38 + 0.76 * torch.rand(B, device=DEVICE, generator=rng_gen)
    pyaw0 = 0.55 * torch.randn(B, device=DEVICE, generator=rng_gen)
    v_start = render_ego_batch(px0, py0, pyaw0, gx_c, gy_c, chx, chy, chr_, 0.66)
    z_start = encode_init_batch(d, v_start).unsqueeze(1).expand(B, M_CAND, 81, C_TOT).contiguous()
    g0 = v_start[:, self_idx, 1].unsqueeze(1)  # [B, 1]
    val_scale = (W_val[:, 0].abs() + W_val[:, 1].abs()).unsqueeze(1)  # [B, 1]

    u_knots = (0.75 * torch.randn((B, M_CAND, 2, 2), device=DEVICE, generator=rng_gen)).clamp(-1.0, 1.0)
    tx = px0.unsqueeze(1).expand(B, M_CAND).clone()
    ty = py0.unsqueeze(1).expand(B, M_CAND).clone()
    tyw = pyaw0.unsqueeze(1).expand(B, M_CAND).clone()
    d0_goal = torch.hypot(gx_c.unsqueeze(1) - tx, gy_c.unsqueeze(1) - ty)

    sc_brain = torch.zeros((B, M_CAND), device=DEVICE)
    sc_true = torch.zeros((B, M_CAND), device=DEVICE)
    alive_true = torch.ones((B, M_CAND), device=DEVICE)
    disc = torch.tensor(1.0, device=DEVICE)
    zc_m = z_start
    H_PLAN = 6
    for t in range(H_PLAN):
        s = t / float(H_PLAN - 1)
        ut = (1.0 - s) * u_knots[:, :, 0, :] + s * u_knots[:, :, 1, :]  # [B, M, 2]
        zc_m = imagine_step_batch(d, W_tr, zc_m, ut)
        zs = zc_m[:, :, self_idx, :]  # [B, M, 6]
        g_prog = zs[:, :, 1] - g0
        cl_pain = zs[:, :, 0].clamp(min=1e-5) ** d["dream_pain_exp"]
        lat_v = torch.matmul(zs[:, :, C_SENS:], d["v_lat"])
        step_v = (d["dream_prog_w"] * W_val[:, 1:2] * g_prog
                  + d["dream_pain_w"] * W_val[:, 0:1] * cl_pain
                  + val_scale * lat_v)
        sc_brain = sc_brain + disc * step_v
        disc = disc * d["dream_gamma"]

        # Ground-truth physical 6-step survival & progress (detached target!)
        with torch.no_grad():
            tx, ty, tyw = phys_step(tx, ty, tyw, ut, noise_sc=0.5)
            dh = torch.minimum(0.66 - ty, 0.66 + ty)
            for hi in range(2):
                d_h = torch.hypot(tx - chx[:, hi:hi + 1], ty - chy[:, hi:hi + 1]) - chr_[:, hi:hi + 1]
                dh = torch.minimum(dh, d_h)
            crashed = (dh < 0.04).float()
            # Smooth physical safety margin penalty + true goal progress
            near_pen = F.relu(0.14 - dh) * 12.0 + crashed * 15.0
            d_goal = torch.hypot(gx_c.unsqueeze(1) - tx, gy_c.unsqueeze(1) - ty)
            prog = (d0_goal - d_goal) * 3.5
            sc_true = sc_true + (0.90 ** t) * (alive_true * prog - near_pen)
            alive_true = alive_true * (1.0 - crashed)

    sc_brain = sc_brain + d["dream_term_w"] * W_val[:, 1:2] * (zc_m[:, :, self_idx, 1] - g0)

    # Normalize score scales per world and minimize KL(target || brain)
    sb_norm = (sc_brain - sc_brain.mean(dim=1, keepdim=True)) / (sc_brain.std(dim=1, keepdim=True) + 0.15)
    st_norm = (sc_true - sc_true.mean(dim=1, keepdim=True)) / (sc_true.std(dim=1, keepdim=True) + 0.15)
    p_tgt = F.softmax(st_norm * 2.5, dim=1)
    log_p_br = F.log_softmax(sb_norm * 2.5, dim=1)
    loss_rank = -(p_tgt * log_p_br).sum(dim=1).mean()

    # Exact top-1 true survival/quality diagnostic
    with torch.no_grad():
        top1_idx = sc_brain.argmax(dim=1)
        top1_true = sc_true.gather(1, top1_idx.unsqueeze(1)).mean()
        opt_true = sc_true.max(dim=1).values.mean()
        rank_gap = float(opt_true - top1_true)

    # Gentle L2 anchor on raw DNA to stay in clean physical range [-4, 4]
    loss_reg = 1e-4 * (raw * raw).mean()
    total_loss = 25.0 * loss_wm + 1.0 * loss_rank + loss_reg

    stats = {
        "loss": float(total_loss.item()),
        "wm": float(loss_wm.item()),
        "rank": float(loss_rank.item()),
        "r1": r2_log[1], "r4": r2_log[4], "r6": r2_log[6],
        "gap": rank_gap,
        "wv0": float(W_val[:, 0].mean().item()),
        "gs": float(d["gain_sens"].item()),
    }
    return total_loss, stats


def train_arm(arm: str, seed: int, steps: int, lr: float) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_gen = torch.Generator(device=DEVICE).manual_seed(seed * 10007 + 13)

    if arm == "arm2_e2e_b":
        # Pure End-to-End 1-Stage Route B from near-zero (ZERO Stage-1 L_phi3 pretraining!)
        init = np.zeros(224, dtype=np.float32)
        rng_np = np.random.default_rng(seed)
        init[:64] = 0.25 * rng_np.standard_normal(64).astype(np.float32)
        init[64:208] = 0.08 * rng_np.standard_normal(144).astype(np.float32)
        freeze_lphi3 = False
        out_name = f"champ_stage5_arm2_e2e_b_seed{seed}.bin"
    elif arm == "arm3_2stage_b":
        # 2-Stage Route B: conserves Stage-1 256 B L_phi3, trains F_theta + scalars with Route B!
        lphi3 = np.fromfile(OUT_DIR / f"champ_lphi3_256b_seed{seed}.bin", dtype=np.float32)
        assert lphi3.shape == (64,)
        init = np.zeros(224, dtype=np.float32)
        init[:64] = lphi3
        rng_np = np.random.default_rng(seed)
        init[64:208] = 0.08 * rng_np.standard_normal(144).astype(np.float32)
        freeze_lphi3 = True
        out_name = f"champ_stage5_arm3_2stage_b_seed{seed}.bin"
    elif arm == "arm5_a_to_b":
        # Hybrid A -> B: initializes from Arm 1 PGPE checkpoint, fine-tunes with Route B!
        p = OUT_DIR / f"champ_stage5_896b_seed{seed}.bin"
        init = np.fromfile(p, dtype=np.float32).copy()
        assert init.shape == (224,)
        freeze_lphi3 = True
        out_name = f"champ_stage5_arm5_a_to_b_seed{seed}.bin"
    else:
        raise ValueError(f"Unknown arm: {arm}")

    raw = torch.nn.Parameter(torch.tensor(init, dtype=torch.float32, device=DEVICE))
    opt = torch.optim.Adam([raw], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    print(f"\n=== [{arm}] SEED {seed} (freeze_lphi3={freeze_lphi3}, steps={steps}) ===", flush=True)
    for st in range(steps):
        opt.zero_grad()
        # Alternate play lengths (256 vs 448) so DNA scales across play durations!
        n_play = 256 if (st % 2 == 0) else 448
        # In 2-Stage B, unfreeze L_phi3 gently in the final 25% steps for joint co-adaptation!
        cur_freeze = freeze_lphi3 and (st < int(0.75 * steps))
        loss, info = run_meta_step(raw, B=24, n_play=n_play, trunc_play=32, freeze_lphi3=cur_freeze, rng_gen=rng_gen)
        loss.backward()
        if cur_freeze:
            raw.grad[:64] = 0.0
        elif freeze_lphi3:
            raw.grad[:64] *= 0.15  # gentle co-adaptation
        torch.nn.utils.clip_grad_norm_([raw], 2.0)
        opt.step()
        with torch.no_grad():
            raw.clamp_(-5.5, 5.5)
        sched.step()

        if st % 40 == 0 or st == steps - 1:
            print(
                f"  [{arm} S{seed} st={st:03d} {time.time()-t0:5.1f}s] loss={info['loss']:5.2f} "
                f"wm={info['wm']:.4f} rank={info['rank']:.3f} gap={info['gap']:.2f} | "
                f"R2(1/4/6s)={info['r1']:+.3f}/{info['r4']:+.3f}/{info['r6']:+.3f} | "
                f"Wv0={info['wv0']:+.2f} gs={info['gs']:.3f}",
                flush=True,
            )

    out_path = OUT_DIR / out_name
    raw.detach().cpu().numpy().astype(np.float32).tofile(out_path)
    print(f"  [SAVED] {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["arm2_e2e_b", "arm3_2stage_b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=0.025)
    args = ap.parse_args()
    t0 = time.time()
    for arm in args.arms:
        for sd in args.seeds:
            train_arm(arm, sd, args.steps, args.lr)
    print(f"\n[ROUTE B COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
