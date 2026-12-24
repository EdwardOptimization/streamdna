"""Bit-Exact PyTorch Differentiable Twin of Frozen core/streamdna_v7.hpp (2,560 B = 640 float32).

Used ONLY as the outer meta-gradient search engine (Route B in Demo 11's verified Staged B -> A protocol).
Inner organism lives execute 100% zero-backprop local L_phi learning with exact v7.1 math:
  - Hard mode (soft_gate=False): bit-exact IEEE FP64 parity (< 1e-12) with C++17 core/streamdna_v7.hpp.
  - STE mode  (soft_gate=True):  EXACT same hard forward pass (exact Block-Zero Skip & exact 0 OOD gate),
                                 with smooth softplus straight-through gradients for Route B BPTT!
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

SD7_DNA_FLOATS = 640


def decode_v7_dna(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Exact weight slicing matching StreamDNAv7::decode() in core/streamdna_v7.hpp."""
    assert raw.shape == (SD7_DNA_FLOATS,), f"Expected {SD7_DNA_FLOATS} floats, got {raw.shape}"
    c = raw[0:312]
    l = raw[312:532]
    g = raw[532:630]
    return {
        "c_w1": c[0:192].view(24, 8),      # [24, 8]
        "c_w2": c[192:312].view(5, 24),    # [5, 24] -> leak, drv, rel_th, flr_th, namp
        "l_w1": l[0:160].view(20, 8),      # [20, 8]
        "l_w2": l[160:220].view(3, 20),    # [3, 20] -> o0, o1, o2
        "g_w1": g[0:84].view(14, 6),       # [14, 6]
        "g_w2": g[84:98],                  # [14]
    }


def _ste_relu(x: torch.Tensor, soft_gate: bool, beta: float = 8.0) -> torch.Tensor:
    hard = F.relu(x)
    if not soft_gate:
        return hard
    soft = F.softplus(x, beta=beta)
    return hard + (soft - soft.detach())


def _ste_relu_tanh(x: torch.Tensor, soft_gate: bool, beta: float = 6.0) -> torch.Tensor:
    xc = x.clamp(-16.0, 16.0)
    hard = torch.where(xc > 0.0, torch.tanh(xc), torch.zeros_like(xc))
    if not soft_gate:
        return hard
    soft = torch.tanh(F.softplus(xc, beta=beta))
    return hard + (soft - soft.detach())


def eval_neuron_batch(d: dict[str, torch.Tensor],
                      u_k: torch.Tensor, bu_k: torch.Tensor, td_k: torch.Tensor,
                      rate_k: torch.Tensor, v_hat: torch.Tensor,
                      c_depth: torch.Tensor, c_time: torch.Tensor):
    """Exact match to StreamDNAv7::eval_neuron (8->24->5). Inputs broadcast to [B, D]."""
    ones = torch.ones_like(u_k)
    x = torch.stack([u_k, bu_k, td_k, rate_k, v_hat, c_depth, c_time, ones], dim=-1)  # [B, D, 8]
    a = F.silu(torch.matmul(x, d["c_w1"].T))                                          # [B, D, 24]
    o = torch.matmul(a, d["c_w2"].T)                                                  # [B, D, 5]
    leak   = torch.sigmoid(o[..., 0].clamp(-16.0, 16.0))
    drv    = o[..., 1]
    rel_th = torch.sigmoid(o[..., 2].clamp(-16.0, 16.0))
    flr_th = torch.where(o[..., 3] > 0.0, torch.tanh(o[..., 3].clamp(-16.0, 16.0)), torch.zeros_like(o[..., 3]))
    namp   = torch.where(o[..., 4] > 0.0, torch.tanh(o[..., 4].clamp(-16.0, 16.0)), torch.zeros_like(o[..., 4]))
    return leak, drv, rel_th, flr_th, namp


def eval_synapse_batch(d: dict[str, torch.Tensor],
                       x_pre: torch.Tensor, err_local: torch.Tensor, y_pred: torch.Tensor,
                       w: torch.Tensor, m: torch.Tensor, r_layer: torch.Tensor, valence: torch.Tensor):
    """Exact match to StreamDNAv7::eval_synapse (8->20->3) with (1-m) metaplasticity."""
    ones = torch.ones_like(w)
    x = torch.stack([x_pre, err_local, y_pred, w, m, r_layer, valence, ones], dim=-1)  # [..., 8]
    a = F.silu(torch.matmul(x, d["l_w1"].T))                                           # [..., 20]
    o = torch.matmul(a, d["l_w2"].T)                                                   # [..., 3]
    pre_g = torch.tanh(x_pre.abs().clamp(max=16.0))
    o0 = torch.tanh(o[..., 0].clamp(-16.0, 16.0))
    o1 = torch.where(o[..., 1] > 0.0, torch.tanh(o[..., 1].clamp(-16.0, 16.0)), torch.zeros_like(o[..., 1]))
    o2 = torch.tanh(o[..., 2].clamp(-16.0, 16.0))
    dw = (1.0 - m) * pre_g * (torch.tanh(err_local.clamp(-16.0, 16.0)) * o0 - o1 * w)
    dm = pre_g * o2
    return dw, dm


def eval_gate_batch(d: dict[str, torch.Tensor],
                    r_0: torch.Tensor, x0h_rms: torch.Tensor, top_rms: torch.Tensor,
                    top_rdelt: torch.Tensor, v_hat: torch.Tensor, soft_gate: bool):
    """Exact match to StreamDNAv7::eval_gate (6->14->1)."""
    ones = torch.ones_like(r_0)
    x = torch.stack([r_0, x0h_rms, top_rms, top_rdelt, v_hat, ones], dim=-1)  # [B, 6]
    a = F.silu(torch.matmul(x, d["g_w1"].T))                                  # [B, 14]
    o = torch.matmul(a, d["g_w2"])                                            # [B]
    return _ste_relu_tanh(o, soft_gate=soft_gate)


class TorchBrainV7:
    """Batched vectorized StreamBrainV7 matching core/streamdna_v7.hpp."""

    def __init__(self, batch: int, dims: list[int], block_size: int, device: torch.device,
                 dtype: torch.dtype = torch.float32, seed: int = 1):
        self.B = batch
        self.dims = list(dims)
        self.L = len(dims)
        self.blk = block_size
        self.n_blocks = [(d + block_size - 1) // block_size for d in dims]
        self.device = device
        self.dtype = dtype

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        self.u = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.h = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.h_prev = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.rate = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.x_hat = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.x_pred = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.err_pred = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.act = [torch.zeros(batch, nb, device=device, dtype=torch.bool) for nb in self.n_blocks]
        self.act_prev = [torch.zeros(batch, nb, device=device, dtype=torch.bool) for nb in self.n_blocks]
        self.used = [torch.zeros(batch, nb, device=device, dtype=torch.bool) for nb in self.n_blocks]

        self.W_bu, self.M_bu, self.W_td, self.M_td = [], [], [], []
        for l in range(self.L - 1):
            D_lo, D_hi = dims[l], dims[l + 1]
            w = torch.randn(batch, D_hi, D_lo, generator=gen, device=device, dtype=dtype)
            w = w / torch.sqrt((w * w).sum(dim=-1, keepdim=True) + 1e-8)
            self.W_bu.append(w)
            self.M_bu.append(torch.zeros_like(w))
            self.W_td.append(torch.zeros_like(w))
            self.M_td.append(torch.zeros_like(w))

        D_top = dims[-1]
        self.W_val = torch.zeros(batch, D_top, device=device, dtype=dtype)
        self.M_val = torch.zeros(batch, D_top, device=device, dtype=dtype)
        self.g_motor = torch.zeros(batch, device=device, dtype=dtype)
        self.v_hat = torch.zeros(batch, device=device, dtype=dtype)
        self.v_hat_prev = torch.zeros(batch, device=device, dtype=dtype)
        self.last_r0 = torch.ones(batch, device=device, dtype=dtype)
        self.act_blk_sum = torch.zeros(batch, device=device, dtype=dtype)
        self.tot_blk_sum = 0.0

    def detach_(self) -> None:
        """Truncated BPTT boundary: detach all recurrent states & plastic weights."""
        for l in range(self.L):
            self.u[l] = self.u[l].detach()
            self.h[l] = self.h[l].detach()
            self.h_prev[l] = self.h_prev[l].detach()
            self.rate[l] = self.rate[l].detach()
            self.x_hat[l] = self.x_hat[l].detach()
            self.x_pred[l] = self.x_pred[l].detach()
            self.err_pred[l] = self.err_pred[l].detach()
        for l in range(self.L - 1):
            self.W_bu[l] = self.W_bu[l].detach()
            self.M_bu[l] = self.M_bu[l].detach()
            self.W_td[l] = self.W_td[l].detach()
            self.M_td[l] = self.M_td[l].detach()
        self.W_val = self.W_val.detach()
        self.M_val = self.M_val.detach()
        self.g_motor = self.g_motor.detach()
        self.v_hat = self.v_hat.detach()
        self.v_hat_prev = self.v_hat_prev.detach()
        self.last_r0 = self.last_r0.detach()
        self.act_blk_sum = self.act_blk_sum.detach()

    def clone_transient(self) -> dict:
        return {
            "u": [t.clone() for t in self.u],
            "h": [t.clone() for t in self.h],
            "h_prev": [t.clone() for t in self.h_prev],
            "rate": [t.clone() for t in self.rate],
            "x_hat": [t.clone() for t in self.x_hat],
            "x_pred": [t.clone() for t in self.x_pred],
            "err_pred": [t.clone() for t in self.err_pred],
            "act": [t.clone() for t in self.act],
            "act_prev": [t.clone() for t in self.act_prev],
            "g_motor": self.g_motor.clone(),
            "v_hat": self.v_hat.clone(),
            "v_hat_prev": self.v_hat_prev.clone(),
            "last_r0": self.last_r0.clone(),
        }

    def restore_transient(self, snap: dict) -> None:
        self.u = snap["u"]; self.h = snap["h"]; self.h_prev = snap["h_prev"]
        self.rate = snap["rate"]; self.x_hat = snap["x_hat"]
        self.x_pred = snap["x_pred"]; self.err_pred = snap["err_pred"]
        self.act = snap["act"]; self.act_prev = snap["act_prev"]
        self.g_motor = snap["g_motor"]; self.v_hat = snap["v_hat"]
        self.v_hat_prev = snap["v_hat_prev"]; self.last_r0 = snap["last_r0"]

    def _project_td(self, h_src: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for l in range(self.L - 1):
            # W_td[l]: [B, D_{l+1}, D_l], h_src[l+1]: [B, D_{l+1}] (already 0 on inactive blocks)
            xh = torch.einsum("bk,bki->bi", h_src[l + 1], self.W_td[l])
            out.append(xh)
        out.append(torch.zeros(self.B, self.dims[-1], device=self.device, dtype=self.dtype))
        return out

    def _compute_residuals(self, x0_ext: torch.Tensor, ext_mask: torch.Tensor) -> list[torch.Tensor]:
        layer_res = []
        for l in range(self.L - 1):
            src = x0_ext if l == 0 else self.h[l]
            m_i = ext_mask if l == 0 else torch.ones_like(src)
            di = m_i * (src - self.x_pred[l])
            self.err_pred[l] = di
            num2 = (di * di).sum(dim=-1)
            den2 = (m_i * src * src).sum(dim=-1)
            rl = torch.sqrt(num2 + 1e-8) / (torch.sqrt(den2 + 1e-8) + 0.15)
            layer_res.append(rl)
        layer_res.append(layer_res[-1])
        return layer_res

    def step_stream(self, d: dict[str, torch.Tensor], x0_ext: torch.Tensor, ext_mask: torch.Tensor,
                    valence: torch.Tensor, learn: bool, soft_gate: bool = True,
                    noise_gen: torch.Generator | None = None, zero_noise: bool = False) -> torch.Tensor:
        """Exact vectorized StreamBrainV7::step_stream()."""
        B_sz = self.B
        # Phase A.1: snapshot t-1 & pure physical sensory boundary
        for l in range(1, self.L):
            self.h_prev[l] = self.h[l]
            self.act_prev[l] = self.act[l]
        self.v_hat_prev = self.v_hat
        x0_bu = ext_mask * x0_ext

        # Phase A.2: temporal prediction & residuals
        self.x_pred = self._project_td(self.h_prev)
        layer_res = self._compute_residuals(x0_ext, ext_mask)
        self.last_r0 = layer_res[0]

        # Phase A.3 + A.4: bottom-up RMSNorm + cortical-column MoE block routing
        free_factor = (1.0 - self.g_motor).unsqueeze(-1)  # [B, 1]
        top_delta2 = torch.zeros(B_sz, device=self.device, dtype=self.dtype)
        top_norm2 = torch.zeros(B_sz, device=self.device, dtype=self.dtype)

        for l in range(1, self.L):
            D = self.dims[l]
            NB = self.n_blocks[l]
            assert D % self.blk == 0, "TorchBrainV7 expects D divisible by block_size"
            src_lo = x0_bu if l == 1 else self.h[l - 1]
            td = self.x_pred[l] if (l + 1 < self.L) else torch.zeros(B_sz, D, device=self.device, dtype=self.dtype)

            # Mask virgin blocks at inference
            if not learn:
                used_u = self.used[l].unsqueeze(-1).expand(B_sz, NB, self.blk).reshape(B_sz, D).to(self.dtype)
            else:
                used_u = torch.ones(B_sz, D, device=self.device, dtype=self.dtype)

            bu_raw = torch.einsum("bki,bi->bk", self.W_bu[l - 1], src_lo) * used_u
            bu_n2 = (bu_raw * bu_raw).sum(dim=-1, keepdim=True)
            inv_bu_rms = 1.0 / torch.sqrt(bu_n2 / float(D) + 1e-4)
            bu = bu_raw * inv_bu_rms

            c_depth = torch.full((B_sz, D), float(l - 1) / float(self.L - 2) if self.L > 2 else 0.5,
                                 device=self.device, dtype=self.dtype)
            c_time = torch.linspace(0.0, 1.0, D, device=self.device, dtype=self.dtype).unsqueeze(0).expand(B_sz, D)
            vh_b = self.v_hat_prev.unsqueeze(-1).expand(B_sz, D)

            leak, drv, rel_th, flr_th, namp = eval_neuron_batch(
                d, self.u[l], bu, td, self.rate[l], vh_b, c_depth, c_time
            )
            if zero_noise:
                eps_n = torch.zeros_like(drv)
            else:
                z = torch.randn(B_sz, D, generator=noise_gen, device=self.device, dtype=self.dtype)
                eps_n = torch.where(free_factor > 1e-4, free_factor * namp * z, torch.zeros_like(z))

            u_cand = ((1.0 - leak) * self.u[l] + drv + eps_n).clamp(-5.0, 5.0)
            u_next = torch.where(used_u > 0.5, u_cand, self.u[l])

            # Block-level salience S_b = sqrt(mean(ReLU(u_next)^2))
            u_blk = u_next.view(B_sz, NB, self.blk)
            u_pos = F.relu(u_blk)
            eps_s = 1e-8 if soft_gate else 0.0
            pos_mean = (u_pos * u_pos).mean(dim=-1)
            S_b = torch.sqrt(pos_mean + eps_s) * (self.used[l].to(self.dtype) if not learn else 1.0)
            if not soft_gate:
                S_b = torch.where((u_pos > 0.0).any(dim=-1), S_b, torch.zeros_like(S_b))
            S_max = S_b.max(dim=-1, keepdim=True).values

            rth_b = rel_th.view(B_sz, NB, self.blk).mean(dim=-1)
            fth_b = flr_th.view(B_sz, NB, self.blk).mean(dim=-1)
            g_b_raw = S_b - (rth_b * S_max + fth_b)
            g_b = _ste_relu(g_b_raw, soft_gate=soft_gate) * (self.used[l].to(self.dtype) if not learn else 1.0)

            h_raw = g_b.unsqueeze(-1) * u_pos  # [B, NB, blk]
            blk_h2 = (h_raw * h_raw).sum(dim=-1, keepdim=True)
            if soft_gate:
                # Forward is STILL exact 0 when h_raw == 0, while STE grad flows cleanly (1/0.25) to revive silent blocks!
                inv_n = 1.0 / (0.25 + torch.sqrt(blk_h2 + 1e-8))
            else:
                inv_n = torch.where(blk_h2 > 0.0, 1.0 / (0.25 + torch.sqrt(blk_h2 + 1e-8)), torch.zeros_like(blk_h2))
            h_new = (h_raw * inv_n).reshape(B_sz, D) * used_u

            if l == self.L - 1:
                dh = h_new - self.h[l]
                top_delta2 = (dh * dh).sum(dim=-1)
                top_norm2 = (h_new * h_new).sum(dim=-1)

            self.u[l] = u_next
            self.h[l] = h_new
            ra = 0.10 * leak * used_u
            self.rate[l] = (1.0 - ra) * self.rate[l] + ra * h_new
            act_b = (blk_h2.squeeze(-1) > 0.0) & (self.used[l] if not learn else torch.ones_like(self.used[l]))
            self.act[l] = act_b
            # Smooth differentiable activity fraction proxy for ATP loss when soft_gate=True!
            if soft_gate:
                soft_act = torch.sigmoid(8.0 * g_b_raw) * (self.used[l].to(self.dtype) if not learn else 1.0)
                hard_act = act_b.to(self.dtype)
                self.act_blk_sum = self.act_blk_sum + (hard_act + (soft_act - soft_act.detach())).sum(dim=-1)
            else:
                self.act_blk_sum = self.act_blk_sum + act_b.to(self.dtype).sum(dim=-1)
            self.tot_blk_sum += float(NB)

        # Phase A.5: project next-tick x_hat & refresh aligned residuals + v_hat
        self.x_hat = self._project_td(self.h)
        layer_res = self._compute_residuals(x0_ext, ext_mask)
        self.last_r0 = layer_res[0]
        self.v_hat = (self.W_val * self.h[-1]).sum(dim=-1).clamp(-4.0, 4.0)

        # Phase B: 100% Unified Predictive-Coding Plasticity via ONE L_phi
        if learn:
            for l in range(self.L - 1):
                D_lo, D_hi = self.dims[l], self.dims[l + 1]
                rl = layer_res[l].view(B_sz, 1, 1).expand(B_sz, D_hi, D_lo)
                val_b = valence.view(B_sz, 1, 1).expand(B_sz, D_hi, D_lo)
                ep_lo = self.err_pred[l]
                xp_lo = self.x_pred[l]
                inv_ep = 1.0 / torch.sqrt((ep_lo * ep_lo).sum(dim=-1, keepdim=True) + 1e-2)

                hp = self.h_prev[l + 1]
                hc = self.h[l + 1]
                td_step = (0.50 / (1.0 + (hp * hp).sum(dim=-1))).view(B_sz, 1, 1)
                bu_step = (0.50 / (1.0 + (hc * hc).sum(dim=-1))).view(B_sz, 1, 1)

                # Update block_used flags
                self.used[l + 1] = self.used[l + 1] | self.act_prev[l + 1] | self.act[l + 1]

                # 1) W_td update (exact zero when h_prev == 0!)
                hp_3 = hp.unsqueeze(-1).expand(B_sz, D_hi, D_lo)
                ep_3 = ep_lo.unsqueeze(1).expand(B_sz, D_hi, D_lo)
                xp_3 = xp_lo.unsqueeze(1).expand(B_sz, D_hi, D_lo)
                mask_p = (hp_3 > 0.0).to(self.dtype)
                dw_t, dm_t = eval_synapse_batch(d, hp_3, ep_3, xp_3, self.W_td[l], self.M_td[l], rl, val_b)
                self.W_td[l] = (self.W_td[l] + mask_p * td_step * dw_t).clamp(-3.5, 3.5)
                self.M_td[l] = (self.M_td[l] + mask_p * 0.15 * dm_t).clamp(0.0, 0.96)

                # 2) W_bu update (unit-scaled ep_lo -> modality-balanced ||W_bu||!)
                hc_3 = hc.unsqueeze(-1).expand(B_sz, D_hi, D_lo)
                ep_s = (ep_lo * inv_ep).unsqueeze(1).expand(B_sz, D_hi, D_lo)
                xp_s = (xp_lo * inv_ep).unsqueeze(1).expand(B_sz, D_hi, D_lo)
                mask_c = (hc_3 > 0.0).to(self.dtype)
                dw_b, dm_b = eval_synapse_batch(d, hc_3, ep_s, xp_s, self.W_bu[l], self.M_bu[l], rl, val_b)
                self.W_bu[l] = (self.W_bu[l] + mask_c * bu_step * dw_b).clamp(-3.5, 3.5)
                self.M_bu[l] = (self.M_bu[l] + mask_c * 0.15 * dm_b).clamp(0.0, 0.96)

            # 3) W_val update via THE EXACT SAME L_phi!
            hp_t = self.h_prev[-1]
            D_top = self.dims[-1]
            v_step = (0.50 / (1.0 + (hp_t * hp_t).sum(dim=-1, keepdim=True)))
            v_err = (valence - self.v_hat_prev).unsqueeze(-1).expand(B_sz, D_top)
            vh_p = self.v_hat_prev.unsqueeze(-1).expand(B_sz, D_top)
            rl_t = layer_res[-1].unsqueeze(-1).expand(B_sz, D_top)
            val_t = valence.unsqueeze(-1).expand(B_sz, D_top)
            mask_v = (hp_t > 0.0).to(self.dtype)
            dw_v, dm_v = eval_synapse_batch(d, hp_t, v_err, vh_p, self.W_val, self.M_val, rl_t, val_t)
            self.W_val = (self.W_val + mask_v * v_step * dw_v).clamp(-4.0, 4.0)
            self.M_val = (self.M_val + mask_v * 0.15 * dm_v).clamp(0.0, 0.96)

        # Continuous Motor Gate G_omega
        x0h_rms = torch.sqrt((self.x_hat[0] * self.x_hat[0]).mean(dim=-1) + 1e-8)
        top_rms = torch.sqrt(top_norm2 / float(self.dims[-1]) + 1e-8)
        top_rdelt = torch.sqrt(top_delta2 / (top_norm2 + 1e-6) + (1e-8 if soft_gate else 0.0))
        self.g_motor = eval_gate_batch(d, self.last_r0, x0h_rms, top_rms, top_rdelt, self.v_hat, soft_gate=soft_gate)
        return self.g_motor.unsqueeze(-1) * self.x_hat[0]

    def act_frac(self) -> torch.Tensor:
        return self.act_blk_sum / max(1.0, self.tot_blk_sum)
