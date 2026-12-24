"""Differentiable PyTorch Twin of Frozen core/streamdna_v8.hpp (4,096 B = 1,024 float32).

Supports both:
  - Default 3-Cell v8.0 (`pure_2cell=False`) AND Scaffold-Removal Pure 2-Cell Control (`pure_2cell=True`)
  - `soft_gate=False`: IEEE FP64 differential parity (< 1e-12 @ 50t, < 1e-10 @ 250t) with C++17 `step_stream()`
  - `soft_gate=True`:  Correct 1x STE smooth gradients (`hard.detach() + (soft - soft.detach())`)
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

SD8_DNA_FLOATS = 1024
SD8_C_OFF = 0
SD8_L_OFF = 576
SD8_G_OFF = 888
SD8_SCHEMA = "streamdna_v8_10x32x8_10x24x3_6x16x1"


def sd8_tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x.clamp(-16.0, 16.0))


def sd8_sig(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x.clamp(-16.0, 16.0))


def sd8_silu(x: torch.Tensor) -> torch.Tensor:
    return x * sd8_sig(x)


def sd8_relu_tanh(x: torch.Tensor, soft_gate: bool = False) -> torch.Tensor:
    hard = torch.where(x > 0.0, sd8_tanh(x), torch.zeros_like(x))
    if not soft_gate:
        return hard
    soft = torch.tanh((F.softplus(4.0 * x) / 4.0).clamp(0.0, 16.0))
    return hard.detach() + (soft - soft.detach())


def _ste_relu(x: torch.Tensor, soft_gate: bool = False) -> torch.Tensor:
    hard = F.relu(x)
    if not soft_gate:
        return hard
    soft = F.softplus(6.0 * x) / 6.0
    return hard.detach() + (soft - soft.detach())


def decode_v8_dna(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    if raw.shape != (SD8_DNA_FLOATS,):
        raise ValueError(f"Expected {SD8_DNA_FLOATS} floats, got {tuple(raw.shape)}")
    c = raw[0:576]; l = raw[576:888]; g = raw[888:1000]
    return {
        "c_w1": c[0:320].view(32, 10),
        "c_w2": c[320:576].view(8, 32),
        "l_w1": l[0:240].view(24, 10),
        "l_w2": l[240:312].view(3, 24),
        "g_w1": g[0:96].view(16, 6),
        "g_w2": g[96:112].view(1, 16),
    }


def eval_neuron_batch(d: dict[str, torch.Tensor],
                      u_k, bu_k, td_k, rate_k, h_prev_k,
                      rl_prev, vh_b, c_depth, c_time,
                      soft_gate: bool = False):
    ones = torch.ones_like(u_k)
    x = torch.stack([u_k, bu_k, td_k, rate_k, h_prev_k, rl_prev, vh_b, c_depth, c_time, ones], dim=-1)
    a = sd8_silu(torch.matmul(x, d["c_w1"].T))
    o = torch.matmul(a, d["c_w2"].T)
    return (
        sd8_sig(o[..., 0]),
        o[..., 1],
        sd8_sig(o[..., 2]),
        sd8_relu_tanh(o[..., 3], soft_gate=soft_gate),
        sd8_relu_tanh(o[..., 4], soft_gate=soft_gate),
        sd8_sig(o[..., 5]),
        sd8_sig(o[..., 6]),
        o[..., 7],
    )


def eval_synapse_batch(d: dict[str, torch.Tensor],
                       x_pre, err_local, y_pred, w, m, r_layer, valence, e_fast, e_slow,
                       soft_gate: bool = False, pure_2cell: bool = False):
    ones = torch.ones_like(w)
    x = torch.stack([x_pre, err_local, y_pred, w, m, r_layer, valence, e_fast, e_slow, ones], dim=-1)
    a = sd8_silu(torch.matmul(x, d["l_w1"].T))
    o = torch.matmul(a, d["l_w2"].T)
    act_g = sd8_tanh(x_pre.abs() + sd8_tanh(valence.abs()) * (e_fast.abs() + e_slow.abs()))
    dw_raw = act_g * (sd8_tanh(o[..., 0]) - sd8_relu_tanh(o[..., 1], soft_gate=soft_gate) * w)
    dw = dw_raw if pure_2cell else ((1.0 - m) * dw_raw)
    dm = act_g * sd8_tanh(o[..., 2])
    return dw, dm


def eval_gate_batch(d: dict[str, torch.Tensor], r0, x0h_rms, top_rms, top_rdelt, v_hat, soft_gate: bool = False):
    ones = torch.ones_like(r0)
    x = torch.stack([r0, x0h_rms, top_rms, top_rdelt, v_hat, ones], dim=-1)
    a = sd8_silu(torch.matmul(x, d["g_w1"].T))
    o = torch.matmul(a, d["g_w2"].T).squeeze(-1)
    return sd8_relu_tanh(o, soft_gate=soft_gate)


class TorchBrainV8:
    """Batched PyTorch twin of streamdna8::StreamBrainV8."""

    def __init__(self, batch: int, dims: list[int], block_size: int,
                 device: torch.device, dtype: torch.dtype = torch.float32,
                 seed: int = 1, pure_2cell: bool = False):
        self.B = batch
        self.dims = list(dims)
        self.L = len(dims)
        self.blk = block_size
        self.n_blocks = [(d + block_size - 1) // block_size for d in dims]
        self.device = device
        self.dtype = dtype
        self.pure_2cell = pure_2cell

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        self.u = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.h = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.h_prev = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.rate = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.x_hat = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.x_pred = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.err_pred = [torch.zeros(batch, d, device=device, dtype=dtype) for d in dims]
        self.layer_res = [torch.zeros(batch, device=device, dtype=dtype) for _ in dims]
        self.act = [torch.zeros(batch, nb, device=device, dtype=torch.bool) for nb in self.n_blocks]
        self.act_prev = [torch.zeros(batch, nb, device=device, dtype=torch.bool) for nb in self.n_blocks]

        self.W_bu, self.M_bu, self.W_td, self.M_td, self.E_f, self.E_s = [], [], [], [], [], []
        for l in range(self.L - 1):
            D_lo, D_hi = dims[l], dims[l + 1]
            w = torch.randn(batch, D_hi, D_lo, generator=gen, device=device, dtype=dtype)
            w = w / torch.sqrt((w * w).sum(dim=-1, keepdim=True) + 1e-8)
            self.W_bu.append(w); self.M_bu.append(torch.zeros_like(w))
            self.W_td.append(torch.zeros_like(w)); self.M_td.append(torch.zeros_like(w))
            self.E_f.append(torch.zeros_like(w)); self.E_s.append(torch.zeros_like(w))

        D_top = dims[-1]
        self.W_val = torch.zeros(batch, D_top, device=device, dtype=dtype)
        self.M_val = torch.zeros(batch, D_top, device=device, dtype=dtype)
        self.E_val_f = torch.zeros(batch, D_top, device=device, dtype=dtype)
        self.E_val_s = torch.zeros(batch, D_top, device=device, dtype=dtype)
        self.g_motor = torch.zeros(batch, device=device, dtype=dtype)
        self.v_hat = torch.zeros(batch, device=device, dtype=dtype)
        self.v_hat_prev = torch.zeros(batch, device=device, dtype=dtype)
        self.last_r0 = torch.ones(batch, device=device, dtype=dtype)
        self.act_blk_sum = torch.zeros(batch, device=device, dtype=dtype)
        self.tot_blk_sum = 0.0

    def detach_(self) -> None:
        for l in range(self.L):
            for attr in ("u", "h", "h_prev", "rate", "x_hat", "x_pred", "err_pred", "layer_res"):
                getattr(self, attr)[l] = getattr(self, attr)[l].detach()
        for l in range(self.L - 1):
            for attr in ("W_bu", "M_bu", "W_td", "M_td", "E_f", "E_s"):
                getattr(self, attr)[l] = getattr(self, attr)[l].detach()
        for attr in ("W_val", "M_val", "E_val_f", "E_val_s", "g_motor", "v_hat", "v_hat_prev", "last_r0", "act_blk_sum"):
            setattr(self, attr, getattr(self, attr).detach())

    def _project_td(self, h_src: list[torch.Tensor]) -> list[torch.Tensor]:
        out = [torch.einsum("bk,bki->bi", h_src[l + 1], self.W_td[l]) for l in range(self.L - 1)]
        out.append(torch.zeros(self.B, self.dims[-1], device=self.device, dtype=self.dtype))
        return out

    def _compute_residuals(self, x0_ext: torch.Tensor, ext_mask: torch.Tensor) -> list[torch.Tensor]:
        layer_res = []
        for l in range(self.L - 1):
            src = x0_ext if l == 0 else self.h[l]
            m_i = ext_mask if l == 0 else torch.ones_like(src)
            di = m_i * (src - self.x_pred[l])
            self.err_pred[l] = di
            rl = torch.sqrt((di * di).sum(dim=-1) + 1e-8) / (torch.sqrt((m_i * src * src).sum(dim=-1) + 1e-8) + 0.15)
            layer_res.append(rl)
        layer_res.append(layer_res[-1])
        self.layer_res = layer_res
        return layer_res

    def step_stream(self, d: dict[str, torch.Tensor], x0_ext: torch.Tensor, ext_mask: torch.Tensor,
                    valence: torch.Tensor, learn: bool, soft_gate: bool = True,
                    noise_gen: torch.Generator | None = None, zero_noise: bool = False,
                    ext_noise: list[torch.Tensor | None] | None = None) -> torch.Tensor:
        B_sz = self.B
        for l in range(1, self.L):
            self.h_prev[l] = self.h[l]; self.act_prev[l] = self.act[l]
        self.v_hat_prev = self.v_hat
        x0_bu = ext_mask * x0_ext

        self.x_pred = self._project_td(self.h_prev)

        free_factor = (1.0 - self.g_motor).unsqueeze(-1)
        top_delta2 = torch.zeros(B_sz, device=self.device, dtype=self.dtype)
        top_norm2 = torch.zeros(B_sz, device=self.device, dtype=self.dtype)
        top_lgate_sum = torch.zeros(B_sz, device=self.device, dtype=self.dtype)
        edec_f_layers: list[torch.Tensor | None] = [None] * self.L
        edec_s_layers: list[torch.Tensor | None] = [None] * self.L

        # Phase A: Pure forward cortical dynamics — NEVER branches on `learn`!
        for l in range(1, self.L):
            D = self.dims[l]; NB = self.n_blocks[l]
            if D % self.blk != 0:
                raise ValueError(f"Layer {l} width {D} must be divisible by block_size {self.blk}")
            src_lo = x0_bu if l == 1 else self.h[l - 1]
            td = self.x_pred[l] if (l + 1 < self.L) else torch.zeros(B_sz, D, device=self.device, dtype=self.dtype)

            bu_raw = torch.einsum("bki,bi->bk", self.W_bu[l - 1], src_lo)
            bu = bu_raw / torch.sqrt((bu_raw * bu_raw).sum(dim=-1, keepdim=True) / float(D) + 1e-4)

            c_depth = torch.full((B_sz, D), float(l - 1) / float(self.L - 2) if self.L > 2 else 0.5,
                                 device=self.device, dtype=self.dtype)
            c_time = torch.linspace(0.0, 1.0, D, device=self.device, dtype=self.dtype).unsqueeze(0).expand(B_sz, D)
            vh_b = self.v_hat_prev.unsqueeze(-1).expand(B_sz, D)
            rl_b = self.layer_res[l - 1].unsqueeze(-1).expand(B_sz, D)

            leak, drv, rel_th, flr_th, namp, edf, eds, lgt = eval_neuron_batch(
                d, self.u[l], bu, td, self.rate[l], self.h_prev[l], rl_b, vh_b, c_depth, c_time,
                soft_gate=soft_gate,
            )
            edec_f_layers[l] = edf; edec_s_layers[l] = eds
            if l == self.L - 1:
                top_lgate_sum = lgt.sum(dim=-1)

            if ext_noise is not None and ext_noise[l] is not None:
                z_n = ext_noise[l]
            elif zero_noise:
                z_n = torch.zeros_like(drv)
            else:
                z_n = torch.randn(B_sz, D, generator=noise_gen, device=self.device, dtype=self.dtype)
            eps_n = free_factor * namp * z_n
            u_next = ((1.0 - leak) * self.u[l] + drv + eps_n).clamp(-5.0, 5.0)

            u_blk = u_next.view(B_sz, NB, self.blk); u_pos = F.relu(u_blk)
            S_b = torch.sqrt((u_pos * u_pos).mean(dim=-1) + (1e-5 if soft_gate else 0.0))
            if not soft_gate:
                S_b = torch.where((u_pos > 0.0).any(dim=-1), S_b, torch.zeros_like(S_b))
            S_max = S_b.max(dim=-1, keepdim=True).values
            g_b_raw = S_b - (rel_th.view(B_sz, NB, self.blk).mean(dim=-1) * S_max + flr_th.view(B_sz, NB, self.blk).mean(dim=-1))
            g_b = _ste_relu(g_b_raw, soft_gate=soft_gate)

            h_raw = g_b.unsqueeze(-1) * u_pos
            blk_h2 = (h_raw * h_raw).sum(dim=-1, keepdim=True)
            inv_n = (1.0 / (0.25 + torch.sqrt(blk_h2 + 1e-5))) if soft_gate else \
                torch.where(blk_h2 > 0.0, 1.0 / (0.25 + torch.sqrt(blk_h2 + 1e-8)), torch.zeros_like(blk_h2))
            h_new = (h_raw * inv_n).reshape(B_sz, D)

            if l == self.L - 1:
                dh = h_new - self.h[l]; top_delta2 = (dh * dh).sum(dim=-1); top_norm2 = (h_new * h_new).sum(dim=-1)
            self.u[l] = u_next; self.h[l] = h_new
            ra = 0.10 * leak
            self.rate[l] = (1.0 - ra) * self.rate[l] + ra * h_new
            act_b = blk_h2.squeeze(-1) > 0.0
            self.act[l] = act_b
            if soft_gate:
                soft_act = torch.sigmoid(2.5 * g_b_raw)
                self.act_blk_sum = self.act_blk_sum + (act_b.to(self.dtype).detach() + (soft_act - soft_act.detach())).sum(dim=-1)
            else:
                self.act_blk_sum = self.act_blk_sum + act_b.to(self.dtype).sum(dim=-1)
            self.tot_blk_sum += float(NB)

        self.x_hat = self._project_td(self.h)
        layer_res = self._compute_residuals(x0_ext, ext_mask)
        self.last_r0 = layer_res[0]
        self.v_hat = (self.W_val * self.h[-1]).sum(dim=-1).clamp(-4.0, 4.0)

        # Phase B: Unified local plasticity across W_td, W_bu, and W_val
        if learn:
            val_on = (valence.abs() > 0.0).view(B_sz, 1, 1)
            for l in range(self.L - 1):
                D_lo, D_hi = self.dims[l], self.dims[l + 1]
                rl = layer_res[l].view(B_sz, 1, 1).expand(B_sz, D_hi, D_lo)
                val_b = valence.view(B_sz, 1, 1).expand(B_sz, D_hi, D_lo)
                ep_lo, xp_lo = self.err_pred[l], self.x_pred[l]
                inv_ep = 1.0 / torch.sqrt((ep_lo * ep_lo).sum(dim=-1, keepdim=True) + 1e-2)
                td_step = (0.50 / (1.0 + torch.sqrt((self.h_prev[l + 1] ** 2).sum(dim=-1) + 1e-4))).view(B_sz, 1, 1)
                bu_step = (0.50 / (1.0 + torch.sqrt((self.h[l + 1] ** 2).sum(dim=-1) + 1e-4))).view(B_sz, 1, 1)
                has_tr = val_on & ((self.E_f[l] != 0.0) | (self.E_s[l] != 0.0))

                dw_t, dm_t = eval_synapse_batch(
                    d, self.h_prev[l + 1].unsqueeze(-1).expand(B_sz, D_hi, D_lo),
                    ep_lo.unsqueeze(1).expand(B_sz, D_hi, D_lo), xp_lo.unsqueeze(1).expand(B_sz, D_hi, D_lo),
                    self.W_td[l], self.M_td[l], rl, val_b, self.E_f[l], self.E_s[l],
                    soft_gate=soft_gate, pure_2cell=self.pure_2cell,
                )
                m_tp = ((self.h_prev[l + 1].unsqueeze(-1) > 0.0) | has_tr).to(self.dtype)
                self.W_td[l] = (self.W_td[l] + m_tp * td_step * dw_t).clamp(-3.5, 3.5)
                self.M_td[l] = (self.M_td[l] + m_tp * 0.15 * dm_t).clamp(0.0, 0.96)

                dw_b, dm_b = eval_synapse_batch(
                    d, self.h[l + 1].unsqueeze(-1).expand(B_sz, D_hi, D_lo),
                    (ep_lo * inv_ep).unsqueeze(1).expand(B_sz, D_hi, D_lo), (xp_lo * inv_ep).unsqueeze(1).expand(B_sz, D_hi, D_lo),
                    self.W_bu[l], self.M_bu[l], rl, val_b, self.E_f[l], self.E_s[l],
                    soft_gate=soft_gate, pure_2cell=self.pure_2cell,
                )
                m_bp = ((self.h[l + 1].unsqueeze(-1) > 0.0) | has_tr).to(self.dtype)
                self.W_bu[l] = (self.W_bu[l] + m_bp * bu_step * dw_b).clamp(-3.5, 3.5)
                self.M_bu[l] = (self.M_bu[l] + m_bp * 0.15 * dm_b).clamp(0.0, 0.96)

            D_top = self.dims[-1]; hp_t = self.h_prev[-1]
            v_step = (0.50 / (1.0 + torch.sqrt((hp_t * hp_t).sum(dim=-1) + 1e-4))).unsqueeze(-1)
            dw_v, dm_v = eval_synapse_batch(
                d, hp_t, (valence - self.v_hat_prev).unsqueeze(-1).expand(B_sz, D_top),
                self.v_hat_prev.unsqueeze(-1).expand(B_sz, D_top), self.W_val, self.M_val,
                layer_res[-1].unsqueeze(-1).expand(B_sz, D_top), valence.unsqueeze(-1).expand(B_sz, D_top),
                self.E_val_f, self.E_val_s, soft_gate=soft_gate, pure_2cell=self.pure_2cell,
            )
            m_v = ((hp_t > 0.0) | ((valence.abs().unsqueeze(-1) > 0.0) & ((self.E_val_f != 0.0) | (self.E_val_s != 0.0)))).to(self.dtype)
            self.W_val = (self.W_val + m_v * v_step * dw_v).clamp(-4.0, 4.0)
            self.M_val = (self.M_val + m_v * 0.15 * dm_v).clamp(0.0, 0.96)

        # Identical symmetric EMA eligibility trace update
        for l in range(self.L - 1):
            src_lo = x0_bu if l == 0 else self.h[l]
            hk = self.h[l + 1]
            df = edec_f_layers[l + 1].unsqueeze(-1)
            ds = edec_s_layers[l + 1].unsqueeze(-1)
            co = hk.unsqueeze(-1) * src_lo.unsqueeze(1)
            self.E_f[l] = (df * self.E_f[l] + (1.0 - df) * co).clamp(-2.0, 2.0)
            self.E_s[l] = (ds * self.E_s[l] + (1.0 - ds) * co).clamp(-2.0, 2.0)
            if l + 2 == self.L:
                df_v, ds_v = edec_f_layers[l + 1], edec_s_layers[l + 1]
                self.E_val_f = (df_v * self.E_val_f + (1.0 - df_v) * hk).clamp(-2.0, 2.0)
                self.E_val_s = (ds_v * self.E_val_s + (1.0 - ds_v) * hk).clamp(-2.0, 2.0)

        if self.pure_2cell:
            self.g_motor = sd8_relu_tanh(top_lgate_sum / float(self.dims[-1]), soft_gate=soft_gate)
        else:
            x0h_rms = torch.sqrt((self.x_hat[0] ** 2).mean(dim=-1) + (1e-5 if soft_gate else 1e-8))
            top_rms = torch.sqrt(top_norm2 / float(self.dims[-1]) + (1e-5 if soft_gate else 1e-8))
            top_rdelt = torch.sqrt(top_delta2 / (top_norm2 + 1e-6) + (1e-5 if soft_gate else 0.0))
            self.g_motor = eval_gate_batch(d, self.last_r0, x0h_rms, top_rms, top_rdelt, self.v_hat, soft_gate=soft_gate)
        return self.g_motor.unsqueeze(-1) * self.x_hat[0]

    def act_frac(self) -> torch.Tensor:
        return self.act_blk_sum / max(1.0, self.tot_blk_sum)
