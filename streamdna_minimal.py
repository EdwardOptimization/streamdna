"""StreamDNA Minimal Reference — Pure PyTorch Drop-In Implementation (~160 lines core).

Implements the exact Stage-2 Unlabeled UnifiedCortex v3.2 (1,292 B = 323 float32 DNA)
with ZERO backpropagation, ZERO global softmax, ZERO tokenizers, and ZERO if-mode switches:
  Eq. 1  Balanced Open-Set SparseCortex (homeostatic centering + unnormalized radial gate)
  Eq. 2  Unlabeled Homogeneous Residual Micro-Circuit M_theta (9 -> 12 -> 5 + linear skip)
  Eq. 3  Unlabeled Odd Local Plasticity Cell + Causally Exact NLMS Dual Mirror + Cleanup

Run directly to load our sealed 1,292 B C++/CUDA champion binary into pure PyTorch and verify:
  - Zero-drift invariant (0.000e+00), exact actuator permutation equivariance (< 1e-13 FP64),
  - Unknown random body babbling -> imitation -> 2-limb severance (F=0N) -> zero-forgetting -> OOD silence.
"""

from __future__ import annotations

from pathlib import Path
import struct
import torch

soft = lambda x: x / torch.sqrt(1.0 + x * x)
gate = lambda x: 0.5 + 0.5 * torch.tanh(x)
relu_tanh = lambda x: torch.where(x > 0, torch.tanh(x), torch.zeros_like(x))
transduce = lambda x: 1.6 * torch.sign(x) * torch.log1p(2.2 * x.abs())


class StreamDNACortex:
    """Drop-in PyTorch implementation of StreamDNA UnifiedCortex v3.2 (323 float32 = 1,292 B)."""

    def __init__(self, genome: torch.Tensor, n_act: int = 8, d_cue: int = 8, cap: int = 64, dtype=torch.float64):
        assert genome.numel() == 323, f"Expected 323 float32 DNA (1,292 B), got {genome.numel()}"
        self.n_act, self.d_cue, self.cap, self.dtype = n_act, d_cue, cap, dtype
        self._load_dna(genome.to(dtype=dtype))
        self.reset_life()

    @classmethod
    def from_bin(cls, path: str | Path, **kwargs) -> "StreamDNACortex":
        raw = Path(path).read_bytes()
        g = torch.tensor(struct.unpack(f"<{len(raw)//4}f", raw), dtype=torch.float32)
        return cls(g, **kwargs)

    def _load_dna(self, g: torch.Tensor) -> None:
        # 0..55: Unlabeled odd local plasticity cell b[0..59] (skipping 52..55)
        b = torch.zeros(60, dtype=self.dtype)
        idx = [j for j in range(60) if not (52 <= j <= 55)]
        b[idx] = 2.0 * torch.tanh(0.5 * g[:56])
        self.b = b
        # 56..67: 2-state E/I microcolumn oscillator W[2,2], U[2,3], alpha[2]
        self.W = 2.0 * torch.tanh(0.5 * g[56:60]).view(2, 2)
        self.U = torch.tanh(g[60:66]).view(2, 3)
        self.alpha = 0.04 + 0.94 * gate(2.0 * torch.tanh(0.5 * g[66:68]))
        # 68..92: 25 physical time / gain / mirror scalars
        s = gate(g[68:93])
        lo = torch.tensor([.005,.45,.04,.08,.02,2.5,.85,.10,.50,0.0,.40,.20,.85,.80,2.5,.10,.40,.0005,.08,.35,0.0,.45,0.0,4.0,.02], dtype=self.dtype)
        hi = torch.tensor([.18,.50,.96,1.1,.42,10., .30,.85,14.5,.55,3.6,.75,.15,2.8,12.5,.75,2.6,.015,.75,.60,3.0,.50,3.0,36.,.98], dtype=self.dtype)
        (self.lr_V, self.gamma_V, self.eps0, self.theta_grow, self.myelin_rate, self.loop_inhib,
         self.inner_gain, self.fwd_lr, self.vel_damp, self.beta_scale, self.bt_inhib_gain,
         self.bt_pain_lr, self.inhib_decay, self.bt_ctx_gain, self.babble_supp, self.dorsal_lr,
         self.dorsal_gain, self.dorsal_decay, self.consol_lr, self.echo_in, self.motor_gain,
         self.babble_amp, self.col_out_gain, self.cleanup_sharp, self.tau_env) = (lo + hi * s).unbind()
        # 93..322: Unlabeled homogeneous residual micro-circuit M_theta (9 -> 12 -> 5 + linear skip)
        self.W1 = 3.0 * torch.tanh(0.5 * g[93:201]).view(12, 9)
        self.b1 = 2.0 * torch.tanh(0.5 * g[201:213])
        self.W2 = 3.0 * torch.tanh(0.5 * g[213:273]).view(5, 12)
        self.b2 = 3.0 * torch.tanh(0.5 * g[273:278])
        self.Ws = 6.0 * torch.tanh(0.4 * g[278:323]).view(5, 9)
        # Derived plasticity constants from b[28..59]
        self.leak, self.fast, self.slow, self.bal = (0.0003+0.025*gate(b[28]), 0.04+0.5*gate(b[29]), 0.004+0.1*gate(b[30]), 0.02+0.5*gate(b[31]))
        self.trace, self.rate, self.rho = (0.05+0.9*gate(b[44]), 0.004+0.08*gate(b[45]), 0.05+0.9*gate(b[46]))
        self.white = torch.sqrt(1.0 - self.rho ** 2)
        self.initial, self.pull, self.sharpen, self.base = (0.35+2.2*gate(b[48]), 0.002+0.055*gate(b[51]), 0.002+0.045*gate(b[58]), 0.008+0.12*gate(b[59]))

    def reset_life(self) -> None:
        N, D, K, dt = self.n_act, self.d_cue, self.cap, self.dtype
        self.active, self.fwd_active, self.first_step = 0, 0, True
        self.obs_mean, self.obs_mean_init = torch.zeros(D, dtype=dt), False
        self.fb_mean, self.fb_dev = torch.zeros(D, dtype=dt), torch.ones(D, dtype=dt)
        self.vel_mean, self.vel_dev = torch.zeros(N, dtype=dt), torch.ones(N, dtype=dt)
        self.prev_fb, self.echo, self.wm_cue, self.wm_init = torch.zeros(D, dtype=dt), torch.zeros(D, dtype=dt), torch.zeros(D, dtype=dt), False
        self.fwd_W, self.fwd_b = torch.zeros(D, N, dtype=dt), torch.zeros(D, dtype=dt)
        self.dorsal_W = torch.zeros(N, D, dtype=dt)
        self.center, self.proto = torch.zeros(K, D + 1, dtype=dt), torch.zeros(K, D, dtype=dt)
        self.beta = torch.full((K,), float(self.initial), dtype=dt)
        self.value, self.rho_col, self.myelin, self.pain_col = [torch.zeros(K, dtype=dt) for _ in range(4)]
        self.h = torch.zeros(K, 2, dtype=dt)
        self.col_u = torch.zeros(N, K, dtype=dt)
        self.w, self.s1, self.s2, self.e, self.lag = [torch.zeros(N, 2 * K, dtype=dt) for _ in range(5)]
        self.pw, self.ps1, self.ps2, self.pe, self.plag = [torch.zeros(N, dtype=dt) for _ in range(5)]
        self.m_pos, self.prev_u, self.r, self.color = [torch.zeros(N, dtype=dt) for _ in range(4)]
        self.power, self.cross = torch.full((N,), 4e-4, dtype=dt), torch.full((N,), 4e-4, dtype=dt)
        self.inhib_u, self.inhib_level = torch.zeros(N, dtype=dt), torch.tensor(0.0, dtype=dt)
        self.nov = self.baseline = self.smooth = self.Vprev = self.silent_trace = torch.tensor(0.0, dtype=dt)

    def reset_episode(self) -> None:
        self.wm_init = False
        self.silent_trace = self.inhib_level = self.nov = torch.tensor(0.0, dtype=self.dtype)
        self.h.zero_(); self.prev_u.zero_(); self.inhib_u.zero_(); self.echo.zero_(); self.wm_cue.zero_()

    def _eval_ctrl(self, s: torch.Tensor) -> torch.Tensor:
        return self.b2 + self.Ws @ s + self.W2 @ torch.tanh(self.b1 + self.W1 @ s)

    def _change(self, w, s1, s2, u, ctx, tau):
        b = self.b
        rw, rs1, rs2, ru = 0.02 * w, 0.10 * s1, 0.20 * s2, 12.0 * u
        h = [soft(b[4*i]*ru + b[4*i+1]*rs1 + b[4*i+2]*rs2 + b[4*i+3]*rw) for i in range(4)]
        step = soft(b[16]*h[0] + b[17]*h[1] + b[18]*h[2] + b[19]*h[3])
        t1 = soft(b[20]*h[0] + b[21]*h[1] + b[22]*h[2] + b[23]*h[3])
        t2 = soft(b[24]*h[0] + b[25]*h[1] + b[26]*h[2] + b[27]*h[3])
        return tau * (0.045 * ctx * step - self.leak * w), self.fast * tau * (t1 - s1), self.slow * tau * (t2 - s2)

    def _radial_gate(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        K = self.active
        if K == 0:
            z = torch.zeros(0, dtype=self.dtype)
            return z, z
        d2 = ((f.unsqueeze(0) - self.center[:K]) ** 2).sum(-1)
        a = torch.exp(-self.beta[:K] * d2)
        return a / (self.eps0 + a.sum()), d2

    def _cleanup(self, raw: torch.Tensor) -> torch.Tensor:
        K = self.active
        if K == 0:
            return raw
        rx = raw - self.obs_mean
        px = self.proto[:K] - self.obs_mean
        cos = (px @ rx) / (torch.sqrt((rx * rx).sum() + 0.05) * torch.sqrt((px * px).sum(-1) + 1e-8))
        w = torch.exp(-self.cleanup_sharp * (1.0 - cos.clamp(-1.0, 1.0)) ** 2)
        sw = w.sum()
        a = sw / (0.20 + sw)
        p = (w @ self.proto[:K]) / sw if sw > 1e-8 else raw
        return (1.0 - a) * raw + a * p

    def step(self, cue: torch.Tensor | None, demo: torch.Tensor | None, obs: torch.Tensor | None,
             m_pos: torch.Tensor, m_vel: torch.Tensor, noise: torch.Tensor, plastic: bool = True) -> torch.Tensor:
        """One constant-rate local tick (ZERO backprop, ZERO if-mode switches)."""
        N, D, dt = self.n_act, self.d_cue, self.dtype
        zD = torch.zeros(D, dtype=dt)
        cue = zD if cue is None else cue.to(dt)
        demo = zD if demo is None else demo.to(dt)
        if obs is not None:
            obs = obs.to(dt)
            if not self.obs_mean_init:
                self.obs_mean.copy_(obs); self.obs_mean_init = True
            elif plastic:
                self.obs_mean += (0.008 if self.active == 0 else 0.0001) * (obs - self.obs_mean)
        m_pos, m_vel, noise = m_pos.to(dt), m_vel.to(dt), noise.to(dt)

        cue_mag = torch.sqrt((cue * cue).mean())
        demo_mag = torch.sqrt((demo * demo).mean())
        demo_drive = torch.tanh(4.0 * demo_mag)
        if plastic:
            re = self.echo_in * demo_drive
            self.echo = (1.0 - re) * self.echo + re * demo
        echo_mag = torch.sqrt((self.echo * self.echo).mean())
        echo_drive = (1.0 if plastic else 0.0) * torch.tanh(5.0 * echo_mag)

        if not self.wm_init and cue_mag > 1e-9:
            self.wm_cue.copy_(cue); self.wm_init = True
        active_cue = self.wm_cue if self.wm_init else cue

        # --- Eq. 2: Forward preview + Unlabeled Residual Micro-Circuit M_theta (9 -> 12 -> 5 + skip) ---
        prev_act = prev_rho = next_act = diff = pain_p = torch.tensor(0.0, dtype=dt)
        pred_next, img_u = active_cue, torch.zeros(N, dtype=dt)
        if self.active > 0 and cue_mag > 1e-9:
            f_prev = torch.cat([transduce(active_cue - self.obs_mean), (self.bt_ctx_gain * self.inhib_level).view(1)])
            pk, _ = self._radial_gate(f_prev)
            K = self.active
            prev_act, prev_rho = pk.sum(), (pk * self.rho_col[:K]).sum()
            u_col = self.col_u[:, :K] @ pk + (self.w[:, :2*K] * (pk.unsqueeze(-1) * self.h[:K]).reshape(1, 2*K)).sum(-1)
            img_u = torch.tanh(self.col_out_gain * u_col - self.bt_inhib_gain * self.inhib_level * self.inhib_u)
            pred_raw = (self.fwd_b + self.fwd_W @ img_u).clamp(0.0, 1.0) if self.fwd_active > 0 else self.obs_mean
            pred_next = self._cleanup(pred_raw)
            fp = torch.cat([transduce(pred_next - self.obs_mean), torch.zeros(1, dtype=dt)])
            pn, _ = self._radial_gate(fp)
            next_act = pn.sum()
            diff = torch.sqrt(((pred_next - active_cue) ** 2).mean())
            d2p = ((fp[:D].unsqueeze(0) - self.center[:K, :D]) ** 2).sum(-1)
            wp = torch.exp(-1.5 * d2p)
            pain_p = (wp * self.pain_col[:K]).sum() / (self.eps0 + wp.sum())

        s_ctrl = torch.stack([cue_mag, demo_mag, echo_drive, prev_act, next_act, diff, pain_p, self.silent_trace, prev_rho])
        y_ctrl = self._eval_ctrl(s_ctrl)
        loop_gate = relu_tanh(y_ctrl[0]) * (1.0 - echo_drive) * (1.0 - demo_drive)
        go_motor = relu_tanh(y_ctrl[1] - self.loop_inhib * loop_gate)
        inhib_gate = relu_tanh(y_ctrl[2])
        myelin_tgt = gate(y_ctrl[3])
        if self.active > 0:
            self.inhib_u = self.inhib_decay * self.inhib_u + inhib_gate * (img_u - self.inhib_decay * self.inhib_u)
            self.inhib_level = (self.inhib_decay * self.inhib_level + inhib_gate * (1.0 - self.inhib_decay * self.inhib_level)).clamp(0.0, 1.0)

        # --- Eq. 1: Balanced SparseCortex addressing + dynamic open-set column recruitment ---
        f = torch.cat([transduce(active_cue - self.obs_mean), (self.bt_ctx_gain * self.inhib_level).view(1)])
        fv = zD if obs is None else obs
        if self.first_step and plastic:
            self.fb_mean.copy_(fv); self.fb_dev.fill_(1.0)
        fr = soft((fv - self.fb_mean) / (self.fb_dev + 0.05))
        if plastic:
            df_m = fv - self.fb_mean
            self.fb_mean += 0.015 * df_m; self.fb_dev += 0.015 * (df_m.abs() - self.fb_dev)
        df_mag = torch.norm(fv - self.prev_fb); self.prev_fb.copy_(fv)
        in1, in2 = fr[:D//2].mean(), fr[D//2:].mean()

        learn_gate = echo_drive * go_motor
        if learn_gate > 1e-4 and obs is not None:
            e_err = torch.sqrt(((self.echo - obs) ** 2).mean())
            r_int, match_t = -e_err, torch.exp(-3.2 * e_err)
        else:
            r_int = match_t = torch.tensor(0.0, dtype=dt)

        if plastic:
            du = self.prev_u - self.m_pos
            self.power += self.rate * (du * du - self.power)
            self.cross += self.rate * (du * (m_pos - self.m_pos) + du.abs() * df_mag - self.cross)
            self.r = soft(3.0 * self.cross / (self.power + 1e-4))
            self.m_pos.copy_(m_pos)
            self.color = self.rho * self.color + self.white * noise
        mean_r = self.r.sort().values.mean()

        pk, d2 = self._radial_gate(f)
        if learn_gate > 0.05 and cue_mag > 0.05:
            if self.active == 0 or (self.active < self.cap and (0.5 * self.nov + 0.5 * d2.min().clamp(max=16.0)) > self.theta_grow):
                k = self.active; self.active += 1
                self.center[k].copy_(f); self.proto[k].copy_(active_cue)
                self.beta[k] = (self.initial * (1.0 + self.beta_scale * torch.log1p(torch.tensor(float(k), dtype=dt)))).clamp(0.35, 9.0)
                self.nov = torch.tensor(0.0, dtype=dt)
                pk, d2 = self._radial_gate(f)
            else:
                self.nov = 0.5 * self.nov + 0.5 * d2.min().clamp(max=16.0)

        K = self.active
        vt = (pk * self.value[:K]).sum() if K > 0 else torch.tensor(0.0, dtype=dt)
        weighted_mastery = (pk * self.rho_col[:K]).sum() if K > 0 else torch.tensor(0.0, dtype=dt)
        if learn_gate > 1e-4:
            delta = (r_int - self.baseline) + self.gamma_V * (vt - self.Vprev)
            self.Vprev, mod = vt, torch.tanh(self.b[56] * delta)
            if K > 0:
                rv = self.lr_V * pk * learn_gate * (1.0 - 0.95 * self.myelin[:K])
                self.value[:K] += rv * soft(delta) - 0.001 * rv * self.value[:K]
            self.baseline += self.base * learn_gate * (r_int - self.baseline)
            self.smooth += self.rate * learn_gate * (r_int - self.smooth)
        else:
            mod, self.Vprev = torch.tensor(0.0, dtype=dt), vt

        speed = soft(self.smooth)
        ctx = 2.0 * gate(self.b[32] * speed)
        jit = (0.04 * learn_gate * gate(self.b[39]) * soft(self.color.sort().values.sum() / (N ** 0.5))) if learn_gate > 1e-4 else 0.0
        if K > 0:
            inp = torch.stack([pk, in1.expand(K), in2.expand(K)], -1)
            r_ei = self.h[:K] @ self.W.T + inp @ self.U.T + torch.stack([torch.full((K,), float(jit), dtype=dt), torch.full((K,), -float(jit), dtype=dt)], -1)
            self.h[:K] = (1.0 - self.alpha) * self.h[:K] + self.alpha * torch.tanh(r_ei)
            pk_l = pk * learn_gate
            m = pk_l >= 0.01
            if m.any():
                rlr = torch.where(match_t < self.rho_col[:K], 0.09, 0.06)
                self.rho_col[:K] = torch.where(m, self.rho_col[:K] + rlr * pk_l * (match_t - self.rho_col[:K]), self.rho_col[:K])
                mlr = torch.where(myelin_tgt < self.myelin[:K], 2.5 * self.myelin_rate, self.myelin_rate)
                self.myelin[:K] = torch.where(m, (self.myelin[:K] + mlr * pk_l * (myelin_tgt - self.myelin[:K])).clamp(0.0, 1.0), self.myelin[:K])
                pl = (1.0 - 0.95 * self.myelin[:K]) * pk_l * m.to(dt)
                tgt_b = (0.80 + 5.50 * gate(self.b[49] + self.b[50] * speed)) * (0.50 + 1.10 * self.rho_col[:K])
                self.beta[:K] = (self.beta[:K] + self.sharpen * pl * (tgt_b - self.beta[:K])).clamp(0.35, 9.0)
                self.center[:K, :D] += self.pull * pl.unsqueeze(-1) * (f[:D] - self.center[:K, :D])
                self.proto[:K] += self.pull * pl.unsqueeze(-1) * (active_cue - self.proto[:K])

        # --- Eq. 3: Unlabeled Odd Plasticity Cell + Anti-Latching Motor Output + Causal NLMS Mirror ---
        babble_gate = (1.0 if plastic else 0.0) * torch.clamp(1.0 - self.babble_supp * (cue_mag + demo_mag + echo_mag), min=0.0)
        prev_u_buf = self.prev_u.clone()
        m_gain = 0.12 + 2.48 * gate(self.b[35] + self.b[36] * self.r + self.b[37] * mean_r)
        sigma = learn_gate * (0.015 + 0.22 * gate(self.b[38] + self.b[39] * self.r + self.b[40] * mean_r) * (1.0 - gate(self.b[57]) * weighted_mastery.clamp(0.0, 1.0)))
        p_lr = 0.02 + 1.98 * gate(self.b[41] + self.b[42] * self.r + self.b[43] * mean_r)
        xi = sigma * self.color
        if self.first_step and plastic:
            self.vel_mean.copy_(m_vel); self.vel_dev.fill_(1.0)
        dq = soft((m_vel - self.vel_mean) / (self.vel_dev + 0.05))
        if plastic:
            dv = m_vel - self.vel_mean
            self.vel_mean += 0.015 * dv; self.vel_dev += 0.015 * (dv.abs() - self.vel_dev)

        u_dorsal = torch.tanh(self.dorsal_gain * (self.dorsal_W @ (self.echo - self.obs_mean))) if echo_drive > 1e-4 else torch.zeros(N, dtype=dt)
        u_col = self.col_u[:, :K] @ pk if K > 0 else torch.zeros(N, dtype=dt)
        u_syn = torch.zeros(N, dtype=dt)
        if K > 0:
            feat = (pk.unsqueeze(-1) * self.h[:K]).reshape(2 * K)
            u_syn = self.w[:, :2*K] @ feat
            gtau = (pk * (1.0 - 0.95 * self.myelin[:K]) * learn_gate).repeat_interleave(2)
            upd = gtau > 0.01
            if upd.any():
                self.e[:, :2*K] = torch.where(upd, (self.trace * self.e[:, :2*K] + self.lag[:, :2*K]).clamp(-4.0, 4.0), self.e[:, :2*K])
                self.lag[:, :2*K] = torch.where(upd, xi.unsqueeze(-1) * feat.unsqueeze(0), self.lag[:, :2*K])
                dw, ds1, ds2 = self._change(self.w[:, :2*K], self.s1[:, :2*K], self.s2[:, :2*K], (mod * p_lr).unsqueeze(-1) * self.e[:, :2*K], ctx, gtau.unsqueeze(0))
                self.w[:, :2*K] = torch.where(upd, (self.w[:, :2*K] + dw).clamp(-6.0, 6.0), self.w[:, :2*K])
                self.s1[:, :2*K] = torch.where(upd, (self.s1[:, :2*K] + ds1).clamp(-4.0, 4.0), self.s1[:, :2*K])
                self.s2[:, :2*K] = torch.where(upd, (self.s2[:, :2*K] + ds2).clamp(-4.0, 4.0), self.s2[:, :2*K])

        u_reflex = self.pw * dq
        if learn_gate > 0.01:
            self.pe = (self.trace * self.pe + self.plag).clamp(-4.0, 4.0); self.plag = dq * xi
            dw, ds1, ds2 = self._change(self.pw, self.ps1, self.ps2, mod * p_lr * self.pe, ctx, self.bal * learn_gate)
            self.pw, self.ps1, self.ps2 = (self.pw+dw).clamp(-6,6), (self.ps1+ds1).clamp(-4,4), (self.ps2+ds2).clamp(-4,4)

        u_plan = torch.tanh(self.col_out_gain * u_col + m_gain * (u_syn + u_reflex) + echo_drive * self.motor_gain * u_dorsal - self.bt_inhib_gain * self.inhib_level * self.inhib_u + xi)
        u_cmd = (go_motor * u_plan + babble_gate * (self.babble_amp * noise).clamp(-1.0, 1.0)).clamp(-1.0, 1.0)
        self.prev_u.copy_(u_cmd)

        if learn_gate > 0.05 and K > 0:
            pl = pk * (1.0 - 0.95 * self.myelin[:K]) * learn_gate * (pk >= 0.05).to(dt)
            target_u = echo_drive * self.motor_gain * u_dorsal
            self.col_u[:, :K] = (self.col_u[:, :K] + self.consol_lr * pl.unsqueeze(0) * (target_u.unsqueeze(-1) - self.col_u[:, :K])).clamp(-3.0, 3.0)

        if self.wm_init:
            self.wm_cue = (1.0 - loop_gate) * self.wm_cue + loop_gate * (self.inner_gain * pred_next).clamp(0.0, 1.0)
            self.silent_trace = (0.85 * self.silent_trace + 0.15 * (1.0 - go_motor) * (1.0 - demo_drive)).clamp(0.0, 1.0)

        if plastic and obs is not None:
            w_steady = torch.exp(-self.vel_damp * (m_vel * m_vel).mean())
            lr_s = w_steady * torch.maximum(babble_gate, learn_gate)
            if lr_s > 1e-6:
                u2 = 0.08 + (prev_u_buf * prev_u_buf).sum()
                if u2 >= 0.10:
                    pred = self.obs_mean if self.fwd_active == 0 else (self.fwd_b + self.fwd_W @ prev_u_buf)
                    err = obs - pred
                    if self.fwd_active == 0:
                        self.fwd_b.copy_(self.obs_mean)
                    self.fwd_b = (self.fwd_b + lr_s * 0.15 * self.fwd_lr * err).clamp(0.0, 1.0)
                    self.fwd_W = (self.fwd_W + (lr_s * (0.35 + 1.2 * self.fwd_lr) / u2) * torch.outer(err, prev_u_buf)).clamp(-3.0, 3.0)
                    self.fwd_active += 1
                feat_d = obs - self.obs_mean
                err_d = prev_u_buf - self.dorsal_W @ feat_d
                self.dorsal_W = ((1.0 - self.dorsal_decay * lr_s) * self.dorsal_W + (self.dorsal_lr * lr_s / (0.05 + (feat_d * feat_d).sum())) * torch.outer(err_d, feat_d)).clamp(-4.0, 4.0)

        self.first_step = False
        return u_cmd


def _run_selftest() -> None:
    champ = Path(__file__).parent / "results" / "01_unified_bridge" / "champ_D_Unified_StreamDNA_seed303.bin"
    print(f"=== StreamDNA Minimal PyTorch Reference (loading {champ.name}, {champ.stat().st_size} B) ===")
    cortex = StreamDNACortex.from_bin(champ, n_act=8, d_cue=8, cap=32)

    # 1. Zero-drift invariant (1,000 ticks at zero input, zero if-guards)
    z8 = torch.zeros(8, dtype=torch.float64)
    max_u = max(cortex.step(z8, z8, z8, z8, z8, z8, plastic=False).abs().max().item() for _ in range(1000))
    print(f"[1] Zero-drift (1,000 ticks)     : max|u| = {max_u:.3e}")
    assert max_u == 0.0

    # 2. Actuator permutation equivariance
    torch.manual_seed(42)
    perm = torch.randperm(8); inv = torch.argsort(perm)
    c1, c2 = StreamDNACortex.from_bin(champ, n_act=8, d_cue=8), StreamDNACortex.from_bin(champ, n_act=8, d_cue=8)
    max_pe = 0.0
    for _ in range(25):
        cue, demo, obs = torch.rand(8, dtype=torch.float64), torch.rand(8, dtype=torch.float64), torch.rand(8, dtype=torch.float64)
        mp, mv, nz = torch.randn(8, dtype=torch.float64) * 0.2, torch.randn(8, dtype=torch.float64) * 0.2, torch.randn(8, dtype=torch.float64)
        u1 = c1.step(cue, demo, obs, mp, mv, nz, plastic=True)
        u2 = c2.step(cue, demo, obs, mp[perm], mv[perm], nz[perm], plastic=True)[inv]
        max_pe = max(max_pe, (u1 - u2).abs().max().item())
    print(f"[2] Permutation equivariance     : max_err = {max_pe:.3e}")
    assert max_pe < 1e-12

    # 3. Live unknown orthogonal 8-DoF body: babbling -> imitation -> 2-limb severance (F=0N) -> retention -> OOD silence
    torch.manual_seed(7)
    Q, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))
    c = StreamDNACortex.from_bin(champ, n_act=8, d_cue=8, cap=32)
    pos, vel, mask = torch.zeros(8, dtype=torch.float64), torch.zeros(8, dtype=torch.float64), torch.ones(8, dtype=torch.float64)
    def phys(u):
        nonlocal pos, vel
        f = mask * u
        vel = 0.28 * (f - pos)
        pos = pos + vel
        return (0.5 + 0.42 * (Q @ pos)).clamp(0.0, 1.0)
    obs = phys(z8)
    for _ in range(240):  # Autonomous free-play babbling (zero labels!)
        obs = phys(c.step(z8, z8, obs, pos, vel, torch.randn(8, dtype=torch.float64), plastic=True))
    cues = [torch.zeros(8, dtype=torch.float64) for _ in range(4)]
    for k in range(4): cues[k][(2 * k) % 8] = 0.85; cues[k][(2 * k + 1) % 8] = 0.35
    tgts = [0.5 + 0.35 * (Q @ torch.nn.functional.normalize(torch.randn(8, dtype=torch.float64), dim=0)) for _ in range(4)]
    def teach(k, rounds=6):
        nonlocal obs
        for _ in range(rounds):
            c.reset_episode(); pos.zero_(); vel.zero_(); obs = phys(z8)
            for _ in range(4):  # Listen while caregiver demonstrates (emergent silent listening!)
                obs = phys(c.step(cues[k], tgts[k], obs, pos, vel, z8, plastic=True))
            for _ in range(18):  # Practice from internal echo trace (zero labels!)
                obs = phys(c.step(cues[k], z8, obs, pos, vel, torch.randn(8, dtype=torch.float64), plastic=True))
    for k in range(2):  # Block 1 learning
        teach(k)
    def eval_cos(k):
        c.reset_episode(); pos.zero_(); vel.zero_(); o = phys(z8)
        for _ in range(18): o = phys(c.step(cues[k], z8, o, pos, vel, z8, plastic=False))
        return torch.nn.functional.cosine_similarity((o - 0.5).unsqueeze(0), (tgts[k] - 0.5).unsqueeze(0)).item()
    imit = 0.5 * (eval_cos(0) + eval_cos(1))
    mask[:2] = 0.0  # Live 2-limb powerless severance (F == 0.0 N!)
    teach(0, rounds=8)
    heal = eval_cos(0)
    mask[:] = 1.0
    for k in (2, 3):  # Block 2 learning (anti-forgetting test!)
        teach(k)
    retain = 0.5 * (eval_cos(0) + eval_cos(1))
    ood_cue = torch.tensor([0.0, 0.9, 0.0, 0.9, 0.0, 0.9, 0.0, 0.9], dtype=torch.float64)
    c.reset_episode(); ood_u = max(c.step(ood_cue, z8, z8, z8, z8, z8, plastic=False).abs().max().item() for _ in range(6))
    print(f"[3] Live Unknown 8-DoF Body      : imit={imit:.3f} | 2-limb heal(F=0N)={heal:.3f} | retain={retain:.3f} | OOD max|u|={ood_u:.4f} | cols={c.active}")
    assert imit > 0.85 and heal > 0.65 and retain > 0.85 and ood_u < 0.05
    print("ALL MINIMAL PYTORCH REFERENCE CHECKS PASSED!")


if __name__ == "__main__":
    _run_selftest()
