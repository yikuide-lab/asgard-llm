from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChunkedVIBReadoutLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z_flat: torch.Tensor, y_flat: torch.Tensor,
        weight: torch.Tensor, bias: Optional[torch.Tensor],
        teacher_logits_flat: Optional[torch.Tensor],
        teacher_hidden_flat: Optional[torch.Tensor],
        teacher_lm_head_w: Optional[torch.Tensor],
        teacher_topk_ids: Optional[torch.Tensor],
        teacher_topk_logits: Optional[torch.Tensor],
        denom: float, soft_kl_weight: float, soft_kl_temp: float,
        chunk_size: int, use_ce: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_valid = z_flat.shape[0]
        device = z_flat.device
        dtype_amp = device.type if device.type in ("cuda", "cpu") else "cpu"

        if teacher_topk_ids is not None and teacher_topk_logits is not None:
            kl_mode = "sparse_topk"
        elif teacher_logits_flat is not None:
            kl_mode = "dense"
        elif teacher_hidden_flat is not None and teacher_lm_head_w is not None:
            kl_mode = "lazy_dense"
        else:
            kl_mode = "none"

        need_kl = (soft_kl_weight > 0.0) and (kl_mode != "none")
        t_val = float(soft_kl_temp)
        inv_t = 1.0 / t_val
        scale_ce = (1.0 / denom) if use_ce else 0.0
        scale_kl = (soft_kl_weight / denom) if need_kl else 0.0

        need_gz = bool(ctx.needs_input_grad[0])
        need_gw = bool(ctx.needs_input_grad[2])
        need_gb = bool(bias is not None and ctx.needs_input_grad[3])
        needs_any_grad = need_gz or need_gw or need_gb

        grad_z = torch.zeros((n_valid, z_flat.shape[1]), device=device, dtype=torch.float32) if need_gz else None
        grad_w = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if need_gw else None
        grad_b = torch.zeros(bias.shape, device=bias.device, dtype=torch.float32) if need_gb else None

        ce_sum = 0.0
        kl_sum = 0.0
        t_is_one = abs(t_val - 1.0) < 1e-6

        with torch.no_grad(), torch.amp.autocast(device_type=dtype_amp, enabled=False):
            w_f32 = weight.detach().to(device=device, dtype=torch.float32)
            b_f32 = bias.detach().to(device=device, dtype=torch.float32) if bias is not None else None
            gw_acc = grad_w.to(device=device) if (grad_w is not None and grad_w.device != device) else grad_w
            gb_acc = grad_b.to(device=device) if (grad_b is not None and grad_b.device != device) else grad_b

            for start in range(0, n_valid, chunk_size):
                end = min(start + chunk_size, n_valid)
                c_len = end - start
                z_c = z_flat[start:end].detach().to(dtype=torch.float32)
                logits_c = F.linear(z_c, w_f32, b_f32)
                y_c = y_flat[start:end].to(device=device, dtype=torch.long)

                log_q_dense = q_dense = None
                tk_ids_c = log_q_tk = q_tk = None
                if need_kl:
                    if kl_mode == "sparse_topk":
                        tk_ids_c = teacher_topk_ids[start:end].to(device=device, dtype=torch.long)
                        tk_logits_c = teacher_topk_logits[start:end].detach().to(device=device, dtype=torch.float32)
                        log_q_tk = F.log_softmax(tk_logits_c * inv_t, dim=-1)
                        q_tk = log_q_tk.exp()
                    elif kl_mode == "dense":
                        t_logits_c = teacher_logits_flat[start:end].detach().to(device=device, dtype=torch.float32)
                        log_q_dense = F.log_softmax(t_logits_c * inv_t, dim=-1)
                        q_dense = log_q_dense.exp()
                    else:
                        th_dev = teacher_lm_head_w.device
                        th_c = teacher_hidden_flat[start:end].detach().to(device=th_dev, dtype=teacher_lm_head_w.dtype)
                        t_logits_c = F.linear(th_c, teacher_lm_head_w.detach()).to(device=device, dtype=torch.float32)
                        log_q_dense = F.log_softmax(t_logits_c * inv_t, dim=-1)
                        q_dense = log_q_dense.exp()
                        del th_c, t_logits_c

                g_logits: Optional[torch.Tensor] = None
                if t_is_one or not need_kl:
                    log_p_c = F.log_softmax(logits_c, dim=-1)
                    if use_ce:
                        ce_sum += float((-log_p_c.gather(1, y_c.unsqueeze(1))).sum().item())
                    if need_kl:
                        if kl_mode == "sparse_topk":
                            kl_sum += float((q_tk * (log_q_tk - log_p_c.gather(1, tk_ids_c))).sum().item())
                        else:
                            kl_sum += float((q_dense * (log_q_dense - log_p_c)).sum().item())
                    if needs_any_grad:
                        g_logits = log_p_c.exp().mul_(scale_ce + scale_kl)
                        if use_ce:
                            g_logits.scatter_add_(1, y_c.unsqueeze(1), torch.full((c_len, 1), -scale_ce, device=device, dtype=torch.float32))
                        if need_kl:
                            if kl_mode == "sparse_topk":
                                g_logits.scatter_add_(1, tk_ids_c, q_tk.mul(-scale_kl))
                            else:
                                g_logits.add_(q_dense, alpha=-scale_kl)
                else:
                    if use_ce:
                        log_p_c = F.log_softmax(logits_c, dim=-1)
                        ce_sum += float((-log_p_c.gather(1, y_c.unsqueeze(1))).sum().item())
                        if needs_any_grad:
                            g_logits = log_p_c.exp()
                            g_logits.scatter_add_(1, y_c.unsqueeze(1), torch.full((c_len, 1), -1.0, device=device, dtype=torch.float32))
                            g_logits.mul_(scale_ce)
                    log_p_t = F.log_softmax(logits_c * inv_t, dim=-1)
                    if kl_mode == "sparse_topk":
                        kl_sum += float((q_tk * (log_q_tk - log_p_t.gather(1, tk_ids_c))).sum().item()) * (t_val * t_val)
                    else:
                        kl_sum += float((q_dense * (log_q_dense - log_p_t)).sum().item()) * (t_val * t_val)
                    if needs_any_grad:
                        p_t = log_p_t.exp()
                        if kl_mode == "sparse_topk":
                            p_t.scatter_add_(1, tk_ids_c, -q_tk)
                        else:
                            p_t.sub_(q_dense)
                        if g_logits is None:
                            g_logits = p_t.mul_(scale_kl * t_val)
                        else:
                            g_logits.add_(p_t, alpha=scale_kl * t_val)

                if g_logits is not None:
                    if grad_z is not None: grad_z[start:end] = g_logits @ w_f32
                    if gw_acc is not None: gw_acc.add_(g_logits.T @ z_c)
                    if gb_acc is not None: gb_acc.add_(g_logits.sum(dim=0))

            if gw_acc is not None and grad_w is not None and gw_acc is not grad_w:
                grad_w.copy_(gw_acc.to(grad_w.device))
            if gb_acc is not None and grad_b is not None and gb_acc is not grad_b:
                grad_b.copy_(gb_acc.to(grad_b.device))

        ce_val = ce_sum / denom if use_ce else 0.0
        kl_val = kl_sum / denom if need_kl else 0.0
        fused_val = (ce_val if use_ce else 0.0) + (soft_kl_weight * kl_val if need_kl else 0.0)
        fused_loss = torch.tensor(fused_val, device=device, dtype=torch.float32)
        ce_scalar = torch.tensor(ce_val, device=device, dtype=torch.float32)
        kl_scalar = torch.tensor(kl_val, device=device, dtype=torch.float32)
        ctx.mark_non_differentiable(ce_scalar, kl_scalar)
        ctx.z_dtype, ctx.w_dtype, ctx.b_dtype = z_flat.dtype, weight.dtype, (bias.dtype if bias is not None else None)
        ctx.save_for_backward(grad_z, grad_w, grad_b)
        return fused_loss, ce_scalar, kl_scalar

    @staticmethod
    def backward(ctx, grad_fused, _grad_ce=None, _grad_kl=None):
        if grad_fused is None:
            return (None,) * 14
        grad_z, grad_w, grad_b = ctx.saved_tensors
        scale = grad_fused.to(dtype=torch.float32)
        g_z = (grad_z * scale.to(grad_z.device)).to(dtype=ctx.z_dtype) if grad_z is not None else None
        g_w = (grad_w * scale.to(grad_w.device)).to(dtype=ctx.w_dtype) if grad_w is not None else None
        g_b = (grad_b * scale.to(grad_b.device)).to(dtype=ctx.b_dtype) if grad_b is not None else None
        return (g_z, None, g_w, g_b, None, None, None, None, None, None, None, None, None, None)


@dataclass
class VIBLossOutput:
    total_loss: torch.Tensor
    task_ce: torch.Tensor
    soft_kl: torch.Tensor
    bottleneck_kl: torch.Tensor
    align_loss: torch.Tensor
    beta_used: float
    n_valid_tokens: int
    kl_mode: str


class VIBDistillationLoss(nn.Module):
    def __init__(
        self, d_org: int = 5120, d_z: int = 256, vocab_size: int = 248320,
        beta_max: float = 1e-2, warmup_steps: int = 500, free_bits_per_dim: float = 0.02,
        soft_kl_weight: float = 0.5, soft_kl_temp: float = 2.0, align_weight: float = 1.0,
        detach_z_for_student: bool = True, chunk_tokens: int = 256, ignore_index: int = -100,
    ):
        super().__init__()
        self.d_z = d_z
        self.vocab_size = vocab_size
        self.beta_max = beta_max
        self.warmup_steps = max(1, warmup_steps)
        self.free_bits_per_dim = free_bits_per_dim
        self.soft_kl_weight = soft_kl_weight
        self.soft_kl_temp = soft_kl_temp
        self.align_weight = align_weight
        self.detach_z_for_student = detach_z_for_student
        self.chunk_tokens = max(1, chunk_tokens)
        self.ignore_index = ignore_index

        self.enc_norm = nn.LayerNorm(d_org)
        self.enc_mu = nn.Linear(d_org, d_z)
        self.enc_logvar = nn.Linear(d_org, d_z)
        self.vib_readout = nn.Linear(d_z, vocab_size)

    def current_beta(self, step: int) -> float:
        return self.beta_max * min(1.0, max(0.0, step / float(self.warmup_steps)))

    def encode_bottleneck(self, h_valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.enc_norm(h_valid)
        mu = self.enc_mu(x)
        logvar = self.enc_logvar(x).clamp(min=-10.0, max=4.0)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return z, mu, logvar

    def forward(
        self, h_org: torch.Tensor, y_verified: torch.Tensor, valid_mask: torch.Tensor, step: int,
        student_z: Optional[torch.Tensor] = None,
        teacher_logits: Optional[torch.Tensor] = None,
        teacher_hidden: Optional[torch.Tensor] = None,
        teacher_lm_head_weight: Optional[torch.Tensor] = None,
        teacher_topk_ids: Optional[torch.Tensor] = None,
        teacher_topk_logits: Optional[torch.Tensor] = None,
    ) -> VIBLossOutput:
        mask = valid_mask.to(dtype=torch.bool) & (y_verified != self.ignore_index)
        n_valid = int(mask.sum().item())
        beta = self.current_beta(step)
        if n_valid == 0:
            zero = (h_org.sum() * 0.0) + (self.vib_readout.weight.sum() * 0.0)
            if student_z is not None:
                zero = zero + (student_z.sum() * 0.0)
            dz = zero.detach()
            return VIBLossOutput(zero, dz, dz, dz, dz, beta, 0, "none")

        h_valid, y_valid = h_org[mask], y_verified[mask]
        z_valid, mu_valid, logvar_valid = self.encode_bottleneck(h_valid)

        t_logits_v = teacher_logits[mask] if teacher_logits is not None else None
        t_hidden_v = teacher_hidden[mask] if teacher_hidden is not None else None
        t_tk_ids_v = teacher_topk_ids[mask] if teacher_topk_ids is not None else None
        t_tk_logits_v = teacher_topk_logits[mask] if teacher_topk_logits is not None else None
        kl_mode = "none" if self.soft_kl_weight <= 0.0 else ("sparse_topk" if t_tk_ids_v is not None else ("dense" if t_logits_v is not None else ("lazy_dense" if t_hidden_v is not None else "none")))

        fused_ce_kl, ce_scalar, kl_scalar = ChunkedVIBReadoutLoss.apply(
            z_valid, y_valid, self.vib_readout.weight, self.vib_readout.bias,
            t_logits_v, t_hidden_v, teacher_lm_head_weight, t_tk_ids_v, t_tk_logits_v,
            float(n_valid), float(self.soft_kl_weight), float(self.soft_kl_temp), int(self.chunk_tokens), True,
        )
        kl_dim_mean = 0.5 * (mu_valid.float().pow(2) + logvar_valid.float().exp() - 1.0 - logvar_valid.float()).mean(dim=0)
        bottleneck_kl = torch.clamp(kl_dim_mean, min=self.free_bits_per_dim).sum()

        if student_z is not None and self.align_weight > 0.0:
            sz_valid = student_z[mask].float()
            target_z = z_valid.detach().float() if self.detach_z_for_student else z_valid.float()
            align_loss = ((1.0 - F.cosine_similarity(sz_valid, target_z, dim=-1, eps=1e-8)) + F.mse_loss(sz_valid, target_z, reduction="none").mean(dim=-1)).mean()
        else:
            align_loss = z_valid.new_zeros((), dtype=torch.float32)

        total = fused_ce_kl + beta * bottleneck_kl + self.align_weight * align_loss
        return VIBLossOutput(total, ce_scalar, kl_scalar, bottleneck_kl, align_loss, beta, n_valid, kl_mode)


if __name__ == "__main__":
    torch.manual_seed(7)
    bsz, seq, d_org, d_z, vocab, k_top = 2, 10, 32, 16, 1024, 16
    h = torch.randn(bsz, seq, d_org)
    y = torch.randint(0, vocab, (bsz, seq))
    mask = torch.ones(bsz, seq, dtype=torch.bool); mask[:, -3:] = False
    t_logits = torch.randn(bsz, seq, vocab)
    tk_vals, tk_ids = torch.topk(t_logits, k=k_top, dim=-1)

    for mode in ("dense", "sparse_topk"):
        crit = VIBDistillationLoss(d_org, d_z, vocab, soft_kl_weight=0.4, soft_kl_temp=2.3, chunk_tokens=5)
        crit.eval()
        h1 = h.clone().requires_grad_(True)
        out = crit(h1, y, mask, 250, teacher_logits=(t_logits if mode == "dense" else None),
                   teacher_topk_ids=(tk_ids if mode == "sparse_topk" else None),
                   teacher_topk_logits=(tk_vals if mode == "sparse_topk" else None))
        out.total_loss.backward()
        g_h, g_w = h1.grad.clone(), crit.vib_readout.weight.grad.clone()

        crit.zero_grad()
        h2 = h.clone().requires_grad_(True)
        z_v, mu_v, lv_v = crit.encode_bottleneck(h2[mask])
        logits_v = crit.vib_readout(z_v)
        ce_ref = F.cross_entropy(logits_v, y[mask])
        t = crit.soft_kl_temp
        if mode == "dense":
            kl_ref = F.kl_div(F.log_softmax(logits_v / t, dim=-1), F.softmax(t_logits[mask] / t, dim=-1), reduction="batchmean") * (t * t)
        else:
            lp_tk = F.log_softmax(logits_v / t, dim=-1).gather(1, tk_ids[mask])
            q_tk = F.softmax(tk_vals[mask] / t, dim=-1)
            kl_ref = (q_tk * (q_tk.clamp_min(1e-12).log() - lp_tk)).sum(dim=-1).mean() * (t * t)
        kl_bn = torch.clamp(0.5 * (mu_v.pow(2) + lv_v.exp() - 1.0 - lv_v).mean(dim=0), min=crit.free_bits_per_dim).sum()
        (ce_ref + crit.soft_kl_weight * kl_ref + crit.current_beta(250) * kl_bn).backward()

        d_loss = abs(out.total_loss.item() - float((ce_ref + crit.soft_kl_weight * kl_ref + crit.current_beta(250) * kl_bn).item()))
        d_gh = float((g_h - h2.grad).abs().max().item())
        d_gw = float((g_w - crit.vib_readout.weight.grad).abs().max().item())
        print(f"[asgard_vib_chunked PASS | {mode}] |dLoss|={d_loss:.2e} | |dGrad_h|={d_gh:.2e} | |dGrad_W|={d_gw:.2e}")
        assert d_loss < 1e-5 and d_gh < 1e-5 and d_gw < 1e-5
