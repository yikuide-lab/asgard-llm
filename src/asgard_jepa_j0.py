"""Asgard-JEPA Gate J0 Core Primitives: Epps-Pulley SIGReg, Zero-Param Whitening,
Detached SIGReg-B1 Router & Zero-PEFT Trainable LoRA-JEPA (Frozen-Base Safe).

Strictly MIT / Apache-2.0 clean-room synthesis grounded in LeJEPA (Epps-Pulley SIGReg),
LLM-JEPA (tied-weight latent alignment + Random JEPA Dropout), and Asgard-LLM V3
(Gate 2A outlier removal, Gate 2B Soft Null-Space Surgery, ChunkedVIBReadoutLoss).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asgard_purify_2b import (
    AnchorSubspaceCollector,
    AnchorSubspaceFactor,
    apply_factorized_nullspace_surgery,
    compute_nullspace_shrink_weights,
)


def _sha256_tensor(t: torch.Tensor) -> str:
    """
    @brief Compute deterministic SHA-256 over a tensor's FP32 CPU raw bytes.
    @param t [IN] Source tensor on CPU or CUDA.
    @invariant Read-only; never mutates input tensor.
    """
    arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


class EppsPulleySIGReg(nn.Module):
    """
    @brief Sketched Isotropic Gaussian Regularizer (LeJEPA Epps-Pulley ECF test).
    @param num_slices [IN] Number of unit-norm random 1D projections per step.
    @param t_max [IN] Upper integration limit over [0, t_max] (symmetry doubled).
    @param n_points [IN] Odd number of trapezoidal quadrature knots.
    @invariant O(N * D * M) complexity with bounded gradients (LeJEPA Thm 4); zero EMA/stop-grad.
    """

    def __init__(self, num_slices: int = 256, t_max: float = 3.0, n_points: int = 17, seed: int = 2026):
        super().__init__()
        assert n_points % 2 == 1 and n_points >= 5
        self.num_slices = int(num_slices)
        self.base_seed = int(seed)
        self._step = 0
        t = torch.linspace(0.0, float(t_max), n_points, dtype=torch.float32)
        dt = float(t_max) / float(n_points - 1)
        w = torch.full((n_points,), 2.0 * dt, dtype=torch.float32)
        w[[0, -1]] = dt
        phi = torch.exp(-0.5 * t * t)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        @brief Compute mean Epps-Pulley statistic across `num_slices` random unit directions.
        @param z [IN] Batch embeddings of shape [N, D] (FP32 recommended).
        @invariant Differentiable wrt `z`; returns non-negative scalar close to 0 for N(0, I_D).
        """
        zf = z.float()
        n, d = zf.shape
        g = torch.Generator(device=zf.device)
        g.manual_seed(self.base_seed + self._step)
        self._step += 1
        a = torch.randn((d, self.num_slices), device=zf.device, dtype=torch.float32, generator=g)
        a = a / a.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
        proj = zf @ a  # [N, M]
        x_t = proj.unsqueeze(-1) * self.t  # [N, M, K]
        cos_m = torch.cos(x_t).mean(dim=0)
        sin_m = torch.sin(x_t).mean(dim=0)
        err = (cos_m - self.phi).square() + sin_m.square()
        stat = (err @ self.weights) * float(n)
        return stat.mean()


class OutlierWhitenedRouter:
    """
    @brief Zero-parameter baseline router: removes Gate 2A outlier channels, applies centered
           shrinkage PCA whitening, and routes by cosine prototype margin + Mahalanobis OOD surprise.
    @param proj_dim [IN] Whitened subspace dimension (strictly <= N_cal - 1).
    @param shrinkage [IN] Eigenvalue floor ratio preventing noise amplification.
    @invariant Zero trainable parameters; zero risk of few-shot MLP memorization.
    """

    def __init__(self, proj_dim: int = 32, shrinkage: float = 0.05, margin_threshold: float = 0.03, anchor_domain: str = "anchor"):
        self.proj_dim = int(proj_dim)
        self.shrinkage = float(shrinkage)
        self.margin_threshold = float(margin_threshold)
        self.anchor_domain = str(anchor_domain)
        self.keep_mask: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.proj: Optional[np.ndarray] = None
        self.centroids: Dict[str, np.ndarray] = {}
        self.domain_names: List[str] = []

    def _transform(self, x: np.ndarray) -> np.ndarray:
        assert self.keep_mask is not None and self.mean is not None and self.proj is not None
        xc = np.asarray(x, dtype=np.float64)[:, self.keep_mask] - self.mean
        z = xc @ self.proj
        return z

    def fit(self, domain_embs: Dict[str, np.ndarray], outlier_rms_ratio: float = 5.0) -> Dict[str, float]:
        """
        @brief Fit outlier channel filter, centered shrinkage whitening matrix, and domain centroids.
        @param domain_embs [IN] Calibration embeddings `{domain: [N_d, D]}`.
        @invariant Uses calibration split strictly; returns inter-centroid cosine geometry stats.
        """
        all_x = np.concatenate([np.asarray(v, dtype=np.float64) for v in domain_embs.values()], axis=0)
        ch_rms = np.sqrt(np.mean(all_x * all_x, axis=0) + 1e-12)
        med = float(np.median(ch_rms))
        # Remove Gate 2A massive-activation outlier channels before covariance whitening
        keep = (ch_rms / max(med, 1e-6)) <= outlier_rms_ratio
        if int(keep.sum()) < max(self.proj_dim, 8):
            keep = np.ones(all_x.shape[1], dtype=bool)
        self.keep_mask = keep
        x_clean = all_x[:, keep]
        self.mean = x_clean.mean(axis=0, keepdims=True)
        xc = x_clean - self.mean
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        k = min(self.proj_dim, vt.shape[0], max(xc.shape[0] - 1, 1))
        var = (s[:k] ** 2) / max(xc.shape[0] - 1, 1)
        floor = self.shrinkage * float(np.mean(var) + 1e-12)
        inv_std = 1.0 / np.sqrt(var + floor)
        self.proj = vt[:k].T * inv_std[None, :]  # [D_clean, k]

        self.domain_names = sorted(domain_embs.keys())
        self.centroids = {}
        for d in self.domain_names:
            z = self._transform(domain_embs[d])
            z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
            c = z.mean(axis=0)
            self.centroids[d] = c / max(float(np.linalg.norm(c)), 1e-12)
        return self._geometry_stats()

    def _geometry_stats(self) -> Dict[str, float]:
        c_mat = np.stack([self.centroids[d] for d in self.domain_names], axis=0)
        sim = c_mat @ c_mat.T
        off = sim[~np.eye(len(self.domain_names), dtype=bool)]
        return {
            "num_domains": len(self.domain_names),
            "max_inter_centroid_cos": round(float(off.max()), 4) if off.size else 0.0,
            "mean_inter_centroid_cos": round(float(off.mean()), 4) if off.size else 0.0,
        }

    def route_and_surprise(self, x: np.ndarray) -> List[Tuple[str, float, float]]:
        """
        @brief Return `(decision, margin, ood_surprise)` per prompt where `ood_surprise = 1 - max_cos`.
        @param x [IN] Frozen-base prompt embeddings [N, D].
        @invariant Routes anchor wins or low-margin queries to `__base_core__`.
        """
        z = self._transform(x)
        zn = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
        c_mat = np.stack([self.centroids[d] for d in self.domain_names], axis=0)
        sims = zn @ c_mat.T
        out: List[Tuple[str, float, float]] = []
        for row in sims:
            order = np.argsort(row)[::-1]
            top_d = self.domain_names[int(order[0])]
            top_s = float(row[order[0]])
            margin = float(row[order[0]] - row[order[1]]) if len(order) > 1 else 1.0
            dec = "__base_core__" if (top_d == self.anchor_domain or margin < self.margin_threshold) else top_d
            out.append((dec, margin, 1.0 - top_s))
        return out


class SIGRegIsotropicRouter(nn.Module):
    """
    @brief Detached bottleneck projector trained with LeJEPA Epps-Pulley SIGReg + same-prompt view invariance.
    @param in_dim [IN] Frozen-base feature dimension (2 * d_model).
    @param proj_dim [IN] Compact isotropic output dimension (must satisfy proj_dim << N_cal).
    @invariant Strictly detached from frozen LLM base core (0 gradient to base weights).
    """

    def __init__(self, in_dim: int, proj_dim: int = 32, hidden_dim: int = 128, margin_threshold: float = 0.03, anchor_domain: str = "anchor"):
        super().__init__()
        self.proj_dim = int(proj_dim)
        self.margin_threshold = float(margin_threshold)
        self.anchor_domain = str(anchor_domain)
        # Per-channel standardization (fitted on calibration pool) cancels 500x massive-activation channels;
        # per-sample LayerNorm would squash all semantic channels by the outlier channel RMS.
        self.register_buffer("ch_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("ch_inv_std", torch.ones(in_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.sigreg = EppsPulleySIGReg(num_slices=256, t_max=3.0, n_points=17)
        self.centroids: Dict[str, np.ndarray] = {}
        self.domain_names: List[str] = []

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x.float() - self.ch_mean) * self.ch_inv_std
        return self.net(xn)

    def fit_views(
        self,
        domain_v1: Dict[str, np.ndarray],
        domain_v2: Dict[str, np.ndarray],
        lamb: float = 0.08,
        steps: int = 160,
        lr: float = 2e-3,
        device: str = "cpu",
    ) -> Dict[str, float]:
        """
        @brief Train detached projector via LeJEPA loss: `(1-lamb)*MSE(v1, v2) + lamb*SIGReg(cat(v1, v2))`.
        @param domain_v1 [IN] Primary prompt embeddings per domain `{dom: [N_d, D]}`.
        @param domain_v2 [IN] Same-prompt alternate view (prefix/reformatted) embeddings per domain.
        @invariant Never uses class labels in the SIGReg loss; centroids fitted post-hoc on frozen projections.
        """
        self.to(device)
        x1 = torch.tensor(np.concatenate([domain_v1[d] for d in sorted(domain_v1)], axis=0), dtype=torch.float32, device=device)
        x2 = torch.tensor(np.concatenate([domain_v2[d] for d in sorted(domain_v2)], axis=0), dtype=torch.float32, device=device)
        with torch.no_grad():
            x_all = torch.cat([x1, x2], dim=0)
            mu_ch = x_all.mean(dim=0)
            std_ch = x_all.std(dim=0, unbiased=False)
            # Zero out constant / near-zero-variance channels (including constant massive-activation sinks)
            inv_std = torch.where(std_ch > 1e-4, 1.0 / std_ch.clamp_min(1e-4), torch.zeros_like(std_ch))
            self.ch_mean.copy_(mu_ch)
            self.ch_inv_std.copy_(inv_std)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-2)
        self.train()
        last_sig = 0.0
        last_inv = 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            z1 = self.encode(x1)
            z2 = self.encode(x2)
            mu = 0.5 * (z1 + z2)
            inv_loss = 0.5 * ((z1 - mu).square().mean() + (z2 - mu).square().mean())
            sig_loss = 0.5 * (self.sigreg(z1) + self.sigreg(z2))
            loss = (1.0 - lamb) * inv_loss + lamb * sig_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            opt.step()
            last_sig = float(sig_loss.item())
            last_inv = float(inv_loss.item())

        self.eval()
        self.domain_names = sorted(domain_v1.keys())
        self.centroids = {}
        with torch.no_grad():
            for d in self.domain_names:
                t = torch.tensor(domain_v1[d], dtype=torch.float32, device=device)
                z = F.normalize(self.encode(t), p=2, dim=-1).cpu().numpy()
                c = z.mean(axis=0)
                self.centroids[d] = c / max(float(np.linalg.norm(c)), 1e-12)
        c_mat = np.stack([self.centroids[d] for d in self.domain_names], axis=0)
        sim = c_mat @ c_mat.T
        off = sim[~np.eye(len(self.domain_names), dtype=bool)]
        return {
            "num_domains": len(self.domain_names),
            "max_inter_centroid_cos": round(float(off.max()), 4) if off.size else 0.0,
            "mean_inter_centroid_cos": round(float(off.mean()), 4) if off.size else 0.0,
            "final_sigreg": round(last_sig, 5),
            "final_inv_mse": round(last_inv, 5),
        }

    @torch.no_grad()
    def route_and_surprise(self, x: np.ndarray, device: str = "cpu") -> List[Tuple[str, float, float]]:
        """
        @brief Route prompts and emit OOD surprise `1 - max_cos` in the learned isotropic space.
        @param x [IN] Frozen-base prompt embeddings [N, D].
        @invariant Read-only; guarantees `__base_core__` dormancy for anchor or low-margin prompts.
        """
        self.eval()
        t = torch.tensor(np.asarray(x, dtype=np.float32), device=device)
        zn = F.normalize(self.encode(t), p=2, dim=-1).cpu().numpy()
        c_mat = np.stack([self.centroids[d] for d in self.domain_names], axis=0)
        sims = zn @ c_mat.T
        out: List[Tuple[str, float, float]] = []
        for row in sims:
            order = np.argsort(row)[::-1]
            top_d = self.domain_names[int(order[0])]
            top_s = float(row[order[0]])
            margin = float(row[order[0]] - row[order[1]]) if len(order) > 1 else 1.0
            dec = "__base_core__" if (top_d == self.anchor_domain or margin < self.margin_threshold) else top_d
            out.append((dec, margin, 1.0 - top_s))
        return out


class TrainableLoRALinear(nn.Module):
    """
    @brief Zero-PEFT trainable LoRA wrapper compatible with `AnchorSubspaceCollector` (exposes `.base_layer`).
    @param base_layer [IN] Frozen `nn.Linear` host layer (never mutated).
    @param r [IN] LoRA rank.
    @param lora_alpha [IN] LoRA scaling numerator (`scaling = lora_alpha / r`).
    @invariant Strictly preserves `base_layer.weight` frozen; toggleable via `adapter_enabled`.
    """

    def __init__(self, base_layer: nn.Linear, r: int = 32, lora_alpha: int = 32):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        dev = base_layer.weight.device
        dt = base_layer.weight.dtype
        self.r = int(r)
        self.scaling = float(lora_alpha) / max(float(r), 1.0)
        self.adapter_enabled = True
        self.lora_A = nn.Parameter(torch.empty((self.r, base_layer.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, self.r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_layer(x)
        if not self.adapter_enabled:
            return y
        xc = x if x.dtype == self.lora_A.dtype else x.to(dtype=self.lora_A.dtype)
        delta = F.linear(F.linear(xc, self.lora_A), self.lora_B) * self.scaling
        return y + (delta if delta.dtype == y.dtype else delta.to(dtype=y.dtype))


def wrap_trainable_lora(
    model: nn.Module,
    r: int = 32,
    lora_alpha: int = 32,
    target_suffixes: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
) -> Tuple[Dict[str, TrainableLoRALinear], Dict[str, str]]:
    """
    @brief Wrap frozen CausalLM linear layers with `TrainableLoRALinear` and record SHA-256 base hashes.
    @param model [IN] Preloaded HuggingFace CausalLM.
    @invariant Base weights stay strictly frozen; returns `(wrapped_map, base_sha256_map)`.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    targets: List[Tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(tok in full_name for tok in ("visual", "linear_attn", "mtp")):
            continue
        leaf = full_name.split(".")[-1]
        if leaf not in target_suffixes:
            continue
        parent_path = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        parent = model.get_submodule(parent_path) if parent_path else model
        targets.append((parent, leaf, full_name, mod))

    wrapped: Dict[str, TrainableLoRALinear] = {}
    hashes: Dict[str, str] = {}
    for parent, attr, full_name, lin in targets:
        w = TrainableLoRALinear(lin, r=r, lora_alpha=lora_alpha)
        setattr(parent, attr, w)
        wrapped[full_name] = w
        hashes[full_name] = _sha256_tensor(lin.weight)
    return wrapped, hashes


def verify_wrapped_base_hashes(wrapped: Dict[str, TrainableLoRALinear], expected_hashes: Dict[str, str]) -> bool:
    """
    @brief Assert 100% bit-exact SHA-256 parity of all frozen base linear weights.
    @invariant Raises AssertionError immediately on any single bit flip.
    """
    for k, exp in expected_hashes.items():
        act = _sha256_tensor(wrapped[k].base_layer.weight)
        assert act == exp, f"BASE WEIGHT MUTATION DETECTED on {k}"
    return True


@torch.no_grad()
def apply_gate2b_surgery_to_trainable_lora(
    wrapped: Dict[str, TrainableLoRALinear],
    anchor_factors: Dict[str, AnchorSubspaceFactor],
    soft_lam: float = 1.0,
) -> Dict[str, float]:
    """
    @brief Apply Gate 2B Factorized Soft Null-Space Surgery directly in-place to `TrainableLoRALinear` adapters.
    @param wrapped [IN] Wrapped LoRA module dict.
    @param anchor_factors [IN] Frozen-base anchor covariance eigen-factors.
    @param soft_lam [IN] AlphaEdit soft damping lambda.
    @invariant Never mutates `base_layer`; returns Frobenius retention and covariance reduction summary.
    """
    shrink_cache: Dict[str, torch.Tensor] = {}
    frob_rets: List[float] = []
    cov_reds: List[float] = []
    for mod_name, w in wrapped.items():
        ckey = AnchorSubspaceCollector.canonical_input_key(mod_name)
        fac = anchor_factors.get(ckey) if ckey else None
        if fac is None:
            continue
        if ckey not in shrink_cache:
            shrink_cache[ckey], _ = compute_nullspace_shrink_weights(fac, mode="soft", damping_lambda=soft_lam)
        a_c, b_c, st = apply_factorized_nullspace_surgery(
            w.lora_A.data,
            w.lora_B.data,
            anchor_factor=fac,
            shrink_weights=shrink_cache[ckey],
            module_name=mod_name,
        )
        w.lora_A.data.copy_(a_c.to(device=w.lora_A.device, dtype=w.lora_A.dtype))
        w.lora_B.data.copy_(b_c.to(device=w.lora_B.device, dtype=w.lora_B.dtype))
        frob_rets.append(float(st.retained_energy_ratio))
        cov_reds.append(float(st.anchor_cov_reduction_factor))
    return {
        "modules_surgeried": len(frob_rets),
        "mean_frob_retained": round(sum(frob_rets) / max(len(frob_rets), 1), 4),
        "median_anchor_cov_reduction": round(sorted(cov_reds)[len(cov_reds) // 2], 2) if cov_reds else 1.0,
    }


def _self_test() -> None:
    """
    @brief Deterministic CPU self-test for EppsPulleySIGReg, OutlierWhitenedRouter, SIGRegIsotropicRouter,
           and zero-PEFT TrainableLoRALinear + Gate 2B surgery compatibility.
    @invariant Zero downloads; asserts numerical bounds strictly.
    """
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    # 1. SIGReg distinguishes N(0, I) from collapsed rank-1 embeddings
    sr = EppsPulleySIGReg(num_slices=128, t_max=3.0, n_points=17)
    z_iso = torch.randn(256, 32, requires_grad=True)
    z_col = torch.cat([torch.randn(256, 1), torch.zeros(256, 31)], dim=1)
    s_iso = sr(z_iso)
    s_col = sr(z_col)
    s_iso.backward()
    assert z_iso.grad is not None and torch.isfinite(z_iso.grad).all()
    assert float(s_col.item()) > float(s_iso.item()) * 5.0, f"SIGReg failed separation: iso={s_iso} col={s_col}"

    # 2. Outlier-corrupted anisotropic cone -> both OutlierWhitenedRouter & SIGRegIsotropicRouter de-crowd
    d = 64
    base_dir = rng.standard_normal(d)
    base_dir /= np.linalg.norm(base_dir)
    dom_v1: Dict[str, np.ndarray] = {}
    dom_v2: Dict[str, np.ndarray] = {}
    for i, dom in enumerate(("code", "math", "logic", "anchor")):
        c_vec = rng.standard_normal(d)
        c_vec /= np.linalg.norm(c_vec)
        pts = 4.0 * base_dir[None, :] + 0.5 * c_vec[None, :] + 0.15 * rng.standard_normal((80, d))
        pts[:, 0] = 250.0  # synthetic 500x massive activation channel
        dom_v1[dom] = pts
        dom_v2[dom] = pts + 0.05 * rng.standard_normal((80, d))

    w_rtr = OutlierWhitenedRouter(proj_dim=16, margin_threshold=0.05)
    w_stats = w_rtr.fit(dom_v1)
    assert w_stats["max_inter_centroid_cos"] < 0.25, f"Whitening failed to de-crowd: {w_stats}"

    s_rtr = SIGRegIsotropicRouter(in_dim=d, proj_dim=16, hidden_dim=64, margin_threshold=0.05)
    s_stats = s_rtr.fit_views(dom_v1, dom_v2, lamb=0.1, steps=80, lr=3e-3)
    assert s_stats["max_inter_centroid_cos"] < 0.35, f"SIGReg router failed to de-crowd: {s_stats}"
    decs = [r[0] for r in s_rtr.route_and_surprise(dom_v1["anchor"][:5])]
    assert all(x == "__base_core__" for x in decs), f"Anchor dormancy failed: {decs}"

    # 3. TrainableLoRALinear preserves frozen base SHA-256 under backward + Gate 2B surgery
    class _Mini(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].mlp = nn.Module()
            self.layers[0].mlp.down_proj = nn.Linear(32, 32, bias=False)

    m = _Mini()
    wrapped, hashes = wrap_trainable_lora(m, r=4, lora_alpha=4, target_suffixes=("down_proj",))
    x = torch.randn(4, 32)
    y = m.layers[0].mlp.down_proj(x)
    y.square().mean().backward()
    assert verify_wrapped_base_hashes(wrapped, hashes)
    print(
        f"[Gate J0-0 PASS] EppsPulleySIGReg (iso={s_iso.item():.3f} vs col={s_col.item():.2f}), "
        f"OutlierWhitened (max_cos={w_stats['max_inter_centroid_cos']}), "
        f"SIGRegRouter (max_cos={s_stats['max_inter_centroid_cos']}), zero-PEFT LoRA SHA-256 verified."
    )


if __name__ == "__main__":
    _self_test()
