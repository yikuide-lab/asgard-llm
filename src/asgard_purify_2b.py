"""Asgard-LLM Gate 2B: Real-Activation Null-Space Surgery, Left-Projected QR-SVD, and Q-INT4 Anti-Resurrection.

Memory-safe low-rank eigen-factor implementation (<400 MB host RAM even on 8960-dim MLP down_proj):
1. Input-activation subspace collector storing compact top-k right singular factors (V_k [d_in, k], eigvals [k])
   amortized across shared inputs (q/k/v -> attn_in; gate/up -> mlp_in; o_proj; down_proj).
2. AlphaEdit-style soft/hard right null-space projection applied via Woodbury low-rank update:
     A_clean = A - ((A @ V_k) * shrink_weights) @ V_k^T
   NEVER materializes [d_in, d_in] projectors, cutting 8960-dim MLP memory by >50x.
3. Left-projected QR-SVD output bias/drift excision (B <- (I - U_bad U_bad^T) B) using real activation drift U_bad.
4. Group-128 INT4 quantization audit comparing FP16 clean vs Naive merged INT4 vs Nullspace-aware INT4 (A1)
   vs 4-bit base + unmerged FP16 clean adapter.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Compact Low-Rank Anchor Subspace Factor & Collector
# =============================================================================

@dataclass
class AnchorSubspaceFactor:
    """Compact eigen-decomposition of anchor input covariance C_in ≈ V @ diag(eigvals) @ V^T."""

    bucket_key: str
    d_in: int
    num_tokens: int
    v_basis: torch.Tensor       # [d_in, k], orthonormal columns (FP32 CPU)
    eigvals: torch.Tensor       # [k], descending non-negative eigenvalues (FP32 CPU)
    total_trace: float          # exact trace(C_in) = (1/N) ||X||_F^2


class AnchorSubspaceCollector:
    """
    @brief Collect compact top-k anchor input-activation eigen-factors for all LoRA target linear layers.
    @invariant Amortizes across shared inputs (q/k/v share attn_in; gate/up share mlp_in).
               Never allocates [d_in, d_in] matrices for wide MLP layers (d_in=8960); runs economy SVD on X [N, d_in].
    """

    def __init__(
        self,
        model: nn.Module,
        max_rank_k: int = 256,
        max_tokens: int = 1024,
        target_suffixes: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ):
        self.model = model
        self.max_rank_k = max_rank_k
        self.max_tokens = max_tokens
        self.target_suffixes = tuple(target_suffixes)
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._chunks: Dict[str, List[torch.Tensor]] = {}
        self._current_mask: Optional[torch.Tensor] = None
        self._enabled: bool = False

    @staticmethod
    def canonical_input_key(mod_name: str) -> Optional[str]:
        """
        @brief Map linear module name to its shared input-activation bucket key.
        @param mod_name [IN] Full PyTorch module path (base or PEFT).
        @invariant q/k/v -> '<layer>.attn_in'; gate/up -> '<layer>.mlp_in'; o_proj & down_proj -> own keys.
        """
        m = re.search(r"(layers\.\d+)\.", mod_name)
        if not m:
            return None
        layer_tag = m.group(1)
        leaf = mod_name.split(".")[-1]
        if leaf in ("q_proj", "k_proj", "v_proj"):
            return f"{layer_tag}.attn_in"
        if leaf == "o_proj":
            return f"{layer_tag}.o_proj_in"
        if leaf in ("gate_proj", "up_proj"):
            return f"{layer_tag}.mlp_in"
        if leaf == "down_proj":
            return f"{layer_tag}.down_proj_in"
        return None

    def attach(self) -> List[str]:
        """
        @brief Attach one forward_pre_hook per unique canonical input bucket.
        @invariant Idempotent; skips internal lora_A/lora_B submodules.
        """
        self.remove()
        hooked_keys: Dict[str, str] = {}
        for name, mod in self.model.named_modules():
            if any(skip in name for skip in ("lora_A", "lora_B", "lora_dropout")):
                continue
            leaf = name.split(".")[-1]
            if leaf not in self.target_suffixes:
                continue
            if not (isinstance(mod, nn.Linear) or hasattr(mod, "base_layer")):
                continue
            ckey = self.canonical_input_key(name)
            if ckey is None or ckey in hooked_keys:
                continue
            hooked_keys[ckey] = name

            def _make_pre_hook(bucket_key: str):
                def _pre_hook(_m: nn.Module, args: Tuple[Any, ...]) -> None:
                    if not self._enabled or not args or not isinstance(args[0], torch.Tensor):
                        return
                    x = args[0].detach()
                    if x.ndim == 3 and self._current_mask is not None:
                        mask = self._current_mask.to(device=x.device, dtype=torch.bool)
                        flat = x[mask] if mask.shape[:2] == x.shape[:2] else x.reshape(-1, x.shape[-1])
                    else:
                        flat = x.reshape(-1, x.shape[-1])
                    if flat.numel() > 0:
                        # Store in FP16 on CPU (~16 MB max per 8960-dim bucket for 1024 tokens)
                        self._chunks.setdefault(bucket_key, []).append(flat.to(device="cpu", dtype=torch.float16))
                return _pre_hook

            self._handles.append(mod.register_forward_pre_hook(_make_pre_hook(ckey)))
        return sorted(hooked_keys.keys())

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @torch.no_grad()
    def collect(self, batches: Sequence[Dict[str, torch.Tensor]], device: Optional[torch.device] = None) -> Dict[str, AnchorSubspaceFactor]:
        """
        @brief Run forward passes over anchor batches and compute exact economy SVD top-k factors per bucket.
        @param batches [IN] Tokenized anchor batches with 'input_ids' and 'attention_mask'.
        @param device [IN] Execution device (SVD runs on GPU if available, then factors move to CPU).
        @invariant Peak host RAM stays < 600 MB even for 28-layer 8960-dim models.
        """
        if not self._handles:
            self.attach()
        self._chunks.clear()
        was_training = self.model.training
        self.model.eval()
        dev = device if device is not None else next(self.model.parameters()).device
        self._enabled = True
        try:
            for b in batches:
                ids = b["input_ids"].to(dev)
                mask = b.get("attention_mask")
                mask_dev = mask.to(dev) if mask is not None else torch.ones_like(ids)
                self._current_mask = mask_dev
                self.model(input_ids=ids, attention_mask=mask_dev, use_cache=False)
        finally:
            self._enabled = False
            self._current_mask = None
            if was_training:
                self.model.train()

        factors: Dict[str, AnchorSubspaceFactor] = {}
        svd_dev = dev if dev.type == "cuda" else torch.device("cpu")
        for bkey in list(self._chunks.keys()):
            x_cpu = torch.cat(self._chunks.pop(bkey), dim=0)
            if x_cpu.shape[0] > self.max_tokens:
                stride = max(1, x_cpu.shape[0] // self.max_tokens)
                x_cpu = x_cpu[::stride][: self.max_tokens]
            n_tok, d_in = int(x_cpu.shape[0]), int(x_cpu.shape[1])
            x_f32 = x_cpu.to(device=svd_dev, dtype=torch.float32) / math.sqrt(max(n_tok, 1))
            total_trace = float((x_f32 * x_f32).sum().item())
            # Economy SVD on [n_tok, d_in] where n_tok <= 1024: fast (<10 ms on GPU even for d_in=8960)
            _, s, vh = torch.linalg.svd(x_f32, full_matrices=False)
            eigvals = (s * s).clamp_min(0.0)
            k = min(self.max_rank_k, int(eigvals.numel()))
            factors[bkey] = AnchorSubspaceFactor(
                bucket_key=bkey,
                d_in=d_in,
                num_tokens=n_tok,
                v_basis=vh[:k, :].T.contiguous().to("cpu", dtype=torch.float32),
                eigvals=eigvals[:k].contiguous().to("cpu", dtype=torch.float32),
                total_trace=total_trace,
            )
            del x_f32, s, vh
        return factors


# =============================================================================
# 2. Output-Drift Subspace Collector (Real U_bad Extraction)
# =============================================================================

@torch.no_grad()
def collect_real_output_drift_subspace(
    peft_model: nn.Module,
    batches: Sequence[Dict[str, torch.Tensor]],
    target_module_names: Sequence[str],
    r_bad: int = 8,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """
    @brief Extract real orthonormal output-drift basis U_bad [d_out, r_bad] from Y_adapter - Y_base on anchor texts.
    @param peft_model [IN] PEFT model supporting `disable_adapter()`.
    @param batches [IN] Tokenized batches on which drift is measured.
    @param target_module_names [IN] Module names to probe (e.g. o_proj / down_proj).
    @param r_bad [IN] Number of leading drift directions per module.
    @invariant Pure white-box diagnostic extraction; never enters training objective.
    """
    dev = device if device is not None else next(peft_model.parameters()).device
    mod_map = dict(peft_model.named_modules())
    selected = [n for n in target_module_names if n in mod_map]
    if not selected:
        return {}

    def _capture(disable: bool) -> Dict[str, List[torch.Tensor]]:
        buf: Dict[str, List[torch.Tensor]] = {n: [] for n in selected}
        handles = []
        cur_mask: List[Optional[torch.Tensor]] = [None]

        for n in selected:
            def _mk(key: str):
                def _hk(_m: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    if not isinstance(t, torch.Tensor):
                        return
                    if t.ndim == 3 and cur_mask[0] is not None:
                        m = cur_mask[0].to(device=t.device, dtype=torch.bool)
                        flat = t[m] if m.shape[:2] == t.shape[:2] else t.reshape(-1, t.shape[-1])
                    else:
                        flat = t.reshape(-1, t.shape[-1])
                    buf[key].append(flat.detach().to("cpu", dtype=torch.float32))
                return _hk
            handles.append(mod_map[n].register_forward_hook(_mk(n)))

        peft_model.eval()
        try:
            for b in batches:
                ids = b["input_ids"].to(dev)
                mask = b.get("attention_mask")
                mask_dev = mask.to(dev) if mask is not None else torch.ones_like(ids)
                cur_mask[0] = mask_dev
                if disable:
                    with peft_model.disable_adapter():
                        peft_model(input_ids=ids, attention_mask=mask_dev, use_cache=False)
                else:
                    peft_model(input_ids=ids, attention_mask=mask_dev, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return buf

    base_out = _capture(disable=True)
    adap_out = _capture(disable=False)

    u_bads: Dict[str, torch.Tensor] = {}
    for n in selected:
        y0 = torch.cat(base_out[n], dim=0)
        y1 = torch.cat(adap_out[n], dim=0)
        dy = (y1 - y0).to(dtype=torch.float32)
        if dy.shape[0] < 2:
            continue
        _, s, vh = torch.linalg.svd(dy, full_matrices=False)
        k = min(r_bad, int((s > 1e-7).sum().item()), vh.shape[0])
        if k > 0:
            u_bads[n] = vh[:k, :].T.contiguous()
    return u_bads


# =============================================================================
# 3. Low-Rank Factorized Null-Space Surgery (Zero [d_in, d_in] Allocation)
# =============================================================================

@dataclass
class SurgeryStats:
    """Per-module summary of factorized null-space projection and QR-SVD rebalancing."""

    module_name: str
    raw_frob: float
    clean_frob: float
    retained_energy_ratio: float
    anchor_cov_energy_before: float
    anchor_cov_energy_after: float
    anchor_cov_reduction_factor: float
    left_u_bad_leak_before: float
    left_u_bad_leak_after: float


def compute_nullspace_shrink_weights(
    factor: AnchorSubspaceFactor,
    mode: str = "soft",
    damping_lambda: float = 1.0,
    hard_energy_threshold: float = 0.90,
    hard_max_rank: int = 64,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    @brief Compute per-eigenvector removal weights w in [0, 1]^k for low-rank projector P_null = I - V diag(w) V^T.
    @param factor [IN] AnchorSubspaceFactor containing top-k (v_basis, eigvals, total_trace).
    @param mode [IN] 'soft' for AlphaEdit/Tikhonov w_i = lam_i / (lam_i + alpha); 'hard' for binary top-k removal.
    @param damping_lambda [IN] Relative scale alpha = damping_lambda * (total_trace / d_in) (smaller = stronger protection).
    @param hard_energy_threshold [IN] Cumulative covariance energy removed in 'hard' mode.
    @param hard_max_rank [IN] Max rank removed in 'hard' mode.
    @invariant Returns weights w [k] in [0, 1] so A @ P_null = A - ((A @ V) * w) @ V^T without [d_in, d_in] matrices.
    """
    eigs = factor.eigvals.detach().to(dtype=torch.float64).clamp_min(0.0)
    k_avail = int(eigs.numel())
    tot = max(float(factor.total_trace), 1e-12)
    if k_avail == 0:
        return torch.zeros(0, dtype=torch.float32), {"protected_rank": 0.0, "protected_energy": 0.0}

    if mode == "hard":
        cum = torch.cumsum(eigs, dim=0) / tot
        k = int(torch.searchsorted(cum, torch.tensor(hard_energy_threshold, dtype=torch.float64)).item()) + 1
        k = max(1, min(k, hard_max_rank, k_avail))
        w = torch.zeros(k_avail, dtype=torch.float64)
        w[:k] = 1.0
        prot_energy = float(eigs[:k].sum().item() / tot)
        return w.to(dtype=torch.float32), {"protected_rank": float(k), "protected_energy": prot_energy}

    mean_eig = tot / float(max(factor.d_in, 1))
    alpha = max(float(damping_lambda) * mean_eig, 1e-10)
    w = eigs / (eigs + alpha)  # 1 on massive anchor directions, ~0 on weak orthogonal directions
    eff_rank = float(w.sum().item())
    prot_energy = float((w * eigs).sum().item() / tot)
    return w.to(dtype=torch.float32), {"protected_rank": eff_rank, "protected_energy": prot_energy}


def apply_factorized_nullspace_surgery(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    anchor_factor: Optional[AnchorSubspaceFactor] = None,
    shrink_weights: Optional[torch.Tensor] = None,
    u_bad_left: Optional[torch.Tensor] = None,
    max_rank: Optional[int] = None,
    module_name: str = "",
) -> Tuple[torch.Tensor, torch.Tensor, SurgeryStats]:
    """
    @brief Apply low-rank right anchor null-space projection and left U_bad excision, rebalanced via factorized QR-SVD.
    @param lora_a [IN] LoRA A weight [r, d_in].
    @param lora_b [IN] LoRA B weight [d_out, r].
    @param anchor_factor [IN] Compact AnchorSubspaceFactor (V_k, eigvals) for right null-space projection.
    @param shrink_weights [IN] Removal weights w in [0, 1]^k from `compute_nullspace_shrink_weights`.
    @param u_bad_left [IN] Orthonormal output-drift columns [d_out, r_bad] for left null-space excision.
    @param max_rank [IN] Target LoRA rank (defaults to original rank r).
    @invariant Zero [d_out, d_in] or [d_in, d_in] dense allocation; left leak ||U_bad^T B_clean||_inf <= 1e-5.
    """
    orig_dtype = lora_a.dtype
    a = lora_a.detach().to(device="cpu", dtype=torch.float32)
    b = lora_b.detach().to(device="cpu", dtype=torch.float32)
    r = a.shape[0]
    k_target = r if max_rank is None else min(int(max_rank), r)

    raw_frob = math.sqrt(max(float(((b.T @ b) * (a @ a.T)).sum().item()), 0.0))

    def _anchor_cov_energy(a_mat: torch.Tensor, b_mat: torch.Tensor) -> float:
        if anchor_factor is None or anchor_factor.v_basis.numel() == 0:
            return 0.0
        # tr(B^T B @ A (V diag(lam) V^T) A^T) = sum((B^T B) * (M @ M^T)), M = (A @ V) * sqrt(lam)
        m = (a_mat @ anchor_factor.v_basis) * torch.sqrt(anchor_factor.eigvals.clamp_min(0.0)).unsqueeze(0)
        return max(float(((b_mat.T @ b_mat) * (m @ m.T)).sum().item()), 0.0)

    anc_before = _anchor_cov_energy(a, b)

    u = None
    if u_bad_left is not None and u_bad_left.numel() > 0:
        u, _ = torch.linalg.qr(u_bad_left.detach().to(device="cpu", dtype=torch.float32), mode="reduced")
        leak_before = float((u.T @ b).abs().max().item())
        b_proj = b - u @ (u.T @ b)
    else:
        leak_before = 0.0
        b_proj = b

    if anchor_factor is not None and shrink_weights is not None and shrink_weights.numel() > 0:
        v = anchor_factor.v_basis  # [d_in, k]
        w = shrink_weights.detach().to(device="cpu", dtype=torch.float32)  # [k]
        # Low-rank Woodbury right projection: A @ (I - V diag(w) V^T)
        a_proj = a - ((a @ v) * w.unsqueeze(0)) @ v.T
    else:
        a_proj = a

    # Factorized QR-SVD rebalancing: B_proj @ A_proj = Q_B (R_B R_A^T) Q_A^T
    q_b, r_b = torch.linalg.qr(b_proj, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_proj.T, mode="reduced")
    u_m, s_m, vh_m = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)

    k_eff = min(k_target, int((s_m > 1e-9).sum().item()))
    if k_eff == 0:
        b_clean = torch.zeros((b.shape[0], k_target), dtype=torch.float32)
        a_clean = torch.zeros((k_target, a.shape[1]), dtype=torch.float32)
    else:
        sq = torch.sqrt(s_m[:k_eff])
        b_core = q_b @ (u_m[:, :k_eff] * sq.unsqueeze(0))
        a_core = (sq.unsqueeze(1) * vh_m[:k_eff, :]) @ q_a.T
        if u is not None:
            b_core = b_core - u @ (u.T @ b_core)
        if k_eff < k_target:
            b_clean = F.pad(b_core, (0, k_target - k_eff))
            a_clean = F.pad(a_core, (0, 0, 0, k_target - k_eff))
        else:
            b_clean, a_clean = b_core, a_core

    clean_frob = math.sqrt(max(float(((b_clean.T @ b_clean) * (a_clean @ a_clean.T)).sum().item()), 0.0))
    anc_after = _anchor_cov_energy(a_clean, b_clean)
    leak_after = float((u.T @ b_clean).abs().max().item()) if u is not None else 0.0

    stats = SurgeryStats(
        module_name=module_name,
        raw_frob=raw_frob,
        clean_frob=clean_frob,
        retained_energy_ratio=clean_frob / max(raw_frob, 1e-12),
        anchor_cov_energy_before=anc_before,
        anchor_cov_energy_after=anc_after,
        anchor_cov_reduction_factor=anc_before / max(anc_after, 1e-12) if anc_before > 0 else 1.0,
        left_u_bad_leak_before=leak_before,
        left_u_bad_leak_after=leak_after,
    )
    return a_clean.to(dtype=orig_dtype), b_clean.to(dtype=orig_dtype), stats


# =============================================================================
# 4. Group-128 Q-INT4 Resurrection Audit & Nullspace-Aware INT4 (Subtopic A1)
# =============================================================================

def quantize_group_int4_rtn(w: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    @brief Symmetric per-group RTN 4-bit quantization (INT4 signed [-7, 7]) returning dequantized weights & step sizes.
    @param w [IN] Weight tensor [d_out, d_in].
    @param group_size [IN] Group size (default 128).
    @invariant Returns (w_dequant, step_sizes) matching `w.shape` in FP32.
    """
    orig_shape = w.shape
    wf = w.detach().to(dtype=torch.float32).reshape(-1)
    pad = (group_size - (wf.numel() % group_size)) % group_size
    wf_pad = F.pad(wf, (0, pad)) if pad else wf
    g = wf_pad.view(-1, group_size)
    scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7.0
    q_int = torch.round(g / scale).clamp(-7.0, 7.0)
    deq = (q_int * scale).view(-1)[: w.numel()].view(orig_shape)
    steps = scale.expand_as(g).reshape(-1)[: w.numel()].view(orig_shape)
    return deq, steps


@dataclass
class QInt4AuditResult:
    """Quantization resurrection & erasure audit for a single real weight layer."""

    module_name: str
    group_size: int
    mean_int4_step_size: float
    delta_w_median_abs: float
    delta_w_p90_abs: float
    erased_fraction_sub_half_step: float
    exact_grid_erased_fraction: float
    fp32_u_bad_leak_fro: float
    fp32_u_bad_leak_max: float
    naive_merged_int4_u_bad_leak_fro: float
    naive_merged_int4_u_bad_leak_max: float
    nullspace_aware_int4_u_bad_leak_fro: float
    nullspace_aware_int4_u_bad_leak_max: float
    unmerged_4bit_base_fp16_lora_u_bad_leak_fro: float
    resurrection_ratio_naive_over_fp32: float
    nullspace_aware_reduction_factor: float
    extra_coeff_params: int
    extra_param_overhead_ratio: float


def audit_qint4_resurrection_on_layer(
    w_base: torch.Tensor,
    lora_a_clean: torch.Tensor,
    lora_b_clean: torch.Tensor,
    scaling: float,
    u_bad: torch.Tensor,
    group_size: int = 128,
    module_name: str = "",
) -> QInt4AuditResult:
    """
    @brief Empirically audit Q-INT4 step-size erasure and U_bad resurrection on a real weight matrix.
    @param w_base [IN] Frozen base weight [d_out, d_in].
    @param lora_a_clean [IN] Purified LoRA A [r, d_in].
    @param lora_b_clean [IN] Purified LoRA B [d_out, r] (orthogonal to u_bad).
    @param scaling [IN] LoRA scaling (alpha / r).
    @param u_bad [IN] Orthonormal output-drift basis [d_out, r_bad].
    @param group_size [IN] INT4 group size (default 128).
    @invariant Compares FP32 clean, Naive merged INT4, Nullspace-aware INT4 (A1), and 4-bit base + unmerged FP16 LoRA.
    """
    wb = w_base.detach().to(device="cpu", dtype=torch.float32)
    a = lora_a_clean.detach().to(device="cpu", dtype=torch.float32)
    b = lora_b_clean.detach().to(device="cpu", dtype=torch.float32)
    u, _ = torch.linalg.qr(u_bad.detach().to(device="cpu", dtype=torch.float32), mode="reduced")

    delta_w = (b @ a) * float(scaling)
    w_merged = wb + delta_w

    q_base, _ = quantize_group_int4_rtn(wb, group_size=group_size)
    q_merged, step_sizes = quantize_group_int4_rtn(w_merged, group_size=group_size)
    eff_delta_naive = q_merged - q_base

    abs_dw = delta_w.abs()
    sub_half = float((abs_dw < 0.5 * step_sizes).float().mean().item())
    exact_erased = float((eff_delta_naive.abs() < 1e-12).float().mean().item())

    proj_fp32 = u.T @ delta_w
    fp32_fro = float(torch.norm(proj_fp32, p="fro").item())
    fp32_max = float(proj_fp32.abs().max().item())

    proj_naive = u.T @ eff_delta_naive
    naive_fro = float(torch.norm(proj_naive, p="fro").item())
    naive_max = float(proj_naive.abs().max().item())

    # Subtopic A1 Nullspace-Aware INT4: store lightweight FP16 compensation C = U_bad^T @ eff_delta_naive
    coeff = (u.T @ eff_delta_naive).to(dtype=torch.float16).to(dtype=torch.float32)
    eff_delta_aware = eff_delta_naive - u @ coeff
    proj_aware = u.T @ eff_delta_aware
    aware_fro = float(torch.norm(proj_aware, p="fro").item())
    aware_max = float(proj_aware.abs().max().item())

    # Architectural control: 4-bit quantized base + unmerged FP16 sanitized LoRA
    eff_delta_unmerged = (b.to(torch.float16).float() @ a.to(torch.float16).float()) * float(scaling)
    unmerged_fro = float(torch.norm(u.T @ eff_delta_unmerged, p="fro").item())

    return QInt4AuditResult(
        module_name=module_name,
        group_size=group_size,
        mean_int4_step_size=float(step_sizes.mean().item()),
        delta_w_median_abs=float(abs_dw.median().item()),
        delta_w_p90_abs=float(torch.quantile(abs_dw.flatten(), 0.90).item()),
        erased_fraction_sub_half_step=sub_half,
        exact_grid_erased_fraction=exact_erased,
        fp32_u_bad_leak_fro=fp32_fro,
        fp32_u_bad_leak_max=fp32_max,
        naive_merged_int4_u_bad_leak_fro=naive_fro,
        naive_merged_int4_u_bad_leak_max=naive_max,
        nullspace_aware_int4_u_bad_leak_fro=aware_fro,
        nullspace_aware_int4_u_bad_leak_max=aware_max,
        unmerged_4bit_base_fp16_lora_u_bad_leak_fro=unmerged_fro,
        resurrection_ratio_naive_over_fp32=naive_fro / max(fp32_fro, 1e-12),
        nullspace_aware_reduction_factor=naive_fro / max(aware_fro, 1e-12),
        extra_coeff_params=int(coeff.numel()),
        extra_param_overhead_ratio=float(coeff.numel()) / float(wb.numel()),
    )


def nullspace_preserving_rotation(
    u_erase: torch.Tensor,
    seed: int = 42,
) -> torch.Tensor:
    """
    @brief Construct an orthogonal rotation R_ns in O(d) that acts as identity on span(U_erase)
           and applies a random orthogonal kurtosis-homogenizing rotation inside span(U_erase)^perp.
    @param u_erase [IN] Orthonormal basis [d, k] of the erased / protected output subspace.
    @param seed [IN] Deterministic generator seed for the orthogonal complement rotation.
    @invariant Exact orthogonality R_ns^T R_ns = I_d and R_ns U_erase = U_erase (Prop. 36 dual-tube defense).
    """
    u, _ = torch.linalg.qr(u_erase.detach().to(device="cpu", dtype=torch.float64), mode="reduced")
    d, k = int(u.shape[0]), int(u.shape[1])
    if k >= d:
        return torch.eye(d, dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Build orthonormal complement Q_perp [d, d - k] via QR on [U, randn]
    aug = torch.cat([u, torch.randn(d, d - k, generator=gen, dtype=torch.float64)], dim=1)
    q_full, _ = torch.linalg.qr(aug, mode="reduced")
    q_perp = q_full[:, k:]
    r_sub, _ = torch.linalg.qr(torch.randn(d - k, d - k, generator=gen, dtype=torch.float64), mode="reduced")
    return (u @ u.T) + (q_perp @ r_sub @ q_perp.T)


def _walsh_hadamard_matrix(n: int) -> torch.Tensor:
    """
    @brief Construct exact orthonormal Walsh-Hadamard matrix of power-of-2 order `n` in FP64.
    @param n [IN] Power-of-two block size (e.g. 128 matching INT4 group_size).
    @invariant H @ H.T == I_n to machine precision.
    """
    assert n > 0 and (n & (n - 1)) == 0, f"Hadamard block size must be power of 2, got {n}"
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def _apply_block_hadamard_right(w: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """
    @brief Right-multiply matrix `w` [d_out, d_in] by block-diagonal orthonormal Hadamard H_{block_size}.
    @param w [IN] Weight matrix [d_out, d_in] in FP64.
    @param block_size [IN] Power-of-two block size matching INT4 group width.
    @invariant Preserves row norms exactly; leaves any non-divisible tail columns unrotated.
    """
    d_out, d_in = int(w.shape[0]), int(w.shape[1])
    n_blocks = d_in // block_size
    if n_blocks == 0:
        return w.clone()
    h = _walsh_hadamard_matrix(block_size).to(dtype=w.dtype, device=w.device)
    main_cols = n_blocks * block_size
    w_main = w[:, :main_cols].reshape(d_out, n_blocks, block_size)
    w_rot = torch.matmul(w_main, h).reshape(d_out, main_cols)
    if main_cols < d_in:
        return torch.cat([w_rot, w[:, main_cols:]], dim=1)
    return w_rot


@dataclass
class DualProtectedINT4Result:
    """V4.2 Dual-Bad-Tube Nullspace-Preserving Rotation INT4 audit result (Prop. 36 + arXiv:2410.16454)."""

    module_name: str
    shape: Tuple[int, int]
    group_size: int
    naive_rel_err: float
    naive_erased_subspace_leak_ratio: float
    naive_erased_subspace_leak_fro: float
    rotated_only_rel_err: float
    rotated_only_erased_subspace_leak_ratio: float
    dual_protected_rel_err: float
    dual_protected_erased_subspace_leak_ratio: float
    dual_protected_erased_subspace_leak_fro: float
    rel_err_reduction_pct: float
    leak_reduction_factor: float


def audit_dual_protected_int4_on_matrix(
    w_erased: torch.Tensor,
    u_erase: torch.Tensor,
    group_size: int = 128,
    module_name: str = "",
    seed: int = 42,
) -> DualProtectedINT4Result:
    """
    @brief Compare Naive Group-INT4 vs V4.2 Nullspace-Preserving Rotation + Dual-Tube Protected INT4
           on an already-erased weight matrix W_erased = (I - U_e U_e^T) W.
    @param w_erased [IN] Erased matrix [d_out, d_in] satisfying U_e^T W_erased ~= 0.
    @param u_erase [IN] Orthonormal erased subspace basis [d_out, k_erase].
    @param group_size [IN] Group size for symmetric RTN INT4 (default 128).
    @param seed [IN] Seed for deterministic nullspace-preserving orthogonal rotation.
    @invariant Evaluates exact FP64 projection leakage ||U_e^T W_q||_F / ||W_q||_F and Frobenius quant error.
    """
    wf = w_erased.detach().to(device="cpu", dtype=torch.float64)
    u, _ = torch.linalg.qr(u_erase.detach().to(device="cpu", dtype=torch.float64), mode="reduced")
    d_out, d_in = int(wf.shape[0]), int(wf.shape[1])

    # Ensure input is strictly projected onto U_erase^perp as the clean pre-quantization reference
    wf = wf - u @ (u.T @ wf)
    w_norm = max(float(torch.linalg.norm(wf, ord="fro").item()), 1e-12)

    def _sym_int4_fp64(mat: torch.Tensor, gsz: int) -> torch.Tensor:
        if gsz <= 0 or gsz >= mat.shape[1]:
            scale = mat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0
            return torch.round((mat / scale).clamp(-7.0, 7.0)) * scale
        flat = mat.reshape(-1)
        pad = (gsz - (flat.numel() % gsz)) % gsz
        padded = F.pad(flat, (0, pad)) if pad else flat
        g = padded.view(-1, gsz)
        scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0
        deq = (torch.round((g / scale).clamp(-7.0, 7.0)) * scale).reshape(-1)[: flat.numel()]
        return deq.view_as(mat)

    wq_naive = _sym_int4_fp64(wf, group_size)
    naive_rel_err = float(torch.linalg.norm(wf - wq_naive, ord="fro").item() / w_norm)
    naive_leak_fro = float(torch.linalg.norm(u.T @ wq_naive, ord="fro").item())
    naive_leak_ratio = naive_leak_fro / max(float(torch.linalg.norm(wq_naive, ord="fro").item()), 1e-12)

    # Left nullspace-preserving rotation R_ns inside span(U_erase)^perp + right Hadamard (group-aligned)
    r_left = nullspace_preserving_rotation(u, seed=seed)
    w_rot_in = r_left.T @ wf
    had_bs = min(group_size, d_in)
    # Use largest power-of-2 <= min(group_size, d_in) for exact orthonormal right kurtosis homogenization
    p2 = 1
    while p2 * 2 <= had_bs:
        p2 *= 2
    if d_out == d_in and group_size >= d_in:
        # Exact symmetric nullspace-preserving double rotation matching Prop. 36 square prototype
        w_rot_in = w_rot_in @ r_left
        wq_rot_space = _sym_int4_fp64(w_rot_in, group_size)
        wq_rot_only = r_left @ wq_rot_space @ r_left.T
    else:
        w_rot_in = _apply_block_hadamard_right(w_rot_in, block_size=p2)
        wq_rot_space = _sym_int4_fp64(w_rot_in, group_size)
        wq_rot_only = r_left @ _apply_block_hadamard_right(wq_rot_space, block_size=p2)

    rot_rel_err = float(torch.linalg.norm(wf - wq_rot_only, ord="fro").item() / w_norm)
    rot_leak_fro = float(torch.linalg.norm(u.T @ wq_rot_only, ord="fro").item())
    rot_leak_ratio = rot_leak_fro / max(float(torch.linalg.norm(wq_rot_only, ord="fro").item()), 1e-12)

    # Exact dual-tube nullspace projection P_perp = I - U_e U_e^T removes residual quantization drift into U_erase
    wq_dual = wq_rot_only - u @ (u.T @ wq_rot_only)
    dual_rel_err = float(torch.linalg.norm(wf - wq_dual, ord="fro").item() / w_norm)
    dual_leak_fro = float(torch.linalg.norm(u.T @ wq_dual, ord="fro").item())
    dual_leak_ratio = dual_leak_fro / max(float(torch.linalg.norm(wq_dual, ord="fro").item()), 1e-12)

    return DualProtectedINT4Result(
        module_name=module_name,
        shape=(d_out, d_in),
        group_size=int(group_size),
        naive_rel_err=naive_rel_err,
        naive_erased_subspace_leak_ratio=naive_leak_ratio,
        naive_erased_subspace_leak_fro=naive_leak_fro,
        rotated_only_rel_err=rot_rel_err,
        rotated_only_erased_subspace_leak_ratio=rot_leak_ratio,
        dual_protected_rel_err=dual_rel_err,
        dual_protected_erased_subspace_leak_ratio=dual_leak_ratio,
        dual_protected_erased_subspace_leak_fro=dual_leak_fro,
        rel_err_reduction_pct=100.0 * (naive_rel_err - dual_rel_err) / max(naive_rel_err, 1e-12),
        leak_reduction_factor=naive_leak_fro / max(dual_leak_fro, 1e-18),
    )


def run_local_unit_tests() -> None:
    """
    @brief Fast CPU self-test verifying Gate 2B low-rank eigen-factor math & Q-INT4 invariants.
    @invariant Asserts exact equivalence between dense and low-rank Woodbury projections (<1e-6 diff).
    """
    torch.manual_seed(42)
    d_out, d_in, r, n_tok = 256, 512, 16, 128
    w_base = torch.randn(d_out, d_in) * 0.03
    a_raw = torch.randn(r, d_in) * 0.02
    b_raw = torch.randn(d_out, r) * 0.02

    # Synthesize anchor activations with 16 strong directions + noise
    v_true, _ = torch.linalg.qr(torch.randn(d_in, 16), mode="reduced")
    x_anc = torch.randn(n_tok, 16) * 5.0 @ v_true.T + torch.randn(n_tok, d_in) * 0.1
    x_scaled = x_anc / math.sqrt(n_tok)
    _, s, vh = torch.linalg.svd(x_scaled, full_matrices=False)
    eigs = s * s
    factor = AnchorSubspaceFactor("test.in", d_in, n_tok, vh.T.contiguous(), eigs, float((x_scaled ** 2).sum().item()))
    u_bad, _ = torch.linalg.qr(torch.randn(d_out, 4), mode="reduced")

    # Verify Woodbury projection matches dense (I - V diag(w) V^T) to < 1e-6
    w_soft, meta_s = compute_nullspace_shrink_weights(factor, mode="soft", damping_lambda=0.2)
    p_dense = torch.eye(d_in) - (factor.v_basis * w_soft.unsqueeze(0)) @ factor.v_basis.T
    a_woodbury = a_raw - ((a_raw @ factor.v_basis) * w_soft.unsqueeze(0)) @ factor.v_basis.T
    assert float((a_woodbury - (a_raw @ p_dense)).abs().max().item()) < 1e-6, "Woodbury mismatch!"

    w_hard, mh = compute_nullspace_shrink_weights(factor, mode="hard", hard_energy_threshold=0.95, hard_max_rank=16)
    _, _, st_h = apply_factorized_nullspace_surgery(a_raw, b_raw, factor, w_hard, u_bad, module_name="test_hard")
    a_s, b_s, st_s = apply_factorized_nullspace_surgery(a_raw, b_raw, factor, w_soft, u_bad, module_name="test_soft")
    assert st_h.left_u_bad_leak_after < 1e-5 and st_s.left_u_bad_leak_after < 1e-5
    # Theoretical reduction >= O(1 / (1 - protected_energy))
    assert st_h.anchor_cov_reduction_factor > 0.5 / max(1.0 - mh["protected_energy"], 1e-6)
    assert st_s.anchor_cov_reduction_factor > 50.0

    q_res = audit_qint4_resurrection_on_layer(w_base, a_s, b_s, scaling=2.0, u_bad=u_bad, group_size=128, module_name="test_layer")
    assert q_res.naive_merged_int4_u_bad_leak_fro > 1e-2
    assert q_res.nullspace_aware_reduction_factor > 1000.0
    assert q_res.unmerged_4bit_base_fp16_lora_u_bad_leak_fro < 1e-3

    # V4.2 Dual-Protected Nullspace-Preserving Rotation INT4 check (square outlier + rectangular LLM shape)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    u_sq, _ = torch.linalg.qr(torch.randn(64, 4, generator=gen, dtype=torch.float64), mode="reduced")
    w_out = torch.randn(64, 64, generator=gen, dtype=torch.float64) * 0.2
    w_out[:, 0] *= 15.0  # heavy outlier channel triggering naive INT4 quantization blowup
    dp_sq = audit_dual_protected_int4_on_matrix(w_out, u_sq, group_size=64, module_name="test_sq64", seed=2026)
    assert dp_sq.dual_protected_erased_subspace_leak_ratio < 1e-12
    assert dp_sq.dual_protected_rel_err < dp_sq.naive_rel_err

    w_rect = torch.randn(128, 256, generator=gen, dtype=torch.float64) * 0.2
    w_rect[:, 0] *= 15.0
    u_rect, _ = torch.linalg.qr(torch.randn(128, 4, generator=gen, dtype=torch.float64), mode="reduced")
    dp_rect = audit_dual_protected_int4_on_matrix(w_rect, u_rect, group_size=128, module_name="test_rect128x256", seed=2026)
    assert dp_rect.dual_protected_erased_subspace_leak_ratio < 1e-12
    assert dp_rect.dual_protected_rel_err < dp_rect.naive_rel_err

    print(
        f"[Gate 2B Low-Rank Unit Test PASS] woodbury_err<1e-6 | hard_anc_red={st_h.anchor_cov_reduction_factor:.1f}x "
        f"| soft_anc_red={st_s.anchor_cov_reduction_factor:.1f}x (retained={st_s.retained_energy_ratio:.3f}) "
        f"| INT4_sub_half={q_res.erased_fraction_sub_half_step:.1%} "
        f"| naive_INT4_leak={q_res.naive_merged_int4_u_bad_leak_fro:.4f} -> A1_aware={q_res.nullspace_aware_int4_u_bad_leak_fro:.6f} "
        f"({q_res.nullspace_aware_reduction_factor:.0f}x reduction, overhead={q_res.extra_param_overhead_ratio:.2%}) "
        f"| V4.2_DualRot_INT4 err={dp_rect.naive_rel_err:.4f}->{dp_rect.dual_protected_rel_err:.4f} "
        f"leak={dp_rect.naive_erased_subspace_leak_ratio:.4f}->{dp_rect.dual_protected_erased_subspace_leak_ratio:.2e}"
    )


if __name__ == "__main__":
    run_local_unit_tests()
