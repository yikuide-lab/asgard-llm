"""Asgard-LLM Gate 2A: Model-Agnostic Telemetry, Bidirectional RankMe, Vendi, Entropy Scissors & Step-Level CUSUM.

Implements the revised Gate 2A monitoring architecture validated against 2025-2026 failure modes:
1. Outlier-removed bidirectional RankMe (defends against massive-activation floor saturation
   and duplicate-data rank inversion).
2. Factorized QR-SVD exact spectral audit for LoRA adapters (O(r^2 * (m + n)), zero dense materialization).
3. Similarity-aware Vendi Score (AST + lexical TF-IDF kernels) and Orthogonal Entropy Scissors
   (lexical vs structural AST entropy, self-consistent failure / confabulation rate, exploration gap).
4. Model-agnostic TelemetryAdapter supporting Qwen2.5, SmolLM2, OLMo 3/3.1, and Qwen3.8 hybrid DeltaNet hosts.
5. Step-level bidirectional CUSUM drift detector and multi-signal circuit breaker.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors import safe_open
except ImportError:  # pragma: no cover
    safe_open = None


# =============================================================================
# 1. Core Spectral & Massive-Activation-Safe RankMe Operators
# =============================================================================

@dataclass
class RankMeStats:
    """Spectral rank diagnostics comparing naive vs massive-activation-safe estimators."""

    num_tokens: int
    hidden_dim: int
    raw_cov_erank: float
    raw_rankme: float
    centered_rankme: float
    outlier_removed_rankme: float
    outlier_removed_cov_erank: float
    outlier_channel_count: int
    outlier_channel_indices: List[int]
    top1_cov_energy_ratio: float
    post_filter_top1_cov_energy_ratio: float
    max_channel_rms_ratio: float
    mean_anisotropy: float
    post_filter_anisotropy: float


def compute_spectral_erank(singular_values: torch.Tensor, eps: float = 1e-12) -> float:
    """
    @brief Compute Roy-Vetterli / RankMe effective rank from non-negative singular values.
    @param singular_values [IN] 1D tensor of singular values (need not be sorted).
    @param eps [IN] Numerical floor preventing log(0).
    @invariant Returns 0.0 for zero/empty spectra and lies in [1, len(s)] for non-zero spectra.
    """
    s = singular_values.detach().to(dtype=torch.float64).clamp_min(0.0).flatten()
    if s.numel() == 0:
        return 0.0
    total = float(s.sum().item())
    if total <= eps:
        return 0.0
    p = s / total
    p = p[p > eps]
    # Shannon entropy of normalized singular values -> exp(H(p))
    ent = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(ent))


def compute_cov_erank(singular_values: torch.Tensor, eps: float = 1e-12) -> float:
    """
    @brief Compute covariance eigenvalue effective rank from singular values (lambda_i = sigma_i^2).
    @param singular_values [IN] 1D tensor of singular values of an activation matrix.
    @param eps [IN] Numerical floor preventing log(0).
    @invariant Used as the naive baseline to expose massive-activation floor saturation.
    """
    s = singular_values.detach().to(dtype=torch.float64).clamp_min(0.0).flatten()
    if s.numel() == 0:
        return 0.0
    lam = s * s
    total = float(lam.sum().item())
    if total <= eps:
        return 0.0
    p = lam / total
    p = p[p > eps]
    ent = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(ent))


def detect_massive_activation_channels(
    hidden: torch.Tensor,
    z_threshold: float = 5.0,
    rms_ratio_threshold: float = 5.0,
    max_outlier_fraction: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    @brief Identify massive-activation outlier channels via robust MAD z-score and RMS ratio.
    @param hidden [IN] 2D activation tensor [N, D].
    @param z_threshold [IN] Robust MAD z-score threshold on channel RMS.
    @param rms_ratio_threshold [IN] Ratio threshold of channel RMS to median channel RMS.
    @param max_outlier_fraction [IN] Cap on fraction of channels flagged as outliers.
    @invariant Does not mutate `hidden`; returns boolean mask [D] where True = outlier channel.
    """
    h = hidden.detach().to(dtype=torch.float32)
    if h.ndim != 2 or h.shape[0] < 2 or h.shape[1] < 4:
        mask = torch.zeros(h.shape[-1] if h.ndim >= 1 else 0, dtype=torch.bool, device=h.device)
        return mask, {"max_channel_rms_ratio": 1.0, "median_channel_rms": 0.0}

    # Per-channel RMS across sampled tokens
    ch_rms = torch.sqrt((h * h).mean(dim=0).clamp_min(1e-12))
    med = torch.median(ch_rms)
    mad = torch.median(torch.abs(ch_rms - med))
    robust_scale = max(1.4826 * float(mad.item()), 1e-6)
    z_scores = (ch_rms - med) / robust_scale
    ratios = ch_rms / med.clamp_min(1e-6)

    cand_mask = (z_scores > z_threshold) & (ratios > rms_ratio_threshold)
    max_outliers = max(1, int(math.floor(h.shape[1] * max_outlier_fraction)))
    if int(cand_mask.sum().item()) > max_outliers:
        # Keep only the most extreme channels up to max_outlier_fraction
        top_idx = torch.topk(ratios, k=max_outliers).indices
        capped = torch.zeros_like(cand_mask)
        capped[top_idx] = True
        cand_mask = cand_mask & capped

    return cand_mask, {
        "max_channel_rms_ratio": float(ratios.max().item()),
        "median_channel_rms": float(med.item()),
    }


def _mean_offdiag_cosine(h: torch.Tensor, max_rows: int = 512) -> float:
    """
    @brief Compute mean off-diagonal pairwise cosine similarity (anisotropy) with strided subsampling.
    @param h [IN] 2D activation tensor [N, D].
    @param max_rows [IN] Row cap for O(N^2) Gram matrix safety.
    @invariant Returns value in [-1.0, 1.0]; returns 1.0 when fewer than 2 rows exist.
    """
    if h.shape[0] < 2 or h.shape[1] == 0:
        return 1.0
    if h.shape[0] > max_rows:
        stride = max(1, h.shape[0] // max_rows)
        h = h[::stride][:max_rows]
    normed = F.normalize(h.detach().to(dtype=torch.float32), p=2, dim=-1, eps=1e-12)
    sim = normed @ normed.T
    n = sim.shape[0]
    off_sum = float(sim.sum().item() - torch.diag(sim).sum().item())
    return off_sum / float(n * (n - 1))


def compute_outlier_removed_rankme(
    hidden: torch.Tensor,
    z_threshold: float = 5.0,
    rms_ratio_threshold: float = 5.0,
    max_outlier_fraction: float = 0.05,
    max_tokens: int = 1024,
) -> RankMeStats:
    """
    @brief Compute raw covariance erank, raw/centered RankMe, and outlier-removed RankMe.
    @param hidden [IN] 2D [N, D] or 3D [B, T, D] activation tensor.
    @param z_threshold [IN] MAD z-score threshold for massive-activation channel detection.
    @param rms_ratio_threshold [IN] Ratio threshold of channel RMS over median channel RMS.
    @param max_outlier_fraction [IN] Maximum fraction of channels allowed to be stripped.
    @param max_tokens [IN] Maximum tokens retained via uniform striding for bounded SVD cost.
    @invariant Read-only on `hidden`; operates in FP32/FP64 to avoid BF16/FP16 SVD collapse.
    """
    h = hidden.detach().to(dtype=torch.float32)
    if h.ndim == 3:
        h = h.reshape(-1, h.shape[-1])
    if h.ndim != 2 or h.shape[0] < 2:
        d = int(h.shape[-1]) if h.ndim >= 1 else 0
        return RankMeStats(int(h.shape[0]) if h.ndim >= 1 else 0, d, 0.0, 0.0, 0.0, 0.0, 0.0, 0, [], 1.0, 1.0, 1.0, 1.0, 1.0)

    if h.shape[0] > max_tokens:
        stride = max(1, h.shape[0] // max_tokens)
        h = h[::stride][:max_tokens]

    # 1. Raw (uncentered) singular spectrum
    s_raw = torch.linalg.svdvals(h)
    raw_cov_erank = compute_cov_erank(s_raw)
    raw_rankme = compute_spectral_erank(s_raw)
    raw_energy = float((s_raw.double() ** 2).sum().item())
    top1_raw = float((s_raw[0].double() ** 2).item() / max(raw_energy, 1e-12)) if s_raw.numel() > 0 else 1.0
    raw_aniso = _mean_offdiag_cosine(h)

    # 2. Centered RankMe (removes mean-vector anisotropy spike)
    hc = h - h.mean(dim=0, keepdim=True)
    s_cent = torch.linalg.svdvals(hc)
    centered_rankme = compute_spectral_erank(s_cent)

    # 3. Massive-activation channel detection and removal
    out_mask, out_info = detect_massive_activation_channels(
        h, z_threshold=z_threshold, rms_ratio_threshold=rms_ratio_threshold, max_outlier_fraction=max_outlier_fraction
    )
    out_indices = torch.nonzero(out_mask, as_tuple=False).flatten().cpu().tolist()
    keep_mask = ~out_mask
    if int(keep_mask.sum().item()) >= 2:
        h_clean = h[:, keep_mask]
        h_clean_c = h_clean - h_clean.mean(dim=0, keepdim=True)
        s_clean = torch.linalg.svdvals(h_clean_c)
        or_rankme = compute_spectral_erank(s_clean)
        or_cov_erank = compute_cov_erank(s_clean)
        clean_energy = float((s_clean.double() ** 2).sum().item())
        top1_clean = float((s_clean[0].double() ** 2).item() / max(clean_energy, 1e-12)) if s_clean.numel() > 0 else 1.0
        clean_aniso = _mean_offdiag_cosine(h_clean)
    else:
        or_rankme = centered_rankme
        or_cov_erank = compute_cov_erank(s_cent)
        top1_clean = top1_raw
        clean_aniso = raw_aniso

    return RankMeStats(
        num_tokens=int(h.shape[0]),
        hidden_dim=int(h.shape[1]),
        raw_cov_erank=raw_cov_erank,
        raw_rankme=raw_rankme,
        centered_rankme=centered_rankme,
        outlier_removed_rankme=or_rankme,
        outlier_removed_cov_erank=or_cov_erank,
        outlier_channel_count=len(out_indices),
        outlier_channel_indices=out_indices[:16],
        top1_cov_energy_ratio=top1_raw,
        post_filter_top1_cov_energy_ratio=top1_clean,
        max_channel_rms_ratio=out_info["max_channel_rms_ratio"],
        mean_anisotropy=raw_aniso,
        post_filter_anisotropy=clean_aniso,
    )


# =============================================================================
# 2. Exact Factorized QR-SVD LoRA Spectral Telemetry
# =============================================================================

@dataclass
class LoRAModuleSpectrum:
    """Exact spectral summary of a single LoRA delta W = scaling * (B @ A)."""

    module_name: str
    layer_idx: int
    group: str  # "attn" or "mlp" or "other"
    rank: int
    d_out: int
    d_in: int
    rankme: float
    cov_erank: float
    frobenius_norm: float
    spectral_norm: float
    top1_energy_ratio: float
    top4_energy_ratio: float
    stable_rank: float


def compute_lora_factor_spectrum(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float = 1.0,
    module_name: str = "",
    layer_idx: int = -1,
    group: str = "other",
) -> LoRAModuleSpectrum:
    """
    @brief Compute exact singular spectrum of deltaW = scaling * B @ A via factorized QR-SVD.
    @param lora_a [IN] LoRA A weight of shape [r, d_in].
    @param lora_b [IN] LoRA B weight of shape [d_out, r].
    @param scaling [IN] LoRA scaling factor (alpha / r).
    @invariant Never materializes [d_out, d_in]; SVD runs on an [r, r] core matrix in FP32.
    """
    a = lora_a.detach().to(device="cpu", dtype=torch.float32)
    b = lora_b.detach().to(device="cpu", dtype=torch.float32)
    r, d_in = int(a.shape[0]), int(a.shape[1])
    d_out = int(b.shape[0])

    # QR factorization: B = Q_B R_B, A^T = Q_A R_A => svdvals(B @ A) == svdvals(R_B @ R_A^T)
    _, r_b = torch.linalg.qr(b, mode="reduced")
    _, r_a = torch.linalg.qr(a.T, mode="reduced")
    core = (r_b @ r_a.T) * float(scaling)
    s = torch.linalg.svdvals(core).clamp_min(0.0)

    s2 = s.double() ** 2
    tot_energy = float(s2.sum().item())
    frob = math.sqrt(max(tot_energy, 0.0))
    s_max = float(s[0].item()) if s.numel() > 0 else 0.0
    top1 = float(s2[0].item() / max(tot_energy, 1e-12)) if s.numel() > 0 else 0.0
    top4 = float(s2[: min(4, s2.numel())].sum().item() / max(tot_energy, 1e-12)) if s.numel() > 0 else 0.0
    stable_rank = float(tot_energy / max(s_max * s_max, 1e-12)) if s_max > 1e-12 else 0.0

    return LoRAModuleSpectrum(
        module_name=module_name,
        layer_idx=layer_idx,
        group=group,
        rank=r,
        d_out=d_out,
        d_in=d_in,
        rankme=compute_spectral_erank(s),
        cov_erank=compute_cov_erank(s),
        frobenius_norm=frob,
        spectral_norm=s_max,
        top1_energy_ratio=top1,
        top4_energy_ratio=top4,
        stable_rank=stable_rank,
    )


def _parse_lora_module_meta(prefix: str) -> Tuple[int, str]:
    """
    @brief Extract layer index and functional group ('attn', 'mlp', 'other') from parameter prefix.
    @param prefix [IN] Parameter prefix before '.lora_A.weight'.
    @invariant Pure string parser; returns layer_idx=-1 if no layer integer is found.
    """
    m = re.search(r"layers\.(\d+)\.", prefix)
    layer_idx = int(m.group(1)) if m else -1
    if any(k in prefix for k in ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj", "linear_attn")):
        group = "attn"
    elif any(k in prefix for k in ("mlp", "gate_proj", "up_proj", "down_proj")):
        group = "mlp"
    else:
        group = "other"
    return layer_idx, group


def load_lora_adapter_pairs(adapter_dir: str | Path) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], float, Dict[str, Any]]:
    """
    @brief Load all (lora_A, lora_B) weight pairs from a PEFT adapter directory without requiring peft.
    @param adapter_dir [IN] Directory containing adapter_model.safetensors (or .bin) and adapter_config.json.
    @invariant Returns CPU tensors and exact LoRA scaling (alpha / r, or alpha / sqrt(r) if use_rslora).
    """
    d = Path(adapter_dir)
    cfg_path = d / "adapter_config.json"
    cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    r = float(cfg.get("r", 32))
    alpha = float(cfg.get("lora_alpha", 2.0 * r))
    scaling = (alpha / math.sqrt(max(r, 1.0))) if cfg.get("use_rslora", False) else (alpha / max(r, 1.0))

    st_path = d / "adapter_model.safetensors"
    bin_path = d / "adapter_model.bin"
    tensors: Dict[str, torch.Tensor] = {}
    if st_path.exists():
        if safe_open is None:
            raise RuntimeError("safetensors is required to read adapter_model.safetensors")
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    elif bin_path.exists():
        tensors = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin found in {d}")

    pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for k in sorted(tensors.keys()):
        if k.endswith(".lora_A.weight"):
            prefix = k[: -len(".lora_A.weight")]
            bk = prefix + ".lora_B.weight"
            if bk in tensors:
                pairs[prefix] = (tensors[k], tensors[bk])
    return pairs, scaling, cfg


def audit_lora_checkpoint(adapter_dir: str | Path) -> Dict[str, Any]:
    """
    @brief Run full-network exact factorized QR-SVD spectral audit on a saved LoRA checkpoint.
    @param adapter_dir [IN] Path to LoRA adapter directory.
    @invariant Summarizes global, attn-only, mlp-only, and depth-quartile spectral statistics.
    """
    pairs, scaling, cfg = load_lora_adapter_pairs(adapter_dir)
    specs: List[LoRAModuleSpectrum] = []
    for prefix, (a, b) in pairs.items():
        layer_idx, group = _parse_lora_module_meta(prefix)
        specs.append(compute_lora_factor_spectrum(a, b, scaling=scaling, module_name=prefix, layer_idx=layer_idx, group=group))

    def _agg(items: List[LoRAModuleSpectrum]) -> Dict[str, float]:
        if not items:
            return {"count": 0.0, "rankme_mean": 0.0, "rankme_std": 0.0, "cov_erank_mean": 0.0, "frob_mean": 0.0, "frob_l2_total": 0.0, "spec_mean": 0.0, "top1_energy_mean": 0.0, "top4_energy_mean": 0.0, "stable_rank_mean": 0.0}
        rms = np.array([x.rankme for x in items], dtype=np.float64)
        cers = np.array([x.cov_erank for x in items], dtype=np.float64)
        frobs = np.array([x.frobenius_norm for x in items], dtype=np.float64)
        smaxs = np.array([x.spectral_norm for x in items], dtype=np.float64)
        t1s = np.array([x.top1_energy_ratio for x in items], dtype=np.float64)
        t4s = np.array([x.top4_energy_ratio for x in items], dtype=np.float64)
        srs = np.array([x.stable_rank for x in items], dtype=np.float64)
        return {
            "count": float(len(items)),
            "rankme_mean": float(rms.mean()),
            "rankme_std": float(rms.std()),
            "rankme_p10": float(np.percentile(rms, 10)),
            "rankme_p90": float(np.percentile(rms, 90)),
            "cov_erank_mean": float(cers.mean()),
            "frob_mean": float(frobs.mean()),
            "frob_l2_total": float(math.sqrt(float((frobs ** 2).sum()))),
            "spec_mean": float(smaxs.mean()),
            "top1_energy_mean": float(t1s.mean()),
            "top4_energy_mean": float(t4s.mean()),
            "stable_rank_mean": float(srs.mean()),
        }

    layer_indices = sorted({x.layer_idx for x in specs if x.layer_idx >= 0})
    n_layers = (max(layer_indices) + 1) if layer_indices else 0
    early = [x for x in specs if 0 <= x.layer_idx < max(1, n_layers // 3)]
    mid = [x for x in specs if max(1, n_layers // 3) <= x.layer_idx < max(2, (2 * n_layers) // 3)]
    late = [x for x in specs if x.layer_idx >= max(2, (2 * n_layers) // 3)]

    return {
        "adapter_dir": str(adapter_dir),
        "r": int(cfg.get("r", 0)),
        "lora_alpha": float(cfg.get("lora_alpha", 0.0)),
        "scaling": scaling,
        "num_modules": len(specs),
        "global": _agg(specs),
        "attn": _agg([x for x in specs if x.group == "attn"]),
        "mlp": _agg([x for x in specs if x.group == "mlp"]),
        "depth_early": _agg(early),
        "depth_mid": _agg(mid),
        "depth_late": _agg(late),
    }


def compare_lora_checkpoints_subspace(dir_a: str | Path, dir_b: str | Path) -> Dict[str, float]:
    """
    @brief Measure exact factorized Frobenius alignment (cosine similarity) and norm ratio between two LoRA adapters.
    @param dir_a [IN] Reference adapter directory.
    @param dir_b [IN] Target adapter directory.
    @invariant Uses inner product <B1 A1, B2 A2>_F = tr((B1^T B2)(A2 A1^T)) in O(r^2 (m + n)) without dense expansion.
    """
    pa, sa, _ = load_lora_adapter_pairs(dir_a)
    pb, sb, _ = load_lora_adapter_pairs(dir_b)
    common = sorted(set(pa.keys()) & set(pb.keys()))
    if not common:
        return {"common_modules": 0.0, "mean_delta_cosine": 0.0, "mean_norm_ratio_b_over_a": 0.0}

    cosines: List[float] = []
    ratios: List[float] = []
    tot_inner = 0.0
    tot_na2 = 0.0
    tot_nb2 = 0.0
    for k in common:
        a1, b1 = pa[k][0].float(), pa[k][1].float()
        a2, b2 = pb[k][0].float(), pb[k][1].float()
        # <sa B1 A1, sb B2 A2>_F = sa * sb * tr((B1^T B2) @ (A2 @ A1^T))
        inner = float((sa * sb) * torch.sum((b1.T @ b2) * (a1 @ a2.T)).item())
        na2 = float((sa * sa) * torch.sum((b1.T @ b1) * (a1 @ a1.T)).item())
        nb2 = float((sb * sb) * torch.sum((b2.T @ b2) * (a2 @ a2.T)).item())
        na = math.sqrt(max(na2, 1e-12))
        nb = math.sqrt(max(nb2, 1e-12))
        cosines.append(inner / max(na * nb, 1e-12))
        ratios.append(nb / max(na, 1e-12))
        tot_inner += inner
        tot_na2 += na2
        tot_nb2 += nb2

    global_cos = tot_inner / max(math.sqrt(max(tot_na2, 1e-12)) * math.sqrt(max(tot_nb2, 1e-12)), 1e-12)
    return {
        "common_modules": float(len(common)),
        "mean_delta_cosine": float(np.mean(cosines)),
        "global_delta_cosine": float(global_cos),
        "mean_norm_ratio_b_over_a": float(np.mean(ratios)),
        "global_norm_ratio_b_over_a": float(math.sqrt(max(tot_nb2, 1e-12)) / math.sqrt(max(tot_na2, 1e-12))),
    }


# =============================================================================
# 3. Vendi Score & Orthogonal Entropy Scissors on Code Trajectories
# =============================================================================

_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|==|!=|<=|>=|\*\*|//|->|[^\s]")
_AST_NODE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def vendi_score_from_kernel(kernel: np.ndarray, eps: float = 1e-12) -> float:
    """
    @brief Compute Vendi Score exp(-sum lambda_i log lambda_i) from a PSD similarity kernel K.
    @param kernel [IN] Square symmetric PSD matrix [k, k] with positive diagonal.
    @param eps [IN] Numerical floor preventing log(0).
    @invariant Returns value in [1.0, k] for unit-diagonal PSD kernels.
    """
    k = kernel.shape[0]
    if k <= 1:
        return float(k)
    sym = 0.5 * (kernel + kernel.T)
    tr = float(np.trace(sym))
    if tr <= eps:
        return 0.0
    norm_k = sym / tr
    eigs = np.linalg.eigvalsh(norm_k)
    eigs = np.clip(eigs, 0.0, None)
    eigs = eigs[eigs > eps]
    if eigs.size == 0:
        return 0.0
    p = eigs / eigs.sum()
    return float(math.exp(float(-(p * np.log(p)).sum())))


def _tfidf_cosine_kernel(token_lists: List[List[str]]) -> np.ndarray:
    """
    @brief Build a unit-diagonal PSD TF-IDF cosine similarity matrix over tokenized sequences.
    @param token_lists [IN] List of k token sequences (empty sequences yield isolated unit basis).
    @invariant Guaranteed positive semi-definite via Gram construction X @ X^T.
    """
    k = len(token_lists)
    if k == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if k == 1:
        return np.ones((1, 1), dtype=np.float64)

    vocab: Dict[str, int] = {}
    df: Counter[str] = Counter()
    tfs: List[Counter[str]] = []
    for toks in token_lists:
        c = Counter(toks)
        tfs.append(c)
        for tok in c:
            if tok not in vocab:
                vocab[tok] = len(vocab)
            df[tok] += 1

    if not vocab:
        return np.eye(k, dtype=np.float64)

    mat = np.zeros((k, len(vocab)), dtype=np.float64)
    for i, c in enumerate(tfs):
        total = float(sum(c.values()))
        if total <= 0:
            continue
        for tok, cnt in c.items():
            idf = math.log((k + 1.0) / (df[tok] + 1.0)) + 1.0
            mat[i, vocab[tok]] = (cnt / total) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    kernel = np.eye(k, dtype=np.float64)
    valid = (norms[:, 0] > 1e-12)
    if np.any(valid):
        z = np.zeros_like(mat)
        z[valid] = mat[valid] / norms[valid]
        gram = z @ z.T
        # Keep unit diagonal for empty rows (orthogonal to everything)
        for i in range(k):
            if not valid[i]:
                gram[i, :] = 0.0
                gram[:, i] = 0.0
                gram[i, i] = 1.0
        kernel = np.clip(gram, 0.0, 1.0)
        np.fill_diagonal(kernel, 1.0)
    return kernel


def _shannon_entropy_from_counts(counts: Iterable[int]) -> float:
    """
    @brief Compute Shannon entropy (nats) of a discrete count distribution.
    @param counts [IN] Non-negative integer counts.
    @invariant Returns 0.0 for empty or degenerate distributions.
    """
    arr = np.array([c for c in counts if c > 0], dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    p = arr / arr.sum()
    return float(-(p * np.log(p)).sum())


def _tokenize_code_bigrams(code: str) -> List[str]:
    """
    @brief Extract lexical unigrams + bigrams from Python code for surface similarity/entropy.
    @param code [IN] Python source string.
    @invariant Deterministic pure regex tokenizer.
    """
    toks = _CODE_TOKEN_RE.findall(code or "")
    if not toks:
        return []
    bigrams = [f"{toks[i]}__{toks[i + 1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


def _tokenize_ast_structure(ast_fp: str) -> List[str]:
    """
    @brief Extract structural AST node-type unigrams and bigrams from canonical AST dump.
    @param ast_fp [IN] Canonical ast.dump string (or fallback raw fingerprint).
    @invariant Strips variable identifiers by retaining capitalized AST node names and operator tokens.
    """
    if not ast_fp:
        return []
    nodes = [t for t in _AST_NODE_RE.findall(ast_fp) if t and t[0].isupper()]
    if not nodes:
        nodes = _AST_NODE_RE.findall(ast_fp)[:64]
    bigrams = [f"{nodes[i]}->{nodes[i + 1]}" for i in range(len(nodes) - 1)]
    return nodes + bigrams


def _unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - math.comb(n - c, k_eff) / math.comb(n, k_eff)


def compute_code_trajectory_telemetry(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    @brief Compute Gate 2A trajectory telemetry (Vendi, Orthogonal Entropy Scissors, Confabulation) from JSONL records.
    @param records [IN] List of task dicts matching Gate 1 `gen_*_samples.jsonl` schema.
    @invariant Strictly separates label-free behavioral signals (usable on unlabeled prompts) from verifier-assisted signals.
    """
    if not records:
        return {}

    vendi_code_norm: List[float] = []
    vendi_ast_norm: List[float] = []
    vendi_pass_ast_norm: List[float] = []
    lex_entropies: List[float] = []
    ast_cluster_entropies: List[float] = []
    ast_unique_ratios: List[float] = []
    dominant_ast_shares: List[float] = []
    self_consistent_fail_flags: List[float] = []
    self_consistent_all_flags: List[float] = []
    pass1_list: List[float] = []
    passk_list: List[float] = []
    code_lens: List[float] = []
    fail_mode_entropies: List[float] = []

    for rec in records:
        samples = rec.get("samples", [])
        k = len(samples)
        if k == 0:
            continue
        codes = [str(s.get("code") or s.get("raw") or "") for s in samples]
        ast_fps = [str(s.get("ast_fp") or "") for s in samples]
        passed = [bool(s.get("passed", False)) for s in samples]
        statuses = [str(s.get("status") or ("PASS" if p else "FAIL")) for s, p in zip(samples, passed)]

        # 1. Label-free Vendi Scores (lexical code kernel + AST structural kernel)
        code_tok_lists = [_tokenize_code_bigrams(c) for c in codes]
        ast_tok_lists = [_tokenize_ast_structure(fp) for fp in ast_fps]
        v_code = vendi_score_from_kernel(_tfidf_cosine_kernel(code_tok_lists)) / float(k)
        v_ast = vendi_score_from_kernel(_tfidf_cosine_kernel(ast_tok_lists)) / float(k)
        vendi_code_norm.append(v_code)
        vendi_ast_norm.append(v_ast)

        # Passing-only Vendi (when >=2 passing samples exist)
        pass_ast_toks = [ast_tok_lists[i] for i, p in enumerate(passed) if p]
        if len(pass_ast_toks) >= 2:
            vendi_pass_ast_norm.append(
                vendi_score_from_kernel(_tfidf_cosine_kernel(pass_ast_toks)) / float(len(pass_ast_toks))
            )

        # 2. Orthogonal Entropy Components (label-free)
        # H_lex: average token-level Shannon entropy across pooled outputs of the task
        pooled_lex = Counter(tok for c in codes for tok in _CODE_TOKEN_RE.findall(c))
        h_lex = _shannon_entropy_from_counts(pooled_lex.values())
        # Normalize by log(max(unique_tokens, 2)) for scale invariance? Keep raw nats AND normalized.
        lex_entropies.append(h_lex)

        # H_ast: cluster entropy over exact canonical AST fingerprints (normalized by log(k))
        ast_keys = [fp if fp else f"__EMPTY_{i}" for i, fp in enumerate(ast_fps)]
        ast_counts = Counter(ast_keys)
        h_ast_norm = _shannon_entropy_from_counts(ast_counts.values()) / max(math.log(float(k)), 1e-12)
        ast_cluster_entropies.append(h_ast_norm)
        ast_unique_ratios.append(len(ast_counts) / float(k))

        dom_share = max(ast_counts.values()) / float(k)
        dominant_ast_shares.append(dom_share)

        # 3. Self-consistent confabulation: high structural agreement (dom_share >= 0.5) yet 0 passes
        c_pass = sum(passed)
        self_consistent_all_flags.append(1.0 if dom_share >= 0.5 else 0.0)
        self_consistent_fail_flags.append(1.0 if (dom_share >= 0.5 and c_pass == 0) else 0.0)

        pass1_list.append(_unbiased_pass_at_k(k, c_pass, 1))
        passk_list.append(_unbiased_pass_at_k(k, c_pass, k))
        code_lens.append(float(np.mean([len(_CODE_TOKEN_RE.findall(c)) for c in codes])))

        # Failure-mode diversity among failed samples
        fail_keys = []
        for s, st, p in zip(samples, statuses, passed):
            if not p:
                err = str(s.get("stderr") or "").strip().splitlines()
                err_sig = err[-1][:80] if err else st
                fail_keys.append(f"{st}:{err_sig}")
        if len(fail_keys) >= 2:
            fail_mode_entropies.append(
                _shannon_entropy_from_counts(Counter(fail_keys).values()) / max(math.log(float(len(fail_keys))), 1e-12)
            )

    mean_p1 = float(np.mean(pass1_list))
    mean_pk = float(np.mean(passk_list))
    exp_gap = (mean_pk - mean_p1) / (1.0 - mean_p1 + 1e-6)
    mean_h_lex = float(np.mean(lex_entropies))
    mean_h_ast = float(np.mean(ast_cluster_entropies))

    return {
        "num_tasks": float(len(records)),
        # Label-free behavioral signals (do not need ground-truth tests)
        "vendi_code_norm": float(np.mean(vendi_code_norm)),
        "vendi_ast_norm": float(np.mean(vendi_ast_norm)),
        "lex_entropy_nats": mean_h_lex,
        "ast_cluster_entropy_norm": mean_h_ast,
        "ast_unique_ratio_all": float(np.mean(ast_unique_ratios)),
        "dominant_ast_share": float(np.mean(dominant_ast_shares)),
        "high_agreement_task_rate": float(np.mean(self_consistent_all_flags)),
        "avg_code_tokens": float(np.mean(code_lens)),
        # Orthogonal scissors (ratio/difference between surface richness and structural diversity)
        "entropy_scissors_lex_over_ast": float(mean_h_lex / max(mean_h_ast, 1e-4)),
        # Verifier-assisted signals
        "pass_at_1": mean_p1,
        "pass_at_k": mean_pk,
        "exploration_gap": float(exp_gap),
        "vendi_pass_ast_norm": float(np.mean(vendi_pass_ast_norm)) if vendi_pass_ast_norm else 0.0,
        "self_consistent_fail_rate": float(np.mean(self_consistent_fail_flags)),
        "fail_mode_entropy_norm": float(np.mean(fail_mode_entropies)) if fail_mode_entropies else 0.0,
    }


# =============================================================================
# 4. Model-Agnostic Hidden-State TelemetryAdapter
# =============================================================================

class TelemetryAdapter:
    """
    @brief Model-agnostic hidden-state & hybrid-layer telemetry collector.
    @invariant Read-only forward hooks; safely supports Qwen2/2.5, SmolLM2, Llama, OLMo 3/3.1, and Qwen3.8 (DeltaNet).
    """

    def __init__(
        self,
        model: nn.Module,
        probe_layer_indices: Optional[Sequence[int]] = None,
        max_probe_tokens: int = 1024,
        outlier_z_threshold: float = 5.0,
        outlier_rms_ratio: float = 5.0,
    ):
        self.model = model
        self.max_probe_tokens = max_probe_tokens
        self.outlier_z_threshold = outlier_z_threshold
        self.outlier_rms_ratio = outlier_rms_ratio
        self.layers, self.arch_path = self._resolve_transformer_layers(model)
        self.n_layers = len(self.layers)
        if probe_layer_indices is None:
            # Automatically probe 4 evenly spaced depths (25%, 50%, 75%, final)
            if self.n_layers <= 4:
                self.probe_layers = list(range(self.n_layers))
            else:
                self.probe_layers = sorted(
                    {
                        max(0, int(round((self.n_layers - 1) * q)))
                        for q in (0.25, 0.50, 0.75, 1.00)
                    }
                )
        else:
            self.probe_layers = [i for i in probe_layer_indices if 0 <= i < self.n_layers]

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._enabled: bool = False
        self._current_mask: Optional[torch.Tensor] = None
        self._hidden_buffers: Dict[str, List[torch.Tensor]] = {}
        self._deltanet_norms: Dict[str, List[float]] = {}

    @staticmethod
    def _resolve_transformer_layers(model: nn.Module) -> Tuple[nn.ModuleList, str]:
        """
        @brief Unwrap PEFT/multimodal wrappers and locate the decoder layer ModuleList.
        @param model [IN] Any HF CausalLM, PeftModel, or multimodal conditional-generation host.
        @invariant Raises ValueError with clear path diagnostics if no standard layer stack is found.
        """
        candidates = [
            "base_model.model.model.language_model.layers",
            "base_model.model.model.layers",
            "base_model.model.transformer.h",
            "model.language_model.layers",
            "language_model.model.layers",
            "model.layers",
            "transformer.h",
            "layers",
        ]
        for path in candidates:
            cur: Any = model
            ok = True
            for part in path.split("."):
                cur = getattr(cur, part, None)
                if cur is None:
                    ok = False
                    break
            if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
                return cur, path
        raise ValueError(f"TelemetryAdapter could not locate transformer layers on {type(model).__name__}")

    def attach(self) -> None:
        """
        @brief Register forward hooks on selected decoder blocks and any linear_attn (DeltaNet) submodules.
        @invariant Idempotent: removes prior hooks before attaching fresh ones.
        """
        self.remove()
        for idx in self.probe_layers:
            layer = self.layers[idx]
            key = f"layer_{idx}"

            def _make_layer_hook(buf_key: str):
                def _hook(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
                    if not self._enabled:
                        return
                    tensor = out[0] if isinstance(out, tuple) else out
                    if not isinstance(tensor, torch.Tensor):
                        return
                    flat = self._masked_flatten(tensor)
                    if flat.numel() > 0:
                        self._hidden_buffers.setdefault(buf_key, []).append(flat.detach().to("cpu", dtype=torch.float32))
                return _hook

            self._handles.append(layer.register_forward_hook(_make_layer_hook(key)))

            # Optional Qwen3.8 Gated DeltaNet telemetry hook if present
            lin_mod = getattr(layer, "linear_attn", None)
            if lin_mod is not None:
                dn_key = f"layer_{idx}.linear_attn"

                def _make_dn_hook(buf_key: str):
                    def _hook(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
                        if not self._enabled:
                            return
                        tensor = out[0] if isinstance(out, tuple) else out
                        if not isinstance(tensor, torch.Tensor):
                            return
                        flat = self._masked_flatten(tensor)
                        if flat.numel() > 0:
                            self._deltanet_norms.setdefault(buf_key, []).append(
                                float(torch.norm(flat.float(), p=2, dim=-1).mean().item())
                            )
                    return _hook

                self._handles.append(lin_mod.register_forward_hook(_make_dn_hook(dn_key)))

    def _masked_flatten(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 3 and self._current_mask is not None:
            mask = self._current_mask.to(device=tensor.device, dtype=torch.bool)
            if mask.shape[:2] == tensor.shape[:2]:
                flat = tensor[mask]
            else:
                flat = tensor.reshape(-1, tensor.shape[-1])
        else:
            flat = tensor.reshape(-1, tensor.shape[-1])
        if flat.shape[0] > self.max_probe_tokens:
            stride = max(1, flat.shape[0] // self.max_probe_tokens)
            flat = flat[::stride][: self.max_probe_tokens]
        return flat

    def reset(self) -> None:
        self._hidden_buffers.clear()
        self._deltanet_norms.clear()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @torch.no_grad()
    def collect_from_batches(
        self,
        batches: Sequence[Dict[str, torch.Tensor]],
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        @brief Run read-only forward passes over tokenized batches and compute layerwise & mean RankMe telemetry.
        @param batches [IN] Sequence of dicts with 'input_ids' and optional 'attention_mask'.
        @param device [IN] Execution device; inferred from model parameters when omitted.
        @invariant Restores hook state and model training mode on exit.
        """
        if not self._handles:
            self.attach()
        self.reset()
        was_training = self.model.training
        self.model.eval()
        dev = device if device is not None else next(self.model.parameters()).device
        self._enabled = True
        try:
            for batch in batches:
                ids = batch["input_ids"].to(dev)
                mask = batch.get("attention_mask")
                mask_dev = mask.to(dev) if mask is not None else torch.ones_like(ids)
                self._current_mask = mask_dev
                self.model(input_ids=ids, attention_mask=mask_dev, use_cache=False)
        finally:
            self._enabled = False
            self._current_mask = None
            if was_training:
                self.model.train()

        per_layer: Dict[str, Dict[str, Any]] = {}
        for key, chunks in self._hidden_buffers.items():
            h = torch.cat(chunks, dim=0)
            st = compute_outlier_removed_rankme(
                h,
                z_threshold=self.outlier_z_threshold,
                rms_ratio_threshold=self.outlier_rms_ratio,
                max_tokens=self.max_probe_tokens,
            )
            per_layer[key] = {
                "num_tokens": st.num_tokens,
                "hidden_dim": st.hidden_dim,
                "raw_cov_erank": st.raw_cov_erank,
                "raw_rankme": st.raw_rankme,
                "centered_rankme": st.centered_rankme,
                "outlier_removed_rankme": st.outlier_removed_rankme,
                "outlier_removed_cov_erank": st.outlier_removed_cov_erank,
                "outlier_channel_count": st.outlier_channel_count,
                "outlier_channel_indices": st.outlier_channel_indices,
                "top1_cov_energy_ratio": st.top1_cov_energy_ratio,
                "post_filter_top1_cov_energy_ratio": st.post_filter_top1_cov_energy_ratio,
                "max_channel_rms_ratio": st.max_channel_rms_ratio,
                "mean_anisotropy": st.mean_anisotropy,
                "post_filter_anisotropy": st.post_filter_anisotropy,
            }

        keys = sorted(per_layer.keys(), key=lambda s: int(s.split("_")[1]))
        def _mean_field(field_name: str) -> float:
            vals = [float(per_layer[k][field_name]) for k in keys]
            return float(np.mean(vals)) if vals else 0.0

        dn_norms = [float(np.mean(v)) for v in self._deltanet_norms.values() if v]
        return {
            "arch_path": self.arch_path,
            "n_layers": self.n_layers,
            "probe_layers": list(self.probe_layers),
            "summary": {
                "raw_cov_erank": _mean_field("raw_cov_erank"),
                "raw_rankme": _mean_field("raw_rankme"),
                "centered_rankme": _mean_field("centered_rankme"),
                "outlier_removed_rankme": _mean_field("outlier_removed_rankme"),
                "outlier_removed_cov_erank": _mean_field("outlier_removed_cov_erank"),
                "outlier_channel_count_mean": _mean_field("outlier_channel_count"),
                "top1_cov_energy_ratio": _mean_field("top1_cov_energy_ratio"),
                "post_filter_top1_cov_energy_ratio": _mean_field("post_filter_top1_cov_energy_ratio"),
                "max_channel_rms_ratio": _mean_field("max_channel_rms_ratio"),
                "mean_anisotropy": _mean_field("mean_anisotropy"),
                "post_filter_anisotropy": _mean_field("post_filter_anisotropy"),
                "deltanet_mean_out_norm": float(np.mean(dn_norms)) if dn_norms else 0.0,
            },
            "per_layer": per_layer,
        }


# =============================================================================
# 5. Step-Level Bidirectional CUSUM & Gate 2A Circuit Breaker
# =============================================================================

@dataclass
class ChannelSpec:
    """Configuration for a single monitored telemetry channel."""

    name: str
    baseline_mean: float
    baseline_std: float
    direction: str = "up"  # "up", "down", or "both" (bidirectional)
    group: str = "drift"   # "geometry", "diversity", "scissors", "drift"
    hard_limit: Optional[float] = None  # optional absolute breach bound (in direction of harm)


class Gate2AState(Enum):
    HEALTHY = "HEALTHY"
    WARN_DAMPEN = "WARN_DAMPEN"
    CRIT_ROLLBACK = "CRIT_ROLLBACK"
    EXOGENOUS_REQUIRED = "EXOGENOUS_REQUIRED"


@dataclass
class StepCUSUMConfig:
    """Step-level bidirectional CUSUM thresholds calibrated for T >= 20 probes."""

    slack_k: float = 0.5
    warn_h: float = 3.5
    crit_h: float = 6.0
    min_std_floor: float = 1e-4
    multi_group_crit_count: int = 2


@dataclass
class StepCUSUMResult:
    """Output snapshot after ingesting one probe step."""

    step: int
    state: Gate2AState
    z_scores: Dict[str, float]
    cusum_pos: Dict[str, float]
    cusum_neg: Dict[str, float]
    cusum_max: Dict[str, float]
    warn_channels: List[str]
    crit_channels: List[str]
    hard_breaches: List[str]
    triggered_groups: List[str]


class BidirectionalStepCUSUM:
    """
    @brief Two-sided (bidirectional) CUSUM drift detector supporting step-level sliding probes.
    @invariant Tracks S_pos = max(0, S_pos + z - k) and S_neg = max(0, S_neg - z - k) per channel.
               Prevents blind spots from bidirectional rank inversion (e.g. duplicate_data RankMe spike).
    """

    def __init__(self, channels: Sequence[ChannelSpec], config: Optional[StepCUSUMConfig] = None):
        self.channels: Dict[str, ChannelSpec] = {c.name: c for c in channels}
        self.cfg = config or StepCUSUMConfig()
        self.s_pos: Dict[str, float] = {c.name: 0.0 for c in channels}
        self.s_neg: Dict[str, float] = {c.name: 0.0 for c in channels}
        self.history: List[StepCUSUMResult] = []

    def reset(self) -> None:
        for k in self.s_pos:
            self.s_pos[k] = 0.0
            self.s_neg[k] = 0.0
        self.history.clear()

    def update(self, step: int, observations: Dict[str, float]) -> StepCUSUMResult:
        """
        @brief Ingest one probe observation dict and update bidirectional CUSUM statistics.
        @param step [IN] Monotonic optimization step or probe index.
        @param observations [IN] Mapping of channel name -> observed scalar value.
        @invariant Missing channels are skipped without corrupting existing accumulators.
        """
        z_scores: Dict[str, float] = {}
        cusum_max: Dict[str, float] = {}
        warn_ch: List[str] = []
        crit_ch: List[str] = []
        hard_b: List[str] = []
        trig_groups = set()

        for name, spec in self.channels.items():
            if name not in observations or observations[name] is None or math.isnan(float(observations[name])):
                cusum_max[name] = max(self.s_pos[name], self.s_neg[name])
                continue

            val = float(observations[name])
            denom = max(float(spec.baseline_std), self.cfg.min_std_floor)
            z = (val - spec.baseline_mean) / denom
            z_scores[name] = z

            if spec.direction in ("up", "both"):
                self.s_pos[name] = max(0.0, self.s_pos[name] + z - self.cfg.slack_k)
            else:
                self.s_pos[name] = 0.0

            if spec.direction in ("down", "both"):
                self.s_neg[name] = max(0.0, self.s_neg[name] - z - self.cfg.slack_k)
            else:
                self.s_neg[name] = 0.0

            score = max(self.s_pos[name], self.s_neg[name])
            cusum_max[name] = score

            if score >= self.cfg.warn_h:
                warn_ch.append(name)
                trig_groups.add(spec.group)
            if score >= self.cfg.crit_h:
                crit_ch.append(name)
                trig_groups.add(spec.group)

            if spec.hard_limit is not None:
                breached = (
                    (spec.direction == "up" and val > spec.hard_limit)
                    or (spec.direction == "down" and val < spec.hard_limit)
                    or (spec.direction == "both" and abs(val - spec.baseline_mean) > spec.hard_limit)
                )
                if breached:
                    hard_b.append(f"hard:{name}")
                    trig_groups.add(spec.group)

        if hard_b or len(trig_groups) >= self.cfg.multi_group_crit_count and len(crit_ch) >= 2:
            state = Gate2AState.CRIT_ROLLBACK
        elif crit_ch or len(trig_groups) >= 2:
            state = Gate2AState.WARN_DAMPEN
        elif warn_ch:
            state = Gate2AState.WARN_DAMPEN
        else:
            state = Gate2AState.HEALTHY

        res = StepCUSUMResult(
            step=step,
            state=state,
            z_scores=z_scores,
            cusum_pos=dict(self.s_pos),
            cusum_neg=dict(self.s_neg),
            cusum_max=cusum_max,
            warn_channels=sorted(warn_ch),
            crit_channels=sorted(crit_ch),
            hard_breaches=sorted(hard_b),
            triggered_groups=sorted(trig_groups),
        )
        self.history.append(res)
        return res


def benchmark_step_vs_gen_cusum(
    n_trials: int = 5000,
    seed: int = 42,
    shift_sigma: float = 1.5,
    slack_k: float = 0.5,
) -> Dict[str, Any]:
    """
    @brief Monte Carlo verification of FPR and detection power for Gen-level (T=4) vs Step-level (T=24) bidirectional CUSUM.
    @param n_trials [IN] Number of independent null & shifted trajectories per horizon.
    @param seed [IN] Deterministic RNG seed.
    @param shift_sigma [IN] Drift magnitude in standard deviations after changepoint.
    @param slack_k [IN] CUSUM reference slack parameter k.
    @invariant Quantifies why step-level probing (T>=20) is mandatory for <=5% FPR with >=90% lead detection.
    """
    rng = np.random.default_rng(seed)
    results: Dict[str, Any] = {"shift_sigma": shift_sigma, "slack_k": slack_k, "n_trials": n_trials, "configs": []}

    # Evaluate Gen-level (T=4, shift starts at step 2 -> 2 steps to detect) vs
    # Step-level (T=24, 6 probes per gen, shift starts at probe 7 -> 6 probes = 1 gen lead window)
    scenarios = [
        {"name": "gen_level_T4_h3.0", "horizon": 4, "lead_window": 2, "h": 3.0},
        {"name": "gen_level_T4_h4.0", "horizon": 4, "lead_window": 2, "h": 4.0},
        {"name": "step_level_T24_h4.5", "horizon": 24, "lead_window": 6, "h": 4.5},
        {"name": "step_level_T24_h5.0", "horizon": 24, "lead_window": 6, "h": 5.0},
        {"name": "step_level_T24_h5.5", "horizon": 24, "lead_window": 6, "h": 5.5},
    ]

    for sc in scenarios:
        T = sc["horizon"]
        W = sc["lead_window"]
        h = sc["h"]

        # Null trajectories (stationary N(0, 1))
        z_null = rng.standard_normal((n_trials, T))
        sp = np.zeros(n_trials, dtype=np.float64)
        sn = np.zeros(n_trials, dtype=np.float64)
        fp = np.zeros(n_trials, dtype=bool)
        for t in range(T):
            sp = np.maximum(0.0, sp + z_null[:, t] - slack_k)
            sn = np.maximum(0.0, sn - z_null[:, t] - slack_k)
            fp |= (sp >= h) | (sn >= h)
        fpr = float(fp.mean())

        # Shifted trajectories (positive shift +shift_sigma for W steps)
        z_shift = rng.standard_normal((n_trials, W)) + shift_sigma
        sp = np.zeros(n_trials, dtype=np.float64)
        sn = np.zeros(n_trials, dtype=np.float64)
        first_hit = np.full(n_trials, W + 1, dtype=np.int32)
        for t in range(W):
            sp = np.maximum(0.0, sp + z_shift[:, t] - slack_k)
            sn = np.maximum(0.0, sn - z_shift[:, t] - slack_k)
            hit = ((sp >= h) | (sn >= h)) & (first_hit > W)
            first_hit[hit] = t + 1

        det_rate = float((first_hit <= W).mean())
        mean_delay = float(first_hit[first_hit <= W].mean()) if np.any(first_hit <= W) else float("nan")
        results["configs"].append(
            {
                "name": sc["name"],
                "horizon_T": T,
                "lead_window_probes": W,
                "threshold_h": h,
                "stationary_fpr": round(fpr, 4),
                "detect_within_1gen_power": round(det_rate, 4),
                "mean_detection_probes": round(mean_delay, 2) if not math.isnan(mean_delay) else None,
            }
        )
    return results


@torch.no_grad()
def compute_live_lora_norm_stats(model: nn.Module) -> Dict[str, float]:
    """
    @brief Compute exact in-memory LoRA Frobenius L2 norm and RankMe across all active PEFT adapters.
    @param model [IN] PyTorch / PEFT model containing `.lora_A.` and `.lora_B.` parameters.
    @invariant Read-only; uses factorized QR-SVD without materializing dense [d_out, d_in] matrices.
    """
    named = dict(model.named_parameters())
    frob2_total = 0.0
    rankmes: List[float] = []
    smaxs: List[float] = []
    # Retrieve scaling per module when PEFT metadata is exposed
    scaling_map: Dict[str, float] = {}
    for mod_name, mod in model.named_modules():
        sc = getattr(mod, "scaling", None)
        if isinstance(sc, dict) and "default" in sc:
            scaling_map[mod_name] = float(sc["default"])
        elif isinstance(sc, (int, float)):
            scaling_map[mod_name] = float(sc)

    for k, a in named.items():
        if ".lora_A." not in k:
            continue
        bk = k.replace(".lora_A.", ".lora_B.")
        if bk not in named:
            continue
        b = named[bk]
        mod_prefix = k.split(".lora_A.")[0]
        sc = scaling_map.get(mod_prefix, 1.0)
        spec = compute_lora_factor_spectrum(a, b, scaling=sc, module_name=mod_prefix)
        frob2_total += spec.frobenius_norm ** 2
        rankmes.append(spec.rankme)
        smaxs.append(spec.spectral_norm)

    return {
        "num_lora_modules": float(len(rankmes)),
        "lora_frob_l2_total": math.sqrt(max(frob2_total, 0.0)),
        "lora_rankme_mean": float(np.mean(rankmes)) if rankmes else 0.0,
        "lora_spec_mean": float(np.mean(smaxs)) if smaxs else 0.0,
    }


class DualTrackGate2ABreaker:
    """
    @brief Dual-track drift breaker separating initial domain adaptation from runaway collapse.
    @invariant Track 1 enforces hard absolute forgetting/KL limits vs Gen 0; Track 2 runs
               bidirectional CUSUM relative to the post-adaptation anchor (probe 1 / Gen 1)
               so a stable adapted plateau (cumulative) does not accumulate false-positive drift,
               while monotonic degradation (continual-new-only) triggers early CRIT_ROLLBACK.
    """

    def __init__(
        self,
        channel_templates: Sequence[ChannelSpec],
        config: Optional[StepCUSUMConfig] = None,
        adapt_anchor_steps: int = 1,
    ):
        self.templates = list(channel_templates)
        self.cfg = config or StepCUSUMConfig()
        self.adapt_anchor_steps = max(1, int(adapt_anchor_steps))
        self._warmup_obs: List[Dict[str, float]] = []
        self.detector: Optional[BidirectionalStepCUSUM] = None
        self.history: List[StepCUSUMResult] = []

    def update(self, step: int, observations: Dict[str, float]) -> StepCUSUMResult:
        """
        @brief Ingest one probe observation under dual-track (absolute guard + post-adapt trend CUSUM).
        @param step [IN] Probe or generation index (>= 1).
        @param observations [IN] Observed scalar telemetry values.
        @invariant Hard limits are checked on every step including the warmup/adaptation anchor step.
        """
        hard_b: List[str] = []
        trig_groups = set()
        for spec in self.templates:
            if spec.hard_limit is None or spec.name not in observations:
                continue
            val = float(observations[spec.name])
            breached = (
                (spec.direction == "up" and val > spec.hard_limit)
                or (spec.direction == "down" and val < spec.hard_limit)
                or (spec.direction == "both" and abs(val - spec.baseline_mean) > spec.hard_limit)
            )
            if breached:
                hard_b.append(f"hard:{spec.name}")
                trig_groups.add(spec.group)

        if self.detector is None:
            self._warmup_obs.append(dict(observations))
            if len(self._warmup_obs) >= self.adapt_anchor_steps:
                # Re-center trend baseline at post-adaptation plateau while preserving hard_limits vs Gen 0
                recentered: List[ChannelSpec] = []
                for spec in self.templates:
                    vals = [float(o[spec.name]) for o in self._warmup_obs if spec.name in o]
                    new_mean = float(np.mean(vals)) if vals else spec.baseline_mean
                    recentered.append(
                        ChannelSpec(
                            name=spec.name,
                            baseline_mean=new_mean,
                            baseline_std=spec.baseline_std,
                            direction=spec.direction,
                            group=spec.group,
                            hard_limit=spec.hard_limit,
                        )
                    )
                self.detector = BidirectionalStepCUSUM(recentered, self.cfg)
            state = Gate2AState.CRIT_ROLLBACK if hard_b else Gate2AState.HEALTHY
            res = StepCUSUMResult(
                step=step,
                state=state,
                z_scores={},
                cusum_pos={s.name: 0.0 for s in self.templates},
                cusum_neg={s.name: 0.0 for s in self.templates},
                cusum_max={s.name: 0.0 for s in self.templates},
                warn_channels=[],
                crit_channels=[],
                hard_breaches=sorted(hard_b),
                triggered_groups=sorted(trig_groups),
            )
            self.history.append(res)
            return res

        res = self.detector.update(step, observations)
        # Ensure absolute Gen-0 hard limits are preserved verbatim
        merged_hard = sorted(set(res.hard_breaches) | set(hard_b))
        if merged_hard and res.state != Gate2AState.CRIT_ROLLBACK:
            res = StepCUSUMResult(
                step=res.step,
                state=Gate2AState.CRIT_ROLLBACK,
                z_scores=res.z_scores,
                cusum_pos=res.cusum_pos,
                cusum_neg=res.cusum_neg,
                cusum_max=res.cusum_max,
                warn_channels=res.warn_channels,
                crit_channels=res.crit_channels,
                hard_breaches=merged_hard,
                triggered_groups=sorted(set(res.triggered_groups) | trig_groups),
            )
        self.history.append(res)
        return res


# =============================================================================
# V4.2 Geometric Telemetry Upgrades (Bright-Ren-Wang arXiv:2612.31315)
# - Quantitative Nonconcentration Index (QNI) sigma(W_m(r))
# - Multi-Scale TwoNN / GRIDE Intrinsic Dimension Estimator
# - Intra-Generation FWER-Calibrated Multi-Metric CUSUM
# =============================================================================

@dataclass
class QNIDiagnostics:
    """Quantitative Nonconcentration Index (QNI) summary for a set of high-dim directions."""

    num_vectors: int
    ambient_dim: int
    m_plane: int
    r_band: float
    numerical_rank: int
    effective_rank_vendi: float
    top_m_energy_fraction: float
    subspace_mass_sigma_wm_r: float


def compute_qni_diagnostics(
    vectors: np.ndarray | torch.Tensor,
    m_plane: int = 2,
    r_band: float = 0.25,
    rank_tol: float = 1e-6,
) -> QNIDiagnostics:
    """
    @brief Compute Quantitative Nonconcentration Index (QNI) detecting cone collapse missed by effective rank.
    @param vectors [IN] 2D array/tensor of shape [N, D] representing direction vectors (rows).
    @param m_plane [IN] Dimension of the principal subspace W_m used to measure cone concentration.
    @param r_band [IN] Euclidean distance threshold r around unit-sphere subspace W_m.
    @param rank_tol [IN] Eigenvalue tolerance for numerical rank count.
    @invariant Read-only on inputs; uses exact thin SVD O(min(N, D)^2 max(N, D)) when D > N.
    """
    if isinstance(vectors, torch.Tensor):
        v = vectors.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        v = np.asarray(vectors, dtype=np.float64)
    if v.ndim != 2 or v.shape[0] == 0 or v.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D vectors [N, D], got shape={v.shape}")

    n_vec, d_amb = int(v.shape[0]), int(v.shape[1])
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    if not np.any(valid):
        return QNIDiagnostics(n_vec, d_amb, m_plane, r_band, 0, 0.0, 0.0, 1.0)
    u = v[valid] / norms[valid]
    n_eff = int(u.shape[0])
    m_eff = min(int(m_plane), n_eff, d_amb)

    if n_eff > 2 * d_amb:
        # Exact symmetric Gram eigendecomposition is ~10x faster than N x D SVD when N >> D
        gram = (u.T @ u) / float(n_eff)
        ev_raw, evec_raw = np.linalg.eigh(gram)
        evals = np.maximum(ev_raw[::-1], 0.0)
        wm = evec_raw[:, ::-1][:, :m_eff]
    else:
        _, svals, vh = np.linalg.svd(u, full_matrices=False)
        evals = np.maximum((svals ** 2) / float(n_eff), 0.0)
        wm = vh[:m_eff, :].T
    total_e = float(evals.sum())
    if total_e <= 1e-15:
        return QNIDiagnostics(n_eff, d_amb, m_eff, r_band, 0, 0.0, 0.0, 1.0)

    p = evals / total_e
    p_pos = p[p > 1e-15]
    erank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    proj = (u @ wm) @ wm.T
    dists = np.linalg.norm(u - proj, axis=1)

    return QNIDiagnostics(
        num_vectors=n_eff,
        ambient_dim=d_amb,
        m_plane=m_eff,
        r_band=float(r_band),
        numerical_rank=int(np.sum(evals > rank_tol)),
        effective_rank_vendi=erank,
        top_m_energy_fraction=float(np.sum(evals[:m_eff]) / total_e),
        subspace_mass_sigma_wm_r=float(np.mean(dists <= r_band)),
    )


def estimate_gride_id(
    x: np.ndarray | torch.Tensor,
    n1: int = 1,
    n2: int = 2,
    max_points: int = 2048,
    seed: int = 42,
) -> float:
    """
    @brief Estimate intrinsic dimension via TwoNN (n1=1, n2=2) or multi-scale GRIDE (n1 < n2).
    @param x [IN] Point cloud [N, D] (hidden states or feature embeddings).
    @param n1 [IN] Shorter neighbor rank index (>= 1, excluding self at 0).
    @param n2 [IN] Longer neighbor rank index (> n1).
    @param max_points [IN] Deterministic subsample cap to bound O(N^2) pairwise distances.
    @invariant Read-only; returns NaN if insufficient non-degenerate neighbor ratios exist.
    """
    if isinstance(x, torch.Tensor):
        arr = x.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= n2 or n1 < 1 or n2 <= n1:
        return float("nan")
    if arr.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(arr.shape[0], size=max_points, replace=False)
        arr = arr[idx]

    sq = np.sum(arr ** 2, axis=1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (arr @ arr.T), 0.0)
    d_sorted = np.sort(np.sqrt(d2), axis=1)
    r1 = np.maximum(d_sorted[:, n1], 1e-12)
    r2 = np.maximum(d_sorted[:, n2], 1e-12)
    mu = r2 / r1
    mu = mu[np.isfinite(mu) & (mu > 1.0 + 1e-9)]
    if len(mu) < 4:
        return float("nan")
    if n1 == 1 and n2 == 2:
        return float(len(mu) / np.sum(np.log(mu)))

    ds = np.linspace(0.5, 150.0, 1500)
    log_mu = np.log(mu)[:, None]
    k = n2 - n1
    ll = np.sum(
        np.log(ds)[None, :]
        + (k - 1) * np.log(np.maximum(1.0 - np.exp(-log_mu * ds[None, :]), 1e-15))
        - n1 * log_mu * ds[None, :],
        axis=0,
    )
    return float(ds[int(np.argmax(ll))])


def calibrate_multi_metric_cusum_fwer(
    n_metrics: int = 6,
    n_steps: int = 16,
    k: float = 0.5,
    target_fwer: float = 0.05,
    n_mc: int = 30000,
    shift_sigma: float = 1.5,
    shift_steps: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """
    @brief Monte Carlo FWER calibration for joint multi-metric intra-generation CUSUM thresholds.
    @param n_metrics [IN] Number of simultaneously monitored telemetry channels.
    @param n_steps [IN] Horizon of intra-generation probe snapshots (e.g., 16 = 4 gens x 4/gen).
    @param k [IN] CUSUM reference slack parameter.
    @param target_fwer [IN] Desired family-wise false-positive error rate across the full horizon.
    @invariant Deterministic for fixed `seed`; also reports detection power under `shift_sigma`.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_mc, n_metrics, n_steps))
    s_acc = np.zeros((n_mc, n_metrics), dtype=np.float64)
    max_s = np.zeros(n_mc, dtype=np.float64)
    for t in range(n_steps):
        s_acc = np.maximum(0.0, s_acc + z[:, :, t] - k)
        max_s = np.maximum(max_s, s_acc.max(axis=1))
    h_cal = float(np.quantile(max_s, 1.0 - target_fwer))

    z_alt = rng.standard_normal((n_mc, n_metrics, shift_steps))
    z_alt[:, 0, :] += shift_sigma
    s_alt = np.zeros((n_mc, n_metrics), dtype=np.float64)
    alarm = np.zeros(n_mc, dtype=bool)
    for t in range(shift_steps):
        s_alt = np.maximum(0.0, s_alt + z_alt[:, :, t] - k)
        alarm |= s_alt.max(axis=1) > h_cal
    return {
        "n_metrics": float(n_metrics),
        "n_steps": float(n_steps),
        "k": float(k),
        "target_fwer": float(target_fwer),
        "h_calibrated": h_cal,
        "tpr_shift_window": float(alarm.mean()),
    }


def audit_lora_checkpoint_qni(
    adapter_dir: str | Path,
    m_plane: int = 2,
    r_band: float = 0.25,
) -> Dict[str, Any]:
    """
    @brief Read-only QNI geometric audit of real LoRA checkpoint factor directions (lora_A rows & lora_B cols).
    @param adapter_dir [IN] Directory containing adapter_model.safetensors / adapter_config.json.
    @param m_plane [IN] Principal subspace dimension m for cone-collapse measurement.
    @param r_band [IN] Sphere distance band radius r around W_m.
    @invariant Zero mutation to checkpoint files; aggregates global + per-module QNI statistics.
    """
    pairs, scaling, cfg = load_lora_adapter_pairs(adapter_dir)
    a_rows_qni: List[Tuple[int, str, QNIDiagnostics]] = []
    b_cols_qni: List[Tuple[int, str, QNIDiagnostics]] = []
    pooled_a_by_dim: Dict[int, List[np.ndarray]] = {}
    for prefix, (a, b) in pairs.items():
        layer_idx, group = _parse_lora_module_meta(prefix)
        a_np = a.detach().to(device="cpu", dtype=torch.float64).numpy()
        b_np = b.detach().to(device="cpu", dtype=torch.float64).numpy().T
        a_rows_qni.append((layer_idx, group, compute_qni_diagnostics(a_np, m_plane=m_plane, r_band=r_band)))
        b_cols_qni.append((layer_idx, group, compute_qni_diagnostics(b_np, m_plane=m_plane, r_band=r_band)))
        pooled_a_by_dim.setdefault(int(a_np.shape[1]), []).append(a_np)

    def _summ(items: List[Tuple[int, str, QNIDiagnostics]]) -> Dict[str, float]:
        if not items:
            return {"count": 0.0}
        er = np.array([q.effective_rank_vendi for _, _, q in items], dtype=np.float64)
        nr = np.array([q.numerical_rank for _, _, q in items], dtype=np.float64)
        tm = np.array([q.top_m_energy_fraction for _, _, q in items], dtype=np.float64)
        sm = np.array([q.subspace_mass_sigma_wm_r for _, _, q in items], dtype=np.float64)
        return {
            "count": float(len(items)),
            "numerical_rank_mean": round(float(nr.mean()), 4),
            "effective_rank_mean": round(float(er.mean()), 4),
            "top_m_energy_mean": round(float(tm.mean()), 4),
            "top_m_energy_max": round(float(tm.max()), 4),
            "sigma_wm_r_mean": round(float(sm.mean()), 4),
            "sigma_wm_r_max": round(float(sm.max()), 4),
        }

    dom_dim = max(pooled_a_by_dim.keys(), key=lambda d: sum(x.shape[0] for x in pooled_a_by_dim[d]))
    pooled_a_mat = np.concatenate(pooled_a_by_dim[dom_dim], axis=0)
    pooled_qni = compute_qni_diagnostics(pooled_a_mat, m_plane=m_plane, r_band=r_band)

    return {
        "adapter_dir": str(adapter_dir),
        "r": int(cfg.get("r", 0)),
        "scaling": float(scaling),
        "m_plane": int(m_plane),
        "r_band": float(r_band),
        "lora_A_per_module": _summ(a_rows_qni),
        "lora_B_per_module": _summ(b_cols_qni),
        "pooled_lora_A_dominant_dim": {
            "ambient_dim": int(dom_dim),
            "num_vectors": pooled_qni.num_vectors,
            "numerical_rank": pooled_qni.numerical_rank,
            "effective_rank_vendi": round(pooled_qni.effective_rank_vendi, 4),
            "top_m_energy_fraction": round(pooled_qni.top_m_energy_fraction, 4),
            "subspace_mass_sigma_wm_r": round(pooled_qni.subspace_mass_sigma_wm_r, 4),
        },
    }


def run_local_gate2a_unit_test() -> Dict[str, Any]:
    """
    @brief Deterministic CPU self-test for Gate 2A V4.2 QNI cone diagnostics, TwoNN/GRIDE ID, and FWER CUSUM.
    @invariant Verifies QNI flags full-rank cone collapse, GRIDE recovers 10D manifold, and FWER calibration converges.
    """
    rng = np.random.default_rng(2026)
    b_raw = np.zeros((1000, 64), dtype=np.float64)
    b_raw[:850, :2] = rng.standard_normal((850, 2))
    b_raw[:850, 2:] = 0.05 * rng.standard_normal((850, 62))
    b_raw[850:, :] = rng.standard_normal((150, 64))
    qni_cone = compute_qni_diagnostics(b_raw, m_plane=2, r_band=0.25)
    assert qni_cone.numerical_rank == 64
    assert qni_cone.top_m_energy_fraction > 0.65
    assert qni_cone.subspace_mass_sigma_wm_r > 0.20

    q16, _ = np.linalg.qr(rng.standard_normal((64, 16)))
    u16 = rng.standard_normal((1000, 16)) @ q16.T
    qni_iso = compute_qni_diagnostics(u16, m_plane=2, r_band=0.25)
    assert qni_iso.subspace_mass_sigma_wm_r < 0.02
    assert qni_iso.effective_rank_vendi > 14.5

    z10 = rng.standard_normal((400, 10))
    q10, _ = np.linalg.qr(rng.standard_normal((64, 10)))
    x64 = z10 @ q10.T
    id_twonn = estimate_gride_id(x64, n1=1, n2=2)
    id_gride = estimate_gride_id(x64, n1=2, n2=4)
    assert 7.0 <= id_twonn <= 13.0 and 7.0 <= id_gride <= 13.0

    cusum_cal = calibrate_multi_metric_cusum_fwer(n_metrics=6, n_steps=16, k=0.5, target_fwer=0.05, n_mc=20000, seed=42)
    assert 4.5 <= cusum_cal["h_calibrated"] <= 6.2

    return {
        "qni_cone": qni_cone.__dict__,
        "qni_iso16": qni_iso.__dict__,
        "twonn_10d": round(id_twonn, 3),
        "gride_2_4_10d": round(id_gride, 3),
        "cusum_fwer": cusum_cal,
    }


if __name__ == "__main__":
    out = run_local_gate2a_unit_test()
    print(
        f"[Gate 2A V4.2 Unit Test PASS] cone_rank={out['qni_cone']['numerical_rank']} "
        f"erank={out['qni_cone']['effective_rank_vendi']:.2f} "
        f"sigma_W2={out['qni_cone']['subspace_mass_sigma_wm_r']:.3f} (iso={out['qni_iso16']['subspace_mass_sigma_wm_r']:.3f}) | "
        f"TwoNN(10D)={out['twonn_10d']:.2f} GRIDE(2,4)={out['gride_2_4_10d']:.2f} | "
        f"FWER_h={out['cusum_fwer']['h_calibrated']:.3f}"
    )

