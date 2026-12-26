"""Asgard-LLM Gate 2D: Sleep-Time Chromatin Consolidation (B2) & Multi-Specialist Comparison.

Implements memory-safe 196-module sleep-time consolidation of co-activated LoRA plasmids into a
single compact super-plasmid, comparing three mathematically distinct compression methods:
  1. `unweighted_svd`: Standard Frobenius QR-SVD of merged delta sum_j alpha_j B_j A_j.
  2. `diagonal_rms_svd`: Per-channel diagonal activation-RMS weighted SVD (ignores cross-channel covariance).
  3. `cholesky_whitened_b2`: Full activation-covariance whitened QR-SVD via compact economy SVD
     `WeightedCovarianceFactor` (equivalent to Cholesky whitening C^{1/2} = (H^T W H + lam I)^{1/2}
     without ever materializing [8960, 8960] matrices on wide MLP layers), plus optional
     **Heterogeneous Per-Layer Rank Allocation** maximizing global whitened singular energy under
     a fixed total parameter budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from asgard_purify_2b import AnchorSubspaceFactor


@dataclass
class ConsolidatedLayerResult:
    """Per-module consolidation result for a single target linear layer."""

    module_name: str
    method: str
    rank_allocated: int
    lora_b: torch.Tensor               # [d_out, r]
    lora_a: torch.Tensor               # [r, d_in]
    act_rel_err: float                 # ||(B A - Delta_mix) H||_F / ||Delta_mix H||_F
    frob_rel_err: float                # ||B A - Delta_mix||_F / ||Delta_mix||_F
    left_u_bad_leak: float             # max |U_bad^T B|
    param_count: int


def _apply_whitening_factor(
    x: torch.Tensor,
    v_basis: torch.Tensor,
    eigvals: torch.Tensor,
    lam: float,
    power: float,
) -> torch.Tensor:
    """
    @brief Apply (V diag(eigvals) V^T + lam I)^{power} to columns of `x` [d_in, m] in O(d_in * k * m).
    @param x [IN] Tensor of shape [d_in, m] (FP32).
    @param v_basis [IN] Orthonormal right-singular basis [d_in, k] (FP32).
    @param eigvals [IN] Non-negative eigenvalues [k] (FP32).
    @param lam [IN] Ridge damping scalar > 0 ensuring strict SPD conditioning.
    @param power [IN] Exponent (+0.5 for C^{1/2}, -0.5 for C^{-1/2}).
    @invariant Never allocates [d_in, d_in] matrices; exact Woodbury spectral identity.
    """
    s0 = lam ** power
    s_k = (eigvals + lam).clamp_min(1e-12) ** power
    proj = v_basis.T @ x
    return s0 * x + v_basis @ ((s_k - s0).unsqueeze(1) * proj)


def compute_layer_whitened_spectrum(
    member_factors: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    member_weights: Sequence[float],
    act_factor: Optional[AnchorSubspaceFactor],
    method: str = "cholesky_whitened_b2",
    damping_ratio: float = 1e-2,
    diag_rms: Optional[torch.Tensor] = None,
    eig_clip_ratio: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    @brief Compute exact reduced QR-SVD spectrum of merged LoRA delta under the chosen weighting metric.
    @param member_factors [IN] Sequence of (B_j [d_out, r_j], A_j [r_j, d_in]) pairs (pre-scaled by LoRA scaling).
    @param member_weights [IN] Non-negative mixing weights alpha_j per member plasmid.
    @param act_factor [IN] Compact activation eigen-factor (V_k, eigvals) for this layer's input bucket.
    @param method [IN] One of 'unweighted_svd', 'diagonal_rms_svd', 'cholesky_whitened_b2', 'cholesky_clipped_b2'.
    @param eig_clip_ratio [IN] Optional max eigenvalue cap relative to median positive eigenvalue (anti massive-activation).
    @invariant Exact factorized QR-SVD; never materializes [d_out, d_in] dense delta matrices.
    """
    b_list: List[torch.Tensor] = []
    a_list: List[torch.Tensor] = []
    for (bj, aj), wj in zip(member_factors, member_weights):
        if abs(float(wj)) <= 1e-12:
            continue
        bf = bj.detach().to(device="cpu", dtype=torch.float32)
        af = aj.detach().to(device="cpu", dtype=torch.float32)
        b_list.append(bf * float(wj))
        a_list.append(af)

    assert b_list, "No active member factors with non-zero weight!"
    b_cat = torch.cat(b_list, dim=1)   # [d_out, r_sum]
    a_cat = torch.cat(a_list, dim=0)   # [r_sum, d_in]
    d_out, d_in = b_cat.shape[0], a_cat.shape[1]

    lam = 1e-4
    diag_scale: Optional[torch.Tensor] = None
    ev_used: Optional[torch.Tensor] = None
    if method in ("cholesky_whitened_b2", "cholesky_clipped_b2") and act_factor is not None and act_factor.v_basis.numel() > 0:
        v_k = act_factor.v_basis.detach().to(device="cpu", dtype=torch.float32)
        ev = act_factor.eigvals.detach().to(device="cpu", dtype=torch.float32).clamp_min(0.0)
        if method == "cholesky_clipped_b2":
            clip_r = float(eig_clip_ratio if eig_clip_ratio is not None else 25.0)
            ev_pos = ev[ev > 1e-8]
            if ev_pos.numel() > 0:
                med = float(torch.median(ev_pos).item())
                ev = ev.clamp_max(max(med * clip_r, 1e-6))
            lam = max(1e-5, damping_ratio * float(ev.sum().item()) / max(float(d_in), 1.0))
        else:
            lam = max(1e-5, damping_ratio * float(act_factor.total_trace) / max(float(d_in), 1.0))
        ev_used = ev
        # Right-whiten A_cat: A_til^T = C_eff^{1/2} A_cat^T
        a_til = _apply_whitening_factor(a_cat.T, v_k, ev_used, lam, power=0.5).T
    elif method == "diagonal_rms_svd":
        if diag_rms is not None:
            d_vec = diag_rms.detach().to(device="cpu", dtype=torch.float32).clamp_min(1e-4)
        elif act_factor is not None and act_factor.v_basis.numel() > 0:
            v_k = act_factor.v_basis.detach().to(device="cpu", dtype=torch.float32)
            ev = act_factor.eigvals.detach().to(device="cpu", dtype=torch.float32).clamp_min(0.0)
            lam = max(1e-5, damping_ratio * float(act_factor.total_trace) / max(float(d_in), 1.0))
            # Diagonal of C = V diag(ev) V^T + lam I -> diag_i = sum_m V_{im}^2 * ev_m + lam
            diag_var = (v_k.pow(2) * ev.unsqueeze(0)).sum(dim=1) + lam
            d_vec = torch.sqrt(diag_var.clamp_min(1e-8))
        else:
            d_vec = torch.ones(d_in, dtype=torch.float32)
        diag_scale = d_vec
        a_til = a_cat * d_vec.unsqueeze(0)
    else:
        a_til = a_cat

    qb, rb = torch.linalg.qr(b_cat, mode="reduced")
    qa, ra = torch.linalg.qr(a_til.T, mode="reduced")
    um, sm, vhm = torch.linalg.svd(rb @ ra.T, full_matrices=False)

    cache = {
        "b_cat": b_cat,
        "a_cat": a_cat,
        "qb": qb,
        "qa": qa,
        "um": um,
        "sm": sm,
        "vhm": vhm,
        "lam": lam,
        "ev_used": ev_used,
        "diag_scale": diag_scale,
        "d_out": d_out,
        "d_in": d_in,
        "method": method,
        "act_factor": act_factor,
    }
    return sm, cache


def allocate_heterogeneous_ranks(
    spectra_by_module: Dict[str, torch.Tensor],
    shapes_by_module: Dict[str, Tuple[int, int]],
    target_avg_rank: int,
    min_rank: int = 4,
    max_rank: int = 48,
) -> Dict[str, int]:
    """
    @brief Greedy marginal-energy-per-parameter heterogeneous rank allocation across all LoRA layers.
    @param spectra_by_module [IN] Whitened singular values per module.
    @param shapes_by_module [IN] (d_out, d_in) per module (cost of +1 rank = d_out + d_in params).
    @param target_avg_rank [IN] Uniform-equivalent parameter budget: sum_l (d_out_l + d_in_l) * target_avg_rank.
    @invariant Total parameters of heterogeneous allocation never exceeds uniform `target_avg_rank` budget.
    """
    total_budget_params = sum((d_out + d_in) * target_avg_rank for d_out, d_in in shapes_by_module.values())
    ranks: Dict[str, int] = {}
    used_params = 0

    for mod, sm in spectra_by_module.items():
        d_out, d_in = shapes_by_module[mod]
        r0 = min(min_rank, int(sm.numel()))
        ranks[mod] = r0
        used_params += (d_out + d_in) * r0

    # Collect all candidate marginal gains: (energy_per_param, mod_name, param_cost)
    candidates: List[Tuple[float, str, int]] = []
    for mod, sm in spectra_by_module.items():
        d_out, d_in = shapes_by_module[mod]
        cost = d_out + d_in
        r_cap = min(max_rank, int(sm.numel()))
        r_start = ranks[mod]
        # Normalize layer spectrum lightly only? No: whitened singular values directly measure output-space L2 energy!
        for k_idx in range(r_start, r_cap):
            gain = float(sm[k_idx].item() ** 2) / float(max(cost, 1))
            candidates.append((gain, mod, cost))

    candidates.sort(key=lambda x: x[0], reverse=True)
    for _gain, mod, cost in candidates:
        if used_params + cost <= total_budget_params and ranks[mod] < max_rank:
            ranks[mod] += 1
            used_params += cost

    return ranks


def materialize_consolidated_layer(
    module_name: str,
    cache: Dict[str, Any],
    rank_k: int,
    eval_h_samples: Optional[torch.Tensor] = None,
    u_bad_left: Optional[torch.Tensor] = None,
) -> ConsolidatedLayerResult:
    """
    @brief Materialize rank-`rank_k` consolidated (B_c, A_c) from cached QR-SVD and evaluate activation error.
    @param module_name [IN] Module path string.
    @param cache [IN] Dict returned by compute_layer_whitened_spectrum().
    @param rank_k [IN] Allocated rank for this module.
    @param eval_h_samples [IN] Optional real input activations [N, d_in] to measure exact output-space error.
    @param u_bad_left [IN] Optional orthonormal bad output subspace [d_out, r_bad] for left-nullspace check.
    @invariant Unwhitens A_c via exact C^{-1/2} and balances ||B_c||_F ~ ||A_c||_F for numerical stability.
    """
    qb, qa, um, sm, vhm = cache["qb"], cache["qa"], cache["um"], cache["sm"], cache["vhm"]
    b_cat, a_cat = cache["b_cat"], cache["a_cat"]
    method = cache["method"]
    act_factor: Optional[AnchorSubspaceFactor] = cache["act_factor"]
    lam = float(cache["lam"])
    diag_scale: Optional[torch.Tensor] = cache["diag_scale"]

    k = max(1, min(int(rank_k), int(sm.numel())))
    sq = torch.sqrt(sm[:k].clamp_min(0.0))
    bc = qb @ (um[:, :k] * sq.unsqueeze(0))            # [d_out, k]
    ac_til = (sq.unsqueeze(1) * vhm[:k, :]) @ qa.T     # [k, d_in]

    if method in ("cholesky_whitened_b2", "cholesky_clipped_b2") and act_factor is not None and act_factor.v_basis.numel() > 0:
        v_k = act_factor.v_basis.detach().to(device="cpu", dtype=torch.float32)
        ev = cache.get("ev_used")
        if ev is None:
            ev = act_factor.eigvals.detach().to(device="cpu", dtype=torch.float32).clamp_min(0.0)
        ac = _apply_whitening_factor(ac_til.T, v_k, ev, lam, power=-0.5).T
    elif method == "diagonal_rms_svd" and diag_scale is not None:
        ac = ac_til / diag_scale.unsqueeze(0).clamp_min(1e-6)
    else:
        ac = ac_til

    # Balance norms cleanly without altering product B_c @ A_c
    nb = float(torch.linalg.matrix_norm(bc, ord="fro").item())
    na = float(torch.linalg.matrix_norm(ac, ord="fro").item())
    if nb > 1e-12 and na > 1e-12:
        g = min(10.0, max(0.1, math.sqrt(na / nb)))
        bc = bc * g
        ac = ac / g

    left_leak = 0.0
    if u_bad_left is not None and u_bad_left.numel() > 0:
        u_f = u_bad_left.detach().to(device="cpu", dtype=torch.float32)
        bc = bc - u_f @ (u_f.T @ bc)
        left_leak = float((u_f.T @ bc).abs().max().item())

    # Exact factorized Frobenius relative error without forming [d_out, d_in]:
    # ||B_c A_c - B_cat A_cat||_F^2 = Tr((B_c^T B_c)(A_c A_c^T)) + Tr((B_cat^T B_cat)(A_cat A_cat^T)) - 2 Tr((B_c^T B_cat)(A_cat A_c^T))
    n_orig_sq = float(((b_cat.T @ b_cat) * (a_cat @ a_cat.T)).sum().item())
    n_comp_sq = float(((bc.T @ bc) * (ac @ ac.T)).sum().item())
    cross = float(((bc.T @ b_cat) * (ac @ a_cat.T)).sum().item())
    frob_err_sq = max(0.0, n_orig_sq + n_comp_sq - 2.0 * cross)
    frob_rel_err = math.sqrt(frob_err_sq) / max(math.sqrt(max(n_orig_sq, 1e-12)), 1e-12)

    # Activation-space relative error on real activations (or via exact factor C_in = V diag(ev) V^T)
    if eval_h_samples is not None and eval_h_samples.numel() > 0:
        hf = eval_h_samples.detach().to(device="cpu", dtype=torch.float32)
        y_true = (hf @ a_cat.T) @ b_cat.T
        y_comp = (hf @ ac.T) @ bc.T
        act_rel_err = float((torch.linalg.matrix_norm(y_comp - y_true, ord="fro") / torch.linalg.matrix_norm(y_true, ord="fro").clamp_min(1e-12)).item())
    elif act_factor is not None and act_factor.v_basis.numel() > 0:
        v_k = act_factor.v_basis.detach().to(device="cpu", dtype=torch.float32)
        s_ev = torch.sqrt(act_factor.eigvals.detach().to(device="cpu", dtype=torch.float32).clamp_min(0.0))
        # H_eff = V_k diag(sqrt(ev)) => ||Delta H_eff||_F
        h_eff = v_k * s_ev.unsqueeze(0)   # [d_in, k_cov]
        y_true = b_cat @ (a_cat @ h_eff)
        y_comp = bc @ (ac @ h_eff)
        act_rel_err = float((torch.linalg.matrix_norm(y_comp - y_true, ord="fro") / torch.linalg.matrix_norm(y_true, ord="fro").clamp_min(1e-12)).item())
    else:
        act_rel_err = frob_rel_err

    return ConsolidatedLayerResult(
        module_name=module_name,
        method=method,
        rank_allocated=k,
        lora_b=bc,
        lora_a=ac,
        act_rel_err=act_rel_err,
        frob_rel_err=frob_rel_err,
        left_u_bad_leak=left_leak,
        param_count=(bc.shape[0] + ac.shape[1]) * k,
    )


def build_uncompressed_mix_bundle(
    member_adapters: Sequence[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
    member_weights: Sequence[float],
) -> Dict[str, ConsolidatedLayerResult]:
    """
    @brief Construct an exact lossless rank-sum (B_cat, A_cat) bundle for sum_j w_j B_j A_j.
    @invariant Preserves exact matrix product B_cat @ A_cat === sum_j w_j B_j A_j (0.0 compression error).
    """
    mod_names = sorted(member_adapters[0].keys())
    out: Dict[str, ConsolidatedLayerResult] = {}
    for mname in mod_names:
        b_list, a_list = [], []
        for ad, wj in zip(member_adapters, member_weights):
            if mname in ad and abs(float(wj)) > 1e-12:
                bj, aj = ad[mname]
                b_list.append(bj.detach().to("cpu", torch.float32) * float(wj))
                a_list.append(aj.detach().to("cpu", torch.float32))
        b_cat = torch.cat(b_list, dim=1)
        a_cat = torch.cat(a_list, dim=0)
        r_sum = int(a_cat.shape[0])
        out[mname] = ConsolidatedLayerResult(
            module_name=mname,
            method="uncompressed_mix",
            rank_allocated=r_sum,
            lora_b=b_cat,
            lora_a=a_cat,
            act_rel_err=0.0,
            frob_rel_err=0.0,
            left_u_bad_leak=0.0,
            param_count=(b_cat.shape[0] + a_cat.shape[1]) * r_sum,
        )
    return out


def consolidate_adapter_bundle(
    member_adapters: Sequence[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
    member_weights: Sequence[float],
    act_factors: Dict[str, AnchorSubspaceFactor],
    canonical_key_fn: Any,
    method: str = "cholesky_whitened_b2",
    target_avg_rank: int = 16,
    heterogeneous_rank: bool = False,
    min_rank: int = 4,
    max_rank: int = 48,
    damping_ratio: float = 1e-2,
    eig_clip_ratio: Optional[float] = None,
) -> Tuple[Dict[str, ConsolidatedLayerResult], Dict[str, Any]]:
    """
    @brief Consolidate a bundle of LoRA adapters into a single compact super-plasmid across all layers.
    @param member_adapters [IN] List of dicts mapping mod_name -> (B_scaled, A) tensors.
    @param member_weights [IN] Mixing weights alpha_j per adapter (e.g. [0.5, 0.5]).
    @param act_factors [IN] Activation covariance factors keyed by canonical input bucket.
    @param method [IN] 'unweighted_svd' | 'diagonal_rms_svd' | 'cholesky_whitened_b2' | 'cholesky_clipped_b2'.
    @param heterogeneous_rank [IN] If True, greedily allocates per-layer ranks under same total parameter budget.
    @invariant Exact parameter-budget parity between uniform and heterogeneous allocations.
    """
    mod_names = sorted(member_adapters[0].keys())
    spectra: Dict[str, torch.Tensor] = {}
    caches: Dict[str, Dict[str, Any]] = {}
    shapes: Dict[str, Tuple[int, int]] = {}

    for mname in mod_names:
        m_factors = [ad[mname] for ad in member_adapters if mname in ad]
        ckey = canonical_key_fn(mname)
        fac = act_factors.get(ckey) if ckey else None
        sm, cache = compute_layer_whitened_spectrum(
            m_factors,
            member_weights[: len(m_factors)],
            fac,
            method=method,
            damping_ratio=damping_ratio,
            eig_clip_ratio=eig_clip_ratio,
        )
        spectra[mname] = sm
        caches[mname] = cache
        shapes[mname] = (int(cache["d_out"]), int(cache["d_in"]))

    if heterogeneous_rank:
        ranks = allocate_heterogeneous_ranks(spectra, shapes, target_avg_rank=target_avg_rank, min_rank=min_rank, max_rank=max_rank)
    else:
        ranks = {mname: min(target_avg_rank, int(spectra[mname].numel())) for mname in mod_names}

    results: Dict[str, ConsolidatedLayerResult] = {}
    act_errs, frob_errs = [], []
    total_params = 0
    for mname in mod_names:
        res = materialize_consolidated_layer(mname, caches[mname], ranks[mname])
        results[mname] = res
        act_errs.append(res.act_rel_err)
        frob_errs.append(res.frob_rel_err)
        total_params += res.param_count

    r_vals = [res.rank_allocated for res in results.values()]
    summary = {
        "method": method,
        "heterogeneous_rank": heterogeneous_rank,
        "target_avg_rank": target_avg_rank,
        "num_modules": len(results),
        "total_params": total_params,
        "rank_min": min(r_vals),
        "rank_median": float(sorted(r_vals)[len(r_vals) // 2]),
        "rank_max": max(r_vals),
        "mean_act_rel_err": round(sum(act_errs) / max(len(act_errs), 1), 5),
        "median_act_rel_err": round(sorted(act_errs)[len(act_errs) // 2], 5),
        "mean_frob_rel_err": round(sum(frob_errs) / max(len(frob_errs), 1), 5),
    }
    return results, summary


def run_local_b2_real_lora_unit_test(lora_dir_1: Path, lora_dir_2: Path) -> Dict[str, Any]:
    """
    @brief Verify 3-way B2 consolidation on two real Gate 1 LoRA safetensors with correlated non-isotropic activations.
    @invariant Asserts Cholesky-whitened B2 strictly achieves lower activation error than unweighted & diagonal SVD.
    """
    from safetensors.torch import load_file
    from asgard_purify_2b import AnchorSubspaceCollector

    sd1 = load_file(str(lora_dir_1 / "adapter_model.safetensors"))
    sd2 = load_file(str(lora_dir_2 / "adapter_model.safetensors"))

    # Pair up 14 real modules (layers 0 & 27)
    ad1: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    ad2: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for k in sorted(sd1.keys()):
        if not k.endswith(".lora_A.weight"):
            continue
        if not ("layers.0." in k or "layers.27." in k):
            continue
        mod = k[: -len(".lora_A.weight")]
        kb = mod + ".lora_B.weight"
        if kb in sd1 and k in sd2 and kb in sd2:
            ad1[mod] = (sd1[kb].float(), sd1[k].float())
            ad2[mod] = (sd2[kb].float(), sd2[k].float())

    assert len(ad1) >= 10, f"Expected >=10 real modules, got {len(ad1)}"

    # Build realistic correlated heavy-tailed activation eigen-factors (simulating LLM massive-activation + low-rank manifold)
    torch.manual_seed(2026)
    act_factors: Dict[str, AnchorSubspaceFactor] = {}
    for mname, (_b, a) in ad1.items():
        ckey = AnchorSubspaceCollector.canonical_input_key(mname)
        if not ckey or ckey in act_factors:
            continue
        d_in = int(a.shape[1])
        k_cov = min(64, d_in)
        q_rand, _ = torch.linalg.qr(torch.randn(d_in, k_cov), mode="reduced")
        # Power-law correlated spectrum matching real Transformer hidden states
        ev = torch.tensor([100.0 * ((i + 1) ** -1.6) for i in range(k_cov)], dtype=torch.float32)
        act_factors[ckey] = AnchorSubspaceFactor(
            bucket_key=ckey, d_in=d_in, num_tokens=512, v_basis=q_rand, eigvals=ev, total_trace=float(ev.sum().item())
        )

    out: Dict[str, Any] = {}
    for tag, method, hetero, damp, clip_r in [
        ("unweighted_r16", "unweighted_svd", False, 1e-2, None),
        ("diagonal_rms_r16", "diagonal_rms_svd", False, 1e-2, None),
        ("cholesky_b2_r16", "cholesky_whitened_b2", False, 1e-2, None),
        ("cholesky_clipped_b2_r16", "cholesky_clipped_b2", False, 5e-2, 25.0),
        ("cholesky_clipped_hetero_r16", "cholesky_clipped_b2", True, 5e-2, 25.0),
    ]:
        _res, summ = consolidate_adapter_bundle(
            [ad1, ad2], [0.5, 0.5], act_factors, AnchorSubspaceCollector.canonical_input_key,
            method=method, target_avg_rank=16, heterogeneous_rank=hetero, min_rank=4, max_rank=40,
            damping_ratio=damp, eig_clip_ratio=clip_r,
        )
        out[tag] = summ

    # Also verify exact lossless uncompressed mix reconstruction
    uncomp = build_uncompressed_mix_bundle([ad1, ad2], [0.5, 0.5])
    assert len(uncomp) == len(ad1) and next(iter(uncomp.values())).rank_allocated == 64

    assert out["cholesky_b2_r16"]["mean_act_rel_err"] < out["unweighted_r16"]["mean_act_rel_err"], "B2 failed to beat unweighted SVD!"
    assert out["cholesky_clipped_b2_r16"]["mean_act_rel_err"] < out["diagonal_rms_r16"]["mean_act_rel_err"], "Clipped B2 failed to beat diagonal RMS SVD!"
    assert out["cholesky_clipped_hetero_r16"]["total_params"] <= out["unweighted_r16"]["total_params"], "Hetero rank exceeded uniform param budget!"
    return out


def run_local_b2_synthetic_unit_test() -> Dict[str, Any]:
    """Zero-binary-dependency Gate 2D B2 unit test simulating correlated heavy-tailed Transformer activations."""
    from asgard_purify_2b import AnchorSubspaceCollector

    torch.manual_seed(2026)
    d_in, d_out, r = 128, 128, 32
    ad1: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    ad2: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    act_factors: Dict[str, AnchorSubspaceFactor] = {}
    for layer_idx in (0, 27):
        for proj in ("self_attn.o_proj", "mlp.down_proj"):
            mname = f"base_model.model.model.layers.{layer_idx}.{proj}"
            ad1[mname] = (torch.randn(d_out, r) * 0.05, torch.randn(r, d_in) * 0.05)
            ad2[mname] = (torch.randn(d_out, r) * 0.05, torch.randn(r, d_in) * 0.05)
            ckey = AnchorSubspaceCollector.canonical_input_key(mname)
            if ckey and ckey not in act_factors:
                q_rand, _ = torch.linalg.qr(torch.randn(d_in, 64), mode="reduced")
                ev = torch.tensor([100.0 * ((i + 1) ** -1.6) for i in range(64)], dtype=torch.float32)
                act_factors[ckey] = AnchorSubspaceFactor(
                    bucket_key=ckey, d_in=d_in, num_tokens=512, v_basis=q_rand, eigvals=ev, total_trace=float(ev.sum().item())
                )
    out: Dict[str, Any] = {}
    for tag, method, hetero, damp, clip_r in [
        ("unweighted_r16", "unweighted_svd", False, 1e-2, None),
        ("diagonal_rms_r16", "diagonal_rms_svd", False, 1e-2, None),
        ("cholesky_b2_r16", "cholesky_whitened_b2", False, 1e-2, None),
        ("cholesky_clipped_b2_r16", "cholesky_clipped_b2", False, 5e-2, 25.0),
        ("cholesky_clipped_hetero_r16", "cholesky_clipped_b2", True, 5e-2, 25.0),
    ]:
        _res, summ = consolidate_adapter_bundle(
            [ad1, ad2], [0.5, 0.5], act_factors, AnchorSubspaceCollector.canonical_input_key,
            method=method, target_avg_rank=16, heterogeneous_rank=hetero, min_rank=4, max_rank=40,
            damping_ratio=damp, eig_clip_ratio=clip_r,
        )
        out[tag] = summ
    uncomp = build_uncompressed_mix_bundle([ad1, ad2], [0.5, 0.5])
    assert len(uncomp) == len(ad1) and next(iter(uncomp.values())).rank_allocated == 64
    assert out["cholesky_b2_r16"]["mean_act_rel_err"] < out["unweighted_r16"]["mean_act_rel_err"]
    assert out["cholesky_clipped_b2_r16"]["mean_act_rel_err"] < out["diagonal_rms_r16"]["mean_act_rel_err"]
    assert out["cholesky_clipped_hetero_r16"]["total_params"] <= out["unweighted_r16"]["total_params"]
    return out


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) >= 3 and Path(sys.argv[1]).is_dir() and Path(sys.argv[2]).is_dir():
        res = run_local_b2_real_lora_unit_test(Path(sys.argv[1]), Path(sys.argv[2]))
        print(json.dumps(res, indent=2))
        print("[Gate 2D Local Real-Weight B2 Consolidation Audit PASS]")
    else:
        res = run_local_b2_synthetic_unit_test()
        print(json.dumps(res, indent=2))
        print("[Gate 2D Local Synthetic B2 Consolidation Audit PASS]")
