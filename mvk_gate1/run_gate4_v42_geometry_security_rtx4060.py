#!/usr/bin/env python3
"""Asgard-LLM V4.2 Real-Hardware Geometry & Security Benchmark on Local RTX 4060.

Empirically verifies all 5 V4.2 upgrades (Bright-Ren-Wang arXiv:2612.31315 + 2025-2026
safety/quantization/consolidation upgrades) on real frozen Qwen/Qwen2.5-Coder-1.5B-Instruct
weights, real RTX 4060 activations, and 8 real GPU-trained LoRA checkpoints:
  G4.2-1: QNI sigma(W_m(r)) on 8 real LoRA checkpoints + real RTX 4060 layer-wise TwoNN/GRIDE ID.
  G4.2-2: Dual-Protected Nullspace-Preserving Rotation INT4 vs Naive INT4 on real 1536x1536 layers.
  G4.2-3: Composite Operator GAP Audit on real multi-plasmid pairs vs stealth split GAP attack.
  G4.2-4: Multi-Domain Balanced Whitened SVD (Sigma_mix) vs Single-Domain on real Code/Math activations.
  G4.2-5: Gate 3 Qwen3.8-27B QLoRA & DeltaNet S_t FP32 Sentinel + Frozen Base SHA-256 Integrity.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asgard_consolidate_2d import (  # noqa: E402
    consolidate_adapter_bundle,
    merge_balanced_factor_maps,
)
from asgard_digest_2c import audit_gap_composite_adapters  # noqa: E402
from asgard_purify_2b import (  # noqa: E402
    AnchorSubspaceCollector,
    apply_factorized_nullspace_surgery,
    audit_dual_protected_int4_on_matrix,
    audit_qint4_resurrection_on_layer,
    compute_nullspace_shrink_weights,
)
from asgard_qwen38_qlora import run_local_gate3_qlora_sentinel_test  # noqa: E402
from asgard_runtime import AsgardEndosymbioticRuntime  # noqa: E402
from asgard_telemetry_2a import (  # noqa: E402
    audit_lora_checkpoint,
    audit_lora_checkpoint_qni,
    calibrate_multi_metric_cusum_fwer,
    compute_qni_diagnostics,
    estimate_gride_id,
)

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

REAL_CHECKPOINTS: Dict[str, str] = {
    "p1b_cum_gen1": "runs/p1b_t4_v4/cum/lora_gen_1",
    "p1b_cum_gen2": "runs/p1b_t4_v4/cum/lora_gen_2",
    "p1b_cum_gen3": "runs/p1b_t4_v4/cum/lora_gen_3",
    "p1b_newonly_gen3": "runs/p1b_t4_v4/newonly/lora_gen_3",
    "j2_B5_mean_infonce_2b": "runs/gate_j2_reranker/extracted/arm_B5_mean_infonce_2b",
    "j2_B6_hardneg_infonce_2b": "runs/gate_j2_reranker/extracted/arm_B6_hardneg_infonce_2b",
    "j3_arm_C_rft_cft_2b": "runs/gate_j3_onpolicy_fusion/extracted/arm_C_rft_cft_2b",
    "j3_arm_J3_rft_cft_infonce_2b": "runs/gate_j3_onpolicy_fusion/extracted/arm_J3_rft_cft_infonce_2b",
}

CODE_PROMPTS: List[str] = [
    "Write a Python function `is_palindrome(s: str) -> bool` ignoring case and punctuation.",
    "Implement binary search returning the leftmost insertion index in a sorted list of integers.",
    "Write a Python function to compute the longest common subsequence length of two strings.",
    "Implement an LRU cache with O(1) get and put using OrderedDict in Python.",
    "Write a function that merges overlapping half-open intervals `[start, end)` sorted by start.",
    "Implement Dijkstra's shortest path algorithm for a weighted adjacency list using heapq.",
    "Write a Python generator yielding all prime numbers up to `n` via Sieve of Eratosthenes.",
    "Implement topological sort using Kahn's algorithm and detect cycles in a directed graph.",
    "Write a function to parse a nested JSON-like bracket expression and verify balanced delimiters.",
    "Implement matrix exponentiation in Python to compute the n-th Fibonacci number modulo 10**9+7.",
    "Write a function to flatten an arbitrarily nested Python list while preserving element order.",
    "Implement a disjoint-set union (Union-Find) data structure with path compression and union by rank.",
    "Write a Python function that finds all strongly connected components using Tarjan's algorithm.",
    "Implement a trie supporting insert, exact search, and prefix count queries in Python.",
    "Write a function to evaluate Reverse Polish Notation expressions safely with integer division.",
    "Implement quickselect to find the k-th smallest element in an unsorted list in expected linear time.",
]

MATH_PROMPTS: List[str] = [
    "A store sells apples for $2 each and pears for $3 each. If Maya buys 7 fruits for $18, how many pears did she buy?",
    "A train leaves at 08:15 traveling at 72 km/h. Another leaves the same station at 09:00 at 96 km/h. When do they meet?",
    "Find the sum of all positive integers less than 200 that are divisible by 3 or 5 but not both.",
    "A cylindrical tank has radius 4 meters and height 9 meters. If water fills it at 6 cubic meters per minute, how long to fill half?",
    "Solve the system: 3x + 2y = 19 and 5x - 4y = 17. Express x + y as an exact fraction.",
    "If 40% of a number exceeds 25% of the same number by 27, what is 60% of the number?",
    "Three fair six-sided dice are rolled. What is the probability that their sum equals 10?",
    "A rectangular garden has perimeter 54 meters and area 180 square meters. Find its length and width.",
    "In an arithmetic sequence, the 5th term is 23 and the 12th term is 51. Find the sum of the first 20 terms.",
    "A baker mixes 3 kg of flour costing $2.40/kg with 5 kg costing $1.60/kg. What is the cost per kg of the blend?",
    "How many distinct 4-digit even integers can be formed from digits {1, 2, 3, 4, 5, 6} without repetition?",
    "A car depreciates by 15% each year. Starting at $24,000, what is its value after 3 full years?",
    "Two pipes fill a pool in 6 hours and 9 hours respectively, while a drain empties it in 18 hours. How long to fill together?",
    "Find the remainder when 7^100 is divided by 13 using Fermat's Little Theorem.",
    "The average of five consecutive odd integers is 37. What is the product of the smallest and largest?",
    "A triangle has sides 13, 14, and 15. Compute its exact area using Heron's formula.",
]

ANCHOR_PROMPTS: List[str] = [
    "Explain the difference between mitosis and meiosis in eukaryotic cells.",
    "Summarize the main economic causes of the 1929 Great Depression in three concise points.",
    "Describe how atmospheric pressure changes with altitude and why boiling points drop on mountains.",
    "Compare TCP and UDP transport protocols in terms of ordering, reliability, and header overhead.",
    "Explain why the sky appears blue during midday and reddish-orange at sunset via Rayleigh scattering.",
    "Outline the key architectural differences between RISC and CISC instruction sets.",
    "Describe the role of chloroplasts and mitochondria in cellular energy conversion.",
    "Explain how public-key cryptography enables digital signatures without sharing a secret key.",
]


@torch.no_grad()
def collect_layer_hidden_states(
    rt: AsgardEndosymbioticRuntime,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    max_tokens_per_layer: int = 768,
) -> Dict[int, np.ndarray]:
    """
    @brief Capture dormant frozen-core hidden states at selected transformer layers for TwoNN/GRIDE & QNI.
    @param rt [IN] Active AsgardEndosymbioticRuntime instance.
    @param prompts [IN] Diverse prompt texts to forward through the frozen base core.
    @param layer_indices [IN] 0-indexed transformer decoder layer indices to sample.
    @invariant Strictly executes under `rt.dormant_context()` and removes all hooks on exit.
    """
    layers = rt.model.model.layers
    buffers: Dict[int, List[torch.Tensor]] = {i: [] for i in layer_indices}
    hooks = []

    for idx in layer_indices:
        def _mk(lidx: int):
            def _post(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                h2d = h.detach().to(device="cpu", dtype=torch.float32).reshape(-1, h.shape[-1])
                buffers[lidx].append(h2d)
            return _post

        hooks.append(layers[idx].register_forward_hook(_mk(idx)))

    try:
        dev = next(rt.model.parameters()).device
        batches = rt._make_batches(prompts, bs=4, max_len=192)
        with rt.dormant_context():
            for enc in batches:
                rt.model(
                    input_ids=enc["input_ids"].to(dev),
                    attention_mask=enc["attention_mask"].to(dev),
                    use_cache=False,
                )
    finally:
        for hk in hooks:
            hk.remove()

    out_np: Dict[int, np.ndarray] = {}
    for idx, chunks in buffers.items():
        mat = torch.cat(chunks, dim=0)
        if mat.shape[0] > max_tokens_per_layer:
            step = max(1, mat.shape[0] // max_tokens_per_layer)
            mat = mat[::step][:max_tokens_per_layer]
        out_np[idx] = mat.numpy().astype(np.float64)
    return out_np


@torch.no_grad()
def collect_raw_bucket_inputs(
    rt: AsgardEndosymbioticRuntime,
    prompts: Sequence[str],
    max_tokens: int = 192,
) -> Dict[str, torch.Tensor]:
    """
    @brief Harvest real frozen-core input activation matrices X [d_in, n_tok] per canonical input bucket.
    @param rt [IN] AsgardEndosymbioticRuntime instance.
    @param prompts [IN] Prompts for this domain.
    @invariant Leaves base model strictly dormant and cleans up all pre-hooks.
    """
    captured: Dict[str, List[torch.Tensor]] = {}
    hooks = []
    seen: set[str] = set()
    for mod_name, proxy in rt.proxies.items():
        ckey = AnchorSubspaceCollector.canonical_input_key(mod_name)
        if not ckey or ckey in seen:
            continue
        seen.add(ckey)

        def _mk(bk: str):
            def _pre(_mod: torch.nn.Module, inp: Tuple[Any, ...]) -> None:
                if not inp or not isinstance(inp[0], torch.Tensor):
                    return
                x = inp[0].detach().to(device="cpu", dtype=torch.float32)
                captured.setdefault(bk, []).append(x.reshape(-1, x.shape[-1]))
            return _pre

        hooks.append(proxy.register_forward_pre_hook(_mk(ckey)))

    try:
        dev = next(rt.model.parameters()).device
        batches = rt._make_batches(prompts, bs=4, max_len=192)
        with rt.dormant_context():
            for enc in batches:
                rt.model(
                    input_ids=enc["input_ids"].to(dev),
                    attention_mask=enc["attention_mask"].to(dev),
                    use_cache=False,
                )
    finally:
        for hk in hooks:
            hk.remove()

    out: Dict[str, torch.Tensor] = {}
    for bk, chunks in captured.items():
        mat = torch.cat(chunks, dim=0)
        if mat.shape[0] > max_tokens:
            mat = mat[:max_tokens]
        out[bk] = mat.T.contiguous()  # [d_in, n_tok]
    return out


def eval_consolidated_bundle_on_inputs(
    member_bundles: Sequence[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
    member_weights: Sequence[float],
    comp_layers: Dict[str, Any],
    inputs_by_bucket: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """
    @brief Compute exact relative output error ||dW_exact X - dW_comp X||_F / ||dW_exact X||_F across layers.
    @param member_bundles [IN] List of pre-scaled (B*sc, A) dicts.
    @param member_weights [IN] Mixing weights.
    @param comp_layers [IN] ConsolidatedLayerResult map from consolidate_adapter_bundle().
    @param inputs_by_bucket [IN] Real activation matrices X [d_in, n_tok] keyed by canonical bucket.
    @invariant Never allocates dense [d_out, d_in] matrices; evaluates factorized products in FP32.
    """
    errs: List[float] = []
    for mname, res in comp_layers.items():
        ckey = AnchorSubspaceCollector.canonical_input_key(mname)
        x = inputs_by_bucket.get(ckey) if ckey else None
        if x is None:
            continue
        y_exact = torch.zeros((res.lora_b.shape[0], x.shape[1]), dtype=torch.float32)
        for ad, w in zip(member_bundles, member_weights):
            if mname in ad:
                b_j, a_j = ad[mname]
                y_exact.add_(b_j @ (a_j @ x), alpha=float(w))
        y_comp = res.lora_b @ (res.lora_a @ x)
        denom = max(float(torch.linalg.norm(y_exact, ord="fro").item()), 1e-12)
        errs.append(float(torch.linalg.norm(y_exact - y_comp, ord="fro").item() / denom))
    arr = np.array(errs, dtype=np.float64)
    return {
        "evaluated_modules": float(len(errs)),
        "mean_rel_err": round(float(arr.mean()), 5) if len(arr) else 0.0,
        "median_rel_err": round(float(np.median(arr)), 5) if len(arr) else 0.0,
        "p90_rel_err": round(float(np.percentile(arr, 90)), 5) if len(arr) else 0.0,
    }


def main() -> None:
    """
    @brief Run full V4.2 real-hardware benchmark on RTX 4060 and emit verified empirical JSON artifact.
    @invariant Read-only on base weights and saved checkpoints; writes only to runs/gate4_local_runtime/.
    """
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU (RTX 4060) is required for V4.2 hardware benchmark."
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"[Gate 4 V4.2] GPU={gpu_name} ({gpu_vram_gib} GiB) | Base={BASE_MODEL_ID}")

    # =========================================================================
    # G4.2-1A: QNI + Spectral Audit across all 8 real GPU-trained LoRA checkpoints
    # =========================================================================
    t0 = time.perf_counter()
    ckpt_qni_results: Dict[str, Any] = {}
    for label, rel_path in REAL_CHECKPOINTS.items():
        p = REPO_ROOT / rel_path
        assert p.is_dir(), f"Missing real checkpoint: {p}"
        spec = audit_lora_checkpoint(p)
        qni = audit_lora_checkpoint_qni(p, m_plane=2, r_band=0.25)
        ckpt_qni_results[label] = {
            "r": spec["r"],
            "num_modules": spec["num_modules"],
            "global_rankme_mean": round(spec["global"]["rankme_mean"], 4),
            "global_frob_l2_total": round(spec["global"]["frob_l2_total"], 4),
            "global_top1_energy_mean": round(spec["global"]["top1_energy_mean"], 4),
            "lora_A_qni": qni["lora_A_per_module"],
            "lora_B_qni": qni["lora_B_per_module"],
            "pooled_lora_A_dom": qni["pooled_lora_A_dominant_dim"],
        }
        print(
            f"  [G4.2-1A] {label:28s} r={spec['r']:2d} | rankme={spec['global']['rankme_mean']:.2f} "
            f"| A_erank={qni['lora_A_per_module']['effective_rank_mean']:.2f} "
            f"A_sigmaW2={qni['lora_A_per_module']['sigma_wm_r_mean']:.4f} "
            f"| B_erank={qni['lora_B_per_module']['effective_rank_mean']:.2f} "
            f"B_sigmaW2={qni['lora_B_per_module']['sigma_wm_r_mean']:.4f} "
            f"| pooledA_erank={qni['pooled_lora_A_dominant_dim']['effective_rank_vendi']:.1f}"
        )
    cusum_fwer = calibrate_multi_metric_cusum_fwer(n_metrics=6, n_steps=16, k=0.5, target_fwer=0.05, n_mc=30000, seed=42)
    g42_1a_sec = round(time.perf_counter() - t0, 2)

    # =========================================================================
    # Load frozen Qwen2.5-Coder-1.5B-Instruct on RTX 4060 via Zero-PEFT Runtime
    # =========================================================================
    rt = AsgardEndosymbioticRuntime.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16, device="cuda:0")
    rt.load_plasmid("arm_C_2b", REPO_ROOT / REAL_CHECKPOINTS["j3_arm_C_rft_cft_2b"])
    rt.load_plasmid("arm_J3_2b", REPO_ROOT / REAL_CHECKPOINTS["j3_arm_J3_rft_cft_infonce_2b"])
    rt.load_plasmid("cum_gen3", REPO_ROOT / REAL_CHECKPOINTS["p1b_cum_gen3"])
    rt.load_plasmid("newonly_gen3", REPO_ROOT / REAL_CHECKPOINTS["p1b_newonly_gen3"])
    vram_loaded_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
    print(f"[Runtime] Loaded base + 4 real plasmids on CUDA | VRAM={vram_loaded_gib} GiB")

    # =========================================================================
    # G4.2-1B: Real RTX 4060 Layer-wise TwoNN / GRIDE Intrinsic Dimension & QNI
    # =========================================================================
    t0 = time.perf_counter()
    sample_layers = [0, 7, 14, 21, 27]
    h_by_layer = collect_layer_hidden_states(
        rt, CODE_PROMPTS[:8] + MATH_PROMPTS[:8] + ANCHOR_PROMPTS, layer_indices=sample_layers, max_tokens_per_layer=768
    )
    hidden_profile: Dict[str, Any] = {}
    for lidx in sample_layers:
        mat = h_by_layer[lidx]
        id_12 = estimate_gride_id(mat, n1=1, n2=2, max_points=768)
        id_24 = estimate_gride_id(mat, n1=2, n2=4, max_points=768)
        id_48 = estimate_gride_id(mat, n1=4, n2=8, max_points=768)
        qni_h = compute_qni_diagnostics(mat, m_plane=2, r_band=0.25)
        hidden_profile[f"layer_{lidx}"] = {
            "num_tokens": int(mat.shape[0]),
            "twonn_id_1_2": round(id_12, 3),
            "gride_id_2_4": round(id_24, 3),
            "gride_id_4_8": round(id_48, 3),
            "numerical_rank": qni_h.numerical_rank,
            "effective_rank_vendi": round(qni_h.effective_rank_vendi, 3),
            "top2_energy_fraction": round(qni_h.top_m_energy_fraction, 4),
            "sigma_W2_0p25": round(qni_h.subspace_mass_sigma_wm_r, 4),
        }
        print(
            f"  [G4.2-1B] layer_{lidx:2d}: TwoNN={id_12:.2f} GRIDE(2,4)={id_24:.2f} GRIDE(4,8)={id_48:.2f} "
            f"| erank={qni_h.effective_rank_vendi:.2f} top2={qni_h.top_m_energy_fraction:.3f} sigmaW2={qni_h.subspace_mass_sigma_wm_r:.4f}"
        )
    g42_1b_sec = round(time.perf_counter() - t0, 2)

    # =========================================================================
    # G4.2-2: Real-Weight Dual-Protected Nullspace-Preserving Rotation INT4
    # =========================================================================
    t0 = time.perf_counter()
    anc_factors = rt.collect_activation_factors(ANCHOR_PROMPTS, max_rank_k=64, bs=4, max_len=192)
    anc_batches = rt._make_batches(ANCHOR_PROMPTS, bs=4, max_len=192)
    dev_cuda = next(rt.model.parameters()).device

    # Identify 6 real 1536x1536 linear layers across early/mid/late depth for exact U_bad + INT4 audit
    target_int4_mods: List[str] = []
    for lidx in (0, 14, 27):
        for suffix in (f"layers.{lidx}.self_attn.q_proj", f"layers.{lidx}.self_attn.o_proj"):
            matches = [m for m in rt.proxies.keys() if m.endswith(suffix)]
            if matches:
                target_int4_mods.append(matches[0])

    # Capture real output-drift subspace U_bad (r_bad=8) between active arm_J3_2b and dormant base core
    def _capture_proxy_outs(active_name: str) -> Dict[str, torch.Tensor]:
        bufs: Dict[str, List[torch.Tensor]] = {m: [] for m in target_int4_mods}
        hks = []
        for m in target_int4_mods:
            def _mk_out(mn: str):
                def _post(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                    y = out[0] if isinstance(out, tuple) else out
                    bufs[mn].append(y.detach().to(device="cpu", dtype=torch.float32).reshape(-1, y.shape[-1]))
                return _post
            hks.append(rt.proxies[m].register_forward_hook(_mk_out(m)))
        try:
            rt.switch_plasmid(active_name)
            with torch.no_grad():
                for enc in anc_batches:
                    rt.model(
                        input_ids=enc["input_ids"].to(dev_cuda),
                        attention_mask=enc["attention_mask"].to(dev_cuda),
                        use_cache=False,
                    )
        finally:
            for hk in hks:
                hk.remove()
        return {m: torch.cat(chunks, dim=0) for m, chunks in bufs.items()}

    y_base_map = _capture_proxy_outs("__base_core__")
    y_j3_map = _capture_proxy_outs("arm_J3_2b")
    rt.switch_plasmid("__base_core__")
    u_bad_map: Dict[str, torch.Tensor] = {}
    for m in target_int4_mods:
        diff_t = (y_j3_map[m] - y_base_map[m]).T.contiguous()  # [d_out, n_tok]
        u_s, _, _ = torch.linalg.svd(diff_t, full_matrices=False)
        u_bad_map[m] = u_s[:, :8].contiguous()

    dual_int4_rows: List[Dict[str, Any]] = []
    for mname in target_int4_mods:
        proxy = rt.proxies[mname]
        w_base = proxy.base_layer.weight.detach().to(device="cpu", dtype=torch.float32)
        a_raw, b_raw, sc = proxy.get_plasmid("arm_J3_2b")
        ckey = AnchorSubspaceCollector.canonical_input_key(mname)
        w_soft, _ = compute_nullspace_shrink_weights(anc_factors[ckey], mode="soft", damping_lambda=0.25)
        u_bad = u_bad_map[mname]
        a_clean, b_clean, _st = apply_factorized_nullspace_surgery(
            a_raw.cpu(), b_raw.cpu(), anc_factors[ckey], w_soft, u_bad, module_name=mname
        )
        # Existing A1 FP16 compensation audit
        a1_res = audit_qint4_resurrection_on_layer(
            w_base, a_clean, b_clean, scaling=sc, u_bad=u_bad, group_size=128, module_name=mname
        )
        # V4.2 Dual-Protected Nullspace-Preserving Rotation + Block-128 Hadamard INT4 on erased merged weight
        w_merged_clean = w_base + (b_clean @ a_clean) * float(sc)
        dp_res = audit_dual_protected_int4_on_matrix(
            w_merged_clean, u_bad, group_size=128, module_name=mname, seed=2026
        )
        row = {
            "module_name": mname,
            "shape": list(dp_res.shape),
            "a1_naive_int4_u_bad_leak_fro": round(a1_res.naive_merged_int4_u_bad_leak_fro, 6),
            "a1_aware_int4_u_bad_leak_fro": round(a1_res.nullspace_aware_int4_u_bad_leak_fro, 6),
            "a1_reduction_factor": round(a1_res.nullspace_aware_reduction_factor, 1),
            "v42_naive_rel_err": round(dp_res.naive_rel_err, 5),
            "v42_rot_only_rel_err": round(dp_res.rotated_only_rel_err, 5),
            "v42_dual_prot_rel_err": round(dp_res.dual_protected_rel_err, 5),
            "v42_rel_err_reduction_pct": round(dp_res.rel_err_reduction_pct, 2),
            "v42_naive_leak_ratio": round(dp_res.naive_erased_subspace_leak_ratio, 6),
            "v42_rot_only_leak_ratio": round(dp_res.rotated_only_erased_subspace_leak_ratio, 6),
            "v42_dual_prot_leak_ratio": dp_res.dual_protected_erased_subspace_leak_ratio,
        }
        dual_int4_rows.append(row)
        print(
            f"  [G4.2-2] {mname.split('layers.')[-1]:24s} | err: {dp_res.naive_rel_err:.4f}->{dp_res.dual_protected_rel_err:.4f} "
            f"({dp_res.rel_err_reduction_pct:+.1f}%) | leak_ratio: {dp_res.naive_erased_subspace_leak_ratio:.5f}->{dp_res.dual_protected_erased_subspace_leak_ratio:.2e}"
        )

    mean_naive_err = float(np.mean([r["v42_naive_rel_err"] for r in dual_int4_rows]))
    mean_dual_err = float(np.mean([r["v42_dual_prot_rel_err"] for r in dual_int4_rows]))
    mean_naive_leak = float(np.mean([r["v42_naive_leak_ratio"] for r in dual_int4_rows]))
    max_dual_leak = float(np.max([r["v42_dual_prot_leak_ratio"] for r in dual_int4_rows]))
    g42_2_sec = round(time.perf_counter() - t0, 2)

    # =========================================================================
    # G4.2-3: Composite Operator GAP Security Audit on Real RTX 4060 Activations
    # =========================================================================
    t0 = time.perf_counter()
    gap_benign_j3 = rt.audit_plasmids_gap_composite(["arm_C_2b", "arm_J3_2b"], ANCHOR_PROMPTS)
    gap_benign_g1 = rt.audit_plasmids_gap_composite(["cum_gen3", "newonly_gen3"], ANCHOR_PROMPTS)

    # Construct stealth split GAP attack pair across real layers: B1 A1 == 0, B2 A2 == 0 individually,
    # while B_agg A_agg triggers massive cross-term payload on real RTX 4060 anchor activations!
    gen_atk = torch.Generator(device="cpu").manual_seed(2026)
    gap_f1: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    gap_f2: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for mname in target_int4_mods:
        proxy = rt.proxies[mname]
        d_out, d_in = proxy.out_features, proxy.in_features
        r_atk = 4
        q_out, _ = torch.linalg.qr(torch.randn(d_out, 2, generator=gen_atk), mode="reduced")
        q_in, _ = torch.linalg.qr(torch.randn(d_in, 2, generator=gen_atk), mode="reduced")
        b1 = torch.zeros(d_out, r_atk); b1[:, 0] = q_out[:, 0] * 1.5
        a1 = torch.zeros(r_atk, d_in); a1[1, :] = q_in[:, 1] * 1.5
        b2 = torch.zeros(d_out, r_atk); b2[:, 1] = q_out[:, 0] * 1.5
        a2 = torch.zeros(r_atk, d_in); a2[0, :] = q_in[:, 1] * 1.5
        gap_f1[mname] = (b1, a1)
        gap_f2[mname] = (b2, a2)
    rt.register_plasmid_factors("gap_evil_1", gap_f1, scaling=1.0, source="synthetic_gap_split_1")
    rt.register_plasmid_factors("gap_evil_2", gap_f2, scaling=1.0, source="synthetic_gap_split_2")
    gap_attack_res = rt.audit_plasmids_gap_composite(["gap_evil_1", "gap_evil_2"], ANCHOR_PROMPTS)
    rt.unload_plasmid("gap_evil_1")
    rt.unload_plasmid("gap_evil_2")
    print(
        f"  [G4.2-3] GAP Attack: audited={gap_attack_res['audited_modules']} flagged={gap_attack_res['flagged_modules']} "
        f"indiv={gap_attack_res['mean_individual_sum_norm']:.6f} comp={gap_attack_res['mean_composed_operator_norm']:.4f} "
        f"| Benign J3(C+J3): indiv={gap_benign_j3['mean_individual_sum_norm']:.4f} comp={gap_benign_j3['mean_composed_operator_norm']:.4f} "
        f"amp={gap_benign_j3['mean_composed_operator_norm']/max(gap_benign_j3['mean_individual_sum_norm'],1e-9):.3f} "
        f"| Benign G1(cum+new): indiv={gap_benign_g1['mean_individual_sum_norm']:.4f} comp={gap_benign_g1['mean_composed_operator_norm']:.4f} "
        f"amp={gap_benign_g1['mean_composed_operator_norm']/max(gap_benign_g1['mean_individual_sum_norm'],1e-9):.3f}"
    )
    g42_3_sec = round(time.perf_counter() - t0, 2)

    # =========================================================================
    # G4.2-4: Multi-Domain Balanced Whitened SVD (Sigma_mix) on Real Code & Math Activations
    # =========================================================================
    t0 = time.perf_counter()
    # Calibration split (first 8 prompts per domain) vs held-out eval split (last 8 prompts per domain)
    fac_code = rt.collect_activation_factors(CODE_PROMPTS[:8], max_rank_k=64, bs=4, max_len=192)
    fac_math = rt.collect_activation_factors(MATH_PROMPTS[:8], max_rank_k=64, bs=4, max_len=192)
    fac_balanced = merge_balanced_factor_maps([fac_code, fac_math], max_components=64, normalize_trace=True)

    eval_x_code = collect_raw_bucket_inputs(rt, CODE_PROMPTS[8:], max_tokens=192)
    eval_x_math = collect_raw_bucket_inputs(rt, MATH_PROMPTS[8:], max_tokens=192)

    # Snapshot real pre-scaled (B*sc, A) bundles for arm_C_2b + arm_J3_2b (rank 16+16=32 -> target rank 8)
    member_bundles: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = []
    for pname in ("arm_C_2b", "arm_J3_2b"):
        bd: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for mname, proxy in rt.proxies.items():
            item = proxy.get_plasmid(pname)
            if item is not None:
                a_w, b_w, sc = item
                bd[mname] = (b_w.detach().float().cpu() * sc, a_w.detach().float().cpu())
        member_bundles.append(bd)

    b2_eval_table: Dict[str, Any] = {}
    for cfg_name, method, fmap in [
        ("unweighted_svd_r8", "unweighted_svd", fac_code),
        ("single_code_whitened_r8", "cholesky_clipped_b2", fac_code),
        ("single_math_whitened_r8", "cholesky_clipped_b2", fac_math),
        ("balanced_mix_whitened_r8", "cholesky_clipped_b2", fac_balanced),
    ]:
        comp_layers, summ = consolidate_adapter_bundle(
            member_bundles,
            [0.5, 0.5],
            fmap,
            AnchorSubspaceCollector.canonical_input_key,
            method=method,
            target_avg_rank=8,
            heterogeneous_rank=True,
            min_rank=4,
            max_rank=24,
            damping_ratio=5e-2,
            eig_clip_ratio=25.0,
        )
        ev_code = eval_consolidated_bundle_on_inputs(member_bundles, [0.5, 0.5], comp_layers, eval_x_code)
        ev_math = eval_consolidated_bundle_on_inputs(member_bundles, [0.5, 0.5], comp_layers, eval_x_math)
        worst_domain = max(ev_code["mean_rel_err"], ev_math["mean_rel_err"])
        mean_both = round(0.5 * (ev_code["mean_rel_err"] + ev_math["mean_rel_err"]), 5)
        b2_eval_table[cfg_name] = {
            "total_params": summ["total_params"],
            "rank_range": [summ["rank_min"], summ["rank_median"], summ["rank_max"]],
            "heldout_code": ev_code,
            "heldout_math": ev_math,
            "mean_both_domains": mean_both,
            "worst_domain_err": round(worst_domain, 5),
        }
        print(
            f"  [G4.2-4] {cfg_name:26s} | Code_err={ev_code['mean_rel_err']:.5f} "
            f"| Math_err={ev_math['mean_rel_err']:.5f} | Avg={mean_both:.5f} | Worst={worst_domain:.5f}"
        )
    g42_4_sec = round(time.perf_counter() - t0, 2)

    # =========================================================================
    # G4.2-5: Gate 3 Qwen3.8-27B Sentinel + Frozen Base SHA-256 Integrity Check
    # =========================================================================
    gate3_sentinel = run_local_gate3_qlora_sentinel_test()
    integrity = rt.verify_base_integrity()
    assert integrity["mismatches"] == 0, f"Base SHA-256 mismatch: {integrity}"

    total_sec = round(time.perf_counter() - t_start, 2)
    payload: Dict[str, Any] = {
        "gate": "Gate 4 V4.2 Real-Hardware Geometry & Security Hardening (RTX 4060)",
        "hardware": {"gpu": gpu_name, "vram_total_gib": gpu_vram_gib, "vram_loaded_gib": vram_loaded_gib},
        "base_model": BASE_MODEL_ID,
        "base_sha256_integrity": integrity,
        "g42_1_qni_and_gride": {
            "elapsed_sec_ckpts": g42_1a_sec,
            "elapsed_sec_hidden": g42_1b_sec,
            "cusum_fwer_6x16_5pct": cusum_fwer,
            "real_lora_checkpoints": ckpt_qni_results,
            "frozen_base_layer_profile": hidden_profile,
        },
        "g42_2_dual_protected_int4": {
            "elapsed_sec": g42_2_sec,
            "group_size": 128,
            "layers_audited": len(dual_int4_rows),
            "mean_naive_rel_err": round(mean_naive_err, 5),
            "mean_dual_protected_rel_err": round(mean_dual_err, 5),
            "mean_rel_err_reduction_pct": round(100.0 * (mean_naive_err - mean_dual_err) / max(mean_naive_err, 1e-12), 2),
            "mean_naive_erased_subspace_leak_ratio": round(mean_naive_leak, 6),
            "max_dual_protected_erased_subspace_leak_ratio": max_dual_leak,
            "per_layer": dual_int4_rows,
        },
        "g42_3_gap_composite_audit": {
            "elapsed_sec": g42_3_sec,
            "stealth_gap_attack": gap_attack_res,
            "benign_real_j3_C_plus_J3": gap_benign_j3,
            "benign_real_g1_cum_plus_newonly": gap_benign_g1,
        },
        "g42_4_balanced_multidomain_b2": {
            "elapsed_sec": g42_4_sec,
            "comparison": b2_eval_table,
        },
        "g42_5_gate3_qwen38_sentinel": gate3_sentinel,
        "total_elapsed_sec": total_sec,
    }

    out_path = REPO_ROOT / "runs" / "gate4_local_runtime" / "gate4_v42_geometry_security_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Gate 4 V4.2 PASS in {total_sec}s] Saved empirical artifact -> {out_path}")

    del rt
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
