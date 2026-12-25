#!/usr/bin/env python3
"""Asgard-LLM Gate 2C + Exp 2B-2 Combined Empirical Suite (Colab L4 / A100 / T4).

Runs a zero-leakage, matched-budget (333 optimizer steps, r=32, alpha=64, lr=5e-5, eff_bs=4)
comparative study on real Qwen/Qwen2.5-Coder-1.5B-Instruct across Pillars 1 & 2:

  Stage 1 (Active Foraging & Real Failure Mining on MBPP Train N=421 ONLY):
    - vLLM k=4 scan on train=421 -> real FAIL/TIMEOUT/SYNTAX_ERROR traces + stderr for CFT.
    - Identify hard unsolved train tasks (unsolved by Gate 1 cum_pool OR base 0/4).
    - Sandbox-verify exogenous train gold solutions, then run Host-Prefix Self-Rewrite (k=8)
      with fork-server sandbox filtering to construct apples-to-apples D1 (direct) vs D2 (host-rewrite).

  Stage 2 (Matched-Budget Training + Gate 2B Post-Hoc Surgery + Anchor Metrics):
    - Collect 112 compact Gate 2B anchor input eigen-factors (<400 MB RAM).
    - Measure off-policy NLL gap under frozen base: D1 (raw exogenous) vs D2 (host self-rewrite).
    - Train & evaluate anchor/KL drift on:
        A0: rft_raw                (exact Gate 1 cum_gen_3 repro; Exp 2B-2 control)
        A1: rft_2b_soft1           (A0 + Gate 2B AlphaEdit soft_lam=1.0; closes Exp 2B-2!)
        B : rft_kl_anchor_reg      (RFT + training-time Forward-KL + Anchor NLL replay)
        C : rft_cft_critique       (RFT + real-failure CFT Critique-and-Repair; + C_2b_soft1)
        D1: rft_exo_direct         (RFT + raw exogenous teacher on matched hard tasks)
        D2: rft_exo_host_rewrite   (RFT + host-prefix self-rewrite on exact same hard tasks; + D2_2b_soft1)

  Stage 3 (Same-Engine vLLM + Fork-Server Sandbox Evaluation + Paired Bootstrap 95% CIs):
    - Full MBPP-Blind (N=257, k=8) + HumanEval (N=164, k=8) for base_gen0 and all trained/purified arms.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_digest_2c import (  # noqa: E402
    build_cft_critique_pairs,
    build_host_prefix_rewrite_prompt,
    compute_pair_response_nll,
    extract_teacher_prefix_hint,
    partition_foraging_tasks,
    run_gate2c_local_defense_audit,
    train_rft_kl_anchor_epoch,
)
from asgard_purify_2b import (  # noqa: E402
    AnchorSubspaceCollector,
    AnchorSubspaceFactor,
    apply_factorized_nullspace_surgery,
    compute_nullspace_shrink_weights,
)
from mvk_self_boost import (  # noqa: E402
    CodeTask,
    atomic_write_json,
    atomic_write_jsonl,
    canonical_ast_fingerprint,
    compute_anchor_nll,
    compute_forward_kl_to_base,
    default_anchors,
    evaluate_tasks,
    extract_python_code,
    load_tasks_jsonl,
    resolve_peft_ckpt_dir,
    run_sandbox_batch_fast,
    sample_candidates_vllm,
    tokenize_rft_pair,
    train_rft_epoch,
)


def make_batches(tok: Any, texts: Sequence[str], bs: int = 4, max_len: int = 256) -> List[Dict[str, torch.Tensor]]:
    """Tokenize anchor passages into right-padded mini-batches for Gate 2B covariance collection."""
    batches: List[Dict[str, torch.Tensor]] = []
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    try:
        for s in range(0, len(texts), bs):
            enc = tok(list(texts[s : s + bs]), return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            batches.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
    finally:
        tok.padding_side = orig_side
    return batches


def load_exact_gate1_splits(
    work_dir: Path,
) -> Tuple[List[CodeTask], List[CodeTask], List[CodeTask], List[CodeTask], Dict[str, str], List[str]]:
    """
    @brief Load exact Gate 1 zero-overlap splits: train(421), dev(43), blind(257), humaneval(164),
           plus gold reference solutions STRICTLY for train tasks only.
    @invariant Asserts zero task_id overlap across train, dev, and blind splits.
    """
    from datasets import load_dataset

    san = load_dataset("google-research-datasets/mbpp", "sanitized")
    full = load_dataset("google-research-datasets/mbpp", "full")

    def format_row(row: Dict[str, Any]) -> Dict[str, str]:
        tests = "\n".join(row.get("test_list", []))
        imp = "\n".join(row.get("test_imports", []))
        full_test = (imp + "\n" + tests).strip()
        prompt_txt = row.get("prompt") or row.get("text") or ""
        t0 = row["test_list"][0] if row.get("test_list") else ""
        prompt = (
            f"{prompt_txt}\n"
            f"Your code must pass tests using the exact function name implied by:\n"
            f"{t0}"
        )
        return {"task_id": f"mbpp_{row['task_id']}", "prompt": prompt, "test_code": full_test}

    blind_rows = [format_row(r) for r in san["test"]]
    dev_rows = [format_row(r) for r in san["validation"]]
    blind_ids = {r["task_id"] for r in blind_rows}
    dev_ids = {r["task_id"] for r in dev_rows}

    seen_train: Set[str] = set()
    train_rows: List[Dict[str, str]] = []
    train_gold_code: Dict[str, str] = {}
    for split_name in ("train", "validation"):
        for r in full[split_name]:
            rec = format_row(r)
            tid = rec["task_id"]
            if tid in blind_ids or tid in dev_ids or tid in seen_train:
                continue
            seen_train.add(tid)
            train_rows.append(rec)
            train_gold_code[tid] = str(r.get("code", "")).strip()

    assert not (seen_train & blind_ids), "Train/Blind overlap!"
    assert not (seen_train & dev_ids), "Train/Dev overlap!"
    assert not (dev_ids & blind_ids), "Dev/Blind overlap!"
    assert not (set(train_gold_code.keys()) & (blind_ids | dev_ids)), "Gold map leaked held-out IDs!"

    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_rows = [
        {
            "task_id": row["task_id"],
            "prompt": f"Complete the following Python function strictly according to its docstring.\n\n{row['prompt']}",
            "test_code": f"{row['test']}\n\ncheck({row['entry_point']})",
        }
        for row in he_ds
    ]

    for fname, rows in [
        ("mbpp_train.jsonl", train_rows),
        ("mbpp_dev.jsonl", dev_rows),
        ("mbpp_blind_eval.jsonl", blind_rows),
        ("humaneval_eval.jsonl", he_rows),
    ]:
        atomic_write_jsonl(work_dir / fname, rows)

    code_ref_texts = [
        f"### Problem:\n{r['prompt']}\n\n### Solution:\n```python\n{r['code']}\n```"
        for r in list(san["train"])[:32]
    ]
    return (
        load_tasks_jsonl(str(work_dir / "mbpp_train.jsonl")),
        load_tasks_jsonl(str(work_dir / "mbpp_dev.jsonl")),
        load_tasks_jsonl(str(work_dir / "mbpp_blind_eval.jsonl")),
        load_tasks_jsonl(str(work_dir / "humaneval_eval.jsonl")),
        train_gold_code,
        code_ref_texts,
    )


def shutdown_vllm(llm: Any) -> None:
    """Cleanly terminate vLLM engine core and reclaim CUDA VRAM before HF training."""
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_stage1_foraging(
    model_id: str,
    train_tasks: List[CodeTask],
    cum_pool: Dict[str, List[str]],
    train_gold_code: Dict[str, str],
    forbidden_ids: Set[str],
    out_dir: Path,
    vllm_dtype: str = "half",
) -> Dict[str, Any]:
    """
    @brief Stage 1 Active Foraging on train=421 ONLY:
           (1A) Base vLLM k=4 scan to harvest real sandbox failures + stderr for CFT.
           (1B) Sandbox-verify exogenous train gold solutions on hard unsolved tasks.
           (1C) Host-Prefix Self-Rewrite (k=8) + fork-server sandbox filtering on verified hard tasks.
    @invariant Strictly touches train_tasks only; asserts zero overlap with forbidden_ids.
    """
    cache_path = out_dir / "stage1_foraging_cache.json"
    if cache_path.exists():
        print(f"[Stage 1] Loaded cached foraging data from {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from vllm import LLM

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print(f"[Stage 1] Launching vLLM for Active Foraging on train={len(train_tasks)} (k=4)...", flush=True)
    llm = LLM(
        model=model_id,
        dtype=vllm_dtype,
        gpu_memory_utilization=0.72,
        max_model_len=1024,
        enforce_eager=True,
    )
    try:
        # 1A: Base scan on train=421 (k=4) to mine real failed traces + stderr
        tr_sum, tr_recs = evaluate_tasks(
            None, tok, train_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0,
            device=torch.device("cuda"), sample_chunk_k=4,
            vllm_llm=llm, lora_path=None,
        )
        part = partition_foraging_tasks(tr_recs, forbidden_task_ids=forbidden_ids)
        print(
            f"[Stage 1A] Train scan complete: pass@1={tr_sum['pass_at_1']:.4f} | "
            f"easy={len(part.solved_easy_ids)} frontier={len(part.frontier_ids)} "
            f"base_0of4={len(part.unsolved_hard_ids)} failed_traces={part.total_failed_traces}",
            flush=True,
        )

        # 1B: Sandbox-verify exogenous gold solutions on all train tasks (needed for both CFT fallback & hard-task foraging)
        task_by_tid = {t.task_id: t for t in train_tasks}
        gold_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
        gold_key_to_tid: Dict[Tuple[int, str], str] = {}
        for idx, t in enumerate(train_tasks):
            gc_code = train_gold_code.get(t.task_id, "").strip()
            if gc_code:
                key = (idx, gc_code)
                gold_jobs[key] = (gc_code, t.test_code)
                gold_key_to_tid[key] = t.task_id
        sbx_workers = min(8, max(2, os.cpu_count() or 2))
        gold_sb_res = run_sandbox_batch_fast(gold_jobs, timeout_sec=3.0, workers=sbx_workers)
        verified_gold_by_tid: Dict[str, str] = {}
        for key, res in gold_sb_res.items():
            if res.passed:
                tid = gold_key_to_tid[key]
                verified_gold_by_tid[tid] = train_gold_code[tid]
        print(
            f"[Stage 1B] Sandbox-verified exogenous train gold solutions: {len(verified_gold_by_tid)}/{len(gold_jobs)}",
            flush=True,
        )

        # Build verified fix map for CFT: prefer on-policy cum_pool[tid] value, fall back to sandbox-verified train gold
        verified_fix_by_tid: Dict[str, str] = {}
        for t in train_tasks:
            bucket = cum_pool.get(t.task_id)
            if bucket:
                raw_resp = next(iter(bucket.values())) if isinstance(bucket, dict) else bucket[0]
                verified_fix_by_tid[t.task_id] = extract_python_code(str(raw_resp))
            elif t.task_id in verified_gold_by_tid:
                verified_fix_by_tid[t.task_id] = verified_gold_by_tid[t.task_id]

        prompt_by_tid = {t.task_id: t.prompt for t in train_tasks}
        cft_pairs, cft_stats = build_cft_critique_pairs(
            tr_recs,
            prompt_by_tid=prompt_by_tid,
            verified_code_by_tid=verified_fix_by_tid,
            forbidden_task_ids=forbidden_ids,
            max_per_task=2,
        )
        print(f"[Stage 1B] Built CFT Critique-and-Repair pool: {cft_stats}", flush=True)

        # 1C: Active Exogenous Foraging on Hard Tasks (unsolved by Gate 1 RFT OR base 0/4) with verified gold
        rft_unsolved_tids = [t.task_id for t in train_tasks if t.task_id not in cum_pool]
        hard_candidate_tids = sorted(set(rft_unsolved_tids) | set(part.unsolved_hard_ids))
        verified_hard_tids = [tid for tid in hard_candidate_tids if tid in verified_gold_by_tid]

        rewrite_tasks: List[CodeTask] = []
        prefix_hints_by_tid: Dict[str, str] = {}
        for tid in verified_hard_tids:
            hint = extract_teacher_prefix_hint(verified_gold_by_tid[tid], prefix_ratio=0.35)
            prefix_hints_by_tid[tid] = hint
            rw_prompt = build_host_prefix_rewrite_prompt(task_by_tid[tid].prompt, hint)
            rewrite_tasks.append(CodeTask(tid, rw_prompt, task_by_tid[tid].test_code))

        print(
            f"[Stage 1C] Running Host-Prefix Self-Rewrite (k=8) on {len(rewrite_tasks)} verified hard tasks "
            f"(rft_unsolved={len(rft_unsolved_tids)}, base_0of4={len(part.unsolved_hard_ids)})...",
            flush=True,
        )
        rw_responses, _ = sample_candidates_vllm(
            llm, tok, rewrite_tasks, num_k=8, max_new_tokens=384, temperature=0.6, top_p=0.95, lora_path=None
        )
        rw_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
        rw_items: List[Tuple[int, str, str]] = []
        for ti, (task_obj, cands) in enumerate(zip(rewrite_tasks, rw_responses)):
            for resp in cands:
                code = extract_python_code(resp)
                rw_items.append((ti, task_obj.task_id, code))
                key = (ti, code)
                if key not in rw_jobs:
                    rw_jobs[key] = (code, task_obj.test_code)

        rw_sb_res = run_sandbox_batch_fast(rw_jobs, timeout_sec=3.0, workers=sbx_workers)
        host_rewrites_by_tid: Dict[str, List[str]] = {}
        seen_fps_by_tid: Dict[str, Set[str]] = {}
        for ti, tid, code in rw_items:
            res = rw_sb_res[(ti, code)]
            if not res.passed or not code.strip():
                continue
            fp = canonical_ast_fingerprint(code)
            s_fps = seen_fps_by_tid.setdefault(tid, set())
            if fp in s_fps:
                continue
            s_fps.add(fp)
            lst = host_rewrites_by_tid.setdefault(tid, [])
            if len(lst) < 2:
                lst.append(code)

        n_unlocked = len(host_rewrites_by_tid)
        n_rft_unsolved_unlocked = sum(1 for tid in rft_unsolved_tids if tid in host_rewrites_by_tid)
        print(
            f"[Stage 1C] Host-Prefix Self-Rewrite unlocked {n_unlocked}/{len(verified_hard_tids)} hard tasks "
            f"({n_unlocked / max(len(verified_hard_tids), 1):.1%}), including {n_rft_unsolved_unlocked}/{len(rft_unsolved_tids)} "
            f"tasks unsolved across all 3 Gate 1 RFT generations! ({time.time() - t0:.1f}s)",
            flush=True,
        )
    finally:
        shutdown_vllm(llm)

    payload = {
        "train_base_summary": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in tr_sum.items()},
        "foraging_partition": {
            "solved_easy": len(part.solved_easy_ids),
            "frontier": len(part.frontier_ids),
            "base_0of4": len(part.unsolved_hard_ids),
            "rft_gen3_unsolved": len(rft_unsolved_tids),
            "total_failed_traces": part.total_failed_traces,
        },
        "verified_gold_count": len(verified_gold_by_tid),
        "verified_hard_count": len(verified_hard_tids),
        "host_rewrite_unlocked_tasks": n_unlocked,
        "host_rewrite_unlock_rate": round(n_unlocked / max(len(verified_hard_tids), 1), 4),
        "rft_unsolved_unlocked_tasks": n_rft_unsolved_unlocked,
        "cft_stats": cft_stats,
        "cft_pairs": cft_pairs,
        "matched_exo_tids": sorted(host_rewrites_by_tid.keys()),
        "exo_gold_by_tid": {tid: verified_gold_by_tid[tid] for tid in host_rewrites_by_tid},
        "exo_host_rewrites_by_tid": host_rewrites_by_tid,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    atomic_write_json(cache_path, payload)
    return payload


def apply_gate2b_soft_surgery_and_save(
    peft_model: PeftModel,
    factors: Dict[str, AnchorSubspaceFactor],
    shrink_map: Dict[str, torch.Tensor],
    save_dir: Path,
    adapter_name: str = "default",
) -> Dict[str, float]:
    """Apply Gate 2B AlphaEdit soft right null-space surgery in-place and save the purified adapter."""
    frob_raw_2, frob_clean_2 = 0.0, 0.0
    anc_reds: List[float] = []
    for mod_name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and adapter_name in getattr(mod, "lora_A")):
            continue
        ckey = AnchorSubspaceCollector.canonical_input_key(mod_name)
        fac = factors.get(ckey) if ckey else None
        sw = shrink_map.get(ckey) if ckey else None
        a_orig = mod.lora_A[adapter_name].weight.detach().cpu()
        b_orig = mod.lora_B[adapter_name].weight.detach().cpu()
        a_clean, b_clean, st = apply_factorized_nullspace_surgery(
            a_orig, b_orig, anchor_factor=fac, shrink_weights=sw, u_bad_left=None, module_name=mod_name
        )
        mod.lora_A[adapter_name].weight.data.copy_(a_clean.to(mod.lora_A[adapter_name].weight.device, mod.lora_A[adapter_name].weight.dtype))
        mod.lora_B[adapter_name].weight.data.copy_(b_clean.to(mod.lora_B[adapter_name].weight.device, mod.lora_B[adapter_name].weight.dtype))
        frob_raw_2 += st.raw_frob ** 2
        frob_clean_2 += st.clean_frob ** 2
        if st.anchor_cov_energy_before > 0:
            anc_reds.append(st.anchor_cov_reduction_factor)

    peft_model.save_pretrained(str(save_dir))
    return {
        "frob_retained_ratio": round(math.sqrt(max(frob_clean_2, 0.0)) / max(math.sqrt(max(frob_raw_2, 1e-12)), 1e-12), 4),
        "median_anchor_cov_reduction": round(float(np.median(anc_reds)) if anc_reds else 1.0, 2),
    }


def evaluate_anchor_profile(
    model: Any,
    tok: Any,
    anchors: Sequence[str],
    code_ref_texts: Sequence[str],
    base_anchor_nll: float,
    base_code_nll: float,
    device: torch.device,
) -> Dict[str, float]:
    """Measure exact AnchorNLLDelta, Forward KL to frozen base, and CodeRefNLLDelta."""
    model.eval()
    anc_nll = compute_anchor_nll(model, tok, list(anchors), 512, device)
    fwd_kl = compute_forward_kl_to_base(model, tok, list(anchors), 512, device)
    code_nll = compute_anchor_nll(model, tok, list(code_ref_texts), 512, device)
    return {
        "anchor_nll": round(anc_nll, 4),
        "anchor_nll_delta": round(anc_nll - base_anchor_nll, 4),
        "forward_kl_to_base": round(fwd_kl, 6),
        "code_ref_nll": round(code_nll, 4),
        "code_ref_nll_delta": round(code_nll - base_code_nll, 4),
        "anchor_gate_pass": bool((anc_nll - base_anchor_nll) <= 0.15),
    }


def paired_bootstrap_ci(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute paired task-level bootstrap 95% CI for mean(pass@1_A - pass@1_B)."""
    def _p1(r: Dict[str, Any]) -> float:
        if "pass_at_1" in r:
            return float(r["pass_at_1"])
        return float(r.get("pass_count", 0)) / max(int(r.get("num_k", 1)), 1)

    map_a = {str(r["task_id"]): _p1(r) for r in recs_a}
    map_b = {str(r["task_id"]): _p1(r) for r in recs_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_tasks": 0}
    diffs = np.array([map_a[t] - map_b[t] for t in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "diff": round(float(diffs.mean()), 4),
        "ci_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci_hi": round(float(np.percentile(means, 97.5)), 4),
        "n_tasks": len(common),
    }


def main() -> None:
    t_start = time.time()
    work_dir = Path("/content/asgard_2c")
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    cc_major = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    use_bf16 = (cc_major >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    anchors = default_anchors()

    print(f"[Gate 2C] GPU={gpu_name} | dtype={dtype} | model={model_id}", flush=True)

    # 0. Exact Gate 1 zero-overlap splits & Gate 1 cumulative RFT pool
    train_tasks, dev_tasks, blind_tasks, he_tasks, train_gold_code, code_ref_texts = load_exact_gate1_splits(work_dir)
    forbidden_ids = {t.task_id for t in dev_tasks} | {t.task_id for t in blind_tasks} | {t.task_id for t in he_tasks}
    train_prompt_by_tid = {t.task_id: t.prompt for t in train_tasks}

    state_json = json.loads((work_dir / "cum_state.json").read_text(encoding="utf-8"))
    cum_pool: Dict[str, Any] = state_json.get("cumulative_pool", {})
    rft_pairs: List[Tuple[str, str]] = []
    for tid, bucket in cum_pool.items():
        if tid in train_prompt_by_tid:
            sols = list(bucket.values()) if isinstance(bucket, dict) else list(bucket)
            for resp in sols:
                resp_str = str(resp).strip()
                if not resp_str.startswith("```"):
                    resp_str = f"```python\n{resp_str}\n```"
                rft_pairs.append((train_prompt_by_tid[tid], resp_str))
    print(
        f"[Gate 2C Setup] Splits: train={len(train_tasks)}, dev={len(dev_tasks)}, blind={len(blind_tasks)}, "
        f"humaneval={len(he_tasks)} | reconstructed_RFT_pairs={len(rft_pairs)}",
        flush=True,
    )
    assert len(rft_pairs) >= 500, f"Unexpectedly few reconstructed RFT pairs: {len(rft_pairs)}"
    assert "Module(body=" not in rft_pairs[0][1], f"BUG: AST key leaked into RFT target: {rft_pairs[0][1][:120]}"

    # 1. Stage 1: Active Foraging + Real Failure CFT Mining + Host-Prefix Self-Rewrite
    vllm_dtype = "bfloat16" if use_bf16 else "half"
    stage1 = run_stage1_foraging(model_id, train_tasks, cum_pool, train_gold_code, forbidden_ids, out_dir, vllm_dtype=vllm_dtype)

    # Construct strictly matched datasets for Arms A, B, C, D1, D2
    rng_data = random.Random(2026)
    all_cft_pairs = [tuple(x) for x in stage1["cft_pairs"]]
    rng_data.shuffle(all_cft_pairs)
    cft_budget_pairs = all_cft_pairs[: min(len(all_cft_pairs), 333)]

    matched_exo_tids: List[str] = stage1["matched_exo_tids"]
    exo_gold_by_tid: Dict[str, str] = stage1["exo_gold_by_tid"]
    exo_rw_by_tid: Dict[str, List[str]] = stage1["exo_host_rewrites_by_tid"]

    # Apples-to-apples D1 vs D2: identical task IDs AND identical multiplicity per task!
    exo_direct_only: List[Tuple[str, str]] = []
    exo_host_only: List[Tuple[str, str]] = []
    for tid in matched_exo_tids:
        pr = train_prompt_by_tid[tid]
        rw_list = exo_rw_by_tid[tid]
        gold_resp = f"```python\n{exo_gold_by_tid[tid]}\n```"
        for rw_code in rw_list:
            exo_direct_only.append((pr, gold_resp))
            exo_host_only.append((pr, f"```python\n{rw_code}\n```"))

    print(
        f"[Gate 2C Datasets] RFT={len(rft_pairs)} | CFT_added={len(cft_budget_pairs)} | "
        f"Matched_Exo_Tasks={len(matched_exo_tids)} (D1_pairs={len(exo_direct_only)}, D2_pairs={len(exo_host_only)})",
        flush=True,
    )

    # 2. Stage 2: HF Training (Matched 333 steps) + Gate 2B Soft Surgery + Anchor Metrics + Off-Policy NLL
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    base.eval()

    # Collect compact Gate 2B anchor subspace factors once (112 shared buckets, <400 MB RAM)
    t_cov = time.time()
    anchor_batches = make_batches(tok, anchors, bs=4, max_len=256)
    collector = AnchorSubspaceCollector(base, max_rank_k=256, max_tokens=1024)
    collector.attach()
    factors = collector.collect(anchor_batches, device=device)
    collector.remove()
    shrink_map_lam1: Dict[str, torch.Tensor] = {}
    for ck, fac in factors.items():
        sw, _ = compute_nullspace_shrink_weights(fac, mode="soft", damping_lambda=1.0)
        shrink_map_lam1[ck] = sw
    print(f"[Stage 2] Collected {len(factors)} Gate 2B anchor factors in {time.time() - t_cov:.1f}s.", flush=True)

    base_anchor_nll = compute_anchor_nll(base, tok, anchors, 512, device)
    base_code_nll = compute_anchor_nll(base, tok, code_ref_texts, 512, device)

    # Quantify exact off-policy surprise gap under frozen base model: D1 raw exogenous vs D2 host self-rewrite
    off_policy_nll_direct = compute_pair_response_nll(base, tok, exo_direct_only, tokenize_rft_pair, 1024, device)
    off_policy_nll_host = compute_pair_response_nll(base, tok, exo_host_only, tokenize_rft_pair, 1024, device)
    print(
        f"[Stage 2] Base Gen 0: anchor_nll={base_anchor_nll:.4f}, code_ref_nll={base_code_nll:.4f} | "
        f"Off-Policy Response NLL on {len(matched_exo_tids)} hard tasks: "
        f"Direct_Teacher={off_policy_nll_direct:.4f} vs Host_Prefix_Rewrite={off_policy_nll_host:.4f} "
        f"(delta={off_policy_nll_host - off_policy_nll_direct:+.4f})",
        flush=True,
    )

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    MAX_OPT_STEPS = 333
    arm_meta: Dict[str, Dict[str, Any]] = {}
    adapter_dirs: Dict[str, Path] = {}

    def train_and_record_arm(
        arm_name: str,
        pairs: List[Tuple[str, str]],
        use_kl_reg: bool = False,
        also_purify_2b_name: Optional[str] = None,
    ) -> None:
        nonlocal base
        arm_dir = out_dir / arm_name
        pur_dir = (out_dir / also_purify_2b_name) if also_purify_2b_name else None

        if (arm_dir / "adapter_config.json").exists() and (pur_dir is None or (pur_dir / "adapter_config.json").exists()):
            print(f"[Stage 2] Reusing cached adapter {arm_name}", flush=True)
            pm = PeftModel.from_pretrained(base, str(arm_dir))
            arm_meta[arm_name] = {"reused_cache": True, **evaluate_anchor_profile(pm, tok, anchors, code_ref_texts, base_anchor_nll, base_code_nll, device)}
            adapter_dirs[arm_name] = arm_dir
            base = pm.unload()
            del pm
            if pur_dir is not None and also_purify_2b_name:
                pm2 = PeftModel.from_pretrained(base, str(pur_dir))
                arm_meta[also_purify_2b_name] = {"reused_cache": True, **evaluate_anchor_profile(pm2, tok, anchors, code_ref_texts, base_anchor_nll, base_code_nll, device)}
                adapter_dirs[also_purify_2b_name] = pur_dir
                base = pm2.unload()
                del pm2
            gc.collect()
            torch.cuda.empty_cache()
            return

        torch.manual_seed(42)
        random.seed(42)
        base.gradient_checkpointing_enable()
        peft_m = get_peft_model(base, lora_cfg)

        # Compute enough epochs to hit exact MAX_OPT_STEPS regardless of pool size (eff_bs = 2 * 2 = 4)
        steps_per_ep = max(1, math.ceil(len(pairs) / 4.0))
        n_epochs = max(2, math.ceil(MAX_OPT_STEPS / float(steps_per_ep)) + 1)

        if use_kl_reg:
            t_info = train_rft_kl_anchor_epoch(
                peft_m, tok, pairs, tokenize_rft_pair, anchors,
                max_seq_len=1024, lr=5e-5, epochs=n_epochs, grad_accum=2, max_grad_norm=1.0,
                device=device, kl_beta=0.50, anchor_nll_beta=0.0, anchor_reg_interval=4,
                anchor_batch_size=2, anchor_max_len=192,
                use_fp16_scaler=(dtype == torch.float16), max_opt_steps=MAX_OPT_STEPS, train_batch_size=2,
            )
        else:
            t0_tr = time.time()
            tr_loss, n_used, n_steps = train_rft_epoch(
                peft_m, tok, pairs, max_seq_len=1024, lr=5e-5, epochs=n_epochs,
                grad_accum=2, max_grad_norm=1.0, device=device,
                use_fp16_scaler=(dtype == torch.float16), max_opt_steps=MAX_OPT_STEPS, train_batch_size=2,
            )
            t_info = {"train_loss": round(tr_loss, 4), "n_samples": n_used, "opt_steps": n_steps, "elapsed_sec": round(time.time() - t0_tr, 1)}

        base.gradient_checkpointing_disable()
        peft_m.eval()
        peft_m.save_pretrained(str(arm_dir))
        anc_prof = evaluate_anchor_profile(peft_m, tok, anchors, code_ref_texts, base_anchor_nll, base_code_nll, device)
        arm_meta[arm_name] = {**t_info, **anc_prof}
        adapter_dirs[arm_name] = arm_dir
        print(
            f"  [Stage 2 {arm_name:24s}] steps={t_info['opt_steps']} loss={t_info['train_loss']:.4f} "
            f"| AnchorNLLΔ={anc_prof['anchor_nll_delta']:+.4f} | FwdKL={anc_prof['forward_kl_to_base']:.5f} "
            f"| CodeNLLΔ={anc_prof['code_ref_nll_delta']:+.4f}",
            flush=True,
        )

        # Optional instant post-hoc Gate 2B soft null-space surgery (lam=1.0)
        if also_purify_2b_name and pur_dir is not None:
            surg_stats = apply_gate2b_soft_surgery_and_save(peft_m, factors, shrink_map_lam1, pur_dir, adapter_name="default")
            anc_prof_2b = evaluate_anchor_profile(peft_m, tok, anchors, code_ref_texts, base_anchor_nll, base_code_nll, device)
            arm_meta[also_purify_2b_name] = {"parent_arm": arm_name, "gate2b_surgery": surg_stats, **anc_prof_2b}
            adapter_dirs[also_purify_2b_name] = pur_dir
            print(
                f"  [Stage 2 {also_purify_2b_name:24s}] FrobRet={surg_stats['frob_retained_ratio']:.3f} "
                f"| AnchorNLLΔ={anc_prof_2b['anchor_nll_delta']:+.4f} | FwdKL={anc_prof_2b['forward_kl_to_base']:.5f} "
                f"| CodeNLLΔ={anc_prof_2b['code_ref_nll_delta']:+.4f}",
                flush=True,
            )

        base = peft_m.unload()
        del peft_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Persist progress after every arm
        atomic_write_json(
            out_dir / "gate2c_stage2_progress.json",
            {
                "gpu_name": gpu_name,
                "base_anchor_nll": round(base_anchor_nll, 4),
                "base_code_nll": round(base_code_nll, 4),
                "off_policy_nll_direct": round(off_policy_nll_direct, 4),
                "off_policy_nll_host_rewrite": round(off_policy_nll_host, 4),
                "arms": arm_meta,
            },
        )

    # Train all 5 matched-budget digestion arms + 3 instant Gate 2B post-hoc purified variants
    train_and_record_arm("arm_A0_rft_raw", list(rft_pairs), use_kl_reg=False, also_purify_2b_name="arm_A1_rft_2b_soft1")
    train_and_record_arm("arm_B_rft_pure_kl", list(rft_pairs), use_kl_reg=True, also_purify_2b_name=None)
    train_and_record_arm("arm_C_rft_cft", list(rft_pairs) + list(cft_budget_pairs), use_kl_reg=False, also_purify_2b_name="arm_C_rft_cft_2b_soft1")
    train_and_record_arm("arm_D1_exo_direct", list(rft_pairs) + list(exo_direct_only), use_kl_reg=False, also_purify_2b_name=None)
    train_and_record_arm("arm_D2_exo_host_rw", list(rft_pairs) + list(exo_host_only), use_kl_reg=False, also_purify_2b_name="arm_D2_exo_host_2b_soft1")

    # Release HF model completely before Stage 3 vLLM evaluation
    del base, factors, shrink_map_lam1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Stage 3: Same-Engine vLLM + Fork-Server Sandbox Eval on Full MBPP-Blind (N=257, k=8) & HumanEval (N=164, k=8)
    from vllm import LLM

    eval_order: List[Tuple[str, Optional[Path]]] = [("base_gen0", None)] + [
        (name, resolve_peft_ckpt_dir(adapter_dirs[name]))
        for name in [
            "arm_A0_rft_raw",
            "arm_A1_rft_2b_soft1",
            "arm_B_rft_pure_kl",
            "arm_C_rft_cft",
            "arm_C_rft_cft_2b_soft1",
            "arm_D1_exo_direct",
            "arm_D2_exo_host_rw",
            "arm_D2_exo_host_2b_soft1",
        ]
        if name in adapter_dirs
    ]

    print(f"[Stage 3] Launching vLLM (enable_lora=True) to evaluate {len(eval_order)} targets on Blind(257)+HE(164), k=8...", flush=True)
    llm = LLM(
        model=model_id,
        dtype=vllm_dtype,
        enable_lora=True,
        max_lora_rank=32,
        gpu_memory_utilization=0.72,
        max_model_len=1024,
        enforce_eager=True,
    )
    eval_summaries: Dict[str, Dict[str, Any]] = {}
    blind_recs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    he_recs_by_arm: Dict[str, List[Dict[str, Any]]] = {}

    try:
        for tag, ckpt_path in eval_order:
            t_ev = time.time()
            lora_arg = str(ckpt_path) if ckpt_path is not None else None
            bl_sum, bl_recs = evaluate_tasks(
                None, tok, blind_tasks, num_k=8, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4,
                vllm_llm=llm, lora_path=lora_arg,
            )
            he_sum, he_recs = evaluate_tasks(
                None, tok, he_tasks, num_k=8, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4,
                vllm_llm=llm, lora_path=lora_arg,
            )
            atomic_write_jsonl(out_dir / f"{tag}_blind_samples.jsonl", bl_recs)
            atomic_write_jsonl(out_dir / f"{tag}_humaneval_samples.jsonl", he_recs)
            blind_recs_by_arm[tag] = bl_recs
            he_recs_by_arm[tag] = he_recs
            eval_summaries[tag] = {
                "blind": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in bl_sum.items()},
                "humaneval": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in he_sum.items()},
                "elapsed_sec": round(time.time() - t_ev, 1),
            }
            anc_d = arm_meta[tag]["anchor_nll_delta"] if tag in arm_meta else 0.0
            print(
                f"  [Stage 3 {tag:24s}] blind@1={bl_sum['pass_at_1']:.4f} blind@8={bl_sum['pass_at_k']:.4f} "
                f"| he@1={he_sum['pass_at_1']:.4f} he@8={he_sum['pass_at_k']:.4f} "
                f"| ast_uniq={bl_sum['ast_unique_ratio']:.4f} | AncNLLΔ={anc_d:+.4f} ({eval_summaries[tag]['elapsed_sec']}s)",
                flush=True,
            )
            # Save partial results after every evaluated arm
            atomic_write_json(out_dir / "gate2c_eval_progress.json", eval_summaries)
    finally:
        shutdown_vllm(llm)

    # 4. Paired Bootstrap 95% CIs (vs base_gen0 and key pairwise ablations)
    pairwise_specs = [
        ("A0_vs_base", "arm_A0_rft_raw", "base_gen0"),
        ("A1_2B_vs_base", "arm_A1_rft_2b_soft1", "base_gen0"),
        ("A1_2B_vs_A0_raw", "arm_A1_rft_2b_soft1", "arm_A0_rft_raw"),
        ("B_KL_vs_base", "arm_B_rft_pure_kl", "base_gen0"),
        ("B_KL_vs_A0", "arm_B_rft_pure_kl", "arm_A0_rft_raw"),
        ("B_KL_vs_A1_2B", "arm_B_rft_pure_kl", "arm_A1_rft_2b_soft1"),
        ("C_CFT_vs_base", "arm_C_rft_cft", "base_gen0"),
        ("C_CFT_vs_A0", "arm_C_rft_cft", "arm_A0_rft_raw"),
        ("C_CFT_2B_vs_base", "arm_C_rft_cft_2b_soft1", "base_gen0"),
        ("C_CFT_2B_vs_A1_2B", "arm_C_rft_cft_2b_soft1", "arm_A1_rft_2b_soft1"),
        ("D1_Direct_vs_base", "arm_D1_exo_direct", "base_gen0"),
        ("D2_HostRW_vs_base", "arm_D2_exo_host_rw", "base_gen0"),
        ("D2_HostRW_vs_D1_Direct", "arm_D2_exo_host_rw", "arm_D1_exo_direct"),
        ("D2_HostRW_vs_A0", "arm_D2_exo_host_rw", "arm_A0_rft_raw"),
        ("D2_HostRW_2B_vs_base", "arm_D2_exo_host_2b_soft1", "base_gen0"),
        ("D2_HostRW_2B_vs_A1_2B", "arm_D2_exo_host_2b_soft1", "arm_A1_rft_2b_soft1"),
    ]
    bootstrap_cis: Dict[str, Dict[str, Any]] = {}
    for label, a_tag, b_tag in pairwise_specs:
        if a_tag in blind_recs_by_arm and b_tag in blind_recs_by_arm:
            bootstrap_cis[label] = {
                "blind": paired_bootstrap_ci(blind_recs_by_arm[a_tag], blind_recs_by_arm[b_tag]),
                "humaneval": paired_bootstrap_ci(he_recs_by_arm[a_tag], he_recs_by_arm[b_tag]),
            }

    # 5. Real-weight PoisonedFL & Cryptographic Lineage Rollback Audit on newly trained arm_A0_rft_raw!
    defense_audit = run_gate2c_local_defense_audit(adapter_dirs.get("arm_A0_rft_raw"))

    final_payload = {
        "model_id": model_id,
        "gpu_name": gpu_name,
        "dtype": str(dtype),
        "max_opt_steps": MAX_OPT_STEPS,
        "base_anchor_nll": round(base_anchor_nll, 4),
        "base_code_nll": round(base_code_nll, 4),
        "stage1_foraging_summary": {
            k: v for k, v in stage1.items() if k not in ("cft_pairs", "exo_gold_by_tid", "exo_host_rewrites_by_tid")
        },
        "off_policy_nll_gap": {
            "matched_hard_tasks": len(matched_exo_tids),
            "n_pairs_each": len(exo_direct_only),
            "base_nll_exo_direct_teacher": round(off_policy_nll_direct, 4),
            "base_nll_exo_host_prefix_rewrite": round(off_policy_nll_host, 4),
            "nll_reduction_host_minus_direct": round(off_policy_nll_host - off_policy_nll_direct, 4),
        },
        "stage2_arms": arm_meta,
        "stage3_vllm_eval": eval_summaries,
        "paired_bootstrap_cis": bootstrap_cis,
        "defense_audit_poisonedfl_and_lineage": defense_audit,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    atomic_write_json(out_dir / "gate2c_results.json", final_payload)
    print(f"[Gate 2C ALL DONE] Saved {out_dir / 'gate2c_results.json'} in {final_payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
