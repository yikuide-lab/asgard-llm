#!/usr/bin/env python3
"""Asgard-LLM Pillar 3 (L1-V2) End-to-End Closure Suite: OOD-Safe Meta-Evolution + B2 Sleep Consolidation.

Directly resolves the Meta-Objective Specification Hazard discovered in Pillar 3 L1 Run 1:
  - Stage 0 (Pillar 1 Foraging Prep, Train N=421 ONLY + Zero-Leakage Docstring Sentinel from MBPP-Dev):
      * Mines real sandbox failures (CFT pairs) + Host-Prefix Self-Rewrite hard-task unlocks on Train ONLY.
      * Reformats MBPP-Dev functions via AST into HumanEval-style docstring-completion prompts (ZERO HumanEval leak!)
        and measures frozen base docstring sentinel pass@1 + avg tokens.
      * Collects frozen-base AnchorSubspaceFactors (for Gate 2B soft surgery) + sleep-time mixed Train+Anchor
        activation factors (for Stage 1.5 B2 consolidation).
  - Stage 1 (OOD-Safe L1-V2 Meta-Evolution: 3 Rounds x 4 Genomes = 12 Real LoRA Runs, Strictly Dev-Only):
      * Starts from 100% uniform prior over (cft_ratio, exo_rw_ratio, kl_beta, soft_lam, lr).
      * Scores every genome on MBPP-Dev (43, k=4) + Docstring-Completion Dev Sentinel (k=4) + Anchors (36)
        using `compute_ood_safe_meta_utility` (forgetting + Goodhart + KL + CFT format leak + OOD doc-drop immunity).
  - Stage 1.5 (Automatic Sleep-Time B2 Elite Consolidation, 4x Compression r=64 -> r=16):
      * Selects top-2 complementary immune-accepted elites strictly from Dev history (`select_diverse_consolidation_elites`),
        and fuses them via Gate 2D `cholesky_clipped_b2` (uniform r=16 + heterogeneous avg_r=16).
  - Stage 2 (Completely Untouched Blind Holdout Verification on MBPP-Blind 257 + HumanEval 164, k=8):
      * Evaluates: base_gen0, static_rft_baseline, p3v2_meta_champion, p3v2_elite_partner,
        p3v2_b2_clipped_r16, p3v2_b2_clipped_hetero_r16 with paired bootstrap 95% CIs.
"""

from __future__ import annotations

import ctypes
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
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_consolidate_2d import (  # noqa: E402
    ConsolidatedLayerResult,
    consolidate_adapter_bundle,
)
from asgard_digest_2c import (  # noqa: E402
    build_cft_critique_pairs,
    build_host_prefix_rewrite_prompt,
    extract_teacher_prefix_hint,
    partition_foraging_tasks,
    train_rft_kl_anchor_epoch,
)
from asgard_meta_evolve_p3 import (  # noqa: E402
    DigestionGenome,
    FactorizedMetaPolicy,
    MetaEvalRecord,
    build_docstring_sentinel_row,
    build_mixed_digestion_pool,
    compute_ood_safe_meta_utility,
    measure_cft_format_leak_rate,
    select_diverse_consolidation_elites,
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
    compute_anchor_nll,
    compute_forward_kl_to_base,
    default_anchors,
    evaluate_tasks,
    extract_python_code,
    load_tasks_jsonl,
    resolve_peft_ckpt_dir,
    run_sandbox_batch_fast,
    tokenize_rft_pair,
    train_rft_epoch,
)


def _trim_host_ram() -> None:
    """Release fragmented glibc heap back to OS (prevents 12 GB T4 host OOM across rounds)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def shutdown_vllm(llm: Any) -> None:
    """Cleanly terminate vLLM engine core and free GPU VRAM."""
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    _trim_host_ram()


def make_batches(tok: Any, texts: Sequence[str], bs: int = 4, max_len: int = 256) -> List[Dict[str, torch.Tensor]]:
    """Tokenize texts into right-padded batches for AnchorSubspaceCollector."""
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


def load_splits_and_docstring_sentinel(work_dir: Path) -> Dict[str, Any]:
    """
    @brief Load zero-overlap MBPP/HumanEval splits plus AST-reformatted MBPP-Dev docstring sentinel.
    @invariant Strictly zero HumanEval or MBPP-Blind rows enter train, dev, or docstring sentinel!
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

    # Build ZERO-LEAKAGE Docstring-Completion Sentinel strictly from MBPP-Dev (san["validation"])!
    doc_sentinel_rows: List[Dict[str, str]] = []
    for r in san["validation"]:
        tests = "\n".join(r.get("test_list", []))
        imp = "\n".join(r.get("test_imports", []))
        full_test = (imp + "\n" + tests).strip()
        prob_txt = str(r.get("prompt") or r.get("text") or "").strip()
        gold_code = str(r.get("code") or "").strip()
        srow = build_docstring_sentinel_row(f"mbpp_{r['task_id']}", prob_txt, gold_code, full_test)
        if srow is not None:
            doc_sentinel_rows.append(srow)
    assert len(doc_sentinel_rows) >= 20, f"Expected >=20 docstring sentinel rows from MBPP-Dev, got {len(doc_sentinel_rows)}"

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

    assert not (seen_train & blind_ids) and not (seen_train & dev_ids) and not (dev_ids & blind_ids)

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
        ("mbpp_dev_docstring_sentinel.jsonl", doc_sentinel_rows),
        ("mbpp_blind_eval.jsonl", blind_rows),
        ("humaneval_eval.jsonl", he_rows),
    ]:
        atomic_write_jsonl(work_dir / fname, rows)

    sleep_code_texts = [
        f"### Problem:\n{r['prompt']}\n\n### Solution:\n```python\n{r['code']}\n```"
        for r in list(san["train"])[:36]
    ]

    return {
        "train_tasks": load_tasks_jsonl(str(work_dir / "mbpp_train.jsonl")),
        "dev_tasks": load_tasks_jsonl(str(work_dir / "mbpp_dev.jsonl")),
        "doc_sentinel_tasks": load_tasks_jsonl(str(work_dir / "mbpp_dev_docstring_sentinel.jsonl")),
        "blind_tasks": load_tasks_jsonl(str(work_dir / "mbpp_blind_eval.jsonl")),
        "he_tasks": load_tasks_jsonl(str(work_dir / "humaneval_eval.jsonl")),
        "train_gold_code": train_gold_code,
        "sleep_code_texts": sleep_code_texts,
    }


def prepare_foraging_and_base_sentinel(
    model_id: str,
    train_tasks: List[CodeTask],
    doc_sentinel_tasks: List[CodeTask],
    cum_pool: Dict[str, Any],
    train_gold_code: Dict[str, str],
    forbidden_ids: Set[str],
    out_dir: Path,
    vllm_dtype: str,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], Dict[str, Any]]:
    """Stage 0: Mine train CFT + Host-Prefix Self-Rewrite pairs AND measure frozen-base docstring sentinel baseline."""
    cache_path = out_dir / "foraging_v2_cache.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return (
            [tuple(x) for x in cached["cft_pairs"]],
            [tuple(x) for x in cached["exo_rw_pairs"]],
            cached["stats"],
        )

    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sbx_workers = min(8, max(2, os.cpu_count() or 2))

    llm = LLM(model=model_id, dtype=vllm_dtype, gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True)
    try:
        # 1) Measure frozen base on zero-leakage MBPP-Dev Docstring Sentinel
        base_doc_sum, base_doc_recs = evaluate_tasks(
            None, tok, doc_sentinel_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0,
            device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=None,
        )
        base_doc_leak = measure_cft_format_leak_rate(base_doc_recs)
        print(
            f"[Stage 0 Base Docstring Sentinel] N={len(doc_sentinel_tasks)} | pass@1={base_doc_sum['pass_at_1']:.4f} "
            f"| avg_tok={base_doc_sum['avg_tokens']:.1f} | leak={base_doc_leak:.4f}",
            flush=True,
        )

        # 2) Train N=421 scan for CFT + hard-task foraging
        tr_sum, tr_recs = evaluate_tasks(
            None, tok, train_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0,
            device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=None,
        )
        part = partition_foraging_tasks(tr_recs, forbidden_task_ids=forbidden_ids)

        task_by_tid = {t.task_id: t for t in train_tasks}
        gold_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
        gold_key_to_tid: Dict[Tuple[int, str], str] = {}
        for idx, t in enumerate(train_tasks):
            gc_code = train_gold_code.get(t.task_id, "").strip()
            if gc_code:
                key = (idx, gc_code)
                gold_jobs[key] = (gc_code, t.test_code)
                gold_key_to_tid[key] = t.task_id
        gold_res = run_sandbox_batch_fast(gold_jobs, timeout_sec=3.0, workers=sbx_workers)
        verified_gold: Dict[str, str] = {}
        for key, res in gold_res.items():
            if res.passed:
                tid = gold_key_to_tid[key]
                verified_gold[tid] = train_gold_code[tid]

        verified_fix: Dict[str, str] = dict(verified_gold)
        for t in train_tasks:
            bucket = cum_pool.get(t.task_id)
            if bucket:
                raw_resp = next(iter(bucket.values())) if isinstance(bucket, dict) else bucket[0]
                verified_fix[t.task_id] = extract_python_code(str(raw_resp))

        prompt_by_tid = {t.task_id: t.prompt for t in train_tasks}
        cft_pairs, cft_stats = build_cft_critique_pairs(
            tr_recs, prompt_by_tid=prompt_by_tid, verified_code_by_tid=verified_fix,
            forbidden_task_ids=forbidden_ids, max_per_task=2,
        )

        hard_tids = [tid for tid in part.unsolved_hard_ids if tid in verified_gold]
        rw_prompts: List[str] = []
        for tid in hard_tids:
            hint = extract_teacher_prefix_hint(verified_gold[tid], prefix_ratio=0.35)
            user_msg = build_host_prefix_rewrite_prompt(prompt_by_tid[tid], hint)
            msgs = [
                {"role": "system", "content": "You are an expert Python programmer. Return concise, correct Python code."},
                {"role": "user", "content": user_msg},
            ]
            rw_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        sp = SamplingParams(n=4, temperature=0.65, top_p=0.95, max_tokens=384)
        rw_outs = llm.generate(rw_prompts, sp) if rw_prompts else []

        rw_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
        rw_meta: Dict[Tuple[int, str], Tuple[str, str]] = {}
        for idx, (tid, req_out) in enumerate(zip(hard_tids, rw_outs)):
            t = task_by_tid[tid]
            for j, cand in enumerate(req_out.outputs):
                code = extract_python_code(cand.text)
                if code:
                    key = (idx * 10 + j, code)
                    rw_jobs[key] = (code, t.test_code)
                    rw_meta[key] = (tid, f"```python\n{code}\n```")

        rw_res = run_sandbox_batch_fast(rw_jobs, timeout_sec=3.0, workers=sbx_workers) if rw_jobs else {}
        exo_rw_pairs: List[Tuple[str, str]] = []
        unlocked_tids: Set[str] = set()
        seen_per_tid: Dict[str, int] = {}
        for key, res in rw_res.items():
            if not res.passed:
                continue
            tid, fenced = rw_meta[key]
            if seen_per_tid.get(tid, 0) >= 2:
                continue
            seen_per_tid[tid] = seen_per_tid.get(tid, 0) + 1
            unlocked_tids.add(tid)
            exo_rw_pairs.append((prompt_by_tid[tid], fenced))
    finally:
        shutdown_vllm(llm)

    stats = {
        "base_doc_sentinel_n": len(doc_sentinel_tasks),
        "base_doc_sentinel_pass1": round(float(base_doc_sum["pass_at_1"]), 4),
        "base_doc_sentinel_avg_tokens": round(float(base_doc_sum["avg_tokens"]), 2),
        "base_doc_sentinel_leak_rate": round(float(base_doc_leak), 4),
        "train_base_pass1": round(float(tr_sum["pass_at_1"]), 4),
        "n_easy": len(part.solved_easy_ids),
        "n_frontier": len(part.frontier_ids),
        "n_hard_0of4": len(part.unsolved_hard_ids),
        "n_cft_pairs": len(cft_pairs),
        "n_hard_unlocked_host_rw": len(unlocked_tids),
        "n_exo_rw_pairs": len(exo_rw_pairs),
        "cft_stats": cft_stats,
    }
    print(f"[Stage 0 DONE] {stats}", flush=True)
    atomic_write_json(cache_path, {"cft_pairs": cft_pairs, "exo_rw_pairs": exo_rw_pairs, "stats": stats})
    return cft_pairs, exo_rw_pairs, stats


def apply_gate2b_soft_surgery_inplace(
    peft_model: PeftModel,
    anchor_factors: Dict[str, AnchorSubspaceFactor],
    soft_lam: float,
) -> Dict[str, float]:
    """Apply Gate 2B factorized soft null-space projection (<2s) across all 196 LoRA layers."""
    ret_ratios, red_factors = [], []
    shrink_cache: Dict[str, torch.Tensor] = {}
    for mod_name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A):
            continue
        ckey = AnchorSubspaceCollector.canonical_input_key(mod_name)
        fac = anchor_factors.get(ckey) if ckey else None
        if fac is None:
            continue
        if ckey not in shrink_cache:
            w, _ = compute_nullspace_shrink_weights(fac, mode="soft", damping_lambda=soft_lam)
            shrink_cache[ckey] = w
        a_w = mod.lora_A["default"].weight.data
        b_w = mod.lora_B["default"].weight.data
        a_clean, b_clean, st = apply_factorized_nullspace_surgery(
            a_w, b_w, anchor_factor=fac, shrink_weights=shrink_cache[ckey], module_name=mod_name
        )
        mod.lora_A["default"].weight.data.copy_(a_clean.to(a_w.device, a_w.dtype))
        mod.lora_B["default"].weight.data.copy_(b_clean.to(b_w.device, b_w.dtype))
        ret_ratios.append(st.retained_energy_ratio)
        red_factors.append(st.anchor_cov_reduction_factor)
    return {
        "mean_frob_retained": round(float(np.mean(ret_ratios)), 4) if ret_ratios else 1.0,
        "median_anchor_cov_reduction": round(float(np.median(red_factors)), 2) if red_factors else 1.0,
    }


def save_consolidated_peft_adapter(
    base_model: torch.nn.Module,
    consolidated: Dict[str, ConsolidatedLayerResult],
    save_dir: Path,
    pad_to_rank: int,
    target_modules: List[str],
) -> torch.nn.Module:
    """Save a B2-consolidated super-plasmid as a standard PEFT checkpoint (`lora_alpha == pad_to_rank`)."""
    lora_cfg = LoraConfig(
        r=pad_to_rank, lora_alpha=pad_to_rank, lora_dropout=0.0,
        target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
    )
    pm = get_peft_model(base_model, lora_cfg)
    copied = 0
    for mod_name, mod in pm.named_modules():
        res = consolidated.get(mod_name)
        if res is None:
            for k, v in consolidated.items():
                if k.endswith(mod_name) or mod_name.endswith(k):
                    res = v
                    break
        if res is None or not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        r_l = res.rank_allocated
        dev = mod.lora_A["default"].weight.device
        dt = mod.lora_A["default"].weight.dtype
        a_pad = torch.zeros((pad_to_rank, res.lora_a.shape[1]), dtype=torch.float32)
        b_pad = torch.zeros((res.lora_b.shape[0], pad_to_rank), dtype=torch.float32)
        a_pad[:r_l, :] = res.lora_a
        b_pad[:, :r_l] = res.lora_b
        mod.lora_A["default"].weight.data.copy_(a_pad.to(dev, dt))
        mod.lora_B["default"].weight.data.copy_(b_pad.to(dev, dt))
        copied += 1
    assert copied == len(consolidated), f"Expected {len(consolidated)} layers copied, got {copied}"
    pm.save_pretrained(str(save_dir))
    base_unloaded = pm.unload()
    del pm
    return base_unloaded


def snapshot_peft_scaled_factors(
    base_model: torch.nn.Module,
    adapter_dir: Path,
) -> Tuple[torch.nn.Module, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
    """Load saved PEFT adapter and extract canonical `(B * (alpha/r), A)` FP32 CPU tensors across all 196 layers."""
    pm = PeftModel.from_pretrained(base_model, str(adapter_dir))
    cfg = pm.peft_config["default"]
    sc = float(cfg.lora_alpha) / float(cfg.r)
    factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_name, mod in pm.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
            factors[mod_name] = (
                mod.lora_B["default"].weight.detach().cpu().float() * sc,
                mod.lora_A["default"].weight.detach().cpu().float(),
            )
    b_sum = sum(float(torch.linalg.matrix_norm(b, ord="fro").item()) for b, _ in factors.values())
    assert b_sum > 0.5, f"BUG: zero/tiny LoRA snapshot for {adapter_dir}: sum||B||={b_sum}"
    base_unloaded = pm.unload()
    del pm
    gc.collect()
    torch.cuda.empty_cache()
    return base_unloaded, factors


def paired_bootstrap_ci(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute paired task-level bootstrap 95% CI for mean(pass@1_A - pass@1_B)."""
    def _p1(r: Dict[str, Any]) -> float:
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
    t_all = time.time()
    work_dir = Path("/content/asgard_p3v2")
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    cc_major = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    use_bf16 = (cc_major >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    vllm_dtype = "bfloat16" if use_bf16 else "half"
    anchors = default_anchors()
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    print(f"[Pillar 3 L1-V2] GPU={gpu_name} (cc={cc_major}) | dtype={dtype} | model={model_id}", flush=True)

    splits = load_splits_and_docstring_sentinel(work_dir)
    train_tasks = splits["train_tasks"]
    dev_tasks = splits["dev_tasks"]
    doc_sentinel_tasks = splits["doc_sentinel_tasks"]
    blind_tasks = splits["blind_tasks"]
    he_tasks = splits["he_tasks"]
    forbidden_ids = {t.task_id for t in dev_tasks} | {t.task_id for t in blind_tasks} | {t.task_id for t in he_tasks}
    train_prompt_by_tid = {t.task_id: t.prompt for t in train_tasks}

    state_json = json.loads((work_dir / "cum_state.json").read_text(encoding="utf-8"))
    cum_pool: Dict[str, Any] = state_json.get("cumulative_pool", {})
    rft_pairs: List[Tuple[str, str]] = []
    for tid, bucket in cum_pool.items():
        if tid in train_prompt_by_tid:
            sols = list(bucket.values()) if isinstance(bucket, dict) else list(bucket)
            for resp in sols:
                rs = str(resp).strip()
                if not rs.startswith("```"):
                    rs = f"```python\n{rs}\n```"
                rft_pairs.append((train_prompt_by_tid[tid], rs))
    assert len(rft_pairs) >= 500 and "Module(body=" not in rft_pairs[0][1]

    # Stage 0: Pillar 1 Foraging + Frozen-Base Zero-Leakage Docstring Sentinel
    cft_pairs, exo_rw_pairs, stage0_stats = prepare_foraging_and_base_sentinel(
        model_id, train_tasks, doc_sentinel_tasks, cum_pool, splits["train_gold_code"],
        forbidden_ids, out_dir, vllm_dtype=vllm_dtype,
    )
    base_doc_p1 = float(stage0_stats["base_doc_sentinel_pass1"])
    base_doc_tok = max(float(stage0_stats["base_doc_sentinel_avg_tokens"]), 1.0)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Collect ONLY AnchorSubspaceFactors now (max_rank_k=128 saves 50% CPU RAM on 12 GB T4);
    # defer sleep_act_factors collection until Stage 1.5 after freeing anchor_factors!
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
    base.eval()
    base_anchor_nll = compute_anchor_nll(base, tok, anchors, 512, device)

    anc_col = AnchorSubspaceCollector(base, max_rank_k=128, max_tokens=1024)
    anc_col.attach()
    anchor_factors = anc_col.collect(make_batches(tok, anchors, bs=4, max_len=256), device=device)
    anc_col.remove()
    print(f"[Pillar 3 V2 Setup] base_anc_nll={base_anchor_nll:.4f} | anc_fac={len(anchor_factors)}", flush=True)
    del base
    _trim_host_ram()

    # =========================================================================
    # Stage 1: OOD-Safe L1-V2 Meta-Evolution (3 Rounds x 4 Genomes = 12 Runs)
    # Supports exact checkpoint resume from pillar3_l1_v2_progress.json!
    # =========================================================================
    NUM_ROUNDS = 3
    GENOMES_PER_ROUND = 4
    OPT_STEPS = 200
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
    )

    policy = FactorizedMetaPolicy(meta_lr=0.90, min_prob=0.05, seed=2027)
    round_logs: List[Dict[str, Any]] = []
    static_rft_dir: Optional[Path] = None

    prog_path = out_dir / "pillar3_l1_v2_progress.json"
    completed_rounds = 0
    if prog_path.exists():
        prog_data = json.loads(prog_path.read_text(encoding="utf-8"))
        for r_entry in prog_data.get("rounds", []):
            r_idx = int(r_entry["meta_round"])
            # Advance RNG deterministically to keep exact proposal sequence
            _ = policy.propose_round_candidates(r_idx, batch_size=GENOMES_PER_ROUND, include_static_rft_seed=(r_idx == 1))
            restored_recs: List[MetaEvalRecord] = []
            for rd in r_entry["records"]:
                g = DigestionGenome.from_dict(rd["genome"])
                rec = MetaEvalRecord(
                    meta_round=int(rd["meta_round"]),
                    genome=g,
                    dev_pass_at_1=float(rd["dev_pass_at_1"]),
                    dev_pass_at_k=float(rd["dev_pass_at_k"]),
                    dev_ast_uniq=float(rd["dev_ast_uniq"]),
                    anchor_nll_delta=float(rd["anchor_nll_delta"]),
                    forward_kl_to_base=float(rd["forward_kl_to_base"]),
                    train_elapsed_sec=float(rd["train_elapsed_sec"]),
                    utility=float(rd["utility"]),
                    immune_accepted=bool(rd["immune_accepted"]),
                    immune_reason=str(rd["immune_reason"]),
                    lineage_commit_id=str(rd["lineage_commit_id"]),
                    adapter_dir=str(rd["adapter_dir"]),
                    doc_sentinel_pass_at_1=rd.get("doc_sentinel_pass_at_1"),
                    cft_format_leak_rate=float(rd.get("cft_format_leak_rate", 0.0)),
                    doc_len_ratio=float(rd.get("doc_len_ratio", 1.0)),
                )
                restored_recs.append(rec)
            policy.record_and_update(restored_recs)
            round_logs.append(r_entry)
            completed_rounds = max(completed_rounds, r_idx)
        if policy.history:
            static_rft_dir = Path(policy.history[0].adapter_dir)
        print(f"[Resume] Restored {completed_rounds} completed meta-rounds ({len(policy.history)} records) from {prog_path}", flush=True)

    from vllm import LLM

    for meta_r in range(completed_rounds + 1, NUM_ROUNDS + 1):
        cands = policy.propose_round_candidates(meta_r, batch_size=GENOMES_PER_ROUND, include_static_rft_seed=(meta_r == 1))
        print(f"\n=== [Meta-Round {meta_r}/{NUM_ROUNDS}] Proposed {len(cands)} unique genomes ===", flush=True)
        for ci, g in enumerate(cands):
            print(f"  Cand {ci}: {g.to_dict()}", flush=True)

        base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

        trained_meta: List[Dict[str, Any]] = []
        for ci, g in enumerate(cands):
            t_g = time.time()
            gid = g.genome_id()
            save_dir = out_dir / f"r{meta_r}_c{ci}_{gid}"
            mix_pairs, mix_counts = build_mixed_digestion_pool(
                g, rft_pairs, cft_pairs, exo_rw_pairs, target_pool_size=666, seed=2027 + meta_r * 100 + ci
            )
            torch.manual_seed(42)
            random.seed(42)
            base.gradient_checkpointing_enable()
            pm = get_peft_model(base, lora_cfg)
            n_ep = max(2, math.ceil(OPT_STEPS / max(1, math.ceil(len(mix_pairs) / 4.0))) + 1)

            if g.kl_beta > 0.0:
                train_rft_kl_anchor_epoch(
                    pm, tok, mix_pairs, tokenize_rft_pair, anchors,
                    max_seq_len=1024, lr=g.lr, epochs=n_ep, grad_accum=2, max_grad_norm=1.0,
                    device=device, kl_beta=g.kl_beta, anchor_nll_beta=0.0, anchor_reg_interval=4,
                    anchor_batch_size=2, anchor_max_len=192,
                    use_fp16_scaler=(dtype == torch.float16), max_opt_steps=OPT_STEPS, train_batch_size=2,
                )
            else:
                train_rft_epoch(
                    pm, tok, mix_pairs, max_seq_len=1024, lr=g.lr, epochs=n_ep, grad_accum=2, max_grad_norm=1.0,
                    device=device, use_fp16_scaler=(dtype == torch.float16), max_opt_steps=OPT_STEPS, train_batch_size=2,
                )
            base.gradient_checkpointing_disable()
            pm.eval()

            surg_stats = {}
            if g.soft_lam is not None:
                surg_stats = apply_gate2b_soft_surgery_inplace(pm, anchor_factors, float(g.soft_lam))

            anc_nll = compute_anchor_nll(pm, tok, anchors, 512, device)
            fwd_kl = compute_forward_kl_to_base(pm, tok, anchors, 512, device)
            pm.save_pretrained(str(save_dir))
            if meta_r == 1 and ci == 0:
                static_rft_dir = save_dir
            base = pm.unload()
            del pm
            gc.collect()
            torch.cuda.empty_cache()

            trained_meta.append({
                "genome": g,
                "save_dir": save_dir,
                "mix_counts": mix_counts,
                "surgery": surg_stats,
                "anchor_nll_delta": anc_nll - base_anchor_nll,
                "forward_kl": fwd_kl,
                "train_sec": time.time() - t_g,
            })
            print(
                f"  [R{meta_r}C{ci} {gid}] mix={mix_counts} | AncΔ={anc_nll - base_anchor_nll:+.4f} "
                f"| FwdKL={fwd_kl:.5f} | surg={surg_stats} ({time.time() - t_g:.1f}s)",
                flush=True,
            )

        del base
        _trim_host_ram()

        # Phase B: Evaluate on MBPP-Dev (43, k=4) + Zero-Leakage Docstring Sentinel (k=4) via vLLM
        llm = LLM(
            model=model_id, dtype=vllm_dtype, enable_lora=True, max_lora_rank=32,
            gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True,
        )
        round_recs: List[MetaEvalRecord] = []
        try:
            for ci, tm in enumerate(trained_meta):
                g: DigestionGenome = tm["genome"]
                ckpt = resolve_peft_ckpt_dir(tm["save_dir"])
                dev_sum, _ = evaluate_tasks(
                    None, tok, dev_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
                    temperature=0.6, top_p=0.95, timeout_sec=3.0,
                    device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=str(ckpt),
                )
                doc_sum, doc_recs = evaluate_tasks(
                    None, tok, doc_sentinel_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
                    temperature=0.6, top_p=0.95, timeout_sec=3.0,
                    device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=str(ckpt),
                )
                leak_r = measure_cft_format_leak_rate(doc_recs)
                len_ratio = float(doc_sum["avg_tokens"]) / base_doc_tok
                u, acc, rsn = compute_ood_safe_meta_utility(
                    dev_pass_at_1=float(dev_sum["pass_at_1"]),
                    dev_pass_at_k=float(dev_sum["pass_at_k"]),
                    dev_ast_uniq=float(dev_sum["ast_unique_ratio"]),
                    doc_sentinel_pass_at_1=float(doc_sum["pass_at_1"]),
                    base_doc_sentinel_pass_at_1=base_doc_p1,
                    cft_format_leak_rate=leak_r,
                    doc_len_ratio=len_ratio,
                    anchor_nll_delta=float(tm["anchor_nll_delta"]),
                    forward_kl_to_base=float(tm["forward_kl"]),
                )
                rec = MetaEvalRecord(
                    meta_round=meta_r,
                    genome=g,
                    dev_pass_at_1=float(dev_sum["pass_at_1"]),
                    dev_pass_at_k=float(dev_sum["pass_at_k"]),
                    dev_ast_uniq=float(dev_sum["ast_unique_ratio"]),
                    anchor_nll_delta=float(tm["anchor_nll_delta"]),
                    forward_kl_to_base=float(tm["forward_kl"]),
                    train_elapsed_sec=float(tm["train_sec"]),
                    utility=u,
                    immune_accepted=acc,
                    immune_reason=rsn,
                    lineage_commit_id=f"r{meta_r}_{g.genome_id()}",
                    adapter_dir=str(tm["save_dir"]),
                    doc_sentinel_pass_at_1=float(doc_sum["pass_at_1"]),
                    cft_format_leak_rate=leak_r,
                    doc_len_ratio=len_ratio,
                )
                round_recs.append(rec)
                print(
                    f"  [R{meta_r}C{ci} DEV+SENT] dev@1={rec.dev_pass_at_1:.4f} doc@1={rec.doc_sentinel_pass_at_1:.4f} "
                    f"(lenR={len_ratio:.2f}, leak={leak_r:.3f}) | AncΔ={rec.anchor_nll_delta:+.4f} "
                    f"| U={rec.utility:.4f} | immune={rec.immune_reason}",
                    flush=True,
                )
        finally:
            shutdown_vllm(llm)

        upd = policy.record_and_update(round_recs)
        round_logs.append({
            "meta_round": meta_r,
            "records": [r.to_dict() for r in round_recs],
            "policy_update": upd,
        })
        print(f"  [Meta-Round {meta_r} Policy Probs] {json.dumps(upd['probs'])}", flush=True)
        atomic_write_json(out_dir / "pillar3_l1_v2_progress.json", {"stage0_stats": stage0_stats, "rounds": round_logs})

    # Free anchor_factors BEFORE Stage 1.5 so 12 GB T4 host RAM never peaks!
    del anchor_factors
    _trim_host_ram()

    # =========================================================================
    # Stage 1.5: Automatic B2 Sleep-Time Consolidation of Top-2 Complementary Elites
    # =========================================================================
    champ, partner = select_diverse_consolidation_elites(policy.history)
    print(f"\n[Stage 1.5 B2 Consolidation] Champion={champ.lineage_commit_id} (U={champ.utility:.4f}) | Partner={partner.lineage_commit_id if partner else None}", flush=True)

    b2_summaries: Dict[str, Any] = {}
    b2_uniform_dir = out_dir / "p3v2_b2_clipped_r16"
    b2_hetero_dir = out_dir / "p3v2_b2_clipped_hetero_r16"
    if partner is not None:
        base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
        base.eval()
        sleep_texts = list(splits["sleep_code_texts"][:32]) + list(anchors[:32])
        sleep_col = AnchorSubspaceCollector(base, max_rank_k=128, max_tokens=1024)
        sleep_col.attach()
        sleep_act_factors = sleep_col.collect(make_batches(tok, sleep_texts, bs=4, max_len=256), device=device)
        sleep_col.remove()
        print(f"[Stage 1.5] Collected {len(sleep_act_factors)} sleep-time mixed activation factors.", flush=True)

        base, fac_champ = snapshot_peft_scaled_factors(base, Path(champ.adapter_dir))
        base, fac_partner = snapshot_peft_scaled_factors(base, Path(partner.adapter_dir))

        for tag, hetero, pad_r, sdir in [
            ("p3v2_b2_clipped_r16", False, 16, b2_uniform_dir),
            ("p3v2_b2_clipped_hetero_r16", True, 32, b2_hetero_dir),
        ]:
            t_b2 = time.time()
            layer_res, summ = consolidate_adapter_bundle(
                [fac_champ, fac_partner], [0.55, 0.45], sleep_act_factors, AnchorSubspaceCollector.canonical_input_key,
                method="cholesky_clipped_b2", target_avg_rank=16, heterogeneous_rank=hetero,
                min_rank=4, max_rank=32, damping_ratio=5e-2, eig_clip_ratio=25.0,
            )
            base = save_consolidated_peft_adapter(base, layer_res, sdir, pad_to_rank=pad_r, target_modules=target_modules)
            pm_ev = PeftModel.from_pretrained(base, str(sdir))
            pm_ev.eval()
            anc_nll = compute_anchor_nll(pm_ev, tok, anchors, 512, device)
            fwd_kl = compute_forward_kl_to_base(pm_ev, tok, anchors, 512, device)
            base = pm_ev.unload()
            del pm_ev
            _trim_host_ram()
            b2_summaries[tag] = {
                **summ,
                "anchor_nll_delta_vs_base": round(anc_nll - base_anchor_nll, 4),
                "forward_kl_to_base": round(fwd_kl, 6),
                "elapsed_sec": round(time.time() - t_b2, 1),
            }
            print(
                f"  [Stage 1.5 {tag:28s}] act_err={summ['mean_act_rel_err']:.4f} | AncΔ={anc_nll - base_anchor_nll:+.4f} "
                f"| FwdKL={fwd_kl:.5f} | params={summ['total_params']:,}",
                flush=True,
            )
        del base, fac_champ, fac_partner, sleep_act_factors
        _trim_host_ram()

    # =========================================================================
    # Stage 2: Untouched Blind Holdout Verification (MBPP-Blind 257 + HE 164, k=8)
    # =========================================================================
    eval_targets: List[Tuple[str, Optional[Path], Optional[Dict[str, Any]]]] = [
        ("base_gen0", None, None),
        ("static_rft_baseline", resolve_peft_ckpt_dir(static_rft_dir), policy.history[0].to_dict()),
        ("p3v2_meta_champion", resolve_peft_ckpt_dir(Path(champ.adapter_dir)), champ.to_dict()),
    ]
    if partner is not None:
        eval_targets.append(("p3v2_elite_partner", resolve_peft_ckpt_dir(Path(partner.adapter_dir)), partner.to_dict()))
        eval_targets.append(("p3v2_b2_clipped_r16", resolve_peft_ckpt_dir(b2_uniform_dir), b2_summaries["p3v2_b2_clipped_r16"]))
        eval_targets.append(("p3v2_b2_clipped_hetero_r16", resolve_peft_ckpt_dir(b2_hetero_dir), b2_summaries["p3v2_b2_clipped_hetero_r16"]))

    print(f"\n[Stage 2 Blind Verification] Evaluating {len(eval_targets)} targets on MBPP-Blind(257)+HE(164), k=8...", flush=True)
    llm = LLM(
        model=model_id, dtype=vllm_dtype, enable_lora=True, max_lora_rank=32,
        gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True,
    )
    blind_summaries: Dict[str, Any] = {}
    blind_recs_by_tag: Dict[str, List[Dict[str, Any]]] = {}
    he_recs_by_tag: Dict[str, List[Dict[str, Any]]] = {}
    try:
        for tag, ckpt, meta_rec in eval_targets:
            t_ev = time.time()
            lp_str = str(ckpt) if ckpt is not None else None
            bl_sum, bl_recs = evaluate_tasks(
                None, tok, blind_tasks, num_k=8, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=lp_str,
            )
            he_sum, he_recs = evaluate_tasks(
                None, tok, he_tasks, num_k=8, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=lp_str,
            )
            blind_recs_by_tag[tag] = bl_recs
            he_recs_by_tag[tag] = he_recs
            blind_summaries[tag] = {
                "blind": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in bl_sum.items()},
                "humaneval": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in he_sum.items()},
                "elapsed_sec": round(time.time() - t_ev, 1),
                "meta_record": meta_rec,
            }
            print(
                f"  [Blind Eval {tag:28s}] blind@1={bl_sum['pass_at_1']:.4f} blind@8={bl_sum['pass_at_k']:.4f} "
                f"| he@1={he_sum['pass_at_1']:.4f} he@8={he_sum['pass_at_k']:.4f} "
                f"| ast_uniq={bl_sum['ast_unique_ratio']:.4f} ({blind_summaries[tag]['elapsed_sec']}s)",
                flush=True,
            )
    finally:
        shutdown_vllm(llm)

    pairwise = {}
    pairs_to_test = [
        ("champ_vs_base", "p3v2_meta_champion", "base_gen0"),
        ("champ_vs_static_rft", "p3v2_meta_champion", "static_rft_baseline"),
    ]
    if partner is not None:
        pairs_to_test.extend([
            ("b2_hetero_vs_base", "p3v2_b2_clipped_hetero_r16", "base_gen0"),
            ("b2_hetero_vs_static_rft", "p3v2_b2_clipped_hetero_r16", "static_rft_baseline"),
            ("b2_hetero_vs_champ", "p3v2_b2_clipped_hetero_r16", "p3v2_meta_champion"),
            ("b2_r16_vs_base", "p3v2_b2_clipped_r16", "base_gen0"),
            ("b2_r16_vs_static_rft", "p3v2_b2_clipped_r16", "static_rft_baseline"),
        ])
    for label, a_tag, b_tag in pairs_to_test:
        pairwise[label] = {
            "blind": paired_bootstrap_ci(blind_recs_by_tag[a_tag], blind_recs_by_tag[b_tag]),
            "humaneval": paired_bootstrap_ci(he_recs_by_tag[a_tag], he_recs_by_tag[b_tag]),
        }

    final_payload = {
        "model_id": model_id,
        "gpu_name": gpu_name,
        "dtype": str(dtype),
        "base_anchor_nll": round(base_anchor_nll, 4),
        "stage0_stats": stage0_stats,
        "meta_evolution_rounds": round_logs,
        "final_policy_probs": policy.probs(),
        "champion_dev_record": champ.to_dict(),
        "partner_dev_record": partner.to_dict() if partner else None,
        "b2_consolidation_summaries": b2_summaries,
        "blind_holdout_verification": blind_summaries,
        "paired_bootstrap_cis": pairwise,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    atomic_write_json(out_dir / "pillar3_l1_v2_results.json", final_payload)
    print(f"[Pillar 3 L1-V2 ALL DONE] Saved {out_dir / 'pillar3_l1_v2_results.json'} in {final_payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
