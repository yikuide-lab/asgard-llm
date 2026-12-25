#!/usr/bin/env python3
"""Asgard-LLM Pillar 3 (L1) Empirical Suite: Autonomous Meta-Evolution of Foraging & Digestion Policy.

End-to-end falsifiable test of Pillar 3 ("自我进化") on real Qwen/Qwen2.5-Coder-1.5B-Instruct:
  - Stage 0 (Pillar 1 Foraging Prep, Train N=421 ONLY):
      * Base vLLM k=4 scan on Train -> mines real sandbox failures into verified CFT pairs.
      * Host-Prefix Self-Rewrite on 0/4 hard train tasks -> unlocks verified on-policy hard-task pairs.
      * Collects frozen-base AnchorSubspaceFactor (U_anc) across all 112 input buckets once.
  - Stage 1 (Pillar 3 L1 Meta-Evolution: 3 Rounds x 4 Genomes = 12 Real LoRA Trainings, Strictly Dev-Only):
      * Starts from 100% uniform prior over (cft_ratio, exo_rw_ratio, kl_beta, soft_lam, lr).
      * Round 1 Seed 0 is always Static RFT Baseline (cft=0, exo=0, kl=0, soft_lam=None, lr=5e-5).
      * Every candidate executes real LoRA training (200 opt_steps, matched budget) + optional Gate 2B
        soft null-space surgery (<2s), then is scored STRICTLY on MBPP-Dev (N=43, k=4) + Anchors (N=36)
        with bidirectional Anti-Goodhart immune gating (-0.05 <= AnchorNLLΔ <= 0.15, FwdKL <= 0.05).
      * Updates FactorizedMetaPolicy via Advantage-Weighted ReST-EM between rounds and proposes Round 2/3
        candidates via Elite Crossover + Policy-Guided Mutation + ReST-EM sampling.
  - Stage 2 (Completely Untouched Blind Holdout Verification on MBPP-Blind N=257 & HumanEval N=164, k=8):
      * Evaluates: base_gen0, static_rft_baseline, round1_best_accepted, meta_evolved_champion
        (plus best Round 2/3 evolved genome if champion occurred in Round 1) with paired bootstrap 95% CIs.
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
    extract_teacher_prefix_hint,
    partition_foraging_tasks,
    train_rft_kl_anchor_epoch,
)
from asgard_meta_evolve_p3 import (  # noqa: E402
    DigestionGenome,
    FactorizedMetaPolicy,
    MetaEvalRecord,
    build_mixed_digestion_pool,
    compute_dev_meta_utility,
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


def shutdown_vllm(llm: Any) -> None:
    """Cleanly terminate vLLM engine core and free GPU VRAM."""
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def load_zero_overlap_splits(work_dir: Path) -> Dict[str, Any]:
    """Load exact Gate 1/2B/2C/2D zero-overlap MBPP (train=421, dev=43, blind=257) and HumanEval (164)."""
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
        ("mbpp_blind_eval.jsonl", blind_rows),
        ("humaneval_eval.jsonl", he_rows),
    ]:
        atomic_write_jsonl(work_dir / fname, rows)

    return {
        "train_tasks": load_tasks_jsonl(str(work_dir / "mbpp_train.jsonl")),
        "dev_tasks": load_tasks_jsonl(str(work_dir / "mbpp_dev.jsonl")),
        "blind_tasks": load_tasks_jsonl(str(work_dir / "mbpp_blind_eval.jsonl")),
        "he_tasks": load_tasks_jsonl(str(work_dir / "humaneval_eval.jsonl")),
        "train_gold_code": train_gold_code,
    }


def prepare_foraging_pools(
    model_id: str,
    train_tasks: List[CodeTask],
    cum_pool: Dict[str, Any],
    train_gold_code: Dict[str, str],
    forbidden_ids: Set[str],
    out_dir: Path,
    vllm_dtype: str,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], Dict[str, Any]]:
    """
    @brief Stage 0 (Pillar 1 Foraging): Build verified CFT pairs + Host-Prefix Self-Rewrite hard-task pairs on Train ONLY.
    @invariant Strictly asserts zero overlap with Dev/Blind/HumanEval task IDs.
    """
    cache_path = out_dir / "foraging_pools_cache.json"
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
        tr_sum, tr_recs = evaluate_tasks(
            None, tok, train_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0,
            device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=None,
        )
        part = partition_foraging_tasks(tr_recs, forbidden_task_ids=forbidden_ids)
        print(
            f"[Stage 0 Foraging] train@1={tr_sum['pass_at_1']:.4f} | easy={len(part.solved_easy_ids)} "
            f"| frontier={len(part.frontier_ids)} | hard_0of4={len(part.unsolved_hard_ids)}",
            flush=True,
        )

        # Verify gold fixes for CFT + identify hard tasks with verified exogenous teacher code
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

        # Build verified fix map (prefer cum_pool on-policy code, fallback to verified gold)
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

        # Host-Prefix Self-Rewrite on 0/4 hard tasks using verified gold prefixes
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
        "train_base_pass1": round(float(tr_sum["pass_at_1"]), 4),
        "n_easy": len(part.solved_easy_ids),
        "n_frontier": len(part.frontier_ids),
        "n_hard_0of4": len(part.unsolved_hard_ids),
        "n_cft_pairs": len(cft_pairs),
        "n_hard_unlocked_host_rw": len(unlocked_tids),
        "n_exo_rw_pairs": len(exo_rw_pairs),
        "cft_stats": cft_stats,
    }
    print(f"[Stage 0 Foraging DONE] {stats}", flush=True)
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
    work_dir = Path("/content/asgard_p3")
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

    print(f"[Pillar 3 L1] GPU={gpu_name} (cc={cc_major}) | dtype={dtype} | model={model_id}", flush=True)

    splits = load_zero_overlap_splits(work_dir)
    train_tasks = splits["train_tasks"]
    dev_tasks = splits["dev_tasks"]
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

    # Stage 0: Pillar 1 Foraging Pools (CFT + Host-Prefix Self-Rewrite on Train ONLY)
    cft_pairs, exo_rw_pairs, foraging_stats = prepare_foraging_pools(
        model_id, train_tasks, cum_pool, splits["train_gold_code"], forbidden_ids, out_dir, vllm_dtype=vllm_dtype
    )

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Collect frozen-base AnchorSubspaceFactors once on GPU, then keep on CPU
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    base.eval()
    base_anchor_nll = compute_anchor_nll(base, tok, anchors, 512, device)
    anc_batches = make_batches(tok, anchors, bs=4, max_len=256)
    collector = AnchorSubspaceCollector(base, max_rank_k=256, max_tokens=1024)
    collector.attach()
    anchor_factors = collector.collect(anc_batches, device=device)
    collector.remove()
    print(f"[Pillar 3 Setup] base_anchor_nll={base_anchor_nll:.4f} | anchor_factors={len(anchor_factors)}", flush=True)
    del base
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # Stage 1: L1 Meta-Evolution (3 Meta-Rounds x 4 Genomes = 12 Real LoRA Runs)
    # =========================================================================
    NUM_ROUNDS = 3
    GENOMES_PER_ROUND = 4
    OPT_STEPS = 200
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
    )

    policy = FactorizedMetaPolicy(meta_lr=0.90, min_prob=0.05, seed=2026)
    round_logs: List[Dict[str, Any]] = []
    static_rft_dir: Optional[Path] = None

    from vllm import LLM

    for meta_r in range(1, NUM_ROUNDS + 1):
        cands = policy.propose_round_candidates(meta_r, batch_size=GENOMES_PER_ROUND, include_static_rft_seed=(meta_r == 1))
        print(f"\n=== [Meta-Round {meta_r}/{NUM_ROUNDS}] Proposed {len(cands)} unique genomes ===", flush=True)
        for ci, g in enumerate(cands):
            print(f"  Cand {ci}: {g.to_dict()}", flush=True)

        # Phase A: Train all 4 candidate LoRA self-edits in HF + apply Gate 2B surgery + measure Anchors
        base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

        trained_meta: List[Dict[str, Any]] = []
        for ci, g in enumerate(cands):
            t_g = time.time()
            gid = g.genome_id()
            save_dir = out_dir / f"r{meta_r}_c{ci}_{gid}"
            mix_pairs, mix_counts = build_mixed_digestion_pool(
                g, rft_pairs, cft_pairs, exo_rw_pairs, target_pool_size=666, seed=2026 + meta_r * 100 + ci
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
                f"  [R{meta_r}C{ci} {gid}] mix={mix_counts} | AncNLLΔ={anc_nll - base_anchor_nll:+.4f} "
                f"| FwdKL={fwd_kl:.5f} | surg={surg_stats} ({time.time() - t_g:.1f}s)",
                flush=True,
            )

        del base
        gc.collect()
        torch.cuda.empty_cache()

        # Phase B: Evaluate all 4 round candidates STRICTLY on MBPP-Dev (N=43, k=4) via vLLM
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
                u, acc, rsn = compute_dev_meta_utility(
                    dev_pass_at_1=float(dev_sum["pass_at_1"]),
                    dev_pass_at_k=float(dev_sum["pass_at_k"]),
                    dev_ast_uniq=float(dev_sum["ast_unique_ratio"]),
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
                )
                round_recs.append(rec)
                print(
                    f"  [R{meta_r}C{ci} DEV] dev@1={rec.dev_pass_at_1:.4f} dev@4={rec.dev_pass_at_k:.4f} "
                    f"| ast={rec.dev_ast_uniq:.4f} | AncΔ={rec.anchor_nll_delta:+.4f} "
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
        atomic_write_json(out_dir / "pillar3_l1_progress.json", {"foraging_stats": foraging_stats, "rounds": round_logs})

    # Select finalists strictly from Dev-only history (zero Blind/HE peek!)
    r1_accepted = [r for r in policy.history if r.meta_round == 1 and r.immune_accepted]
    r1_best = max(r1_accepted, key=lambda r: r.utility) if r1_accepted else max([r for r in policy.history if r.meta_round == 1], key=lambda r: r.utility)
    champ = policy.elites(top_k=1, accepted_only=True)[0]
    r23_accepted = [r for r in policy.history if r.meta_round >= 2 and r.immune_accepted]
    r23_best = max(r23_accepted, key=lambda r: r.utility) if r23_accepted else None

    # =========================================================================
    # Stage 2: Untouched Blind Holdout Verification (MBPP-Blind 257 + HE 164, k=8)
    # =========================================================================
    eval_targets: List[Tuple[str, Optional[Path], Optional[Dict[str, Any]]]] = [
        ("base_gen0", None, None),
        ("static_rft_baseline", resolve_peft_ckpt_dir(static_rft_dir), policy.history[0].to_dict()),
        ("round1_best_accepted", resolve_peft_ckpt_dir(Path(r1_best.adapter_dir)), r1_best.to_dict()),
        ("meta_evolved_champion", resolve_peft_ckpt_dir(Path(champ.adapter_dir)), champ.to_dict()),
    ]
    if r23_best is not None and r23_best.genome.genome_id() != champ.genome.genome_id():
        eval_targets.append(("round23_best_evolved", resolve_peft_ckpt_dir(Path(r23_best.adapter_dir)), r23_best.to_dict()))

    # Deduplicate identical adapter dirs while keeping semantic labels
    print(f"\n[Stage 2 Blind Verification] Evaluating {len(eval_targets)} targets on MBPP-Blind(257)+HE(164), k=8...", flush=True)
    llm = LLM(
        model=model_id, dtype=vllm_dtype, enable_lora=True, max_lora_rank=32,
        gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True,
    )
    blind_summaries: Dict[str, Any] = {}
    blind_recs_by_tag: Dict[str, List[Dict[str, Any]]] = {}
    he_recs_by_tag: Dict[str, List[Dict[str, Any]]] = {}
    cached_by_ckpt: Dict[str, Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    try:
        for tag, ckpt, meta_rec in eval_targets:
            ck_key = str(ckpt) if ckpt is not None else "__BASE__"
            if ck_key in cached_by_ckpt:
                summ, bl_recs, he_recs = cached_by_ckpt[ck_key]
                blind_summaries[tag] = {**summ, "meta_record": meta_rec}
                blind_recs_by_tag[tag] = bl_recs
                he_recs_by_tag[tag] = he_recs
                continue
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
            summ = {
                "blind": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in bl_sum.items()},
                "humaneval": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in he_sum.items()},
                "elapsed_sec": round(time.time() - t_ev, 1),
            }
            cached_by_ckpt[ck_key] = (summ, bl_recs, he_recs)
            blind_summaries[tag] = {**summ, "meta_record": meta_rec}
            blind_recs_by_tag[tag] = bl_recs
            he_recs_by_tag[tag] = he_recs
            print(
                f"  [Blind Eval {tag:24s}] blind@1={bl_sum['pass_at_1']:.4f} blind@8={bl_sum['pass_at_k']:.4f} "
                f"| he@1={he_sum['pass_at_1']:.4f} he@8={he_sum['pass_at_k']:.4f} "
                f"| ast_uniq={bl_sum['ast_unique_ratio']:.4f} ({summ['elapsed_sec']}s)",
                flush=True,
            )
    finally:
        shutdown_vllm(llm)

    pairwise = {}
    for label, a_tag, b_tag in [
        ("champion_vs_base", "meta_evolved_champion", "base_gen0"),
        ("champion_vs_static_rft", "meta_evolved_champion", "static_rft_baseline"),
        ("champion_vs_round1_best", "meta_evolved_champion", "round1_best_accepted"),
        ("static_rft_vs_base", "static_rft_baseline", "base_gen0"),
    ]:
        pairwise[label] = {
            "blind": paired_bootstrap_ci(blind_recs_by_tag[a_tag], blind_recs_by_tag[b_tag]),
            "humaneval": paired_bootstrap_ci(he_recs_by_tag[a_tag], he_recs_by_tag[b_tag]),
        }

    final_payload = {
        "model_id": model_id,
        "gpu_name": gpu_name,
        "dtype": str(dtype),
        "base_anchor_nll": round(base_anchor_nll, 4),
        "foraging_stats": foraging_stats,
        "meta_evolution_rounds": round_logs,
        "final_policy_probs": policy.probs(),
        "champion_dev_record": champ.to_dict(),
        "blind_holdout_verification": blind_summaries,
        "paired_bootstrap_cis": pairwise,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    atomic_write_json(out_dir / "pillar3_l1_results.json", final_payload)
    print(f"[Pillar 3 L1 ALL DONE] Saved {out_dir / 'pillar3_l1_results.json'} in {final_payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
