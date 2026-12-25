#!/usr/bin/env python3
"""Asgard-LLM Gate 2E / Cross-Domain Continual Evolution: Code (MBPP/HE) + Verifiable Math (GSM8K + Math-AZR).

Falsifiable Cross-Domain Continual Learning & B2 Sleep Consolidation Experiment:
  - Evaluates 5 targets on THREE untouched orthogonal blind benchmarks (same vLLM engine, k=4):
      1. Coding: MBPP-Blind (257) + HumanEval (164) via fork-server sandbox
      2. Verifiable Math: GSM8K-Test (fixed N=300 subset) via exact numerical grading (ZERO LLM-judge)
      3. General World Knowledge Anchors (36): AnchorNLLΔ + Forward-KL to Base
  - 5-Way Comparison:
      1. `base_gen0`: Frozen Qwen2.5-Coder-1.5B-Instruct
      2. `code_specialist`: L1-V2 evolved recipe on MBPP-Train (Pure-KL + Gate 2B Soft Surgery)
      3. `math_azr_specialist`: Math-AZR Symbolic Oracle (Python `solve()`) + GSM8K-Train Frontier/CFT
         (Pure-KL + Gate 2B Soft Surgery)
      4. `seq_code_then_math_naive`: Sequential continual learning (Code -> Math, NO KL / NO Surgery / NO B2)
         directly testing Cross-Domain Catastrophic Forgetting!
      5. `asgard_crossdomain_b2_r16` (4x compressed avg_r=16) & `asgard_crossdomain_b2_r24` (2.67x avg_r=24):
         Gate 2D `cholesky_clipped_b2` Heterogeneous Sleep Consolidation fusing `code_specialist + math_azr_specialist`
         calibrated on Tri-Domain Sleep Activations (Anchors + Code + Math).
"""

from __future__ import annotations

import ctypes
import gc
import gzip
import hashlib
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

from asgard_consolidate_2d import ConsolidatedLayerResult, consolidate_adapter_bundle  # noqa: E402
from asgard_digest_2c import (  # noqa: E402
    build_cft_critique_pairs,
    build_host_prefix_rewrite_prompt,
    extract_teacher_prefix_hint,
    partition_foraging_tasks,
    train_rft_kl_anchor_epoch,
)
from asgard_math_azr import (  # noqa: E402
    MATH_AZR_TAXONOMY,
    MathAZRProposal,
    MathAntiContaminationGuard,
    MathTask,
    build_math_azr_proposer_prompt,
    build_math_cft_pairs,
    extract_math_answer,
    format_math_prompt,
    math_answers_equal,
    parse_math_azr_proposal,
    verify_math_azr_oracle_batch,
)
from asgard_meta_evolve_p3 import DigestionGenome, build_mixed_digestion_pool  # noqa: E402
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
    run_sandbox_batch_fast,
    tokenize_rft_pair,
    train_rft_epoch,
)


def _trim_host_ram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def shutdown_vllm(llm: Any) -> None:
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    _trim_host_ram()


def make_batches(tok: Any, texts: Sequence[str], bs: int = 4, max_len: int = 256) -> List[Dict[str, torch.Tensor]]:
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


def apply_gate2b_soft_surgery_inplace(
    peft_model: PeftModel,
    anchor_factors: Dict[str, AnchorSubspaceFactor],
    soft_lam: float,
) -> Dict[str, float]:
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


def snapshot_peft_scaled_factors(
    base_model: torch.nn.Module,
    adapter_dir: Path,
) -> Tuple[torch.nn.Module, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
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
    _trim_host_ram()
    return base_unloaded, factors


def save_consolidated_peft_adapter(
    base_model: torch.nn.Module,
    consolidated: Dict[str, ConsolidatedLayerResult],
    save_dir: Path,
    pad_to_rank: int,
    target_modules: List[str],
) -> torch.nn.Module:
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
    _trim_host_ram()
    return base_unloaded


def paired_bootstrap_ci(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    map_a = {r["task_id"]: float(r["pass_count"]) / max(float(r["num_k"]), 1.0) for r in recs_a}
    map_b = {r["task_id"]: float(r["pass_count"]) / max(float(r["num_k"]), 1.0) for r in recs_b}
    common = sorted(set(map_a) & set(map_b))
    diffs = np.array([map_a[t] - map_b[t] for t in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_tasks": len(common),
        "mean_diff": round(float(diffs.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "stat_sig_positive": bool(lo > 0.0),
    }


def evaluate_math_tasks_vllm(
    llm: Any,
    tok: Any,
    tasks: Sequence[MathTask],
    num_k: int = 4,
    temperature: float = 0.6,
    max_tokens: int = 384,
    lora_path: Optional[str] = None,
    lora_id: int = 1,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Evaluate verifiable math tasks on vLLM with exact deterministic numerical grading."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    chats: List[str] = []
    for t in tasks:
        msgs = [
            {"role": "system", "content": "You are a precise mathematical reasoner. End your final line with `#### <number>`."},
            {"role": "user", "content": t.prompt},
        ]
        chats.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    sp = SamplingParams(n=num_k, temperature=temperature, top_p=0.95, max_tokens=max_tokens)
    lreq = LoRARequest(f"math_eval_{lora_id}", lora_id, lora_path) if lora_path else None
    t0 = time.time()
    outs = llm.generate(chats, sp, lora_request=lreq)
    sec = round(time.time() - t0, 1)

    recs: List[Dict[str, Any]] = []
    p1_sum = pk_sum = maj_sum = 0.0
    for task, req_out in zip(tasks, outs):
        samples = []
        c_pass = 0
        pred_counts: Dict[str, int] = {}
        for o in req_out.outputs:
            pred = extract_math_answer(o.text)
            ok = math_answers_equal(pred, task.gold_answer)
            if ok:
                c_pass += 1
            if pred is not None:
                pred_counts[pred] = pred_counts.get(pred, 0) + 1
            samples.append({"raw": o.text, "pred": pred, "passed": ok})
        p1 = c_pass / float(max(num_k, 1))
        pk = 1.0 if c_pass > 0 else 0.0
        maj_pred = max(pred_counts.items(), key=lambda kv: kv[1])[0] if pred_counts else None
        maj_ok = 1.0 if math_answers_equal(maj_pred, task.gold_answer) else 0.0
        p1_sum += p1
        pk_sum += pk
        maj_sum += maj_ok
        recs.append({"task_id": task.task_id, "num_k": num_k, "pass_count": c_pass, "samples": samples})

    n = max(len(tasks), 1)
    summary = {
        "pass_at_1": round(p1_sum / n, 4),
        "pass_at_k": round(pk_sum / n, 4),
        "maj_at_k": round(maj_sum / n, 4),
        "elapsed_sec": sec,
    }
    return summary, recs


def load_crossdomain_splits(work_dir: Path) -> Dict[str, Any]:
    """Load zero-overlap Code (MBPP-Train/Blind + HumanEval) and Math (GSM8K-Train/Test-300) splits."""
    from datasets import load_dataset

    san = load_dataset("google-research-datasets/mbpp", "sanitized")
    full = load_dataset("google-research-datasets/mbpp", "full")

    def fmt_code(row: Dict[str, Any]) -> Dict[str, str]:
        tests = "\n".join(row.get("test_list", []))
        imp = "\n".join(row.get("test_imports", []))
        full_test = (imp + "\n" + tests).strip()
        prompt_txt = row.get("prompt") or row.get("text") or ""
        t0 = row["test_list"][0] if row.get("test_list") else ""
        prompt = f"{prompt_txt}\nYour code must pass tests using the exact function name implied by:\n{t0}"
        return {"task_id": f"mbpp_{row['task_id']}", "prompt": prompt, "test_code": full_test}

    blind_rows = [fmt_code(r) for r in san["test"]]
    dev_rows = [fmt_code(r) for r in san["validation"]]
    blind_ids = {r["task_id"] for r in blind_rows}
    dev_ids = {r["task_id"] for r in dev_rows}

    seen_tr: Set[str] = set()
    train_rows: List[Dict[str, str]] = []
    train_gold: Dict[str, str] = {}
    for sp in ("train", "validation"):
        for r in full[sp]:
            rec = fmt_code(r)
            tid = rec["task_id"]
            if tid in blind_ids or tid in dev_ids or tid in seen_tr:
                continue
            seen_tr.add(tid)
            train_rows.append(rec)
            train_gold[tid] = str(r.get("code", "")).strip()
    assert not (seen_tr & blind_ids) and not (seen_tr & dev_ids)

    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_rows = [
        {
            "task_id": row["task_id"],
            "prompt": f"Complete the following Python function strictly according to its docstring.\n\n{row['prompt']}",
            "test_code": f"{row['test']}\n\ncheck({row['entry_point']})",
        }
        for row in he_ds
    ]

    for fn, rows in [("mbpp_train.jsonl", train_rows), ("mbpp_blind.jsonl", blind_rows), ("humaneval.jsonl", he_rows)]:
        atomic_write_jsonl(work_dir / fn, rows)

    # GSM8K zero-overlap Train (500) + Untouched Test (fixed deterministic 300 subset)
    gsm = load_dataset("openai/gsm8k", "main")
    math_train: List[MathTask] = []
    for i, r in enumerate(list(gsm["train"])[:500]):
        ans = extract_math_answer(r["answer"])
        if ans is not None:
            math_train.append(MathTask(f"gsm_tr_{i}", format_math_prompt(r["question"]), ans, r["answer"], "gsm8k_train"))

    test_all = list(gsm["test"])
    rng = random.Random(2026)
    test_idx = sorted(rng.sample(range(len(test_all)), 300))
    math_test: List[MathTask] = []
    heldout_math_qs: List[str] = [r["question"] for r in test_all]
    for i in test_idx:
        r = test_all[i]
        ans = extract_math_answer(r["answer"])
        if ans is not None:
            math_test.append(MathTask(f"gsm_te_{i}", format_math_prompt(r["question"]), ans, r["answer"], "gsm8k_test"))

    sleep_code_texts = [
        f"### Problem:\n{r['prompt']}\n\n### Solution:\n```python\n{r['code']}\n```"
        for r in list(san["train"])[:24]
    ]
    sleep_math_texts = [
        f"{t.prompt}\n\n{t.gold_solution}" for t in math_train[:24]
    ]
    return {
        "code_train": load_tasks_jsonl(str(work_dir / "mbpp_train.jsonl")),
        "code_blind": load_tasks_jsonl(str(work_dir / "mbpp_blind.jsonl")),
        "code_he": load_tasks_jsonl(str(work_dir / "humaneval.jsonl")),
        "code_train_gold": train_gold,
        "code_forbidden": blind_ids | dev_ids | {r["task_id"] for r in he_rows},
        "math_train": math_train,
        "math_test": math_test,
        "math_guard": MathAntiContaminationGuard(heldout_math_qs),
        "sleep_code_texts": sleep_code_texts,
        "sleep_math_texts": sleep_math_texts,
    }


def forage_code_and_math_pools(
    model_id: str,
    vllm_dtype: str,
    splits: Dict[str, Any],
    cum_pool: Dict[str, Any],
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], Dict[str, Any]]:
    """Single vLLM pass to mine BOTH Code (L1-V2 MBPP-Train) AND Math (Math-AZR Symbolic Oracle + GSM8K-Train)."""
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sbx_workers = min(8, max(2, os.cpu_count() or 2))

    llm = LLM(model=model_id, dtype=vllm_dtype, gpu_memory_utilization=0.72, max_model_len=1280, enforce_eager=True)
    try:
        # ---- 1) Code Foraging (MBPP-Train 421 ONLY) ----
        train_tasks: List[CodeTask] = splits["code_train"]
        train_gold: Dict[str, str] = splits["code_train_gold"]
        forbidden: Set[str] = splits["code_forbidden"]
        pmap_c = {t.task_id: t.prompt for t in train_tasks}

        rft_pairs: List[Tuple[str, str]] = []
        for tid, bucket in cum_pool.items():
            if tid in pmap_c:
                sols = list(bucket.values()) if isinstance(bucket, dict) else list(bucket)
                for resp in sols:
                    rs = str(resp).strip()
                    if not rs.startswith("```"):
                        rs = f"```python\n{rs}\n```"
                    rft_pairs.append((pmap_c[tid], rs))

        tr_sum, tr_recs = evaluate_tasks(
            None, tok, train_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0,
            device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=None,
        )
        part = partition_foraging_tasks(tr_recs, forbidden_task_ids=forbidden)
        gold_jobs, gmap = {}, {}
        for idx, t in enumerate(train_tasks):
            gc_c = train_gold.get(t.task_id, "").strip()
            if gc_c:
                gold_jobs[(idx, gc_c)] = (gc_c, t.test_code)
                gmap[(idx, gc_c)] = t.task_id
        gres = run_sandbox_batch_fast(gold_jobs, timeout_sec=3.0, workers=sbx_workers)
        vgold = {gmap[k]: train_gold[gmap[k]] for k, r in gres.items() if r.passed}
        vfix = dict(vgold)
        for t in train_tasks:
            b = cum_pool.get(t.task_id)
            if b:
                raw_r = next(iter(b.values())) if isinstance(b, dict) else b[0]
                vfix[t.task_id] = extract_python_code(str(raw_r))
        cft_c, _ = build_cft_critique_pairs(tr_recs, pmap_c, vfix, forbidden_task_ids=forbidden, max_per_task=2)

        hard_c = [tid for tid in part.unsolved_hard_ids if tid in vgold]
        rw_p = []
        for tid in hard_c:
            hint = extract_teacher_prefix_hint(vgold[tid], prefix_ratio=0.35)
            msgs = [
                {"role": "system", "content": "You are an expert Python programmer. Return concise, correct Python code."},
                {"role": "user", "content": build_host_prefix_rewrite_prompt(pmap_c[tid], hint)},
            ]
            rw_p.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        rw_o = llm.generate(rw_p, SamplingParams(n=4, temperature=0.65, top_p=0.95, max_tokens=384)) if rw_p else []
        rw_j, rw_m = {}, {}
        tbyid = {t.task_id: t for t in train_tasks}
        for i, (tid, ro) in enumerate(zip(hard_c, rw_o)):
            for j, cand in enumerate(ro.outputs):
                code = extract_python_code(cand.text)
                if code:
                    rw_j[(i * 10 + j, code)] = (code, tbyid[tid].test_code)
                    rw_m[(i * 10 + j, code)] = (tid, f"```python\n{code}\n```")
        rw_r = run_sandbox_batch_fast(rw_j, timeout_sec=3.0, workers=sbx_workers) if rw_j else {}
        exo_c, seen_rw = [], {}
        for k, res in rw_r.items():
            if res.passed:
                tid, fcd = rw_m[k]
                if seen_rw.get(tid, 0) < 2:
                    seen_rw[tid] = seen_rw.get(tid, 0) + 1
                    exo_c.append((pmap_c[tid], fcd))

        code_mix, code_counts = build_mixed_digestion_pool(
            DigestionGenome(0.25, 0.20, 0.25, 2.0, 5e-5), rft_pairs, cft_c, exo_c, target_pool_size=600, seed=2027
        )

        # ---- 2A) Zero-Data Math-AZR Symbolic Oracle Proposing (128 candidates) ----
        rng = random.Random(2027)
        cats = [rng.choice(MATH_AZR_TAXONOMY) for _ in range(64)]
        m_chats = []
        for cat in cats:
            msgs = [
                {"role": "system", "content": "You are an expert math competition author."},
                {"role": "user", "content": build_math_azr_proposer_prompt(cat, rng)},
            ]
            m_chats.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        m_outs = llm.generate(m_chats, SamplingParams(n=2, temperature=0.85, top_p=0.95, max_tokens=512))
        parsed_cands = []
        for cat, ro in zip(cats, m_outs):
            for o in ro.outputs:
                p = parse_math_azr_proposal(o.text)
                if p is not None:
                    parsed_cands.append((cat["cid"], p[0], p[1]))
        oracle_ans = verify_math_azr_oracle_batch([c[2] for c in parsed_cands], workers=sbx_workers)
        m_guard: MathAntiContaminationGuard = splits["math_guard"]
        azr_math_tasks: List[MathTask] = []
        azr_blocked = 0
        for idx, ((cid, prob, scode), ans) in enumerate(zip(parsed_cands, oracle_ans)):
            if ans is None:
                continue
            ok, reason, ov = m_guard.check_and_register(prob)
            if not ok:
                if "HELDOUT" in reason:
                    azr_blocked += 1
                continue
            azr_math_tasks.append(
                MathTask(f"mazr_{idx:03d}", format_math_prompt(prob), ans, f"```python\n{scode}\n```\n#### {ans}", "math_azr")
            )

        azr_msum, azr_mrecs = (
            evaluate_math_tasks_vllm(llm, tok, azr_math_tasks, num_k=4, temperature=0.6, max_tokens=384)
            if azr_math_tasks else ({"pass_at_1": 0.0}, [])
        )
        azr_by_id = {t.task_id: t for t in azr_math_tasks}
        math_azr_frontier_pairs: List[Tuple[str, str]] = []
        n_mazr_frontier = 0
        for rec in azr_mrecs:
            t = azr_by_id[rec["task_id"]]
            c = rec["pass_count"]
            if 0 < c < rec["num_k"]:
                n_mazr_frontier += 1
                for s in rec["samples"]:
                    if s["passed"]:
                        math_azr_frontier_pairs.append((t.prompt, s["raw"].strip()))
                        break

        # ---- 2B) GSM8K-Train (500) Active Foraging (On-Policy Frontier + CFT + Gold) ----
        m_train: List[MathTask] = splits["math_train"]
        mtr_sum, mtr_recs = evaluate_math_tasks_vllm(llm, tok, m_train, num_k=2, temperature=0.6, max_tokens=384)
        mt_by_id = {t.task_id: t for t in m_train}
        math_onpolicy: List[Tuple[str, str]] = []
        math_gold_hard: List[Tuple[str, str]] = []
        vsol_map: Dict[str, str] = {}
        gans_map: Dict[str, str] = {}
        pmap_m: Dict[str, str] = {}
        n_m_easy = n_m_front = n_m_hard = 0
        for rec in mtr_recs:
            t = mt_by_id[rec["task_id"]]
            pmap_m[t.task_id] = t.prompt
            gans_map[t.task_id] = t.gold_answer
            c = rec["pass_count"]
            if c == 0:
                n_m_hard += 1
                vsol_map[t.task_id] = t.gold_solution
                math_gold_hard.append((t.prompt, t.gold_solution))
            elif c < rec["num_k"]:
                n_m_front += 1
                for s in rec["samples"]:
                    if s["passed"]:
                        vsol_map[t.task_id] = s["raw"].strip()
                        math_onpolicy.append((t.prompt, s["raw"].strip()))
                        break
            else:
                n_m_easy += 1
                for s in rec["samples"]:
                    if s["passed"]:
                        math_onpolicy.append((t.prompt, s["raw"].strip()))
                        break

        math_cft = build_math_cft_pairs(mtr_recs, pmap_m, vsol_map, gans_map, max_per_task=1)
        rng.shuffle(math_onpolicy)
        rng.shuffle(math_cft)
        rng.shuffle(math_gold_hard)
        # Balanced verifiable math digestion pool: Math-AZR Frontier + GSM8K On-Policy + 20% Math-CFT + Hard Gold
        math_mix = math_azr_frontier_pairs + math_onpolicy[:340] + math_cft[:120] + math_gold_hard[:120]
        rng.shuffle(math_mix)
    finally:
        shutdown_vllm(llm)

    stats = {
        "code_train_base_pass1": round(float(tr_sum["pass_at_1"]), 4),
        "code_mix_counts": code_counts,
        "math_azr_parsed": len(parsed_cands),
        "math_azr_oracle_clean": len(azr_math_tasks),
        "math_azr_heldout_blocked": azr_blocked,
        "math_azr_blind_pass1": azr_msum["pass_at_1"],
        "math_azr_frontier": n_mazr_frontier,
        "gsm8k_train_base_pass1": mtr_sum["pass_at_1"],
        "gsm8k_partition": {"easy": n_m_easy, "frontier": n_m_front, "hard": n_m_hard},
        "math_mix_size": len(math_mix),
        "math_cft_used": min(len(math_cft), 120),
    }
    print(f"[Stage 1 Cross-Domain Foraging DONE] {stats}", flush=True)
    return code_mix, math_mix, stats


def train_adapter(
    name: str,
    model_id: str,
    compute_dtype: torch.dtype,
    tok: Any,
    pairs: List[Tuple[str, str]],
    anchors: List[str],
    anchor_factors: Optional[Dict[str, AnchorSubspaceFactor]],
    save_dir: Path,
    target_modules: List[str],
    init_from_dir: Optional[Path] = None,
    kl_beta: float = 0.25,
    soft_lam: Optional[float] = 2.0,
    lr: float = 5e-5,
    max_steps: int = 180,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    base_model.config.use_cache = False
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    torch.manual_seed(seed)
    random.seed(seed)
    if init_from_dir is not None:
        pm = PeftModel.from_pretrained(base_model, str(init_from_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05,
            target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
        )
        pm = get_peft_model(base_model, lora_cfg)

    n_ep = max(2, math.ceil(max_steps / max(1, math.ceil(len(pairs) / 4.0))) + 1)
    if kl_beta > 0.0:
        tr = train_rft_kl_anchor_epoch(
            pm, tok, pairs, tokenize_rft_pair, anchors,
            max_seq_len=768, lr=lr, epochs=n_ep, grad_accum=2, max_grad_norm=1.0,
            device=torch.device("cuda"), kl_beta=kl_beta, anchor_nll_beta=0.0,
            anchor_reg_interval=4, anchor_batch_size=2, anchor_max_len=192,
            use_fp16_scaler=(compute_dtype == torch.float16), max_opt_steps=max_steps, train_batch_size=2,
        )
        loss_v, steps_v = float(tr["train_loss"]), int(tr["opt_steps"])
    else:
        tr = train_rft_epoch(
            pm, tok, pairs, max_seq_len=768, lr=lr, epochs=n_ep, grad_accum=2, max_grad_norm=1.0,
            device=torch.device("cuda"), use_fp16_scaler=(compute_dtype == torch.float16),
            max_opt_steps=max_steps, train_batch_size=2,
        )
        loss_v, steps_v = (float(tr[0]), int(tr[2])) if isinstance(tr, tuple) else (float(tr.get("train_loss", 0.0)), int(tr.get("opt_steps", max_steps)))

    base_model.gradient_checkpointing_disable()
    pm.eval()
    surg = apply_gate2b_soft_surgery_inplace(pm, anchor_factors, soft_lam=soft_lam) if (soft_lam is not None and anchor_factors is not None) else {}
    save_dir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(str(save_dir))
    anc_nll = float(compute_anchor_nll(pm, tok, anchors, 512, torch.device("cuda")))
    fwd_kl = float(compute_forward_kl_to_base(pm, tok, anchors, 512, torch.device("cuda")))
    del pm, base_model
    _trim_host_ram()
    res = {
        "name": name, "n_pairs": len(pairs), "kl_beta": kl_beta, "soft_lam": soft_lam,
        "steps": steps_v, "loss": round(loss_v, 4), "anchor_nll": round(anc_nll, 4),
        "forward_kl_to_base": round(fwd_kl, 6), "surgery": surg, "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[Train {name}] {res}", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    work_dir = Path("/content/asgard_cd")
    out_dir = work_dir / "out"
    ckpt_root = work_dir / "ckpts"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    vllm_dtype = "bfloat16" if cc_major >= 8 else "float16"
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    print(f"[Cross-Domain Code+Math] GPU={gpu_name} (cc={cc_major}) | dtype={vllm_dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    anchors = default_anchors()
    anc_batches = make_batches(tok, anchors, bs=4, max_len=256)
    splits = load_crossdomain_splits(work_dir)

    with gzip.open(work_dir / "cum_state.json.gz", "rt", encoding="utf-8") as gf:
        cum_pool = json.load(gf)["cumulative_pool"]

    # Stage 0: Frozen-base Anchor NLL + AnchorSubspaceFactors
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0})
    base_model.eval()
    base_anc_nll = float(compute_anchor_nll(base_model, tok, anchors, 512, torch.device("cuda")))
    col = AnchorSubspaceCollector(base_model, max_rank_k=128, max_tokens=1024)
    col.attach()
    anchor_factors = col.collect(anc_batches, device=torch.device("cuda"))
    col.remove()
    del base_model
    _trim_host_ram()
    print(f"[Stage 0] base_anchor_nll={base_anc_nll:.4f}", flush=True)

    # Stage 1: Unified Code + Math-AZR/GSM8K Foraging
    code_mix, math_mix, forage_stats = forage_code_and_math_pools(model_id, vllm_dtype, splits, cum_pool)

    # Stage 2: Train 3 Adapters (Code Specialist, Math-AZR Specialist, Naive Sequential Code->Math)
    code_dir = ckpt_root / "code_specialist"
    math_dir = ckpt_root / "math_azr_specialist"
    seq_dir = ckpt_root / "seq_code_then_math_naive"

    tr_code = train_adapter(
        "code_specialist", model_id, compute_dtype, tok, code_mix, anchors, anchor_factors,
        code_dir, target_modules, kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=160, seed=101,
    )
    tr_code["anchor_nll_delta"] = round(tr_code["anchor_nll"] - base_anc_nll, 4)

    tr_math = train_adapter(
        "math_azr_specialist", model_id, compute_dtype, tok, math_mix, anchors, anchor_factors,
        math_dir, target_modules, kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=180, seed=202,
    )
    tr_math["anchor_nll_delta"] = round(tr_math["anchor_nll"] - base_anc_nll, 4)

    tr_seq = train_adapter(
        "seq_code_then_math_naive", model_id, compute_dtype, tok, math_mix, anchors, None,
        seq_dir, target_modules, init_from_dir=code_dir, kl_beta=0.0, soft_lam=None, lr=5e-5, max_steps=180, seed=202,
    )
    tr_seq["anchor_nll_delta"] = round(tr_seq["anchor_nll"] - base_anc_nll, 4)

    del anchor_factors
    _trim_host_ram()

    # Stage 3: Tri-Domain Gate 2D B2 Sleep Consolidation (Anchors + Code + Math calibration)
    b2_r16_dir = ckpt_root / "asgard_crossdomain_b2_r16"
    b2_r24_dir = ckpt_root / "asgard_crossdomain_b2_r24"
    sleep_texts = list(anchors[:24]) + list(splits["sleep_code_texts"][:24]) + list(splits["sleep_math_texts"][:24])
    sleep_batches = make_batches(tok, sleep_texts, bs=4, max_len=256)

    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0})
    base_model.eval()
    col_s = AnchorSubspaceCollector(base_model, max_rank_k=128, max_tokens=1024)
    col_s.attach()
    sleep_factors = col_s.collect(sleep_batches, device=torch.device("cuda"))
    col_s.remove()

    base_model, fac_code = snapshot_peft_scaled_factors(base_model, code_dir)
    base_model, fac_math = snapshot_peft_scaled_factors(base_model, math_dir)

    b2_reports: Dict[str, Any] = {}
    for tag, avg_r, sdir in [("asgard_crossdomain_b2_r16", 16, b2_r16_dir), ("asgard_crossdomain_b2_r24", 24, b2_r24_dir)]:
        t_b2 = time.time()
        layers, summ = consolidate_adapter_bundle(
            [fac_code, fac_math], [0.50, 0.50], sleep_factors, AnchorSubspaceCollector.canonical_input_key,
            method="cholesky_clipped_b2", target_avg_rank=avg_r, heterogeneous_rank=True,
            min_rank=4, max_rank=32, damping_ratio=5e-2, eig_clip_ratio=25.0,
        )
        base_model = save_consolidated_peft_adapter(base_model, layers, sdir, pad_to_rank=32, target_modules=target_modules)
        pm_ev = PeftModel.from_pretrained(base_model, str(sdir))
        pm_ev.eval()
        anll = float(compute_anchor_nll(pm_ev, tok, anchors, 512, torch.device("cuda")))
        fkl = float(compute_forward_kl_to_base(pm_ev, tok, anchors, 512, torch.device("cuda")))
        base_model = pm_ev.unload()
        del pm_ev
        _trim_host_ram()
        b2_reports[tag] = {
            "anchor_nll": round(anll, 4), "anchor_nll_delta": round(anll - base_anc_nll, 4),
            "forward_kl_to_base": round(fkl, 6), "elapsed_sec": round(time.time() - t_b2, 1),
            "consolidation_summary": summ,
        }
        print(f"[Stage 3 Tri-Domain B2 {tag}] {b2_reports[tag]}", flush=True)

    del base_model, fac_code, fac_math, sleep_factors
    _trim_host_ram()

    # Stage 4: Untouched Tri-Domain Blind Holdout Verification (MBPP-Blind 257 + HE 164 + GSM8K-Test 300, k=4)
    from vllm import LLM

    targets: List[Tuple[str, Optional[Path]]] = [
        ("base_gen0", None),
        ("code_specialist", code_dir),
        ("math_azr_specialist", math_dir),
        ("seq_code_then_math_naive", seq_dir),
        ("asgard_crossdomain_b2_r16", b2_r16_dir),
        ("asgard_crossdomain_b2_r24", b2_r24_dir),
    ]
    nll_map = {
        "base_gen0": (0.0, 0.0),
        "code_specialist": (tr_code["anchor_nll_delta"], tr_code["forward_kl_to_base"]),
        "math_azr_specialist": (tr_math["anchor_nll_delta"], tr_math["forward_kl_to_base"]),
        "seq_code_then_math_naive": (tr_seq["anchor_nll_delta"], tr_seq["forward_kl_to_base"]),
        "asgard_crossdomain_b2_r16": (b2_reports["asgard_crossdomain_b2_r16"]["anchor_nll_delta"], b2_reports["asgard_crossdomain_b2_r16"]["forward_kl_to_base"]),
        "asgard_crossdomain_b2_r24": (b2_reports["asgard_crossdomain_b2_r24"]["anchor_nll_delta"], b2_reports["asgard_crossdomain_b2_r24"]["forward_kl_to_base"]),
    }

    llm = LLM(
        model=model_id, dtype=vllm_dtype, gpu_memory_utilization=0.72,
        max_model_len=1024, enforce_eager=True, enable_lora=True, max_lora_rank=32,
    )
    eval_res: Dict[str, Any] = {}
    mbpp_recs, he_recs, gsm_recs = {}, {}, {}
    try:
        for idx, (label, adir) in enumerate(targets, start=1):
            lp = str(adir) if adir is not None else None
            b_sum, b_rec = evaluate_tasks(
                None, tok, splits["code_blind"], num_k=4, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=lp,
            )
            h_sum, h_rec = evaluate_tasks(
                None, tok, splits["code_he"], num_k=4, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=lp,
            )
            g_sum, g_rec = evaluate_math_tasks_vllm(
                llm, tok, splits["math_test"], num_k=4, temperature=0.6, max_tokens=384, lora_path=lp, lora_id=idx + 10,
            )
            mbpp_recs[label], he_recs[label], gsm_recs[label] = b_rec, h_rec, g_rec
            anc_d, fkl = nll_map[label]
            row = {
                "mbpp_blind_pass1": round(float(b_sum["pass_at_1"]), 4),
                "mbpp_blind_pass4": round(float(b_sum["pass_at_k"]), 4),
                "he_pass1": round(float(h_sum["pass_at_1"]), 4),
                "he_pass4": round(float(h_sum["pass_at_k"]), 4),
                "gsm8k_pass1": g_sum["pass_at_1"],
                "gsm8k_maj4": g_sum["maj_at_k"],
                "gsm8k_pass4": g_sum["pass_at_k"],
                "anchor_nll_delta": anc_d,
                "forward_kl_to_base": fkl,
            }
            eval_res[label] = row
            print(f"[Cross-Domain Eval {label}] {row}", flush=True)
    finally:
        shutdown_vllm(llm)

    cis: Dict[str, Any] = {}
    for label in ("code_specialist", "math_azr_specialist", "seq_code_then_math_naive", "asgard_crossdomain_b2_r16", "asgard_crossdomain_b2_r24"):
        cis[f"{label}_vs_base"] = {
            "mbpp_blind": paired_bootstrap_ci(mbpp_recs[label], mbpp_recs["base_gen0"]),
            "humaneval": paired_bootstrap_ci(he_recs[label], he_recs["base_gen0"]),
            "gsm8k": paired_bootstrap_ci(gsm_recs[label], gsm_recs["base_gen0"]),
        }
    cis["b2_r16_vs_seq_naive"] = {
        "mbpp_blind": paired_bootstrap_ci(mbpp_recs["asgard_crossdomain_b2_r16"], mbpp_recs["seq_code_then_math_naive"]),
        "humaneval": paired_bootstrap_ci(he_recs["asgard_crossdomain_b2_r16"], he_recs["seq_code_then_math_naive"]),
        "gsm8k": paired_bootstrap_ci(gsm_recs["asgard_crossdomain_b2_r16"], gsm_recs["seq_code_then_math_naive"]),
    }

    payload = {
        "experiment": "Gate 2E / Cross-Domain Continual Evolution: Code (MBPP+HE) + Verifiable Math (Math-AZR+GSM8K)",
        "model_id": model_id, "gpu_name": gpu_name, "vllm_dtype": vllm_dtype,
        "base_anchor_nll": round(base_anc_nll, 4),
        "foraging_stats": forage_stats,
        "train_code": tr_code, "train_math": tr_math, "train_seq_naive": tr_seq,
        "tri_domain_b2": b2_reports,
        "final_crossdomain_eval": eval_res,
        "paired_bootstrap_cis": cis,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    atomic_write_json(out_dir / "crossdomain_code_math_results.json", payload)
    print(f"[Cross-Domain COMPLETE] Saved {out_dir / 'crossdomain_code_math_results.json'} in {payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
