#!/usr/bin/env python3
"""Asgard-LLM Gate 2F: Quad-Domain Continual Evolution (Code + Math + Zero-Data Formal Logic + Anchors).

Directly tests TWO capstone scientific hypotheses on 901 untouched blind tasks + 36 General Anchors:
  - Benchmarks (STRICT ZERO OVERLAP, same vLLM engine, k=4, deterministic graders):
      1. Coding: MBPP-Blind (257) + HumanEval (164) via isolated fork-server sandbox
      2. Verifiable Math: GSM8K-Test (240 fixed subset) via exact numerical grading
      3. Verifiable Formal Logic (ZERO EXTERNAL TRAIN DATA): BBH-Logic-Blind (240 = 60 x 4 subtasks:
         boolean_expressions, web_of_lies, navigate, tracking_shuffled_objects_five_objects)
      4. General World-Knowledge Preservation: Anchors (36) -> AnchorNLLΔ & Forward-KL to Base
  - Hypothesis 1 (Orthogonal-Domain Rank-Capacity Scaling Law at M = 3 Specialists, eff_r = 96, 110.8M params):
      Compare 3-specialist B2 consolidation (`code_specialist + math_azr_specialist + logic_azr_specialist`)
      at `avg r = 16 (6.0x)`, `avg r = 24 (4.0x, clipped hetero vs unweighted baseline)`, and `avg r = 32 (3.0x)`
      against 3-stage naive sequential continual training (`seq_code_math_logic_naive`).
  - Hypothesis 2 (B1-ZeroLag Prototype Epigenetic Router vs Single B2 Super-Plasmid):
      Extract frozen-base prompt hidden states (calibrated strictly on training/anchor pools — ZERO blind
      leakage!) to route every query at token 0 (`0`-step lag) to `{code, math, logic, __base_core__}`,
      measuring exact routing accuracy, anchor dormancy, and 901-task blind pass@1 alongside B2.
"""

from __future__ import annotations

import ctypes
import gc
import gzip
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
from asgard_logic_azr import (  # noqa: E402
    LOGIC_AZR_TAXONOMY,
    B1ZeroLagPrototypeRouter,
    LogicAZRProposal,
    LogicAntiContaminationGuard,
    LogicTask,
    build_logic_azr_proposer_prompt,
    build_logic_cft_pairs,
    extract_logic_answer,
    format_logic_prompt,
    logic_answers_equal,
    parse_logic_azr_proposal,
    verify_logic_azr_oracle_batch,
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


BBH_LOGIC_CONFIGS: Tuple[Tuple[str, str], ...] = (
    ("boolean_expressions", "boolean"),
    ("web_of_lies", "yesno"),
    ("navigate", "yesno"),
    ("tracking_shuffled_objects_five_objects", "mcq5"),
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


@torch.no_grad()
def extract_prompt_embeddings(
    base_model: torch.nn.Module,
    tok: Any,
    prompts: Sequence[str],
    bs: int = 8,
    max_len: int = 256,
) -> np.ndarray:
    """
    @brief Extract mean+last pooled last-layer hidden representations from frozen base for B1-ZeroLag routing.
    @param base_model [IN] Frozen causal LM on GPU.
    @param prompts [IN] Plain user prompt strings (no answers, zero future information).
    @invariant Read-only forward pass; never mutates base weights.
    """
    device = next(base_model.parameters()).device
    backbone = base_model.model if hasattr(base_model, "model") else base_model
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    chunks: List[np.ndarray] = []
    try:
        for s in range(0, len(prompts), bs):
            batch_txt = list(prompts[s : s + bs])
            enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
            h = out.last_hidden_state.float()  # [B, T, d]
            m_f = mask.unsqueeze(-1).float()
            mean_h = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            last_idx = mask.sum(dim=1).clamp_min(1) - 1
            last_h = h[torch.arange(h.shape[0], device=device), last_idx]
            feat = torch.cat([mean_h, last_h], dim=-1)
            chunks.append(feat.cpu().numpy())
    finally:
        tok.padding_side = orig_side
    return np.concatenate(chunks, axis=0)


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
) -> Dict[str, Any]:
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
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    chats = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": "You are a precise mathematical reasoner. End your final line with `#### <number>`."},
                {"role": "user", "content": t.prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in tasks
    ]
    sp = SamplingParams(n=num_k, temperature=temperature, top_p=0.95, max_tokens=max_tokens)
    lreq = LoRARequest(f"math_eval_{lora_id}", lora_id, lora_path) if lora_path else None
    t0 = time.time()
    outs = llm.generate(chats, sp, lora_request=lreq)
    sec = round(time.time() - t0, 1)

    recs: List[Dict[str, Any]] = []
    p1_sum = pk_sum = maj_sum = 0.0
    for task, req_out in zip(tasks, outs):
        samples, c_pass, pred_counts = [], 0, {}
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
    return {
        "pass_at_1": round(p1_sum / n, 4),
        "pass_at_k": round(pk_sum / n, 4),
        "maj_at_k": round(maj_sum / n, 4),
        "elapsed_sec": sec,
    }, recs


def evaluate_logic_tasks_vllm(
    llm: Any,
    tok: Any,
    tasks: Sequence[LogicTask],
    num_k: int = 4,
    temperature: float = 0.6,
    max_tokens: int = 384,
    lora_path: Optional[str] = None,
    lora_id: int = 1,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate formal-logic / BBH tasks on vLLM with exact deterministic schema grading."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    chats = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": "You are a precise formal-logic reasoner. Track every state explicitly and end with `#### <answer>`."},
                {"role": "user", "content": t.prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in tasks
    ]
    sp = SamplingParams(n=num_k, temperature=temperature, top_p=0.95, max_tokens=max_tokens)
    lreq = LoRARequest(f"logic_eval_{lora_id}", lora_id, lora_path) if lora_path else None
    t0 = time.time()
    outs = llm.generate(chats, sp, lora_request=lreq)
    sec = round(time.time() - t0, 1)

    recs: List[Dict[str, Any]] = []
    p1_sum = pk_sum = maj_sum = 0.0
    sub_sums: Dict[str, List[float]] = {}
    for task, req_out in zip(tasks, outs):
        samples, c_pass, pred_counts = [], 0, {}
        for o in req_out.outputs:
            pred = extract_logic_answer(o.text, task.schema)
            ok = logic_answers_equal(pred, task.gold_answer, task.schema)
            if ok:
                c_pass += 1
            if pred is not None:
                pred_counts[pred] = pred_counts.get(pred, 0) + 1
            samples.append({"raw": o.text, "pred": pred, "passed": ok})
        p1 = c_pass / float(max(num_k, 1))
        pk = 1.0 if c_pass > 0 else 0.0
        maj_pred = max(pred_counts.items(), key=lambda kv: kv[1])[0] if pred_counts else None
        maj_ok = 1.0 if logic_answers_equal(maj_pred, task.gold_answer, task.schema) else 0.0
        p1_sum += p1
        pk_sum += pk
        maj_sum += maj_ok
        sub_sums.setdefault(task.subtask, []).append(p1)
        recs.append({"task_id": task.task_id, "subtask": task.subtask, "num_k": num_k, "pass_count": c_pass, "samples": samples})

    n = max(len(tasks), 1)
    by_sub = {k: round(float(np.mean(v)), 4) for k, v in sorted(sub_sums.items())}
    return {
        "pass_at_1": round(p1_sum / n, 4),
        "pass_at_k": round(pk_sum / n, 4),
        "maj_at_k": round(maj_sum / n, 4),
        "by_subtask": by_sub,
        "elapsed_sec": sec,
    }, recs


def load_quad_domain_splits(work_dir: Path) -> Dict[str, Any]:
    """Load zero-overlap Code (MBPP+HE), Math (GSM8K), and Untouched Formal Logic (BBH-Logic-240) splits."""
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

    # GSM8K zero-overlap Train (450) + Untouched Test (fixed 240 subset)
    gsm = load_dataset("openai/gsm8k", "main")
    math_train: List[MathTask] = []
    for i, r in enumerate(list(gsm["train"])[:450]):
        ans = extract_math_answer(r["answer"])
        if ans is not None:
            math_train.append(MathTask(f"gsm_tr_{i}", format_math_prompt(r["question"]), ans, r["answer"], "gsm8k_train"))

    test_all = list(gsm["test"])
    rng = random.Random(2026)
    test_idx = sorted(rng.sample(range(len(test_all)), 240))
    math_test: List[MathTask] = []
    math_test_raw_q: List[str] = []
    for idx in test_idx:
        r = test_all[idx]
        ans = extract_math_answer(r["answer"])
        if ans is not None:
            math_test.append(MathTask(f"gsm_te_{idx}", format_math_prompt(r["question"]), ans, r["answer"], "gsm8k_test"))
            math_test_raw_q.append(r["question"])

    # BBH Formal Logic (STRICT UNTOUCHED BLIND ONLY — 60 x 4 = 240 real tasks, ZERO train split!)
    bbh_blind: List[LogicTask] = []
    bbh_raw_q: List[str] = []
    rng_bbh = random.Random(202608)
    for cfg_name, schema in BBH_LOGIC_CONFIGS:
        ds = list(load_dataset("lukaemon/bbh", cfg_name, split="test"))
        pick = sorted(rng_bbh.sample(range(len(ds)), min(60, len(ds))))
        for idx in pick:
            row = ds[idx]
            inp = str(row["input"]).strip()
            tgt = str(row["target"]).strip()
            bbh_blind.append(LogicTask(f"bbh_{cfg_name}_{idx}", cfg_name, schema, format_logic_prompt(inp, schema), tgt, "bbh_blind"))
            bbh_raw_q.append(inp)

    return {
        "code_train": load_tasks_jsonl(work_dir / "mbpp_train.jsonl"),
        "code_blind": load_tasks_jsonl(work_dir / "mbpp_blind.jsonl"),
        "code_he": load_tasks_jsonl(work_dir / "humaneval.jsonl"),
        "code_train_gold": train_gold,
        "code_forbidden": blind_ids | dev_ids | {r["task_id"] for r in he_rows},
        "math_train": math_train,
        "math_test": math_test,
        "math_guard": MathAntiContaminationGuard(math_test_raw_q),
        "bbh_blind": bbh_blind,
        "bbh_raw_q": bbh_raw_q,
        "sleep_code_texts": [r["prompt"] for r in train_rows[:32]],
        "sleep_math_texts": [t.prompt for t in math_train[:32]],
    }


def forage_all_three_domains(
    model_id: str,
    vllm_dtype: str,
    splits: Dict[str, Any],
    cum_pool: Dict[str, Any],
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]], List[str], Dict[str, Any]]:
    """
    @brief Single vLLM foraging phase for Code (MBPP-Train), Math (Math-AZR + GSM8K-Train), and Zero-Data Logic-AZR.
    @invariant Zero MBPP-Blind, HumanEval, GSM8K-Test, or BBH-Logic-Blind tasks are ever used for training.
    """
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sbx_workers = min(8, max(2, os.cpu_count() or 2))
    llm = LLM(model=model_id, dtype=vllm_dtype, gpu_memory_utilization=0.72, max_model_len=1280, enforce_eager=True)
    rng = random.Random(202609)
    stats: Dict[str, Any] = {}

    try:
        # ---- 1. Code Foraging (MBPP-Train 421 ONLY) ----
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
                    if "Module(body=" in rs:
                        continue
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
        stats["code"] = {"base_train_pass1": round(float(tr_sum["pass_at_1"]), 4), "mix_counts": code_counts, "exo_unlocked": len(seen_rw)}

        # ---- 2. Math Foraging (Symbolic Math-AZR + GSM8K-Train Frontier/CFT) ----
        cats_m = [rng.choice(MATH_AZR_TAXONOMY) for _ in range(64)]
        m_chats = [
            tok.apply_chat_template(
                [{"role": "system", "content": "You are an expert math competition author."}, {"role": "user", "content": build_math_azr_proposer_prompt(cat, rng)}],
                tokenize=False, add_generation_prompt=True,
            )
            for cat in cats_m
        ]
        m_outs = llm.generate(m_chats, SamplingParams(n=2, temperature=0.85, top_p=0.95, max_tokens=512))
        parsed_cands = []
        for cat, ro in zip(cats_m, m_outs):
            for o in ro.outputs:
                p = parse_math_azr_proposal(o.text)
                if p is not None:
                    parsed_cands.append((cat["cid"], p[0], p[1]))
        oracle_ans = verify_math_azr_oracle_batch([c[2] for c in parsed_cands], workers=sbx_workers)
        m_guard: MathAntiContaminationGuard = splits["math_guard"]
        azr_math_tasks: List[MathTask] = []
        azr_m_blocked = 0
        for idx, ((cid, prob, scode), ans) in enumerate(zip(parsed_cands, oracle_ans)):
            if ans is None:
                continue
            ok, reason, _ov = m_guard.check_and_register(prob)
            if not ok:
                if "HELDOUT" in reason:
                    azr_m_blocked += 1
                continue
            azr_math_tasks.append(MathTask(f"mazr_{idx:03d}", format_math_prompt(prob), ans, f"```python\n{scode}\n```\n#### {ans}", "math_azr"))

        azr_msum, azr_mrecs = (
            evaluate_math_tasks_vllm(llm, tok, azr_math_tasks, num_k=4, temperature=0.6, max_tokens=384)
            if azr_math_tasks else ({"pass_at_1": 0.0}, [])
        )
        azr_by_id = {t.task_id: t for t in azr_math_tasks}
        math_azr_frontier: List[Tuple[str, str]] = []
        for rec in azr_mrecs:
            t = azr_by_id[rec["task_id"]]
            if 0 < rec["pass_count"] < rec["num_k"]:
                for s in rec["samples"]:
                    if s["passed"]:
                        math_azr_frontier.append((t.prompt, s["raw"].strip()))
                        break

        m_train: List[MathTask] = splits["math_train"]
        mtr_sum, mtr_recs = evaluate_math_tasks_vllm(llm, tok, m_train, num_k=2, temperature=0.6, max_tokens=384)
        mt_by_id = {t.task_id: t for t in m_train}
        math_onpolicy: List[Tuple[str, str]] = []
        math_gold_hard: List[Tuple[str, str]] = []
        vsol_map, gans_map, pmap_m = {}, {}, {}
        for rec in mtr_recs:
            t = mt_by_id[rec["task_id"]]
            pmap_m[t.task_id], gans_map[t.task_id] = t.prompt, t.gold_answer
            c = rec["pass_count"]
            if c == 0:
                vsol_map[t.task_id] = t.gold_solution
                math_gold_hard.append((t.prompt, t.gold_solution))
            else:
                for s in rec["samples"]:
                    if s["passed"]:
                        vsol_map[t.task_id] = s["raw"].strip()
                        math_onpolicy.append((t.prompt, s["raw"].strip()))
                        break
        math_cft = build_math_cft_pairs(mtr_recs, pmap_m, vsol_map, gans_map, max_per_task=1)
        rng.shuffle(math_onpolicy)
        rng.shuffle(math_cft)
        rng.shuffle(math_gold_hard)
        math_mix = math_azr_frontier + math_onpolicy[:340] + math_cft[:120] + math_gold_hard[:120]
        rng.shuffle(math_mix)
        stats["math"] = {
            "azr_parsed": len(parsed_cands), "azr_clean": len(azr_math_tasks), "azr_blocked": azr_m_blocked,
            "azr_blind_p1": azr_msum["pass_at_1"], "azr_frontier": len(math_azr_frontier),
            "gsm_base_train_p1": mtr_sum["pass_at_1"], "mix": len(math_mix),
        }

        # ---- 3. Zero-External-Data Formal Logic-AZR Foraging (100% ZERO BBH TRAIN DATA!) ----
        l_prop_chats, l_prop_meta = [], []
        for i in range(192):
            cat = LOGIC_AZR_TAXONOMY[i % len(LOGIC_AZR_TAXONOMY)]
            l_prop_chats.append(tok.apply_chat_template([{"role": "user", "content": build_logic_azr_proposer_prompt(cat, rng)}], tokenize=False, add_generation_prompt=True))
            l_prop_meta.append((cat["cid"], cat["schema"]))
        l_prop_outs = llm.generate(l_prop_chats, SamplingParams(n=1, temperature=0.85, top_p=0.95, max_tokens=448))
        l_parsed: List[LogicAZRProposal] = []
        l_parse_reasons: Dict[str, int] = {}
        for idx, ((cid, sch), ro) in enumerate(zip(l_prop_meta, l_prop_outs)):
            p_obj, st = parse_logic_azr_proposal(ro.outputs[0].text, cid, sch, f"lazr_{idx:03d}")
            l_parse_reasons[st] = l_parse_reasons.get(st, 0) + 1
            if p_obj is not None:
                l_parsed.append(p_obj)
        l_guard = LogicAntiContaminationGuard(splits["bbh_raw_q"], max_5gram=0.30)
        l_verified, l_ost = verify_logic_azr_oracle_batch(l_parsed, guard=l_guard, max_workers=4, timeout_sec=2.0)
        l_by_cat: Dict[str, int] = {}
        for p in l_verified:
            l_by_cat[p.category_id] = l_by_cat.get(p.category_id, 0) + 1
        l_azr_tasks = [LogicTask(p.proposal_id, p.category_id, p.schema, p.prompt, p.oracle_answer, "logic_azr") for p in l_verified]
        l_azr_sum, l_azr_recs = (
            evaluate_logic_tasks_vllm(llm, tok, l_azr_tasks, num_k=4, max_tokens=384)
            if l_azr_tasks else ({"pass_at_1": 0.0}, [])
        )

        logic_rft: List[Tuple[str, str]] = []
        l_frontier = l_hard = l_trivial = 0
        tmap_l = {t.task_id: t for t in l_azr_tasks}
        pmap_l = {p.proposal_id: p for p in l_verified}
        for rec in l_azr_recs:
            t = tmap_l[rec["task_id"]]
            p = pmap_l[rec["task_id"]]
            c = int(rec["pass_count"])
            if 0 < c < rec["num_k"]:
                l_frontier += 1
            elif c == 0:
                l_hard += 1
            else:
                l_trivial += 1
            if c > 0:
                goods = [s["raw"] for s in rec["samples"] if s["passed"]]
                reps = 3 if (0 < c < rec["num_k"]) else 1
                for g_txt in sorted(goods, key=len)[:reps]:
                    logic_rft.append((t.prompt, g_txt))
            else:
                sym_resp = (
                    "Let us trace the state step by step using exact symbolic logic:\n"
                    f"```python\n{p.solve_code}\n```\n"
                    f"Evaluating this deterministic state machine yields:\n#### {p.oracle_answer}"
                )
                logic_rft.append((t.prompt, sym_resp))

        logic_cft_dicts = build_logic_cft_pairs(l_azr_tasks, l_azr_recs, max_pairs=160, seed=303)
        logic_cft = [(d["prompt"], d["response"]) for d in logic_cft_dicts]
        rng.shuffle(logic_rft)
        logic_mix = logic_rft[:320] + logic_cft[:120]
        rng.shuffle(logic_mix)
        sleep_logic_texts = [t.prompt for t in l_azr_tasks[:32]]

        stats["logic_azr"] = {
            "raw_proposals": 192,
            "parsed": len(l_parsed),
            "parse_reasons": l_parse_reasons,
            "verified": len(l_verified),
            "by_category": l_by_cat,
            "oracle_stats": l_ost,
            "blind_pass1": l_azr_sum["pass_at_1"],
            "frontier": l_frontier,
            "hard_0of4": l_hard,
            "trivial_4of4": l_trivial,
            "rft_pairs": len(logic_rft),
            "cft_pairs": len(logic_cft),
            "mix": len(logic_mix),
        }
        print(f"[Stage 1 Foraging Complete] {json.dumps(stats)}", flush=True)
    finally:
        shutdown_vllm(llm)
    return code_mix, math_mix, logic_mix, sleep_logic_texts, stats


def train_adapter(
    label: str,
    model_id: str,
    compute_dtype: torch.dtype,
    tok: Any,
    pairs: Sequence[Tuple[str, str]],
    anchors: Sequence[str],
    anchor_factors: Optional[Dict[str, AnchorSubspaceFactor]],
    save_dir: Path,
    target_modules: List[str],
    init_from_dir: Optional[Path] = None,
    kl_beta: float = 0.25,
    soft_lam: Optional[float] = 2.0,
    lr: float = 5e-5,
    max_steps: int = 160,
    seed: int = 101,
) -> Dict[str, Any]:
    t0 = time.time()
    pairs_list = list(pairs)
    random.Random(seed).shuffle(pairs_list)
    torch.manual_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0})
    base.config.use_cache = False
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if init_from_dir is not None:
        pm = PeftModel.from_pretrained(base, str(init_from_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=target_modules, bias="none", task_type="CAUSAL_LM")
        pm = get_peft_model(base, lora_cfg)

    n_ep = max(2, math.ceil(max_steps / max(1, math.ceil(len(pairs_list) / 4.0))) + 1)
    if kl_beta > 0.0:
        tr = train_rft_kl_anchor_epoch(
            pm, tok, pairs_list, tokenize_rft_pair, list(anchors),
            max_seq_len=768, lr=lr, epochs=n_ep, grad_accum=2, max_grad_norm=1.0,
            device=torch.device("cuda"), kl_beta=kl_beta, anchor_nll_beta=0.0,
            anchor_reg_interval=4, anchor_batch_size=2, anchor_max_len=192,
            use_fp16_scaler=(compute_dtype == torch.float16), max_opt_steps=max_steps, train_batch_size=2,
        )
        loss_val, opt_steps = float(tr["train_loss"]), int(tr["opt_steps"])
    else:
        tr = train_rft_epoch(
            pm, tok, pairs_list, max_seq_len=768, lr=lr, epochs=n_ep, grad_accum=2, max_grad_norm=1.0,
            device=torch.device("cuda"), use_fp16_scaler=(compute_dtype == torch.float16),
            max_opt_steps=max_steps, train_batch_size=2,
        )
        loss_val, opt_steps = (float(tr[0]), int(tr[2])) if isinstance(tr, tuple) else (float(tr.get("train_loss", 0.0)), int(tr.get("opt_steps", max_steps)))

    base.gradient_checkpointing_disable()
    pm.eval()
    surg_stats: Dict[str, float] = {}
    if soft_lam is not None and anchor_factors is not None:
        surg_stats = apply_gate2b_soft_surgery_inplace(pm, anchor_factors, soft_lam=soft_lam)

    save_dir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(str(save_dir))
    anc_nll = float(compute_anchor_nll(pm, tok, anchors, 512, torch.device("cuda")))
    fkl = float(compute_forward_kl_to_base(pm, tok, anchors, 512, torch.device("cuda")))
    del pm, base
    _trim_host_ram()
    out = {
        "label": label, "n_samples": len(pairs_list), "opt_steps": opt_steps, "train_loss": round(loss_val, 4),
        "anchor_nll": round(anc_nll, 4), "forward_kl_to_base": round(fkl, 6),
        "surgery": surg_stats, "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[Stage 2 Trained {label}] {out}", flush=True)
    return out


def compute_routed_summary(
    route_decisions: Sequence[str],
    per_expert_recs: Dict[str, List[Dict[str, Any]]],
    domain_expert_map: Dict[str, str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Assemble exact per-task routed records & pass@1/pass@4 for B1-ZeroLag Prototype Router."""
    n = len(route_decisions)
    routed_recs: List[Dict[str, Any]] = []
    p1_sum = pk_sum = 0.0
    route_counts: Dict[str, int] = {}
    for i, dom in enumerate(route_decisions):
        exp_key = domain_expert_map.get(dom, "base_gen0")
        route_counts[exp_key] = route_counts.get(exp_key, 0) + 1
        rec = per_expert_recs[exp_key][i]
        routed_recs.append(rec)
        p1_sum += float(rec["pass_count"]) / max(float(rec["num_k"]), 1.0)
        pk_sum += 1.0 if int(rec["pass_count"]) > 0 else 0.0
    return {
        "pass_at_1": round(p1_sum / max(n, 1), 4),
        "pass_at_k": round(pk_sum / max(n, 1), 4),
        "route_counts": route_counts,
    }, routed_recs


def main() -> None:
    t0 = time.time()
    work_dir = Path("/content/asgard_g2f")
    ckpt_root = work_dir / "ckpts"
    out_dir = work_dir / "out"
    for d in (work_dir, ckpt_root, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "Gate 2F requires CUDA!"
    gpu_name = torch.cuda.get_device_name(0)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    vllm_dtype = "bfloat16" if cc_major >= 8 else "float16"
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    print(f"[Gate 2F Quad-Domain] GPU={gpu_name} (cc={cc_major}) | dtype={compute_dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    anchors = default_anchors()
    anc_batches = make_batches(tok, anchors, bs=4, max_len=256)
    splits = load_quad_domain_splits(work_dir)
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

    # Stage 1: Tri-Domain Active Foraging (Code + Math-AZR/GSM8K + Zero-Data Logic-AZR)
    code_mix, math_mix, logic_mix, sleep_logic_texts, forage_stats = forage_all_three_domains(model_id, vllm_dtype, splits, cum_pool)

    # Stage 2: Train 3 Specialists + 3-Stage Naive Sequential Continual Baseline
    code_dir = ckpt_root / "code_specialist"
    math_dir = ckpt_root / "math_azr_specialist"
    logic_dir = ckpt_root / "logic_azr_specialist"
    seq_cm_dir = ckpt_root / "_seq_tmp_code_math"
    seq_dir = ckpt_root / "seq_code_math_logic_naive"

    tr_code = train_adapter(
        "code_specialist", model_id, compute_dtype, tok, code_mix, anchors, anchor_factors,
        code_dir, target_modules, kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=160, seed=101,
    )
    tr_code["anchor_nll_delta"] = round(tr_code["anchor_nll"] - base_anc_nll, 4)

    tr_math = train_adapter(
        "math_azr_specialist", model_id, compute_dtype, tok, math_mix, anchors, anchor_factors,
        math_dir, target_modules, kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=160, seed=202,
    )
    tr_math["anchor_nll_delta"] = round(tr_math["anchor_nll"] - base_anc_nll, 4)

    tr_logic = train_adapter(
        "logic_azr_specialist", model_id, compute_dtype, tok, logic_mix, anchors, anchor_factors,
        logic_dir, target_modules, kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=160, seed=303,
    )
    tr_logic["anchor_nll_delta"] = round(tr_logic["anchor_nll"] - base_anc_nll, 4)

    # 3-Stage Naive Sequential (Code -> Math -> Logic, NO KL, NO Soft Surgery)
    _ = train_adapter(
        "seq_step2_math", model_id, compute_dtype, tok, math_mix, anchors, None,
        seq_cm_dir, target_modules, init_from_dir=code_dir, kl_beta=0.0, soft_lam=None, lr=5e-5, max_steps=160, seed=202,
    )
    tr_seq = train_adapter(
        "seq_code_math_logic_naive", model_id, compute_dtype, tok, logic_mix, anchors, None,
        seq_dir, target_modules, init_from_dir=seq_cm_dir, kl_beta=0.0, soft_lam=None, lr=5e-5, max_steps=160, seed=303,
    )
    tr_seq["anchor_nll_delta"] = round(tr_seq["anchor_nll"] - base_anc_nll, 4)

    del anchor_factors
    _trim_host_ram()

    # Stage 3: Quad-Domain B2 Sleep Consolidation (M=3 Specialists, eff_r=96) + B1-ZeroLag Router Fit
    b2_unw_r24_dir = ckpt_root / "quad_b2_unweighted_r24"
    b2_r16_dir = ckpt_root / "quad_b2_clipped_hetero_r16"
    b2_r24_dir = ckpt_root / "quad_b2_clipped_hetero_r24"
    b2_r32_dir = ckpt_root / "quad_b2_clipped_hetero_r32"

    sleep_texts = (
        list(anchors[:24])
        + list(splits["sleep_code_texts"][:24])
        + list(splits["sleep_math_texts"][:24])
        + list(sleep_logic_texts[:24])
    )
    sleep_batches = make_batches(tok, sleep_texts, bs=4, max_len=256)

    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0})
    base_model.eval()
    col_s = AnchorSubspaceCollector(base_model, max_rank_k=128, max_tokens=1024)
    col_s.attach()
    sleep_factors = col_s.collect(sleep_batches, device=torch.device("cuda"))
    col_s.remove()

    # Fit B1-ZeroLag Prototype Router strictly on training/anchor prompts (ZERO blind data!)
    # Use first 18 anchors as prototype calibrators and evaluate anchor routing on remaining 18 held-out anchors + all 36
    b1_router = B1ZeroLagPrototypeRouter(margin_threshold=0.015)
    tr_embs = {
        "code": extract_prompt_embeddings(base_model, tok, splits["sleep_code_texts"][:32]),
        "math": extract_prompt_embeddings(base_model, tok, splits["sleep_math_texts"][:32]),
        "logic": extract_prompt_embeddings(base_model, tok, sleep_logic_texts[:32]),
        "anchor": extract_prompt_embeddings(base_model, tok, anchors[:18]),
    }
    b1_fit_info = b1_router.fit(tr_embs)
    b1_routes = {
        "mbpp_blind": b1_router.route_batch(extract_prompt_embeddings(base_model, tok, [t.prompt for t in splits["code_blind"]]))[0],
        "humaneval": b1_router.route_batch(extract_prompt_embeddings(base_model, tok, [t.prompt for t in splits["code_he"]]))[0],
        "gsm8k": b1_router.route_batch(extract_prompt_embeddings(base_model, tok, [t.prompt for t in splits["math_test"]]))[0],
        "bbh_logic": b1_router.route_batch(extract_prompt_embeddings(base_model, tok, [t.prompt for t in splits["bbh_blind"]]))[0],
        "anchors_heldout18": b1_router.route_batch(extract_prompt_embeddings(base_model, tok, anchors[18:]))[0],
        "anchors_all36": b1_router.route_batch(extract_prompt_embeddings(base_model, tok, anchors))[0],
    }
    b1_acc = {
        "mbpp_blind_to_code": round(sum(1 for d in b1_routes["mbpp_blind"] if d == "code") / len(b1_routes["mbpp_blind"]), 4),
        "humaneval_to_code": round(sum(1 for d in b1_routes["humaneval"] if d == "code") / len(b1_routes["humaneval"]), 4),
        "gsm8k_to_math": round(sum(1 for d in b1_routes["gsm8k"] if d == "math") / len(b1_routes["gsm8k"]), 4),
        "bbh_logic_to_logic": round(sum(1 for d in b1_routes["bbh_logic"] if d == "logic") / len(b1_routes["bbh_logic"]), 4),
        "anchors_heldout18_to_base": round(sum(1 for d in b1_routes["anchors_heldout18"] if d == "__base_core__") / len(b1_routes["anchors_heldout18"]), 4),
    }
    print(f"[Stage 3 B1-ZeroLag Router] fit={b1_fit_info} | acc={b1_acc}", flush=True)

    # Snapshot all 3 specialist factors for M=3 Quad-Domain B2 consolidation
    base_model, fac_code = snapshot_peft_scaled_factors(base_model, code_dir)
    base_model, fac_math = snapshot_peft_scaled_factors(base_model, math_dir)
    base_model, fac_logic = snapshot_peft_scaled_factors(base_model, logic_dir)

    b2_configs = [
        ("quad_b2_unweighted_r24", "unweighted_svd", 24, False, 4, 32, 32, b2_unw_r24_dir),
        ("quad_b2_clipped_hetero_r16", "cholesky_clipped_b2", 16, True, 4, 32, 32, b2_r16_dir),
        ("quad_b2_clipped_hetero_r24", "cholesky_clipped_b2", 24, True, 4, 40, 64, b2_r24_dir),
        ("quad_b2_clipped_hetero_r32", "cholesky_clipped_b2", 32, True, 8, 48, 64, b2_r32_dir),
    ]
    b2_reports: Dict[str, Any] = {}
    for tag, meth, avg_r, hetero, r_min, r_max, pad_r, sdir in b2_configs:
        t_b2 = time.time()
        layers, summ = consolidate_adapter_bundle(
            [fac_code, fac_math, fac_logic], [0.34, 0.33, 0.33],
            sleep_factors, AnchorSubspaceCollector.canonical_input_key,
            method=meth, target_avg_rank=avg_r, heterogeneous_rank=hetero,
            min_rank=r_min, max_rank=r_max, damping_ratio=5e-2, eig_clip_ratio=25.0,
        )
        base_model = save_consolidated_peft_adapter(base_model, layers, sdir, pad_to_rank=pad_r, target_modules=target_modules)
        pm_ev = PeftModel.from_pretrained(base_model, str(sdir))
        pm_ev.eval()
        anll = float(compute_anchor_nll(pm_ev, tok, anchors, 512, torch.device("cuda")))
        fkl = float(compute_forward_kl_to_base(pm_ev, tok, anchors, 512, torch.device("cuda")))
        base_model = pm_ev.unload()
        del pm_ev
        _trim_host_ram()
        b2_reports[tag] = {
            "anchor_nll": round(anll, 4),
            "anchor_nll_delta": round(anll - base_anc_nll, 4),
            "forward_kl_to_base": round(fkl, 6),
            "compression_vs_r96": round(96.0 / float(avg_r), 2),
            "elapsed_sec": round(time.time() - t_b2, 1),
            "consolidation_summary": summ,
        }
        print(f"[Stage 3 Quad-Domain B2 {tag}] {b2_reports[tag]}", flush=True)

    del base_model, fac_code, fac_math, fac_logic, sleep_factors
    _trim_host_ram()

    # Stage 4: Full 901-Task Untouched Quad-Domain Blind Evaluation (same vLLM engine, k=4)
    from vllm import LLM

    targets: List[Tuple[str, Optional[Path]]] = [
        ("base_gen0", None),
        ("code_specialist", code_dir),
        ("math_azr_specialist", math_dir),
        ("logic_azr_specialist", logic_dir),
        ("seq_code_math_logic_naive", seq_dir),
        ("quad_b2_unweighted_r24", b2_unw_r24_dir),
        ("quad_b2_clipped_hetero_r16", b2_r16_dir),
        ("quad_b2_clipped_hetero_r24", b2_r24_dir),
        ("quad_b2_clipped_hetero_r32", b2_r32_dir),
    ]
    nll_map = {
        "base_gen0": (0.0, 0.0),
        "code_specialist": (tr_code["anchor_nll_delta"], tr_code["forward_kl_to_base"]),
        "math_azr_specialist": (tr_math["anchor_nll_delta"], tr_math["forward_kl_to_base"]),
        "logic_azr_specialist": (tr_logic["anchor_nll_delta"], tr_logic["forward_kl_to_base"]),
        "seq_code_math_logic_naive": (tr_seq["anchor_nll_delta"], tr_seq["forward_kl_to_base"]),
        "quad_b2_unweighted_r24": (b2_reports["quad_b2_unweighted_r24"]["anchor_nll_delta"], b2_reports["quad_b2_unweighted_r24"]["forward_kl_to_base"]),
        "quad_b2_clipped_hetero_r16": (b2_reports["quad_b2_clipped_hetero_r16"]["anchor_nll_delta"], b2_reports["quad_b2_clipped_hetero_r16"]["forward_kl_to_base"]),
        "quad_b2_clipped_hetero_r24": (b2_reports["quad_b2_clipped_hetero_r24"]["anchor_nll_delta"], b2_reports["quad_b2_clipped_hetero_r24"]["forward_kl_to_base"]),
        "quad_b2_clipped_hetero_r32": (b2_reports["quad_b2_clipped_hetero_r32"]["anchor_nll_delta"], b2_reports["quad_b2_clipped_hetero_r32"]["forward_kl_to_base"]),
    }

    llm = LLM(
        model=model_id, dtype=vllm_dtype, gpu_memory_utilization=0.72,
        max_model_len=1024, enforce_eager=True, enable_lora=True, max_lora_rank=64,
    )
    eval_res: Dict[str, Any] = {}
    mbpp_recs, he_recs, gsm_recs, bbh_recs = {}, {}, {}, {}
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
            l_sum, l_rec = evaluate_logic_tasks_vllm(
                llm, tok, splits["bbh_blind"], num_k=4, temperature=0.6, max_tokens=384, lora_path=lp, lora_id=idx + 30,
            )
            mbpp_recs[label], he_recs[label], gsm_recs[label], bbh_recs[label] = b_rec, h_rec, g_rec, l_rec
            anc_d, fkl = nll_map[label]
            macro4 = round(float(np.mean([b_sum["pass_at_1"], h_sum["pass_at_1"], g_sum["pass_at_1"], l_sum["pass_at_1"]])), 4)
            row = {
                "mbpp_blind_pass1": round(float(b_sum["pass_at_1"]), 4),
                "mbpp_blind_pass4": round(float(b_sum["pass_at_k"]), 4),
                "he_pass1": round(float(h_sum["pass_at_1"]), 4),
                "he_pass4": round(float(h_sum["pass_at_k"]), 4),
                "gsm8k_pass1": g_sum["pass_at_1"],
                "gsm8k_maj4": g_sum["maj_at_k"],
                "bbh_logic_pass1": l_sum["pass_at_1"],
                "bbh_logic_maj4": l_sum["maj_at_k"],
                "bbh_by_subtask": l_sum["by_subtask"],
                "macro_4suite_pass1": macro4,
                "anchor_nll_delta": anc_d,
                "forward_kl_to_base": fkl,
            }
            eval_res[label] = row
            print(f"[Quad-Domain Eval {label}] {row}", flush=True)
    finally:
        shutdown_vllm(llm)

    # Assemble exact B1-ZeroLag Prototype Router metrics over the exact same 901 tasks + 36 Anchors
    dom_map = {"code": "code_specialist", "math": "math_azr_specialist", "logic": "logic_azr_specialist", "__base_core__": "base_gen0"}
    b1_mbpp_s, mbpp_recs["b1_zerolag_router"] = compute_routed_summary(b1_routes["mbpp_blind"], mbpp_recs, dom_map)
    b1_he_s, he_recs["b1_zerolag_router"] = compute_routed_summary(b1_routes["humaneval"], he_recs, dom_map)
    b1_gsm_s, gsm_recs["b1_zerolag_router"] = compute_routed_summary(b1_routes["gsm8k"], gsm_recs, dom_map)
    b1_bbh_s, bbh_recs["b1_zerolag_router"] = compute_routed_summary(b1_routes["bbh_logic"], bbh_recs, dom_map)
    # Expected AnchorNLLΔ & FwdKL under B1-ZeroLag routing on held-out 18 anchors
    b1_anc_d = round(float(np.mean([nll_map[dom_map[d]][0] for d in b1_routes["anchors_heldout18"]])), 4)
    b1_fkl = round(float(np.mean([nll_map[dom_map[d]][1] for d in b1_routes["anchors_heldout18"]])), 6)
    b1_macro4 = round(float(np.mean([b1_mbpp_s["pass_at_1"], b1_he_s["pass_at_1"], b1_gsm_s["pass_at_1"], b1_bbh_s["pass_at_1"]])), 4)
    eval_res["b1_zerolag_router"] = {
        "mbpp_blind_pass1": b1_mbpp_s["pass_at_1"],
        "mbpp_blind_pass4": b1_mbpp_s["pass_at_k"],
        "he_pass1": b1_he_s["pass_at_1"],
        "he_pass4": b1_he_s["pass_at_k"],
        "gsm8k_pass1": b1_gsm_s["pass_at_1"],
        "bbh_logic_pass1": b1_bbh_s["pass_at_1"],
        "macro_4suite_pass1": b1_macro4,
        "anchor_nll_delta": b1_anc_d,
        "forward_kl_to_base": b1_fkl,
        "routing_accuracy": b1_acc,
        "route_counts": {
            "mbpp": b1_mbpp_s["route_counts"],
            "he": b1_he_s["route_counts"],
            "gsm8k": b1_gsm_s["route_counts"],
            "bbh": b1_bbh_s["route_counts"],
        },
    }
    print(f"[Quad-Domain Eval b1_zerolag_router] {eval_res['b1_zerolag_router']}", flush=True)

    # Paired Task-Level Bootstrap 95% CIs (2,000 resamples)
    cis: Dict[str, Any] = {}
    for label in (
        "code_specialist", "math_azr_specialist", "logic_azr_specialist",
        "seq_code_math_logic_naive", "quad_b2_unweighted_r24",
        "quad_b2_clipped_hetero_r16", "quad_b2_clipped_hetero_r24", "quad_b2_clipped_hetero_r32",
        "b1_zerolag_router",
    ):
        cis[f"{label}_vs_base"] = {
            "mbpp_blind": paired_bootstrap_ci(mbpp_recs[label], mbpp_recs["base_gen0"]),
            "humaneval": paired_bootstrap_ci(he_recs[label], he_recs["base_gen0"]),
            "gsm8k": paired_bootstrap_ci(gsm_recs[label], gsm_recs["base_gen0"]),
            "bbh_logic": paired_bootstrap_ci(bbh_recs[label], bbh_recs["base_gen0"]),
        }
    cis["b2_r32_vs_seq_naive"] = {
        "mbpp_blind": paired_bootstrap_ci(mbpp_recs["quad_b2_clipped_hetero_r32"], mbpp_recs["seq_code_math_logic_naive"]),
        "humaneval": paired_bootstrap_ci(he_recs["quad_b2_clipped_hetero_r32"], he_recs["seq_code_math_logic_naive"]),
        "gsm8k": paired_bootstrap_ci(gsm_recs["quad_b2_clipped_hetero_r32"], gsm_recs["seq_code_math_logic_naive"]),
        "bbh_logic": paired_bootstrap_ci(bbh_recs["quad_b2_clipped_hetero_r32"], bbh_recs["seq_code_math_logic_naive"]),
    }
    cis["b2_r24_clipped_vs_unweighted"] = {
        "mbpp_blind": paired_bootstrap_ci(mbpp_recs["quad_b2_clipped_hetero_r24"], mbpp_recs["quad_b2_unweighted_r24"]),
        "humaneval": paired_bootstrap_ci(he_recs["quad_b2_clipped_hetero_r24"], he_recs["quad_b2_unweighted_r24"]),
        "gsm8k": paired_bootstrap_ci(gsm_recs["quad_b2_clipped_hetero_r24"], gsm_recs["quad_b2_unweighted_r24"]),
        "bbh_logic": paired_bootstrap_ci(bbh_recs["quad_b2_clipped_hetero_r24"], bbh_recs["quad_b2_unweighted_r24"]),
    }

    payload = {
        "experiment": "Gate 2F / Quad-Domain Continual Evolution: Code + Math + Zero-Data Formal Logic (BBH) + Anchors",
        "model_id": model_id,
        "gpu_name": gpu_name,
        "vllm_dtype": vllm_dtype,
        "base_anchor_nll": round(base_anc_nll, 4),
        "foraging_stats": forage_stats,
        "train_code": tr_code,
        "train_math": tr_math,
        "train_logic": tr_logic,
        "train_seq_naive": tr_seq,
        "b1_zerolag_fit": b1_fit_info,
        "b1_zerolag_acc": b1_acc,
        "quad_domain_b2": b2_reports,
        "final_quad_domain_eval": eval_res,
        "paired_bootstrap_cis": cis,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    atomic_write_json(out_dir / "gate2f_quad_domain_results.json", payload)
    print(f"[Gate 2F COMPLETE] Saved {out_dir / 'gate2f_quad_domain_results.json'} in {payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
