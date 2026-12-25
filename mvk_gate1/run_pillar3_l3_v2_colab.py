#!/usr/bin/env python3
"""Asgard-LLM Pillar 3 (L3-V2): Execution-Oracle AZR + Anti-Spec-Drift Consensus + Cross-Source B2 Super-Plasmid.

Directly resolves BOTH bottlenecks discovered in L3-V1 and validates Cross-Source B2 Sleep Consolidation:
  - Part A (100% ZERO EXTERNAL TRAINING DATA — MBPP-Train is NOT loaded until Part A completes & saves!):
      * Execution-Oracle Proposer: generates (PROBLEM, CODE, TEST_INPUTS) — Python sandbox computes exact
        ground-truth outputs (2/2 deterministic, >=5 valid inputs, >=2 distinct outputs), eliminating the
        1.5B mental-arithmetic wall (REF_SBX_FAIL 66-81% in V1).
      * Anti-Spec-Drift Dual-Implementation Consensus:
          - `0 < p < 1` blind rollouts (`AZR_FRONTIER`): independent blind solver matches oracle on all tests ->
            cryptographic semantic consensus + real CFT failures!
          - `p == 0` (`AZR_HARD_CANDIDATE`): tested with 2 concrete I/O examples (`io[:2]`) strictly on HELD-OUT
            oracle tests (`io[2:]`). Passing tasks enter as `AZR_HARD_IO_CONSENSUS`; persistent 0/4 failures are
            quarantined as `SPEC_DRIFT_REJECTED` (zero spec-drifted tasks ever poison training!).
      * 2-Round Proposer-Solver Co-Evolution -> `azr_v2_r1` and `azr_v2_zero_data`.
  - Part B (Pillar 3 L1-V2 MBPP-Train Specialist — strictly AFTER Part A is frozen on disk):
      * Trains `l1v2_mbpp_specialist` using our verified L1-V2 evolved recipe (cft=0.25, exo_rw=0.20,
        kl_beta=0.25, soft_lam=2.0, lr=5e-5) on zero-overlap MBPP-Train (421).
  - Part C (Cross-Source Gate 2D B2 Sleep Consolidation):
      * Fuses `azr_v2_zero_data` (algorithmic / HumanEval specialist) + `l1v2_mbpp_specialist` (idiomatic / MBPP
        specialist) via `cholesky_clipped_b2` Heterogeneous Rank Allocation at 4x (`avg r=16`) and 2.67x (`avg r=24`).
  - Part D (Untouched Same-Engine Blind Holdout Verification on MBPP-Blind 257 + HumanEval 164, k=8):
      * Paired bootstrap 95% CIs across all 6 targets.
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

from asgard_azr_forage_p3 import (  # noqa: E402
    AZR_CONCEPT_TAXONOMY,
    AZRProposal,
    AZRProposerBandit,
    AntiContaminationGuard,
    _build_constant_stub,
    _format_assert_line,
    audit_oracle_code_and_inputs,
    build_azr_dual_format_prompt,
    build_io_disambiguated_prompt,
    build_oracle_proposer_prompt,
    compute_azr_learnability_reward,
    parse_oracle_azr_proposal,
    synthesize_oracle_batch,
)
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
    build_docstring_sentinel_row,
    build_mixed_digestion_pool,
    measure_cft_format_leak_rate,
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
    run_sandbox_batch_fast,
    tokenize_rft_pair,
)


def _trim_host_ram() -> None:
    """Release fragmented glibc heap back to OS (prevents 12 GiB T4 host OOM)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def shutdown_vllm(llm: Any) -> None:
    """Cleanly terminate vLLM engine core and reclaim VRAM + host RAM."""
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


def load_heldout_and_guard(work_dir: Path) -> Dict[str, Any]:
    """Load ONLY held-out splits for AntiContaminationGuard (rejection-only) and final blind eval."""
    from datasets import load_dataset

    san = load_dataset("google-research-datasets/mbpp", "sanitized")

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
    heldout_prompts: List[str] = [str(r.get("prompt") or r.get("text") or "") for r in san["test"]]
    heldout_codes: List[str] = [str(r.get("code") or "") for r in san["test"]]
    heldout_prompts += [str(r.get("prompt") or r.get("text") or "") for r in san["validation"]]
    heldout_codes += [str(r.get("code") or "") for r in san["validation"]]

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

    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_rows = [
        {
            "task_id": row["task_id"],
            "prompt": f"Complete the following Python function strictly according to its docstring.\n\n{row['prompt']}",
            "test_code": f"{row['test']}\n\ncheck({row['entry_point']})",
        }
        for row in he_ds
    ]
    heldout_prompts += [str(row["prompt"]) for row in he_ds]
    heldout_codes += [f"{row['prompt']}\n{row['canonical_solution']}" for row in he_ds]

    for fname, rows in [
        ("mbpp_dev.jsonl", dev_rows),
        ("mbpp_dev_docstring_sentinel.jsonl", doc_sentinel_rows),
        ("mbpp_blind_eval.jsonl", blind_rows),
        ("humaneval_eval.jsonl", he_rows),
    ]:
        atomic_write_jsonl(work_dir / fname, rows)

    guard = AntiContaminationGuard(
        heldout_prompts=heldout_prompts,
        heldout_codes=heldout_codes,
        max_prompt_5gram_containment=0.25,
        max_ast_trigram_jaccard=0.85,
        max_intra_4gram_jaccard=0.55,
    )
    blind_ids = {r["task_id"] for r in blind_rows}
    dev_ids = {r["task_id"] for r in dev_rows}
    he_ids = {r["task_id"] for r in he_rows}
    return {
        "dev_tasks": load_tasks_jsonl(str(work_dir / "mbpp_dev.jsonl")),
        "doc_sentinel_tasks": load_tasks_jsonl(str(work_dir / "mbpp_dev_docstring_sentinel.jsonl")),
        "blind_tasks": load_tasks_jsonl(str(work_dir / "mbpp_blind_eval.jsonl")),
        "he_tasks": load_tasks_jsonl(str(work_dir / "humaneval_eval.jsonl")),
        "guard": guard,
        "blind_ids": blind_ids,
        "dev_ids": dev_ids,
        "forbidden_ids": blind_ids | dev_ids | he_ids,
    }


def load_mbpp_train_for_part_b(work_dir: Path, blind_ids: Set[str], dev_ids: Set[str]) -> Dict[str, Any]:
    """Load zero-overlap MBPP-Train (421) STRICTLY AFTER Part A Zero-Data AZR has completed."""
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

    assert not (seen_train & blind_ids) and not (seen_train & dev_ids)
    atomic_write_jsonl(work_dir / "mbpp_train.jsonl", train_rows)
    sleep_code_texts = [
        f"### Problem:\n{r['prompt']}\n\n### Solution:\n```python\n{r['code']}\n```"
        for r in list(san["train"])[:24]
    ]
    return {
        "train_tasks": load_tasks_jsonl(str(work_dir / "mbpp_train.jsonl")),
        "train_gold_code": train_gold_code,
        "sleep_code_texts": sleep_code_texts,
    }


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


def snapshot_peft_scaled_factors(
    base_model: torch.nn.Module,
    adapter_dir: Path,
) -> Tuple[torch.nn.Module, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
    """Extract canonical `(B * (alpha/r), A)` FP32 CPU tensors across all 196 layers."""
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
    _trim_host_ram()
    return base_unloaded


def paired_bootstrap_ci(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute paired task-level bootstrap 95% CI for mean(pass@1_A - pass@1_B)."""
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


def run_oracle_azr_round(
    round_idx: int,
    model_id: str,
    vllm_dtype: str,
    bandit: AZRProposerBandit,
    guard: AntiContaminationGuard,
    forbidden_ids: Set[str],
    rng: random.Random,
    n_prompts: int = 96,
    n_per_prompt: int = 2,
    exemplars: Sequence[AZRProposal] = (),
    lora_dir: Optional[Path] = None,
) -> Tuple[List[AZRProposal], Dict[str, List[Tuple[str, str]]], Dict[str, Any]]:
    """
    @brief Execute one Execution-Oracle AZR-V2 round with Anti-Spec-Drift Dual-Implementation Consensus.
    @invariant Zero external training tasks; zero hand-computed assert outputs; every digested task has
               independent blind semantic consensus (1..3/4 frontier OR 2-I/O held-out oracle consensus).
    """
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sbx_workers = min(8, max(2, os.cpu_count() or 2))

    sampled_cats = bandit.sample_categories(n_prompts, rng)
    proposer_chats: List[str] = []
    for cat in sampled_cats:
        user_msg = build_oracle_proposer_prompt(cat, rng, exemplars=exemplars if exemplars else None)
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an expert competitive-programming problem author. "
                    "Design original, challenging, unambiguous Python tasks with diverse literal TEST_INPUTS."
                ),
            },
            {"role": "user", "content": user_msg},
        ]
        proposer_chats.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    use_lora = lora_dir is not None and lora_dir.exists()
    llm = LLM(
        model=model_id,
        dtype=vllm_dtype,
        gpu_memory_utilization=0.72,
        max_model_len=1536,
        enforce_eager=True,
        enable_lora=use_lora,
        max_lora_rank=32 if use_lora else 16,
    )
    lora_req = LoRARequest(f"azrv2_r{round_idx}_prop", round_idx + 1, str(lora_dir)) if use_lora else None

    try:
        # 1) Generate raw Execution-Oracle proposals
        sp_prop = SamplingParams(n=n_per_prompt, temperature=0.85, top_p=0.95, max_tokens=768)
        raw_outs = llm.generate(proposer_chats, sp_prop, lora_request=lora_req)

        reject_hist: Dict[str, int] = {}
        cat_rewards: Dict[str, List[float]] = {c["cid"]: [] for c in AZR_CONCEPT_TAXONOMY}
        static_cands: List[Dict[str, Any]] = []
        raw_total = 0

        for cat, req_out in zip(sampled_cats, raw_outs):
            cid = cat["cid"]
            for out_j in req_out.outputs:
                raw_total += 1
                parsed = parse_oracle_azr_proposal(out_j.text)
                if parsed is None:
                    reject_hist["PARSE_FAIL"] = reject_hist.get("PARSE_FAIL", 0) + 1
                    cat_rewards[cid].append(0.0)
                    continue
                prob, code, _fn, inps = parsed
                ok_s, r_s, meta = audit_oracle_code_and_inputs(prob, code, inps, min_inputs=5)
                if not ok_s:
                    tag = r_s.split(":")[0]
                    reject_hist[tag] = reject_hist.get(tag, 0) + 1
                    cat_rewards[cid].append(0.0)
                    continue
                static_cands.append({
                    "cid": cid,
                    "problem": prob,
                    "code": code,
                    "fn_name": meta["fn_name"],
                    "signature": meta["signature"],
                    "clean_inputs": meta["clean_inputs"],
                })

        # 2) Parallel Execution-Oracle Sandbox Synthesis (2/2 deterministic outputs + >=2 distinct values)
        oracle_outs = synthesize_oracle_batch(static_cands, min_passed=5, timeout_sec=2.5, workers=sbx_workers)
        oracle_passed: List[Dict[str, Any]] = []
        for c, (ok_o, r_o, tests_str, io_list) in zip(static_cands, oracle_outs):
            if not ok_o:
                tag = r_o.split(":")[0]
                reject_hist[tag] = reject_hist.get(tag, 0) + 1
                cat_rewards[c["cid"]].append(0.0)
                continue
            c["tests"] = tests_str
            c["io_list"] = io_list
            oracle_passed.append(c)

        # 3) Parallel 7 constant-stub mutation kills + Anti-Contamination Guard
        const_lits = ("None", "0", "1", "[]", "''", "True", "False")
        mut_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
        for idx, c in enumerate(oracle_passed):
            for m_i, lit in enumerate(const_lits):
                m_code = _build_constant_stub(c["fn_name"], c["signature"], lit)
                mut_jobs[(idx * 10 + m_i, m_code)] = (m_code, c["tests"])
        mut_res = run_sandbox_batch_fast(mut_jobs, timeout_sec=1.5, workers=sbx_workers) if mut_jobs else {}

        verified_proposals: List[AZRProposal] = []
        io_by_pid: Dict[str, List[Dict[str, Any]]] = {}
        for idx, c in enumerate(oracle_passed):
            survived = False
            for m_i, lit in enumerate(const_lits):
                m_code = _build_constant_stub(c["fn_name"], c["signature"], lit)
                rm = mut_res.get((idx * 10 + m_i, m_code))
                if rm is not None and rm.passed:
                    survived = True
                    break
            if survived:
                reject_hist["WEAK_TESTS_MUTANT_SURVIVED"] = reject_hist.get("WEAK_TESTS_MUTANT_SURVIVED", 0) + 1
                cat_rewards[c["cid"]].append(0.0)
                continue

            ok_clean, r_clean, max_ng, max_ast = guard.check_and_register(c["fn_name"], c["problem"], c["code"])
            if not ok_clean:
                tag = r_clean.split(":")[0]
                reject_hist[tag] = reject_hist.get(tag, 0) + 1
                cat_rewards[c["cid"]].append(0.0)
                continue

            style = "docstring" if (len(verified_proposals) % 2 == 1) else "instruction"
            fmt_prompt = build_azr_dual_format_prompt(c["fn_name"], c["signature"], c["problem"], c["code"], style=style)
            pid = f"azrv2_r{round_idx}_{len(verified_proposals):03d}_{hashlib.sha256(c['code'].encode()).hexdigest()[:6]}"
            verified_proposals.append(
                AZRProposal(
                    proposal_id=pid,
                    category_id=c["cid"],
                    round_idx=round_idx,
                    fn_name=c["fn_name"],
                    signature=c["signature"],
                    problem=c["problem"],
                    reference_code=c["code"],
                    test_code=c["tests"],
                    n_asserts=len(c["io_list"]),
                    prompt_style=style,
                    formatted_prompt=fmt_prompt,
                    max_heldout_ngram_overlap=max_ng,
                    max_heldout_ast_sim=max_ast,
                )
            )
            io_by_pid[pid] = c["io_list"]

        print(
            f"[AZR-V2 Round {round_idx} Oracle Verification] raw={raw_total} -> static={len(static_cands)} "
            f"-> oracle_synth={len(oracle_passed)} -> clean_verified={len(verified_proposals)} | rejects={reject_hist}",
            flush=True,
        )

        # 4) Blind k=4 Semantic Consensus & Learnability Scoring (NO reference code / NO inputs shown!)
        azr_tasks = [CodeTask(p.proposal_id, p.formatted_prompt, p.test_code) for p in verified_proposals]
        eval_sum, eval_recs = (
            evaluate_tasks(
                None, tok, azr_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=2.5,
                device=torch.device("cuda"), sample_chunk_k=4,
                vllm_llm=llm, lora_path=str(lora_dir) if use_lora else None,
            )
            if azr_tasks
            else ({"pass_at_1": 0.0, "pass_at_k": 0.0}, [])
        )

        prop_by_id = {p.proposal_id: p for p in verified_proposals}
        frontier_pairs: List[Tuple[str, str]] = []
        trivial_pairs: List[Tuple[str, str]] = []
        hard_candidates: List[AZRProposal] = []
        frontier_recs: List[Dict[str, Any]] = []
        n_frontier = n_trivial = 0

        for rec in eval_recs:
            pid = str(rec["task_id"])
            prop = prop_by_id[pid]
            k_n = max(int(rec.get("num_k", 4)), 1)
            c_p = int(rec.get("pass_count", 0))
            prop.base_pass_rate = round(c_p / float(k_n), 4)
            if c_p == 0:
                hard_candidates.append(prop)
            elif c_p >= k_n:
                n_trivial += 1
                prop.difficulty_bucket = "AZR_TRIVIAL"
                prop.proposer_reward = 0.0
                cat_rewards[prop.category_id].append(0.0)
                for s in rec["samples"]:
                    if s["passed"]:
                        trivial_pairs.append((prop.formatted_prompt, f"```python\n{s['code']}\n```"))
                        break
            else:
                n_frontier += 1
                bucket, rew = compute_azr_learnability_reward(c_p, k_n)
                prop.difficulty_bucket = bucket
                prop.proposer_reward = rew
                cat_rewards[prop.category_id].append(rew)
                frontier_recs.append(rec)
                seen_fp: Set[str] = set()
                for s in rec["samples"]:
                    if s["passed"] and s["ast_fp"] not in seen_fp and len(seen_fp) < 2:
                        seen_fp.add(s["ast_fp"])
                        frontier_pairs.append((prop.formatted_prompt, f"```python\n{s['code']}\n```"))

        # 5) Anti-Spec-Drift 2-I/O Held-Out Consensus Audit for 0/4 `hard_candidates`!
        #    Give ONLY 2 oracle I/O examples (`io[:2]`), NEVER reference_code; verify on HELD-OUT tests (`io[2:]`)!
        hard_audit_tasks: List[CodeTask] = []
        disambig_prompt_by_pid: Dict[str, str] = {}
        for p in hard_candidates:
            ios = io_by_pid[p.proposal_id]
            if len(ios) < 5:
                continue
            dp = build_io_disambiguated_prompt(p.formatted_prompt, p.fn_name, ios[:2])
            heldout_test = "\n".join(
                _format_assert_line(p.fn_name, it["args_repr"], it["out_repr"], bool(it.get("is_float", False)))
                for it in ios[2:]
            )
            disambig_prompt_by_pid[p.proposal_id] = dp
            hard_audit_tasks.append(CodeTask(p.proposal_id, dp, heldout_test))

        _, hard_audit_recs = (
            evaluate_tasks(
                None, tok, hard_audit_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
                temperature=0.65, top_p=0.95, timeout_sec=2.5,
                device=torch.device("cuda"), sample_chunk_k=4,
                vllm_llm=llm, lora_path=str(lora_dir) if use_lora else None,
            )
            if hard_audit_tasks
            else ({}, [])
        )

        n_hard_consensus = 0
        n_spec_drift_quarantined = 0
        hard_consensus_pairs: List[Tuple[str, str]] = []
        hard_consensus_recs: List[Dict[str, Any]] = []
        audited_ids: Set[str] = set()

        for rec in hard_audit_recs:
            pid = str(rec["task_id"])
            audited_ids.add(pid)
            prop = prop_by_id[pid]
            c_h = int(rec.get("pass_count", 0))
            if c_h > 0:
                n_hard_consensus += 1
                prop.difficulty_bucket = "AZR_HARD_IO_CONSENSUS"
                prop.formatted_prompt = disambig_prompt_by_pid[pid]
                prop.proposer_reward = 0.70
                cat_rewards[prop.category_id].append(0.70)
                hard_consensus_recs.append(rec)
                seen_fp = set()
                for s in rec["samples"]:
                    if s["passed"] and s["ast_fp"] not in seen_fp and len(seen_fp) < 2:
                        seen_fp.add(s["ast_fp"])
                        hard_consensus_pairs.append((prop.formatted_prompt, f"```python\n{s['code']}\n```"))
            else:
                n_spec_drift_quarantined += 1
                prop.difficulty_bucket = "SPEC_DRIFT_REJECTED"
                prop.proposer_reward = 0.0
                cat_rewards[prop.category_id].append(0.0)

        for p in hard_candidates:
            if p.proposal_id not in audited_ids:
                n_spec_drift_quarantined += 1
                p.difficulty_bucket = "SPEC_DRIFT_REJECTED"
                p.proposer_reward = 0.0
                cat_rewards[p.category_id].append(0.0)

        # 6) Build CFT critique+repair pairs STRICTLY from consensus-verified tasks (NEVER spec-drifted!)
        consensus_recs = frontier_recs + hard_consensus_recs
        prompt_by_tid = {p.proposal_id: p.formatted_prompt for p in verified_proposals}
        verified_fix: Dict[str, str] = {}
        for rec in consensus_recs:
            for s in rec["samples"]:
                if s["passed"]:
                    verified_fix[str(rec["task_id"])] = s["code"]
                    break
        cft_pairs, cft_stats = build_cft_critique_pairs(
            consensus_recs, prompt_by_tid=prompt_by_tid, verified_code_by_tid=verified_fix,
            forbidden_task_ids=forbidden_ids, max_per_task=2,
        )
    finally:
        shutdown_vllm(llm)

    bandit_summary = bandit.update(cat_rewards, round_idx=round_idx)
    max_obs_ng = max((p.max_heldout_ngram_overlap for p in verified_proposals), default=0.0)
    max_obs_ast = max((p.max_heldout_ast_sim for p in verified_proposals), default=0.0)

    round_stats = {
        "round": round_idx,
        "raw_proposals": raw_total,
        "static_passed": len(static_cands),
        "oracle_synth_passed": len(oracle_passed),
        "clean_verified_tasks": len(verified_proposals),
        "reject_hist": reject_hist,
        "max_observed_heldout_5gram": round(max_obs_ng, 4),
        "max_observed_heldout_ast_sim": round(max_obs_ast, 4),
        "blind_eval_pass1_on_azr": round(float(eval_sum.get("pass_at_1", 0.0)), 4),
        "n_frontier": n_frontier,
        "n_hard_candidates": len(hard_candidates),
        "n_hard_io_consensus": n_hard_consensus,
        "n_spec_drift_quarantined": n_spec_drift_quarantined,
        "n_trivial_4of4": n_trivial,
        "n_frontier_pairs": len(frontier_pairs),
        "n_hard_consensus_pairs": len(hard_consensus_pairs),
        "n_cft_pairs": len(cft_pairs),
        "n_trivial_pairs": len(trivial_pairs),
        "consensus_non_trivial_tasks": n_frontier + n_hard_consensus,
        "bandit_update": bandit_summary,
        "cft_stats": cft_stats,
    }
    print(f"[AZR-V2 Round {round_idx} COMPLETE] {json.dumps({k: v for k, v in round_stats.items() if k != 'bandit_update'})}", flush=True)
    return (
        verified_proposals,
        {
            "frontier": frontier_pairs,
            "hard_consensus": hard_consensus_pairs,
            "cft": cft_pairs,
            "trivial": trivial_pairs,
        },
        round_stats,
    )


def digest_adapter_kl_soft(
    name: str,
    model_id: str,
    compute_dtype: torch.dtype,
    tok: Any,
    pairs: List[Tuple[str, str]],
    anchors: List[str],
    anchor_factors: Dict[str, AnchorSubspaceFactor],
    save_dir: Path,
    target_modules: List[str],
    kl_beta: float = 0.25,
    soft_lam: float = 2.0,
    lr: float = 5e-5,
    max_steps: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Digest a pair pool into a LoRA r=32 plasmid with Pure Forward-KL + Gate 2B Soft Surgery."""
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

    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
    )
    torch.manual_seed(seed)
    random.seed(seed)
    pm = get_peft_model(base_model, lora_cfg)
    n_ep = max(2, math.ceil(max_steps / max(1, math.ceil(len(pairs) / 4.0))) + 1)
    tr_stats = train_rft_kl_anchor_epoch(
        pm,
        tok,
        pairs,
        tokenize_rft_pair,
        anchors,
        max_seq_len=768,
        lr=lr,
        epochs=n_ep,
        grad_accum=2,
        max_grad_norm=1.0,
        device=torch.device("cuda"),
        kl_beta=kl_beta,
        anchor_nll_beta=0.0,
        anchor_reg_interval=4,
        anchor_batch_size=2,
        anchor_max_len=192,
        use_fp16_scaler=(compute_dtype == torch.float16),
        max_opt_steps=max_steps,
        train_batch_size=2,
    )
    base_model.gradient_checkpointing_disable()
    pm.eval()
    surg_stats = apply_gate2b_soft_surgery_inplace(pm, anchor_factors, soft_lam=soft_lam)
    save_dir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(str(save_dir))

    anc_nll = float(compute_anchor_nll(pm, tok, anchors, 512, torch.device("cuda")))
    fwd_kl = float(compute_forward_kl_to_base(pm, tok, anchors, 512, torch.device("cuda")))

    del pm, base_model
    _trim_host_ram()
    res = {
        "name": name,
        "n_pairs": len(pairs),
        "kl_beta": kl_beta,
        "soft_lam": soft_lam,
        "lr": lr,
        "steps": int(tr_stats["opt_steps"]),
        "loss": round(float(tr_stats["train_loss"]), 4),
        "anchor_nll": round(anc_nll, 4),
        "forward_kl_to_base": round(fwd_kl, 6),
        "surgery": surg_stats,
        "elapsed_sec": round(time.time() - t0, 1),
        "adapter_dir": str(save_dir),
    }
    print(f"[Digest {name}] {res}", flush=True)
    return res


def assemble_azr_v2_mix(
    pools: Sequence[Dict[str, List[Tuple[str, str]]]],
    rng: random.Random,
    cft_cap_ratio: float = 0.25,
    trivial_cap_ratio: float = 0.08,
) -> List[Tuple[str, str]]:
    """Combine consensus-verified AZR frontier + 2-I/O hard consensus + capped CFT + tiny trivial replay."""
    front: List[Tuple[str, str]] = []
    hcons: List[Tuple[str, str]] = []
    cft: List[Tuple[str, str]] = []
    triv: List[Tuple[str, str]] = []
    for p in pools:
        front.extend(p["frontier"])
        hcons.extend(p["hard_consensus"])
        cft.extend(p["cft"])
        triv.extend(p["trivial"])

    core = list(front) + list(hcons)
    rng.shuffle(cft)
    rng.shuffle(triv)
    max_cft = max(12, int(len(core) * cft_cap_ratio / max(1.0 - cft_cap_ratio, 0.1)))
    max_triv = max(6, int(len(core) * trivial_cap_ratio))
    mix = core + cft[:max_cft] + triv[:max_triv]
    rng.shuffle(mix)
    return mix


def build_l1v2_mbpp_specialist_pool(
    model_id: str,
    vllm_dtype: str,
    train_tasks: List[CodeTask],
    train_gold_code: Dict[str, str],
    cum_pool: Dict[str, Any],
    forbidden_ids: Set[str],
) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """Mine MBPP-Train (421) CFT + Host-Prefix Self-Rewrite and mix via Pillar 3 L1-V2 winning genome."""
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sbx_workers = min(8, max(2, os.cpu_count() or 2))

    prompt_by_tid = {t.task_id: t.prompt for t in train_tasks}
    rft_pairs: List[Tuple[str, str]] = []
    for tid, bucket in cum_pool.items():
        if tid in prompt_by_tid:
            sols = list(bucket.values()) if isinstance(bucket, dict) else list(bucket)
            for resp in sols:
                rs = str(resp).strip()
                if not rs.startswith("```"):
                    rs = f"```python\n{rs}\n```"
                rft_pairs.append((prompt_by_tid[tid], rs))

    llm = LLM(model=model_id, dtype=vllm_dtype, gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True)
    try:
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
        verified_gold: Dict[str, str] = {
            gold_key_to_tid[k]: train_gold_code[gold_key_to_tid[k]] for k, r in gold_res.items() if r.passed
        }
        verified_fix: Dict[str, str] = dict(verified_gold)
        for t in train_tasks:
            bucket = cum_pool.get(t.task_id)
            if bucket:
                raw_resp = next(iter(bucket.values())) if isinstance(bucket, dict) else bucket[0]
                verified_fix[t.task_id] = extract_python_code(str(raw_resp))

        cft_pairs, _ = build_cft_critique_pairs(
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
        seen_rw: Dict[str, int] = {}
        for key, res in rw_res.items():
            if not res.passed:
                continue
            tid, fenced = rw_meta[key]
            if seen_rw.get(tid, 0) >= 2:
                continue
            seen_rw[tid] = seen_rw.get(tid, 0) + 1
            exo_rw_pairs.append((prompt_by_tid[tid], fenced))
    finally:
        shutdown_vllm(llm)

    # Pillar 3 L1-V2 evolved winning genome: cft=0.25, exo_rw=0.20, kl_beta=0.25, soft_lam=2.0, lr=5e-5
    l1v2_genome = DigestionGenome(cft_ratio=0.25, exo_rw_ratio=0.20, kl_beta=0.25, soft_lam=2.0, lr=5e-5)
    mix_pairs, mix_counts = build_mixed_digestion_pool(
        l1v2_genome, rft_pairs, cft_pairs, exo_rw_pairs, target_pool_size=666, seed=2027
    )
    stats = {
        "train_base_pass1": round(float(tr_sum["pass_at_1"]), 4),
        "n_rft": len(rft_pairs),
        "n_cft": len(cft_pairs),
        "n_exo_rw": len(exo_rw_pairs),
        "mix_counts": mix_counts,
    }
    print(f"[Part B MBPP L1-V2 Foraging] {stats}", flush=True)
    return mix_pairs, stats


def main() -> None:
    t_start = time.time()
    work_dir = Path("/content/asgard_azr_v2")
    out_dir = work_dir / "out"
    ckpt_root = work_dir / "ckpts"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "azr_l3_v2_progress.json"

    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    vllm_dtype = "bfloat16" if cc_major >= 8 else "float16"
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    print(f"[Pillar 3 L3-V2] GPU={gpu_name} (cc={cc_major}) | dtype={vllm_dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    anchors = default_anchors()
    anc_batches = make_batches(tok, anchors, bs=4, max_len=256)

    splits = load_heldout_and_guard(work_dir)
    dev_tasks = splits["dev_tasks"]
    doc_sentinel_tasks = splits["doc_sentinel_tasks"]
    blind_tasks = splits["blind_tasks"]
    he_tasks = splits["he_tasks"]
    guard: AntiContaminationGuard = splits["guard"]
    forbidden_ids: Set[str] = splits["forbidden_ids"]
    rng = random.Random(2027)

    prog: Dict[str, Any] = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}

    # Stage 0: Frozen-base Anchor NLL + AnchorSubspaceFactors (max_rank_k=128)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    base_model.eval()
    base_anchor_nll = float(compute_anchor_nll(base_model, tok, anchors, 512, torch.device("cuda")))
    col = AnchorSubspaceCollector(base_model, max_rank_k=128, max_tokens=1024)
    col.attach()
    anchor_factors = col.collect(anc_batches, device=torch.device("cuda"))
    col.remove()
    del base_model
    _trim_host_ram()
    print(f"[Stage 0] base_anchor_nll={base_anchor_nll:.4f} | anchor_factors={len(anchor_factors)} keys", flush=True)

    bandit = AZRProposerBandit(AZR_CONCEPT_TAXONOMY, lr=1.2, min_prob=0.015)

    # =========================================================================
    # PART A: 100% ZERO-EXTERNAL-DATA EXECUTION-ORACLE AZR-V2 (2 ROUNDS)
    # =========================================================================
    r1_dir = ckpt_root / "azr_v2_r1"
    if "r1_done" in prog and r1_dir.exists():
        r1_props = [AZRProposal(**d) for d in prog["r1_props"]]
        r1_pools = {k: [tuple(x) for x in v] for k, v in prog["r1_pools"].items()}
        r1_stats = prog["r1_stats"]
        r1_digest = prog["r1_digest"]
        bandit.logits = dict(prog["bandit_logits_after_r1"])
        for p in r1_props:
            guard.check_and_register(p.fn_name, p.problem, p.reference_code)
        print(f"[Resume] Restored AZR-V2 Round 1 ({len(r1_props)} verified tasks)", flush=True)
    else:
        r1_props, r1_pools, r1_stats = run_oracle_azr_round(
            round_idx=1, model_id=model_id, vllm_dtype=vllm_dtype, bandit=bandit, guard=guard,
            forbidden_ids=forbidden_ids, rng=rng, n_prompts=96, n_per_prompt=2, exemplars=(), lora_dir=None,
        )
        r1_mix = assemble_azr_v2_mix([r1_pools], rng=random.Random(301), cft_cap_ratio=0.25, trivial_cap_ratio=0.08)
        r1_digest = digest_adapter_kl_soft(
            "azr_v2_r1", model_id, compute_dtype, tok, r1_mix, anchors, anchor_factors,
            save_dir=r1_dir, target_modules=target_modules,
            kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=160, seed=301,
        )
        r1_digest["anchor_nll_delta"] = round(r1_digest["anchor_nll"] - base_anchor_nll, 4)
        prog.update({
            "r1_done": True,
            "r1_props": [p.to_dict() for p in r1_props],
            "r1_pools": r1_pools,
            "r1_stats": r1_stats,
            "r1_digest": r1_digest,
            "bandit_logits_after_r1": dict(bandit.logits),
        })
        atomic_write_json(progress_path, prog)

    azr_v2_dir = ckpt_root / "azr_v2_zero_data"
    if "r2_done" in prog and azr_v2_dir.exists():
        r2_props = [AZRProposal(**d) for d in prog["r2_props"]]
        r2_pools = {k: [tuple(x) for x in v] for k, v in prog["r2_pools"].items()}
        r2_stats = prog["r2_stats"]
        r2_digest = prog["r2_digest"]
        bandit.logits = dict(prog["bandit_logits_after_r2"])
        print(f"[Resume] Restored AZR-V2 Round 2 ({len(r2_props)} verified tasks)", flush=True)
    else:
        r1_ex = [p for p in r1_props if p.difficulty_bucket in ("AZR_FRONTIER", "AZR_HARD_IO_CONSENSUS")][:24]
        r2_props, r2_pools, r2_stats = run_oracle_azr_round(
            round_idx=2, model_id=model_id, vllm_dtype=vllm_dtype, bandit=bandit, guard=guard,
            forbidden_ids=forbidden_ids, rng=rng, n_prompts=96, n_per_prompt=2, exemplars=r1_ex, lora_dir=r1_dir,
        )
        cum_mix = assemble_azr_v2_mix(
            [r1_pools, r2_pools], rng=random.Random(302), cft_cap_ratio=0.25, trivial_cap_ratio=0.06
        )
        r2_digest = digest_adapter_kl_soft(
            "azr_v2_zero_data", model_id, compute_dtype, tok, cum_mix, anchors, anchor_factors,
            save_dir=azr_v2_dir, target_modules=target_modules,
            kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=160, seed=302,
        )
        r2_digest["anchor_nll_delta"] = round(r2_digest["anchor_nll"] - base_anchor_nll, 4)
        prog.update({
            "r2_done": True,
            "r2_props": [p.to_dict() for p in r2_props],
            "r2_pools": r2_pools,
            "r2_stats": r2_stats,
            "r2_digest": r2_digest,
            "bandit_logits_after_r2": dict(bandit.logits),
        })
        atomic_write_json(progress_path, prog)

    # =========================================================================
    # PART B: PILLAR 3 L1-V2 MBPP-TRAIN SPECIALIST (LOADED STRICTLY AFTER PART A!)
    # =========================================================================
    mbpp_info = load_mbpp_train_for_part_b(work_dir, splits["blind_ids"], splits["dev_ids"])
    l1v2_dir = ckpt_root / "l1v2_mbpp_specialist"
    if "part_b_done" in prog and l1v2_dir.exists():
        l1v2_forage_stats = prog["l1v2_forage_stats"]
        l1v2_digest = prog["l1v2_digest"]
        print("[Resume] Restored Part B l1v2_mbpp_specialist", flush=True)
    else:
        cum_gz = work_dir / "cum_state.json.gz"
        with gzip.open(cum_gz, "rt", encoding="utf-8") as gf:
            cum_pool = json.load(gf)["cumulative_pool"]
        l1v2_mix, l1v2_forage_stats = build_l1v2_mbpp_specialist_pool(
            model_id, vllm_dtype, mbpp_info["train_tasks"], mbpp_info["train_gold_code"],
            cum_pool, forbidden_ids,
        )
        l1v2_digest = digest_adapter_kl_soft(
            "l1v2_mbpp_specialist", model_id, compute_dtype, tok, l1v2_mix, anchors, anchor_factors,
            save_dir=l1v2_dir, target_modules=target_modules,
            kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=180, seed=2027,
        )
        l1v2_digest["anchor_nll_delta"] = round(l1v2_digest["anchor_nll"] - base_anchor_nll, 4)
        prog.update({"part_b_done": True, "l1v2_forage_stats": l1v2_forage_stats, "l1v2_digest": l1v2_digest})
        atomic_write_json(progress_path, prog)

    # Free anchor_factors BEFORE Part C so 12 GiB T4 host RAM never peaks!
    del anchor_factors
    _trim_host_ram()

    # =========================================================================
    # PART C: CROSS-SOURCE B2 SLEEP CONSOLIDATION SUPER-PLASMID
    #         Fuses azr_v2_zero_data (0.45) + l1v2_mbpp_specialist (0.55)
    # =========================================================================
    super_r16_dir = ckpt_root / "asgard_super_b2_r16"
    super_r24_dir = ckpt_root / "asgard_super_b2_r24"

    azr_sleep_texts = [
        f"### Problem:\n{p.problem}\n\n### Solution:\n```python\n{p.reference_code}\n```"
        for p in (r1_props + r2_props)
        if p.difficulty_bucket in ("AZR_FRONTIER", "AZR_HARD_IO_CONSENSUS")
    ][:24]
    sleep_texts = list(anchors[:24]) + azr_sleep_texts + list(mbpp_info["sleep_code_texts"][:24])
    sleep_batches = make_batches(tok, sleep_texts, bs=4, max_len=256)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    base_model.eval()
    col_sleep = AnchorSubspaceCollector(base_model, max_rank_k=128, max_tokens=1024)
    col_sleep.attach()
    sleep_act_factors = col_sleep.collect(sleep_batches, device=torch.device("cuda"))
    col_sleep.remove()

    base_model, fac_azr = snapshot_peft_scaled_factors(base_model, azr_v2_dir)
    base_model, fac_mbpp = snapshot_peft_scaled_factors(base_model, l1v2_dir)

    b2_reports: Dict[str, Any] = {}
    for tag, avg_r, sdir in [
        ("asgard_super_b2_r16", 16, super_r16_dir),
        ("asgard_super_b2_r24", 24, super_r24_dir),
    ]:
        t_b2 = time.time()
        b2_layers, b2_summary = consolidate_adapter_bundle(
            [fac_azr, fac_mbpp],
            [0.45, 0.55],
            sleep_act_factors,
            AnchorSubspaceCollector.canonical_input_key,
            method="cholesky_clipped_b2",
            target_avg_rank=avg_r,
            heterogeneous_rank=True,
            min_rank=4,
            max_rank=32,
            damping_ratio=5e-2,
            eig_clip_ratio=25.0,
        )
        base_model = save_consolidated_peft_adapter(
            base_model, b2_layers, sdir, pad_to_rank=32, target_modules=target_modules
        )
        pm_ev = PeftModel.from_pretrained(base_model, str(sdir))
        pm_ev.eval()
        b2_anc_nll = float(compute_anchor_nll(pm_ev, tok, anchors, 512, torch.device("cuda")))
        b2_fwd_kl = float(compute_forward_kl_to_base(pm_ev, tok, anchors, 512, torch.device("cuda")))
        base_model = pm_ev.unload()
        del pm_ev
        _trim_host_ram()
        b2_reports[tag] = {
            "anchor_nll": round(b2_anc_nll, 4),
            "anchor_nll_delta": round(b2_anc_nll - base_anchor_nll, 4),
            "forward_kl_to_base": round(b2_fwd_kl, 6),
            "elapsed_sec": round(time.time() - t_b2, 1),
            "consolidation_summary": b2_summary,
        }
        print(f"[Part C Cross-Source B2 {tag}] {b2_reports[tag]}", flush=True)

    del base_model, fac_azr, fac_mbpp, sleep_act_factors
    _trim_host_ram()

    # =========================================================================
    # PART D: UNTOUCHED SAME-ENGINE BLIND HOLDOUT EVALUATION (k=8, 6 TARGETS)
    # =========================================================================
    from vllm import LLM

    eval_targets: List[Tuple[str, Optional[Path]]] = [
        ("base_gen0", None),
        ("azr_v2_zero_data", azr_v2_dir),
        ("l1v2_mbpp_specialist", l1v2_dir),
        ("asgard_super_b2_r16", super_r16_dir),
        ("asgard_super_b2_r24", super_r24_dir),
    ]
    nll_lookup: Dict[str, Tuple[float, float]] = {
        "base_gen0": (0.0, 0.0),
        "azr_v2_zero_data": (r2_digest["anchor_nll_delta"], r2_digest["forward_kl_to_base"]),
        "l1v2_mbpp_specialist": (l1v2_digest["anchor_nll_delta"], l1v2_digest["forward_kl_to_base"]),
        "asgard_super_b2_r16": (b2_reports["asgard_super_b2_r16"]["anchor_nll_delta"], b2_reports["asgard_super_b2_r16"]["forward_kl_to_base"]),
        "asgard_super_b2_r24": (b2_reports["asgard_super_b2_r24"]["anchor_nll_delta"], b2_reports["asgard_super_b2_r24"]["forward_kl_to_base"]),
    }

    llm = LLM(
        model=model_id,
        dtype=vllm_dtype,
        gpu_memory_utilization=0.72,
        max_model_len=1024,
        enforce_eager=True,
        enable_lora=True,
        max_lora_rank=32,
    )
    eval_results: Dict[str, Any] = {}
    blind_recs_map: Dict[str, List[Dict[str, Any]]] = {}
    he_recs_map: Dict[str, List[Dict[str, Any]]] = {}

    try:
        for label, adir in eval_targets:
            lp = str(adir) if adir is not None else None
            dev_sum, _ = evaluate_tasks(
                None, tok, dev_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=lp,
            )
            doc_sum, doc_recs = evaluate_tasks(
                None, tok, doc_sentinel_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=lp,
            )
            blind_sum, blind_recs = evaluate_tasks(
                None, tok, blind_tasks, num_k=8, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=8, vllm_llm=llm, lora_path=lp,
            )
            he_sum, he_recs = evaluate_tasks(
                None, tok, he_tasks, num_k=8, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=8, vllm_llm=llm, lora_path=lp,
            )
            blind_recs_map[label] = blind_recs
            he_recs_map[label] = he_recs
            anc_d, fkl = nll_lookup[label]
            row = {
                "dev_pass1": round(float(dev_sum["pass_at_1"]), 4),
                "doc_sentinel_pass1": round(float(doc_sum["pass_at_1"]), 4),
                "cft_leak_rate": round(float(measure_cft_format_leak_rate(doc_recs)), 4),
                "blind_pass1": round(float(blind_sum["pass_at_1"]), 4),
                "blind_pass8": round(float(blind_sum["pass_at_k"]), 4),
                "blind_ast_uniq": round(float(blind_sum["ast_unique_ratio"]), 4),
                "he_pass1": round(float(he_sum["pass_at_1"]), 4),
                "he_pass8": round(float(he_sum["pass_at_k"]), 4),
                "he_ast_uniq": round(float(he_sum["ast_unique_ratio"]), 4),
                "anchor_nll_delta": anc_d,
                "forward_kl_to_base": fkl,
            }
            eval_results[label] = row
            print(f"[Blind Eval {label}] {row}", flush=True)
    finally:
        shutdown_vllm(llm)

    bootstrap_cis: Dict[str, Any] = {}
    for label in ("azr_v2_zero_data", "l1v2_mbpp_specialist", "asgard_super_b2_r16", "asgard_super_b2_r24"):
        bootstrap_cis[f"{label}_vs_base"] = {
            "mbpp_blind": paired_bootstrap_ci(blind_recs_map[label], blind_recs_map["base_gen0"]),
            "humaneval": paired_bootstrap_ci(he_recs_map[label], he_recs_map["base_gen0"]),
        }
    bootstrap_cis["super_r16_vs_l1v2"] = {
        "mbpp_blind": paired_bootstrap_ci(blind_recs_map["asgard_super_b2_r16"], blind_recs_map["l1v2_mbpp_specialist"]),
        "humaneval": paired_bootstrap_ci(he_recs_map["asgard_super_b2_r16"], he_recs_map["l1v2_mbpp_specialist"]),
    }
    bootstrap_cis["super_r16_vs_azr_v2"] = {
        "mbpp_blind": paired_bootstrap_ci(blind_recs_map["asgard_super_b2_r16"], blind_recs_map["azr_v2_zero_data"]),
        "humaneval": paired_bootstrap_ci(he_recs_map["asgard_super_b2_r16"], he_recs_map["azr_v2_zero_data"]),
    }

    payload = {
        "experiment": "Pillar 3 L3-V2: Execution-Oracle AZR + Anti-Spec-Drift Consensus + Cross-Source B2 Super-Plasmid",
        "model_id": model_id,
        "gpu_name": gpu_name,
        "vllm_dtype": vllm_dtype,
        "base_anchor_nll": round(base_anchor_nll, 4),
        "part_a_round1_foraging": r1_stats,
        "part_a_round1_digest": r1_digest,
        "part_a_round2_foraging": r2_stats,
        "part_a_round2_digest": r2_digest,
        "part_b_l1v2_foraging": l1v2_forage_stats,
        "part_b_l1v2_digest": l1v2_digest,
        "part_c_cross_source_b2": b2_reports,
        "final_holdout_eval": eval_results,
        "paired_bootstrap_cis": bootstrap_cis,
        "sample_verified_azr_v2_tasks": [
            p.to_dict() for p in (r1_props + r2_props)
            if p.difficulty_bucket in ("AZR_FRONTIER", "AZR_HARD_IO_CONSENSUS")
        ][:10],
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    atomic_write_json(out_dir / "pillar3_l3_v2_results.json", payload)
    print(f"[Pillar 3 L3-V2 COMPLETE] Saved {out_dir / 'pillar3_l3_v2_results.json'} in {payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
