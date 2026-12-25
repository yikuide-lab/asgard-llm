#!/usr/bin/env python3
"""Asgard-LLM Pillar 3 (L3) End-to-End Experiment: AZR Autonomous Self-Proposed Foraging Loop.

Falsifiable Zero-External-Data Continual Learning Experiment:
  - ZERO external training problems (MBPP-Train is NEVER loaded or touched!).
  - Held-out splits (MBPP-Blind 257, HumanEval 164, MBPP-Dev 43) are indexed strictly inside
    `AntiContaminationGuard` (REJECTION-ONLY) and used only for final blind verification (plus Dev Sentinel).
  - Stage 1 (2-Round Closed-Loop AZR Self-Play):
      * Round 1: Frozen base host proposes 192 candidate tasks across 24 orthogonal algorithmic concept seeds ->
        6-gate deterministic audit (AST safety, >=4 non-tautological asserts, Anti-Contamination, 2/2 determinism,
        7 constant-stub mutation kills) -> 50/50 Dual-Format prompts (instruction + docstring) -> blind k=4
        learnability scoring -> Frontier + CFT + Host-Prefix Self-Rewrite digestion with Pillar 3 L1-V2 recipe
        (Pure Forward-KL + Gate 2B Soft Surgery) -> AZRProposerBandit ReST-EM update.
      * Round 2: Evolved Bandit + Round-1 digested host (with self-generated R1 frontier exemplars) proposes
        192 new tasks -> 6-gate audit + blind k=4 scoring on R1 host -> cumulative R1+R2 digestion AND
        R2 fresh-frontier specialist -> Gate 2D B2 Cholesky-Clipped Heterogeneous Sleep Consolidation (4x -> avg r=16).
  - Stage 2: Dev + Docstring Sentinel + Anchor NLL + Forward-KL + CFT Format Leak immunity audit.
  - Stage 3: Final Untouched Blind Holdout Evaluation on MBPP-Blind (257) + HumanEval (164), k=8,
    with paired bootstrap 95% CIs vs frozen base.
"""

from __future__ import annotations

import ctypes
import gc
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
    audit_azr_code_and_tests,
    build_azr_dual_format_prompt,
    build_proposer_prompt,
    compute_azr_learnability_reward,
    parse_azr_proposal,
)
from asgard_consolidate_2d import (  # noqa: E402
    ConsolidatedLayerResult,
    consolidate_adapter_bundle,
)
from asgard_digest_2c import (  # noqa: E402
    build_cft_critique_pairs,
    build_host_prefix_rewrite_prompt,
    extract_teacher_prefix_hint,
    train_rft_kl_anchor_epoch,
)
from asgard_meta_evolve_p3 import (  # noqa: E402
    build_docstring_sentinel_row,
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
    train_rft_epoch,
)


def _trim_host_ram() -> None:
    """Release fragmented glibc heap back to OS (prevents 12 GiB T4 host OOM across rounds)."""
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
    """
    @brief Load ONLY held-out benchmarks (MBPP-Blind 257, HumanEval 164, MBPP-Dev 43) and build AntiContaminationGuard.
    @invariant MBPP-Train is NEVER loaded or accessed; zero external training data enters AZR!
    """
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
    forbidden_ids = {r["task_id"] for r in blind_rows} | {r["task_id"] for r in dev_rows} | {r["task_id"] for r in he_rows}

    return {
        "dev_tasks": load_tasks_jsonl(str(work_dir / "mbpp_dev.jsonl")),
        "doc_sentinel_tasks": load_tasks_jsonl(str(work_dir / "mbpp_dev_docstring_sentinel.jsonl")),
        "blind_tasks": load_tasks_jsonl(str(work_dir / "mbpp_blind_eval.jsonl")),
        "he_tasks": load_tasks_jsonl(str(work_dir / "humaneval_eval.jsonl")),
        "guard": guard,
        "forbidden_ids": forbidden_ids,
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


def run_azr_propose_and_forage_round(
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
    @brief Execute one complete AZR propose -> 6-gate verify -> blind k=4 score -> CFT/Host-RW harvest round.
    @invariant Zero external training tasks are used; every kept task passes determinism, mutation-kill, and anti-contamination.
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
        user_msg = build_proposer_prompt(cat, rng, exemplars=exemplars if exemplars else None)
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an expert competitive-programming problem author. "
                    "Design original, unambiguous, deterministic Python coding tasks with thorough unit tests."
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
    lora_req = LoRARequest(f"azr_r{round_idx}_proposer", round_idx + 1, str(lora_dir)) if use_lora else None

    try:
        # 1) Generate raw AZR proposals
        sp_prop = SamplingParams(n=n_per_prompt, temperature=0.85, top_p=0.95, max_tokens=768)
        raw_outs = llm.generate(proposer_chats, sp_prop, lora_request=lora_req)

        reject_hist: Dict[str, int] = {}
        cat_rewards: Dict[str, List[float]] = {c["cid"]: [] for c in AZR_CONCEPT_TAXONOMY}
        static_candidates: List[Dict[str, Any]] = []
        raw_total = 0

        for cat, req_out in zip(sampled_cats, raw_outs):
            cid = cat["cid"]
            for out_j in req_out.outputs:
                raw_total += 1
                parsed = parse_azr_proposal(out_j.text)
                if parsed is None:
                    reject_hist["PARSE_FAIL"] = reject_hist.get("PARSE_FAIL", 0) + 1
                    cat_rewards[cid].append(0.0)
                    continue
                prob, code, tests = parsed
                ok_s, r_s, meta = audit_azr_code_and_tests(prob, code, tests, min_asserts=4)
                if not ok_s:
                    tag = r_s.split(":")[0]
                    reject_hist[tag] = reject_hist.get(tag, 0) + 1
                    cat_rewards[cid].append(0.0)
                    continue
                static_candidates.append({
                    "cid": cid,
                    "problem": prob,
                    "code": code,
                    "tests": tests,
                    "fn_name": meta["fn_name"],
                    "signature": meta["signature"],
                    "n_asserts": meta["n_asserts"],
                })

        # 2) Parallel batched Gate C (2/2 determinism) + Gate D (7 constant-stub mutation kills)
        det_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
        for idx, c in enumerate(static_candidates):
            det_jobs[(idx * 2, c["code"])] = (c["code"], c["tests"])
            det_jobs[(idx * 2 + 1, c["code"])] = (c["code"], c["tests"])
        det_res = run_sandbox_batch_fast(det_jobs, timeout_sec=2.5, workers=sbx_workers) if det_jobs else {}

        det_passed: List[Dict[str, Any]] = []
        for idx, c in enumerate(static_candidates):
            r1 = det_res.get((idx * 2, c["code"]))
            r2 = det_res.get((idx * 2 + 1, c["code"]))
            if r1 is not None and r2 is not None and r1.passed and r2.passed:
                det_passed.append(c)
            else:
                st = getattr(r1, "status", "ERR") if (r1 is None or not r1.passed) else "NONDET"
                reject_hist[f"REF_SBX_{st}"] = reject_hist.get(f"REF_SBX_{st}", 0) + 1
                cat_rewards[c["cid"]].append(0.0)

        const_lits = ("None", "0", "1", "[]", "''", "True", "False")
        mut_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
        for idx, c in enumerate(det_passed):
            for m_i, lit in enumerate(const_lits):
                m_code = _build_constant_stub(c["fn_name"], c["signature"], lit)
                mut_jobs[(idx * 10 + m_i, m_code)] = (m_code, c["tests"])
        mut_res = run_sandbox_batch_fast(mut_jobs, timeout_sec=1.5, workers=sbx_workers) if mut_jobs else {}

        verified_proposals: List[AZRProposal] = []
        for idx, c in enumerate(det_passed):
            survived_lit = None
            for m_i, lit in enumerate(const_lits):
                m_code = _build_constant_stub(c["fn_name"], c["signature"], lit)
                rm = mut_res.get((idx * 10 + m_i, m_code))
                if rm is not None and rm.passed:
                    survived_lit = lit
                    break
            if survived_lit is not None:
                reject_hist["WEAK_TESTS_MUTANT_SURVIVED"] = reject_hist.get("WEAK_TESTS_MUTANT_SURVIVED", 0) + 1
                cat_rewards[c["cid"]].append(0.0)
                continue

            # Gate E & F: Strict Anti-Contamination + Intra-Pool Dedup
            ok_clean, r_clean, max_ng, max_ast = guard.check_and_register(c["fn_name"], c["problem"], c["code"])
            if not ok_clean:
                tag = r_clean.split(":")[0]
                reject_hist[tag] = reject_hist.get(tag, 0) + 1
                cat_rewards[c["cid"]].append(0.0)
                continue

            style = "docstring" if (len(verified_proposals) % 2 == 1) else "instruction"
            fmt_prompt = build_azr_dual_format_prompt(c["fn_name"], c["signature"], c["problem"], c["code"], style=style)
            pid = f"azr_r{round_idx}_{len(verified_proposals):03d}_{hashlib.sha256(c['code'].encode()).hexdigest()[:6]}"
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
                    n_asserts=c["n_asserts"],
                    prompt_style=style,
                    formatted_prompt=fmt_prompt,
                    max_heldout_ngram_overlap=max_ng,
                    max_heldout_ast_sim=max_ast,
                )
            )

        print(
            f"[AZR Round {round_idx} Verification] raw={raw_total} -> static={len(static_candidates)} "
            f"-> det_pass={len(det_passed)} -> clean_mutation_verified={len(verified_proposals)} | rejects={reject_hist}",
            flush=True,
        )

        # 3) Blind k=4 learnability rollouts on every verified AZR task (NO reference/tests shown!)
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
        hard_props: List[AZRProposal] = []
        n_frontier = n_hard = n_trivial = 0

        for rec in eval_recs:
            pid = str(rec["task_id"])
            prop = prop_by_id[pid]
            k_n = max(int(rec.get("num_k", 4)), 1)
            c_p = int(rec.get("pass_count", 0))
            prop.base_pass_rate = round(c_p / float(k_n), 4)
            bucket, rew = compute_azr_learnability_reward(c_p, k_n, hard_verified_reward=0.60)
            prop.difficulty_bucket = bucket
            prop.proposer_reward = rew
            cat_rewards[prop.category_id].append(rew)

            if bucket == "AZR_FRONTIER":
                n_frontier += 1
                seen_fp: Set[str] = set()
                for s in rec["samples"]:
                    if s["passed"] and s["ast_fp"] not in seen_fp and len(seen_fp) < 2:
                        seen_fp.add(s["ast_fp"])
                        frontier_pairs.append((prop.formatted_prompt, f"```python\n{s['code']}\n```"))
            elif bucket == "AZR_HARD":
                n_hard += 1
                hard_props.append(prop)
            else:
                n_trivial += 1
                for s in rec["samples"]:
                    if s["passed"]:
                        trivial_pairs.append((prop.formatted_prompt, f"```python\n{s['code']}\n```"))
                        break

        # 4) Build CFT critique+repair pairs from real sandbox failures on AZR frontier & hard tasks
        prompt_by_tid = {p.proposal_id: p.formatted_prompt for p in verified_proposals}
        verified_fix = {p.proposal_id: p.reference_code for p in verified_proposals}
        # Prefer host's own verified passing solution when available (more on-policy!)
        for rec in eval_recs:
            for s in rec["samples"]:
                if s["passed"]:
                    verified_fix[str(rec["task_id"])] = s["code"]
                    break
        cft_pairs, cft_stats = build_cft_critique_pairs(
            eval_recs, prompt_by_tid=prompt_by_tid, verified_code_by_tid=verified_fix,
            forbidden_task_ids=forbidden_ids, max_per_task=2,
        )

        # 5) Host-Prefix Self-Rewrite on AZR_HARD (0/4) tasks using verified self-proposed reference prefix (35%)
        rw_chats: List[str] = []
        for p in hard_props:
            hint = extract_teacher_prefix_hint(p.reference_code, prefix_ratio=0.35)
            user_msg = build_host_prefix_rewrite_prompt(p.formatted_prompt, hint)
            msgs = [
                {"role": "system", "content": "You are an expert Python programmer. Return concise, correct Python code."},
                {"role": "user", "content": user_msg},
            ]
            rw_chats.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        sp_rw = SamplingParams(n=4, temperature=0.65, top_p=0.95, max_tokens=384)
        rw_outs = llm.generate(rw_chats, sp_rw, lora_request=lora_req) if rw_chats else []

        rw_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
        rw_meta: Dict[Tuple[int, str], Tuple[str, str]] = {}
        for idx, (p, req_out) in enumerate(zip(hard_props, rw_outs)):
            for j, cand in enumerate(req_out.outputs):
                code = extract_python_code(cand.text)
                if code:
                    key = (idx * 10 + j, code)
                    rw_jobs[key] = (code, p.test_code)
                    rw_meta[key] = (p.proposal_id, f"```python\n{code}\n```")

        rw_res = run_sandbox_batch_fast(rw_jobs, timeout_sec=2.5, workers=sbx_workers) if rw_jobs else {}
        exo_rw_pairs: List[Tuple[str, str]] = []
        unlocked_hard_ids: Set[str] = set()
        seen_rw: Dict[str, int] = {}
        for key, res in rw_res.items():
            if not res.passed:
                continue
            pid, fenced = rw_meta[key]
            if seen_rw.get(pid, 0) >= 2:
                continue
            seen_rw[pid] = seen_rw.get(pid, 0) + 1
            unlocked_hard_ids.add(pid)
            exo_rw_pairs.append((prompt_by_tid[pid], fenced))
    finally:
        shutdown_vllm(llm)

    bandit_summary = bandit.update(cat_rewards, round_idx=round_idx)
    max_obs_ng = max((p.max_heldout_ngram_overlap for p in verified_proposals), default=0.0)
    max_obs_ast = max((p.max_heldout_ast_sim for p in verified_proposals), default=0.0)

    round_stats = {
        "round": round_idx,
        "raw_proposals": raw_total,
        "static_passed": len(static_candidates),
        "det_sandbox_passed": len(det_passed),
        "clean_verified_tasks": len(verified_proposals),
        "reject_hist": reject_hist,
        "max_observed_heldout_5gram": round(max_obs_ng, 4),
        "max_observed_heldout_ast_sim": round(max_obs_ast, 4),
        "blind_eval_pass1_on_azr": round(float(eval_sum.get("pass_at_1", 0.0)), 4),
        "n_frontier": n_frontier,
        "n_hard_0of4": n_hard,
        "n_trivial_4of4": n_trivial,
        "n_hard_unlocked_host_rw": len(unlocked_hard_ids),
        "n_frontier_pairs": len(frontier_pairs),
        "n_cft_pairs": len(cft_pairs),
        "n_exo_rw_pairs": len(exo_rw_pairs),
        "n_trivial_pairs": len(trivial_pairs),
        "frontier_yield_of_verified": round((n_frontier + n_hard) / max(len(verified_proposals), 1), 4),
        "bandit_update": bandit_summary,
        "cft_stats": cft_stats,
    }
    print(f"[AZR Round {round_idx} COMPLETE] {json.dumps({k: v for k, v in round_stats.items() if k != 'bandit_update'})}", flush=True)
    return (
        verified_proposals,
        {
            "frontier": frontier_pairs,
            "cft": cft_pairs,
            "exo_rw": exo_rw_pairs,
            "trivial": trivial_pairs,
        },
        round_stats,
    )


def digest_azr_adapter(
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
    max_steps: int = 180,
    seed: int = 42,
) -> Dict[str, Any]:
    """Digest a pure-AZR pair pool into a LoRA r=32 plasmid with Pure Forward-KL + Gate 2B Soft Surgery."""
    t0 = time.time()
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
    if kl_beta > 0.0:
        tr_stats = train_rft_kl_anchor_epoch(
            pm,
            tok,
            pairs,
            tokenize_rft_pair,
            anchors,
            max_seq_len=1024,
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
        loss_val = float(tr_stats["train_loss"])
        steps_val = int(tr_stats["opt_steps"])
    else:
        tr_res = train_rft_epoch(
            pm,
            tok,
            pairs,
            max_seq_len=1024,
            lr=lr,
            epochs=n_ep,
            grad_accum=2,
            max_grad_norm=1.0,
            device=torch.device("cuda"),
            use_fp16_scaler=(compute_dtype == torch.float16),
            max_opt_steps=max_steps,
            train_batch_size=2,
        )
        if isinstance(tr_res, dict):
            loss_val = float(tr_res.get("train_loss", tr_res.get("loss", 0.0)))
            steps_val = int(tr_res.get("opt_steps", max_steps))
        else:
            steps_val, loss_val = int(tr_res[0]), float(tr_res[1])
    base_model.gradient_checkpointing_disable()
    pm.eval()
    surg_stats = apply_gate2b_soft_surgery_inplace(pm, anchor_factors, soft_lam=soft_lam)
    save_dir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(str(save_dir))

    anc_nll = compute_anchor_nll(pm, tok, anchors, 512, torch.device("cuda"))
    fwd_kl = compute_forward_kl_to_base(pm, tok, anchors, 512, torch.device("cuda"))

    del pm, base_model
    _trim_host_ram()
    res = {
        "name": name,
        "n_pairs": len(pairs),
        "kl_beta": kl_beta,
        "soft_lam": soft_lam,
        "lr": lr,
        "steps": steps_val,
        "loss": round(loss_val, 4),
        "anchor_nll": round(float(anc_nll), 4),
        "forward_kl_to_base": round(float(fwd_kl), 6),
        "surgery": surg_stats,
        "elapsed_sec": round(time.time() - t0, 1),
        "adapter_dir": str(save_dir),
    }
    print(f"[AZR Digest {name}] {res}", flush=True)
    return res


def assemble_digestion_mix(
    pools: Sequence[Dict[str, List[Tuple[str, str]]]],
    rng: random.Random,
    cft_cap_ratio: float = 0.28,
    trivial_cap_ratio: float = 0.12,
) -> List[Tuple[str, str]]:
    """Combine AZR frontier + Host-Prefix Self-Rewrite + capped CFT + tiny trivial replay cleanly."""
    front: List[Tuple[str, str]] = []
    exo: List[Tuple[str, str]] = []
    cft: List[Tuple[str, str]] = []
    triv: List[Tuple[str, str]] = []
    for p in pools:
        front.extend(p["frontier"])
        exo.extend(p["exo_rw"])
        cft.extend(p["cft"])
        triv.extend(p["trivial"])

    core = list(front) + list(exo)
    rng.shuffle(cft)
    rng.shuffle(triv)
    max_cft = max(16, int(len(core) * cft_cap_ratio / max(1.0 - cft_cap_ratio, 0.1)))
    max_triv = max(8, int(len(core) * trivial_cap_ratio))
    mix = core + cft[:max_cft] + triv[:max_triv]
    rng.shuffle(mix)
    return mix


def main() -> None:
    t_start = time.time()
    work_dir = Path("/content/asgard_azr")
    out_dir = work_dir / "out"
    ckpt_root = work_dir / "ckpts"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "azr_l3_progress.json"

    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    vllm_dtype = "bfloat16" if cc_major >= 8 else "float16"
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    print(f"[Pillar 3 L3 AZR] GPU={gpu_name} (cc={cc_major}) | dtype={vllm_dtype} | ZERO EXTERNAL TRAIN DATA", flush=True)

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
    rng = random.Random(2026)

    # Restore progress if resuming after disconnect
    prog: Dict[str, Any] = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}

    # =========================================================================
    # Stage 0: Collect Frozen-Base Anchor Factors + Base Anchor NLL
    # =========================================================================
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
    # Stage 1A: AZR Round 1 (Uniform Prior on Frozen Base) + Digest R1
    # =========================================================================
    r1_dir = ckpt_root / "azr_r1_digested"
    if "r1_done" in prog and r1_dir.exists():
        r1_props = [AZRProposal(**d) for d in prog["r1_props"]]
        r1_pools = {k: [tuple(x) for x in v] for k, v in prog["r1_pools"].items()}
        r1_stats = prog["r1_stats"]
        r1_digest = prog["r1_digest"]
        bandit.logits = dict(prog["bandit_logits_after_r1"])
        # Re-register R1 proposals in guard so R2 deduplicates against R1!
        for p in r1_props:
            guard.check_and_register(p.fn_name, p.problem, p.reference_code)
        print(f"[Resume] Restored AZR Round 1 ({len(r1_props)} verified tasks)", flush=True)
    else:
        r1_props, r1_pools, r1_stats = run_azr_propose_and_forage_round(
            round_idx=1,
            model_id=model_id,
            vllm_dtype=vllm_dtype,
            bandit=bandit,
            guard=guard,
            forbidden_ids=forbidden_ids,
            rng=rng,
            n_prompts=96,
            n_per_prompt=2,
            exemplars=(),
            lora_dir=None,
        )
        r1_mix = assemble_digestion_mix([r1_pools], rng=random.Random(101), cft_cap_ratio=0.28, trivial_cap_ratio=0.12)
        r1_digest = digest_azr_adapter(
            "azr_r1_digested", model_id, compute_dtype, tok, r1_mix, anchors, anchor_factors,
            save_dir=r1_dir, target_modules=target_modules,
            kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=160, seed=101,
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

    # =========================================================================
    # Stage 1B: AZR Round 2 (Evolved Bandit + R1 Host Co-Evolution) + Digest R2
    # =========================================================================
    r2_cum_dir = ckpt_root / "azr_r2_cumulative"
    r2_spec_dir = ckpt_root / "azr_r2_specialist"
    if "r2_done" in prog and r2_cum_dir.exists() and r2_spec_dir.exists():
        r2_props = [AZRProposal(**d) for d in prog["r2_props"]]
        r2_pools = {k: [tuple(x) for x in v] for k, v in prog["r2_pools"].items()}
        r2_stats = prog["r2_stats"]
        r2_cum_digest = prog["r2_cum_digest"]
        r2_spec_digest = prog["r2_spec_digest"]
        bandit.logits = dict(prog["bandit_logits_after_r2"])
        print(f"[Resume] Restored AZR Round 2 ({len(r2_props)} verified tasks)", flush=True)
    else:
        r1_frontier_exemplars = [p for p in r1_props if p.difficulty_bucket in ("AZR_FRONTIER", "AZR_HARD")][:20]
        r2_props, r2_pools, r2_stats = run_azr_propose_and_forage_round(
            round_idx=2,
            model_id=model_id,
            vllm_dtype=vllm_dtype,
            bandit=bandit,
            guard=guard,
            forbidden_ids=forbidden_ids,
            rng=rng,
            n_prompts=96,
            n_per_prompt=2,
            exemplars=r1_frontier_exemplars,
            lora_dir=r1_dir,
        )
        # Cumulative R1 + R2 AZR digestion (high-stability Pure-KL + soft_lam=2.0)
        cum_mix = assemble_digestion_mix(
            [r1_pools, r2_pools], rng=random.Random(202), cft_cap_ratio=0.25, trivial_cap_ratio=0.10
        )
        r2_cum_digest = digest_azr_adapter(
            "azr_r2_cumulative", model_id, compute_dtype, tok, cum_mix, anchors, anchor_factors,
            save_dir=r2_cum_dir, target_modules=target_modules,
            kl_beta=0.25, soft_lam=2.0, lr=5e-5, max_steps=200, seed=202,
        )
        r2_cum_digest["anchor_nll_delta"] = round(r2_cum_digest["anchor_nll"] - base_anchor_nll, 4)

        # Round-2 Fresh-Frontier Specialist (higher CFT + sharper soft_lam=1.0 for complementary B2 fusion)
        spec_mix = assemble_digestion_mix(
            [r2_pools], rng=random.Random(203), cft_cap_ratio=0.40, trivial_cap_ratio=0.05
        )
        if len(spec_mix) < 24:
            spec_mix = assemble_digestion_mix(
                [r1_pools, r2_pools], rng=random.Random(203), cft_cap_ratio=0.40, trivial_cap_ratio=0.05
            )
        r2_spec_digest = digest_azr_adapter(
            "azr_r2_specialist", model_id, compute_dtype, tok, spec_mix, anchors, anchor_factors,
            save_dir=r2_spec_dir, target_modules=target_modules,
            kl_beta=0.0, soft_lam=1.0, lr=5e-5, max_steps=160, seed=203,
        )
        r2_spec_digest["anchor_nll_delta"] = round(r2_spec_digest["anchor_nll"] - base_anchor_nll, 4)

        prog.update({
            "r2_done": True,
            "r2_props": [p.to_dict() for p in r2_props],
            "r2_pools": r2_pools,
            "r2_stats": r2_stats,
            "r2_cum_digest": r2_cum_digest,
            "r2_spec_digest": r2_spec_digest,
            "bandit_logits_after_r2": dict(bandit.logits),
        })
        atomic_write_json(progress_path, prog)

    # Free anchor_factors before Stage 1.5 B2 sleep consolidation to preserve T4 12 GiB host RAM!
    del anchor_factors
    _trim_host_ram()

    # =========================================================================
    # Stage 1.5: Gate 2D B2 Cholesky-Clipped Heterogeneous Sleep Consolidation
    #            Fuses azr_r1_digested (r=32) + azr_r2_specialist (r=32) -> 4x compressed avg_r=16!
    # =========================================================================
    b2_dir = ckpt_root / "azr_b2_sleep_hetero_r16"
    # Build sleep activation calibration strictly from Anchors + self-generated AZR code (ZERO external code!)
    azr_sleep_texts = [
        f"### Problem:\n{p.problem}\n\n### Solution:\n```python\n{p.reference_code}\n```"
        for p in (r1_props + r2_props)[:36]
    ]
    sleep_batches = make_batches(tok, list(anchors) + azr_sleep_texts, bs=4, max_len=256)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    base_model.eval()
    col_sleep = AnchorSubspaceCollector(base_model, max_rank_k=128, max_tokens=1024)
    col_sleep.attach()
    sleep_act_factors = col_sleep.collect(sleep_batches, device=torch.device("cuda"))
    col_sleep.remove()

    base_model, fac_r1 = snapshot_peft_scaled_factors(base_model, r1_dir)
    base_model, fac_r2s = snapshot_peft_scaled_factors(base_model, r2_spec_dir)

    b2_layers, b2_summary = consolidate_adapter_bundle(
        [fac_r1, fac_r2s],
        [0.5, 0.5],
        sleep_act_factors,
        AnchorSubspaceCollector.canonical_input_key,
        method="cholesky_clipped_b2",
        target_avg_rank=16,
        heterogeneous_rank=True,
        min_rank=4,
        max_rank=32,
        damping_ratio=5e-2,
        eig_clip_ratio=25.0,
    )
    del fac_r1, fac_r2s, sleep_act_factors
    _trim_host_ram()

    base_model = save_consolidated_peft_adapter(base_model, b2_layers, b2_dir, pad_to_rank=32, target_modules=target_modules)
    pm_b2 = PeftModel.from_pretrained(base_model, str(b2_dir))
    pm_b2.eval()
    b2_anc_nll = float(compute_anchor_nll(pm_b2, tok, anchors, 512, torch.device("cuda")))
    b2_fwd_kl = float(compute_forward_kl_to_base(pm_b2, tok, anchors, 512, torch.device("cuda")))
    del pm_b2, base_model
    _trim_host_ram()

    b2_meta = {
        "anchor_nll": round(b2_anc_nll, 4),
        "anchor_nll_delta": round(b2_anc_nll - base_anchor_nll, 4),
        "forward_kl_to_base": round(b2_fwd_kl, 6),
        "consolidation_summary": b2_summary,
    }
    print(f"[Stage 1.5 B2 Sleep Consolidation] {b2_meta}", flush=True)

    # =========================================================================
    # Stage 2 & 3: Dev + Docstring Sentinel + Final Untouched Blind Holdout (MBPP-Blind 257 + HumanEval 164, k=8)
    # =========================================================================
    from vllm import LLM

    eval_targets: List[Tuple[str, Optional[Path]]] = [
        ("base_gen0", None),
        ("azr_r1_digested", r1_dir),
        ("azr_r2_cumulative", r2_cum_dir),
        ("azr_r2_specialist", r2_spec_dir),
        ("azr_b2_sleep_hetero_r16", b2_dir),
    ]
    nll_lookup: Dict[str, Tuple[float, float]] = {
        "base_gen0": (0.0, 0.0),
        "azr_r1_digested": (r1_digest["anchor_nll_delta"], r1_digest["forward_kl_to_base"]),
        "azr_r2_cumulative": (r2_cum_digest["anchor_nll_delta"], r2_cum_digest["forward_kl_to_base"]),
        "azr_r2_specialist": (r2_spec_digest["anchor_nll_delta"], r2_spec_digest["forward_kl_to_base"]),
        "azr_b2_sleep_hetero_r16": (b2_meta["anchor_nll_delta"], b2_meta["forward_kl_to_base"]),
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

    # Paired bootstrap 95% CIs vs frozen base
    bootstrap_cis: Dict[str, Any] = {}
    for label in ("azr_r1_digested", "azr_r2_cumulative", "azr_r2_specialist", "azr_b2_sleep_hetero_r16"):
        bootstrap_cis[f"{label}_vs_base"] = {
            "mbpp_blind": paired_bootstrap_ci(blind_recs_map[label], blind_recs_map["base_gen0"]),
            "humaneval": paired_bootstrap_ci(he_recs_map[label], he_recs_map["base_gen0"]),
        }
    bootstrap_cis["azr_r2_cum_vs_r1"] = {
        "mbpp_blind": paired_bootstrap_ci(blind_recs_map["azr_r2_cumulative"], blind_recs_map["azr_r1_digested"]),
        "humaneval": paired_bootstrap_ci(he_recs_map["azr_r2_cumulative"], he_recs_map["azr_r1_digested"]),
    }

    payload = {
        "experiment": "Pillar 3 L3: AZR Autonomous Self-Proposed Foraging Loop (ZERO External Training Data)",
        "model_id": model_id,
        "gpu_name": gpu_name,
        "vllm_dtype": vllm_dtype,
        "base_anchor_nll": round(base_anchor_nll, 4),
        "round1_foraging": r1_stats,
        "round1_digest": r1_digest,
        "round2_foraging": r2_stats,
        "round2_cumulative_digest": r2_cum_digest,
        "round2_specialist_digest": r2_spec_digest,
        "b2_sleep_consolidation": b2_meta,
        "final_holdout_eval": eval_results,
        "paired_bootstrap_cis": bootstrap_cis,
        "sample_verified_azr_tasks": [p.to_dict() for p in (r1_props[:5] + r2_props[:5])],
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    atomic_write_json(out_dir / "pillar3_l3_azr_results.json", payload)
    print(f"[Pillar 3 L3 AZR COMPLETE] Saved {out_dir / 'pillar3_l3_azr_results.json'} in {payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
