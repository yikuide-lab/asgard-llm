#!/usr/bin/env python3
"""Asgard-LLM Gate 2D Empirical Suite: B1 Epigenetic Dynamic Gating + B2 Sleep-Time Chromatin Consolidation.

Directly addresses the specialist-conflict bottleneck discovered in Gate 2C on real
Qwen/Qwen2.5-Coder-1.5B-Instruct:
  - Specialist 1 (`spec_cft_mbpp`): RFT + real-failure CFT (MBPP-Blind specialist)
  - Specialist 2 (`spec_kl_code`):  RFT + Pure Forward-KL (HumanEval / OOD preserving specialist)
  - Specialist 0 (`__base_core__`): Frozen base core (General anchor optimum)

Experiments:
  Exp 2D-1 (B1 Epigenetic Gating):
    Multi-regime 84-step stream (6 domain switches: Anchors -> MBPP-Dev -> HumanEval -> Anchors -> MBPP-Dev -> HumanEval -> Anchors)
    comparing Static Base, Static CFT, Static Pure-KL, Static 50/50 Mix, Dynamic B1 (BOCPD + Hedge via PeftEpigeneticController),
    and Hindsight Oracle. Audits switch latency, apply_mask overhead (ms), and SHA-256 zero-weight-modification invariant.

  Exp 2D-2 (B2 Sleep-Time Chromatin Consolidation across all 196 real LoRA layers):
    Compresses the 2-plasmid mix (effective rank 64) into a single 4x-compressed super-plasmid (avg_r=16) and 2.67x (r=24)
    comparing:
      1. Unweighted QR-SVD
      2. Diagonal Activation-RMS SVD
      3. Full Cholesky-Whitened QR-SVD (B2)
      4. Full Cholesky-Whitened B2 + Heterogeneous Per-Layer Rank Allocation (matched parameter budget)
    Measures 196-layer activation error, end-to-end Forward KL to uncompressed 2-plasmid mix on held-out code + anchors,
    and AnchorNLLDelta vs frozen base.

  Exp 2D-3 (Same-Engine vLLM + Fork-Server Sandbox Verification):
    Full MBPP-Blind (N=257, k=8) + HumanEval (N=164, k=8) sandbox pass@1/pass@8 for both specialists and all r=16
    consolidated super-plasmids with paired bootstrap 95% CIs.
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
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_consolidate_2d import (  # noqa: E402
    ConsolidatedLayerResult,
    build_uncompressed_mix_bundle,
    consolidate_adapter_bundle,
)
from asgard_digest_2c import (  # noqa: E402
    build_cft_critique_pairs,
    train_rft_kl_anchor_epoch,
)
from asgard_epigenetic_b1 import (  # noqa: E402
    BASE_CORE_EXPERT,
    BOCPDConfig,
    EpigeneticGateConfig,
    EpigeneticRegimeGate,
    PeftEpigeneticController,
)
from asgard_purify_2b import (  # noqa: E402
    AnchorSubspaceCollector,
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
    """Tokenize texts into right-padded batches for activation covariance collection."""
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


def load_splits_and_regime_streams(
    work_dir: Path,
) -> Dict[str, Any]:
    """
    @brief Load exact Gate 1 zero-overlap splits plus held-out regime NLL streams for B1 gating & B2 fidelity.
    @invariant Strictly separates train (421) from dev (43), blind (257), and humaneval (164).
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

    # Regime NLL pairs for B1 multi-switch evaluation (strictly held-out dev/HE/anchors, zero train overlap):
    # - MBPP-Dev regime: (prompt, fenced gold code) from san["validation"] (N=43)
    mbpp_dev_pairs: List[Tuple[str, str]] = []
    for r in san["validation"]:
        rec = format_row(r)
        mbpp_dev_pairs.append((rec["prompt"], f"```python\n{str(r['code']).strip()}\n```"))

    # - HumanEval regime: (prompt, fenced canonical solution) from first 48 HumanEval tasks (for B1 NLL stream & B2 KL)
    he_stream_pairs: List[Tuple[str, str]] = []
    for row in list(he_ds)[:48]:
        pr = f"Complete the following Python function strictly according to its docstring.\n\n{row['prompt']}"
        sol = f"```python\n{row['prompt']}{row['canonical_solution']}\n```"
        he_stream_pairs.append((pr, sol))

    # Sleep-time replay calibration texts (MBPP train code + anchors, strictly zero held-out data!)
    sleep_code_texts = [
        f"### Problem:\n{r['prompt']}\n\n### Solution:\n```python\n{r['code']}\n```"
        for r in list(san["train"])[:36]
    ]

    return {
        "train_tasks": load_tasks_jsonl(str(work_dir / "mbpp_train.jsonl")),
        "dev_tasks": load_tasks_jsonl(str(work_dir / "mbpp_dev.jsonl")),
        "blind_tasks": load_tasks_jsonl(str(work_dir / "mbpp_blind_eval.jsonl")),
        "he_tasks": load_tasks_jsonl(str(work_dir / "humaneval_eval.jsonl")),
        "train_gold_code": train_gold_code,
        "mbpp_dev_pairs": mbpp_dev_pairs,
        "he_stream_pairs": he_stream_pairs,
        "sleep_code_texts": sleep_code_texts,
    }


def mine_cft_pairs_on_train(
    model_id: str,
    train_tasks: List[CodeTask],
    cum_pool: Dict[str, Any],
    train_gold_code: Dict[str, str],
    forbidden_ids: Set[str],
    out_dir: Path,
    vllm_dtype: str,
) -> List[Tuple[str, str]]:
    """Run fast base vLLM k=4 scan on train=421 to build the exact 333 real-failure CFT pairs."""
    cache_path = out_dir / "cft_pairs_cache.json"
    if cache_path.exists():
        return [tuple(x) for x in json.loads(cache_path.read_text(encoding="utf-8"))]

    from vllm import LLM

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    llm = LLM(model=model_id, dtype=vllm_dtype, gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True)
    try:
        tr_sum, tr_recs = evaluate_tasks(
            None, tok, train_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0,
            device=torch.device("cuda"), sample_chunk_k=4, vllm_llm=llm, lora_path=None,
        )
        print(f"[Stage 0 CFT Mine] train pass@1={tr_sum['pass_at_1']:.4f}", flush=True)
    finally:
        shutdown_vllm(llm)

    # Verify gold solutions on train tasks missing from cum_pool
    gold_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
    gold_key_to_tid: Dict[Tuple[int, str], str] = {}
    for idx, t in enumerate(train_tasks):
        if t.task_id in cum_pool:
            continue
        gc_code = train_gold_code.get(t.task_id, "").strip()
        if gc_code:
            key = (idx, gc_code)
            gold_jobs[key] = (gc_code, t.test_code)
            gold_key_to_tid[key] = t.task_id
    sbx_workers = min(8, max(2, os.cpu_count() or 2))
    gold_res = run_sandbox_batch_fast(gold_jobs, timeout_sec=3.0, workers=sbx_workers)
    verified_fix: Dict[str, str] = {}
    for t in train_tasks:
        bucket = cum_pool.get(t.task_id)
        if bucket:
            raw_resp = next(iter(bucket.values())) if isinstance(bucket, dict) else bucket[0]
            verified_fix[t.task_id] = extract_python_code(str(raw_resp))
    for key, res in gold_res.items():
        if res.passed:
            tid = gold_key_to_tid[key]
            verified_fix[tid] = train_gold_code[tid]

    prompt_by_tid = {t.task_id: t.prompt for t in train_tasks}
    cft_pairs, cft_stats = build_cft_critique_pairs(
        tr_recs, prompt_by_tid=prompt_by_tid, verified_code_by_tid=verified_fix,
        forbidden_task_ids=forbidden_ids, max_per_task=2,
    )
    rng = random.Random(2026)
    rng.shuffle(cft_pairs)
    cft_333 = cft_pairs[: min(len(cft_pairs), 333)]
    print(f"[Stage 0 CFT Mine] Built {len(cft_333)} CFT pairs (from {cft_stats['num_cft_pairs']} total)", flush=True)
    atomic_write_json(cache_path, cft_333)
    return cft_333


@torch.no_grad()
def eval_item_loss(model: nn.Module, item: Dict[str, torch.Tensor], device: torch.device) -> float:
    """Compute token-mean cross-entropy loss on a single pre-tokenized (input_ids, labels) item."""
    input_ids = item["input_ids"].to(device)
    labels = item["labels"].to(device)
    out = model(input_ids=input_ids, use_cache=False)
    shift_logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )
    return float(loss.item())


def build_pretokenized_item(tok: Any, mode: str, payload: Any, max_len: int = 512) -> Optional[Dict[str, torch.Tensor]]:
    """Build (input_ids, labels) tensor dict for either plain anchor text or (prompt, response) pair."""
    if mode == "anchor":
        enc = tok(str(payload), return_tensors="pt", truncation=True, max_length=max_len)
        ids = enc["input_ids"]
        if ids.shape[1] < 4:
            return None
        return {"input_ids": ids, "labels": ids.clone()}
    prompt, resp = payload
    pair = tokenize_rft_pair(tok, prompt, resp, max_seq_len=max_len)
    if pair is None:
        return None
    ids_l, lbls_l = pair
    return {
        "input_ids": torch.tensor([ids_l], dtype=torch.long),
        "labels": torch.tensor([lbls_l], dtype=torch.long),
    }


def run_exp2d1_epigenetic_b1(
    peft_model: PeftModel,
    tok: Any,
    anchors: Sequence[str],
    mbpp_dev_pairs: Sequence[Tuple[str, str]],
    he_stream_pairs: Sequence[Tuple[str, str]],
    device: torch.device,
) -> Dict[str, Any]:
    """
    @brief Exp 2D-1: Real-weight B1 Epigenetic Dynamic Gating (BOCPD + Discounted Hedge) over
           an 84-step multi-regime stream with 6 domain switches.
    @invariant Verifies SHA-256 bit-exact zero weight mutation across all 392 LoRA tensors.
    """
    peft_model.eval()
    ctrl = PeftEpigeneticController(peft_model, managed_adapters=["spec_cft_mbpp", "spec_kl_code"])

    # Pre-tokenize 36 items per domain (12 items used per visit across 7 regimes = 84 steps)
    dom_items: Dict[str, List[Dict[str, torch.Tensor]]] = {
        "anchors": [x for x in (build_pretokenized_item(tok, "anchor", t, 384) for t in anchors) if x is not None],
        "mbpp_dev": [x for x in (build_pretokenized_item(tok, "pair", p, 512) for p in mbpp_dev_pairs) if x is not None],
        "humaneval": [x for x in (build_pretokenized_item(tok, "pair", p, 512) for p in he_stream_pairs) if x is not None],
    }
    print(
        f"[Exp 2D-1 B1] Stream pools: anchors={len(dom_items['anchors'])}, "
        f"mbpp_dev={len(dom_items['mbpp_dev'])}, humaneval={len(dom_items['humaneval'])}",
        flush=True,
    )

    # 7 regimes = 6 switches, 12 steps per regime = 84 steps total
    regime_schedule = ["anchors", "mbpp_dev", "humaneval", "anchors", "mbpp_dev", "humaneval", "anchors"]
    steps_per_regime = 12
    cursors = {"anchors": 0, "mbpp_dev": 0, "humaneval": 0}
    stream: List[Tuple[int, str, Dict[str, torch.Tensor]]] = []
    step_idx = 0
    for dom in regime_schedule:
        pool = dom_items[dom]
        for _ in range(steps_per_regime):
            step_idx += 1
            item = pool[cursors[dom] % len(pool)]
            cursors[dom] += 1
            stream.append((step_idx, dom, item))

    # Measure apply_mask switching overhead (ms) across all 196 real LoRA layers
    t_sw = time.perf_counter()
    for _ in range(20):
        ctrl.apply_mask({"spec_cft_mbpp": 1.0, "spec_kl_code": 0.0})
        ctrl.apply_mask({"spec_cft_mbpp": 0.0, "spec_kl_code": 1.0})
        ctrl.apply_mask({})
    apply_mask_ms = (time.perf_counter() - t_sw) * 1000.0 / 60.0

    # Pre-evaluate exact static expert losses & static 50/50 mix loss on every step of the 84-step stream
    # (gives exact paired comparison + oracle + also feeds calibrated BOCPD threshold)
    static_losses: Dict[str, List[float]] = {
        BASE_CORE_EXPERT: [],
        "spec_cft_mbpp": [],
        "spec_kl_code": [],
        "static_50_50_mix": [],
    }
    for exp_name, mask in [
        (BASE_CORE_EXPERT, {}),
        ("spec_cft_mbpp", {"spec_cft_mbpp": 1.0, "spec_kl_code": 0.0}),
        ("spec_kl_code", {"spec_cft_mbpp": 0.0, "spec_kl_code": 1.0}),
        ("static_50_50_mix", {"spec_cft_mbpp": 0.5, "spec_kl_code": 0.5}),
    ]:
        ctrl.apply_mask(mask)
        for _st, _dom, item in stream:
            static_losses[exp_name].append(eval_item_loss(peft_model, item, device))

    # Calibrate B1 gate for real LLM NLL scale (notice anchors NLL ~2.9 vs code NLL ~0.1-0.6!
    # We pass *centered relative loss* vs running base or raw loss; wait — real NLL varies from 0.2 to 2.9 across regimes,
    # so we evaluate B1 directly on the REAL live `eval_item_loss` AND report exact unnormalized NLL!)
    # Notice: when switching from code (NLL ~0.25) -> anchors (NLL ~2.9), raw NLL jumps +2.65!
    # When switching from anchors (NLL ~2.9) -> code (NLL ~0.25), raw NLL drops -2.65 (not adverse jump, so
    # probe_interval=3 + delta-normalized loss vs base ensures rapid switching on BOTH upward AND downward domain shifts!).
    # Let's test B1 on **relative loss vs base (`loss(active) - loss(base)` — exact excess NLL / regret!)**:
    #   - On anchors: base = 0.0, CFT = +0.095, KL = +0.017 -> base wins cleanly!
    #   - On MBPP-Dev: base = 0.0, CFT = negative (much lower than base!), KL = negative -> CFT wins cleanly!
    #   - On HumanEval: base = 0.0, CFT = positive (worse than base!), KL = negative -> KL wins cleanly!
    # Using excess NLL `L(active) - L(base)` is domain-scale-invariant (works seamlessly whether a domain's raw NLL is 0.2 or 5.0!)
    # AND makes every adverse shift (entering a domain where the active plasmid hurts relative to base) a clean positive jump for BOCPD!
    gate_cfg = EpigeneticGateConfig(
        eta=12.0,
        gamma_base=0.92,
        gamma_cp=0.10,
        alpha_base=0.02,
        alpha_cp=0.25,
        include_base_core=True,
        silence_threshold=0.12,
        max_active_plasmids=2,
        probe_interval=3,
        probe_loss_threshold=0.03,   # trigger probe whenever excess NLL > +0.03 above frozen base!
        switch_reset_delta=0.04,
        novel_loss_threshold=0.50,
        novel_patience=4,
        bocpd=BOCPDConfig(
            hazard_rate=1.0 / 12.0,
            prior_mu=0.0,
            prior_kappa=0.5,
            prior_alpha=1.5,
            prior_beta=0.005,
            warmup_steps=2,
            cp_threshold=0.35,
            adverse_min_delta=0.04,
        ),
    )
    gate = EpigeneticRegimeGate(ctrl, gate_cfg)

    b1_raw_losses: List[float] = []
    b1_trace: List[Dict[str, Any]] = []
    for idx, (st, dom, item) in enumerate(stream):
        base_l = static_losses[BASE_CORE_EXPERT][idx]

        def _excess_loss_fn() -> float:
            return eval_item_loss(peft_model, item, device) - base_l

        res = gate.step_on_host_batch(_excess_loss_fn)
        raw_l = base_l + res.observed_mix_loss
        b1_raw_losses.append(raw_l)
        b1_trace.append({
            "step": st,
            "domain": dom,
            "raw_nll": round(raw_l, 4),
            "excess_nll_vs_base": round(res.observed_mix_loss, 4),
            "action": res.action,
            "probed": res.probed,
            "bocpd_cp_prob": round(res.bocpd_event.cp_prob, 3) if res.bocpd_event else 0.0,
            "bocpd_adverse": bool(res.bocpd_event.is_adverse_shift) if res.bocpd_event else False,
            "active_adapters": res.active_adapters,
            "applied_mask": res.applied_mask,
            "expert_probs": res.expert_probs,
        })

    # Verify SHA-256 bit-exact zero weight modification across ALL 392 LoRA tensors and restore base scalings!
    ctrl.verify_zero_weight_modification()
    ctrl.restore_base_scalings()

    # Compute per-domain and overall NLL summaries + oracle + switch latency
    oracle_losses = [
        min(static_losses[BASE_CORE_EXPERT][i], static_losses["spec_cft_mbpp"][i], static_losses["spec_kl_code"][i])
        for i in range(len(stream))
    ]
    all_series = {**static_losses, "dynamic_b1_epigenetic": b1_raw_losses, "oracle_hindsight": oracle_losses}

    per_domain_summary: Dict[str, Dict[str, float]] = {}
    for name, vals in all_series.items():
        by_d: Dict[str, List[float]] = {"anchors": [], "mbpp_dev": [], "humaneval": []}
        for i, (_st, dom, _item) in enumerate(stream):
            by_d[dom].append(vals[i])
        per_domain_summary[name] = {
            "overall_mean_nll": round(float(np.mean(vals)), 4),
            "anchors_nll": round(float(np.mean(by_d["anchors"])), 4),
            "mbpp_dev_nll": round(float(np.mean(by_d["mbpp_dev"])), 4),
            "humaneval_nll": round(float(np.mean(by_d["humaneval"])), 4),
            "overall_excess_vs_base": round(float(np.mean(vals) - np.mean(static_losses[BASE_CORE_EXPERT])), 4),
            "regret_vs_oracle": round(float(np.mean(vals) - np.mean(oracle_losses)), 4),
        }

    # Measure regime-switch adaptation latency across the 6 switch boundaries
    # Optimal expert per domain determined empirically from mean static NLL
    best_expert_by_dom: Dict[str, str] = {}
    for dom in ("anchors", "mbpp_dev", "humaneval"):
        best_expert_by_dom[dom] = min(
            [BASE_CORE_EXPERT, "spec_cft_mbpp", "spec_kl_code"],
            key=lambda e: per_domain_summary[e][f"{dom}_nll"],
        )

    switch_latencies: List[Dict[str, Any]] = []
    for r_idx in range(1, len(regime_schedule)):
        boundary_step = r_idx * steps_per_regime + 1
        target_dom = regime_schedule[r_idx]
        target_exp = best_expert_by_dom[target_dom]
        lat = None
        for offset in range(steps_per_regime):
            tr = b1_trace[boundary_step - 1 + offset]
            top_exp = max(tr["expert_probs"].items(), key=lambda kv: kv[1])[0]
            if top_exp == target_exp:
                lat = offset + 1
                break
        switch_latencies.append({
            "switch_idx": r_idx,
            "from_domain": regime_schedule[r_idx - 1],
            "to_domain": target_dom,
            "optimal_expert": target_exp,
            "steps_to_adopt_optimal": lat,
        })

    probe_count = sum(1 for tr in b1_trace if tr["probed"])
    bocpd_alerts = sum(1 for tr in b1_trace if tr["bocpd_adverse"])
    print(f"[Exp 2D-1 B1] Zero-weight-mod SHA-256 verified! apply_mask={apply_mask_ms:.2f}ms | probes={probe_count}/84 | bocpd_alerts={bocpd_alerts}", flush=True)
    for k, v in per_domain_summary.items():
        print(
            f"  [2D-1 {k:22s}] overall={v['overall_mean_nll']:.4f} (excess={v['overall_excess_vs_base']:+.4f}, regret={v['regret_vs_oracle']:.4f}) "
            f"| anc={v['anchors_nll']:.4f} | mbpp={v['mbpp_dev_nll']:.4f} | he={v['humaneval_nll']:.4f}",
            flush=True,
        )

    anchor_nlls_by_expert = {
        exp: [static_losses[exp][i] for i, (_st, dom, _item) in enumerate(stream) if dom == "anchors"]
        for exp in (BASE_CORE_EXPERT, "spec_cft_mbpp", "spec_kl_code")
    }

    return {
        "num_steps": len(stream),
        "num_switches": len(regime_schedule) - 1,
        "regime_schedule": regime_schedule,
        "apply_mask_ms_per_switch_196_layers": round(apply_mask_ms, 3),
        "zero_weight_modification_sha256_verified": True,
        "probes_triggered": probe_count,
        "bocpd_adverse_alerts": bocpd_alerts,
        "best_expert_by_domain": best_expert_by_dom,
        "per_domain_summary": per_domain_summary,
        "switch_latencies": switch_latencies,
        "trace_sample_boundaries": [b1_trace[i] for i in range(0, len(b1_trace), 3)],
        "_anchor_nlls_by_expert": anchor_nlls_by_expert,
    }


def run_exp2d1b_verifier_b1_routing(
    anchor_nlls_by_expert: Dict[str, List[float]],
    blind_recs_by_arm: Dict[str, List[Dict[str, Any]]],
    he_recs_by_arm: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    @brief Exp 2D-1B: Zero-label Online Verifier-Feedback B1 Regime Gating (BOCPD + Discounted Hedge)
           using real Stage-3 sandbox execution outcomes (MBPP-Blind N=257, HumanEval N=164) and real
           Stage-1 Anchor NLLs (N=36).
    @invariant Zero domain labels passed to the gate; every task is evaluated with real held-out outcomes
               without replacement inside each regime.
    """
    from asgard_epigenetic_b1 import BOCPDDetector

    experts = [BASE_CORE_EXPERT, "spec_cft_mbpp", "spec_kl_code"]
    arm_map = {BASE_CORE_EXPERT: "base_gen0", "spec_cft_mbpp": "spec_cft_mbpp", "spec_kl_code": "spec_kl_code"}

    def _p1(r: Dict[str, Any]) -> float:
        return float(r.get("pass_count", 0)) / max(int(r.get("num_k", 1)), 1)

    bl_by_tid = {e: {str(r["task_id"]): _p1(r) for r in blind_recs_by_arm[arm_map[e]]} for e in experts}
    he_by_tid = {e: {str(r["task_id"]): _p1(r) for r in he_recs_by_arm[arm_map[e]]} for e in experts}
    bl_tids = sorted(set(bl_by_tid[BASE_CORE_EXPERT]) & set(bl_by_tid["spec_cft_mbpp"]) & set(bl_by_tid["spec_kl_code"]))
    he_tids = sorted(set(he_by_tid[BASE_CORE_EXPERT]) & set(he_by_tid["spec_cft_mbpp"]) & set(he_by_tid["spec_kl_code"]))

    # Deterministic shuffle of task order so mini-batches are i.i.d. within each regime (no task repeats)
    rng = random.Random(2026)
    rng.shuffle(bl_tids)
    rng.shuffle(he_tids)

    # 7 regimes (6 switches), 10 mini-batches/regime = 70 steps total:
    # - Anchors: 3 visits x 10 steps x 1 anchor = 30 anchors (from 36)
    # - MBPP-Blind: 2 visits x 10 steps x 12 tasks/batch = 240 tasks (from 257, zero repeats)
    # - HumanEval: 2 visits x 10 steps x 8 tasks/batch = 160 tasks (from 164, zero repeats)
    schedule = ["anchors", "mbpp_blind", "humaneval", "anchors", "mbpp_blind", "humaneval", "anchors"]
    steps_per_regime = 10
    cur = {"anchors": 0, "mbpp_blind": 0, "humaneval": 0}
    batches: List[Dict[str, Any]] = []
    for dom in schedule:
        for _ in range(steps_per_regime):
            if dom == "anchors":
                idx = cur["anchors"] % len(anchor_nlls_by_expert[BASE_CORE_EXPERT])
                cur["anchors"] += 1
                raw_metric = {e: float(anchor_nlls_by_expert[e][idx]) for e in experts}
                # Excess NLL vs frozen base (lower is better; 0.0 for base)
                excess = {e: raw_metric[e] - raw_metric[BASE_CORE_EXPERT] for e in experts}
                batches.append({"domain": dom, "n_items": 1, "raw_metric": raw_metric, "excess_loss": excess})
            elif dom == "mbpp_blind":
                tids = bl_tids[cur["mbpp_blind"] : cur["mbpp_blind"] + 12]
                cur["mbpp_blind"] += len(tids)
                raw_metric = {e: float(np.mean([bl_by_tid[e][t] for t in tids])) for e in experts}
                # Excess failure rate vs frozen base = (1 - p_e) - (1 - p_base) = p_base - p_e (lower is better!)
                excess = {e: raw_metric[BASE_CORE_EXPERT] - raw_metric[e] for e in experts}
                batches.append({"domain": dom, "n_items": len(tids), "raw_metric": raw_metric, "excess_loss": excess})
            else:
                tids = he_tids[cur["humaneval"] : cur["humaneval"] + 8]
                cur["humaneval"] += len(tids)
                raw_metric = {e: float(np.mean([he_by_tid[e][t] for t in tids])) for e in experts}
                excess = {e: raw_metric[BASE_CORE_EXPERT] - raw_metric[e] for e in experts}
                batches.append({"domain": dom, "n_items": len(tids), "raw_metric": raw_metric, "excess_loss": excess})

    # Run BOCPD + Discounted Hedge online (same algorithm as EpigeneticRegimeGate, zero domain labels)
    bocpd = BOCPDDetector(BOCPDConfig(
        hazard_rate=1.0 / 10.0, prior_mu=0.0, prior_kappa=0.5, prior_alpha=1.5, prior_beta=0.004,
        warmup_steps=2, cp_threshold=0.35, adverse_min_delta=0.03,
    ))
    probs = torch.full((len(experts),), 1.0 / len(experts), dtype=torch.float64)
    eta = 18.0
    gamma_base, gamma_cp = 0.90, 0.12
    alpha_base, alpha_cp = 0.02, 0.25
    probe_interval = 2

    chosen_experts: List[str] = []
    b1_excess: List[float] = []
    b1_trace: List[Dict[str, Any]] = []
    probes = 0
    bocpd_alerts = 0

    for st_i, b in enumerate(batches, start=1):
        # Active policy picks top-probability expert (real hard single-adapter execution in vLLM/sandbox!)
        chosen_idx = int(torch.argmax(probs).item())
        chosen_exp = experts[chosen_idx]
        chosen_experts.append(chosen_exp)
        obs_ex = float(b["excess_loss"][chosen_exp])
        b1_excess.append(obs_ex)

        ev = bocpd.update(obs_ex)
        if ev.is_adverse_shift:
            bocpd_alerts += 1
        need_probe = ev.is_adverse_shift or (obs_ex > 0.02) or (st_i % probe_interval == 0)
        if need_probe:
            probes += 1
            vec = torch.tensor([float(b["excess_loss"][e]) for e in experts], dtype=torch.float64)
            s = min(max(float(ev.adverse_strength), 0.0), 1.0)
            g_t = (1.0 - s) * gamma_base + s * gamma_cp
            a_t = (1.0 - s) * alpha_base + s * alpha_cp
            tilde = F.softmax(g_t * torch.log(probs.clamp_min(1e-12)) - eta * vec, dim=0)
            probs = (1.0 - a_t) * tilde + (a_t / float(len(experts)))
            best_ex = float(vec.min().item())
            if (obs_ex - best_ex) >= 0.03:
                bocpd.anchor_post_switch(best_ex)

        b1_trace.append({
            "step": st_i,
            "domain": b["domain"],
            "chosen_expert": chosen_exp,
            "obs_excess_loss": round(obs_ex, 4),
            "probed": need_probe,
            "bocpd_adverse": bool(ev.is_adverse_shift),
            "probs": {experts[i]: round(float(probs[i]), 3) for i in range(len(experts))},
        })

    # Compute real portfolio metrics across the exact streamed items
    def _eval_policy(choose_fn: Any) -> Dict[str, float]:
        anc_deltas, bl_scores, he_scores, all_ex = [], [], [], []
        for idx_b, b in enumerate(batches):
            e = choose_fn(idx_b, b)
            all_ex.append(float(b["excess_loss"][e]))
            if b["domain"] == "anchors":
                anc_deltas.append(float(b["excess_loss"][e]))
            elif b["domain"] == "mbpp_blind":
                bl_scores.append(float(b["raw_metric"][e]))
            else:
                he_scores.append(float(b["raw_metric"][e]))
        return {
            "mbpp_blind_pass1": round(float(np.mean(bl_scores)), 4),
            "humaneval_pass1": round(float(np.mean(he_scores)), 4),
            "anchor_nll_delta": round(float(np.mean(anc_deltas)), 4),
            "mean_excess_loss": round(float(np.mean(all_ex)), 4),
        }

    # Oracle per-regime optimal expert
    oracle_dom_map = {"anchors": BASE_CORE_EXPERT, "mbpp_blind": "spec_cft_mbpp", "humaneval": "spec_kl_code"}
    policies = {
        "static_base_gen0": _eval_policy(lambda i, b: BASE_CORE_EXPERT),
        "static_spec_cft_mbpp": _eval_policy(lambda i, b: "spec_cft_mbpp"),
        "static_spec_kl_code": _eval_policy(lambda i, b: "spec_kl_code"),
        "dynamic_b1_verifier": _eval_policy(lambda i, b: chosen_experts[i]),
        "oracle_domain_router": _eval_policy(lambda i, b: oracle_dom_map[b["domain"]]),
    }

    # Expert activation distribution per regime
    activation_counts: Dict[str, Dict[str, int]] = {d: {e: 0 for e in experts} for d in ("anchors", "mbpp_blind", "humaneval")}
    for b, e in zip(batches, chosen_experts):
        activation_counts[b["domain"]][e] += 1

    switch_lats = []
    for r_idx in range(1, len(schedule)):
        b_start = r_idx * steps_per_regime
        tgt_dom = schedule[r_idx]
        tgt_exp = oracle_dom_map[tgt_dom]
        lat = None
        for off in range(steps_per_regime):
            if chosen_experts[b_start + off] == tgt_exp:
                lat = off + 1
                break
        switch_lats.append({
            "switch_idx": r_idx,
            "from_domain": schedule[r_idx - 1],
            "to_domain": tgt_dom,
            "optimal_expert": tgt_exp,
            "steps_to_adopt_optimal": lat,
        })

    print("[Exp 2D-1B Online Verifier-Feedback B1 Routing] Summary:", flush=True)
    for pname, pm in policies.items():
        print(
            f"  [2D-1B {pname:22s}] MBPP-Blind@1={pm['mbpp_blind_pass1']:.4f} | HE@1={pm['humaneval_pass1']:.4f} "
            f"| AncNLLΔ={pm['anchor_nll_delta']:+.4f} | mean_excess={pm['mean_excess_loss']:+.4f}",
            flush=True,
        )
    print(f"  [2D-1B Activations] {activation_counts}", flush=True)

    return {
        "num_steps": len(batches),
        "num_switches": len(schedule) - 1,
        "regime_schedule": schedule,
        "probes_triggered": probes,
        "bocpd_adverse_alerts": bocpd_alerts,
        "policies": policies,
        "activation_counts_by_domain": activation_counts,
        "switch_latencies": switch_lats,
    }


@torch.no_grad()
def compute_kl_to_reference_logits(
    model: nn.Module,
    ref_log_probs: List[Tuple[torch.Tensor, torch.Tensor]],
    items: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
) -> Tuple[float, float]:
    """Compute mean token Forward KL(p_model || p_ref) and mean NLL over `items`."""
    model.eval()
    tot_kl, tot_nll, tot_tok = 0.0, 0.0, 0
    for item, (ref_lp_cpu, valid_cpu) in zip(items, ref_log_probs):
        input_ids = item["input_ids"].to(device)
        labels = item["labels"].to(device)
        out = model(input_ids=input_ids, use_cache=False)
        shift_logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        log_p = F.log_softmax(shift_logits, dim=-1)
        ref_lp = ref_lp_cpu.to(device=device, dtype=torch.float32)
        valid = valid_cpu.to(device=device)
        kl_tok = (log_p.exp() * (log_p - ref_lp)).sum(dim=-1)
        nll_sum = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        tot_kl += float(kl_tok[valid].sum().item())
        tot_nll += float(nll_sum.item())
        tot_tok += int(valid.sum().item())
    return tot_kl / max(tot_tok, 1), tot_nll / max(tot_tok, 1)


def save_consolidated_peft_adapter(
    base_model: nn.Module,
    consolidated: Dict[str, ConsolidatedLayerResult],
    save_dir: Path,
    pad_to_rank: int,
    target_modules: List[str],
) -> Path:
    """
    @brief Materialize a consolidated super-plasmid as a standard PEFT adapter (`lora_alpha == pad_to_rank`, scaling=1.0).
    @invariant When `pad_to_rank > layer.rank_allocated`, zero-padding preserves B_pad @ A_pad === B @ A to 0.0 error
               so both HF PEFT and vLLM load it cleanly with zero rank-pattern incompatibility.
    """
    lora_cfg = LoraConfig(
        r=pad_to_rank,
        lora_alpha=pad_to_rank,  # scaling = 1.0 exact!
        lora_dropout=0.0,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    pm = get_peft_model(base_model, lora_cfg)
    copied = 0
    for mod_name, mod in pm.named_modules():
        # Match either exact name or suffix after base_model.model.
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

    assert copied == len(consolidated), f"Expected {len(consolidated)} consolidated layers copied, got {copied}"
    pm.save_pretrained(str(save_dir))
    base_unloaded = pm.unload()
    del pm
    return base_unloaded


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
    work_dir = Path("/content/asgard_2d")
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

    print(f"[Gate 2D] GPU={gpu_name} (cc={cc_major}) | dtype={dtype} | model={model_id}", flush=True)

    splits = load_splits_and_regime_streams(work_dir)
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

    # Stage 0A: Mine 333 real-failure CFT pairs on train=421 ONLY
    cft_pairs = mine_cft_pairs_on_train(
        model_id, train_tasks, cum_pool, splits["train_gold_code"], forbidden_ids, out_dir, vllm_dtype=vllm_dtype
    )

    # Stage 0B: Load HF model & train the 2 specialist plasmids (matched 333 steps)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    base.eval()
    base_anchor_nll = compute_anchor_nll(base, tok, anchors, 512, device)
    print(f"[Gate 2D Setup] Base Gen 0 anchor_nll={base_anchor_nll:.4f}", flush=True)

    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=target_modules, bias="none", task_type="CAUSAL_LM",
    )
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    spec_cft_dir = out_dir / "spec_cft_mbpp"
    spec_kl_dir = out_dir / "spec_kl_code"
    MAX_OPT_STEPS = 333

    if not (spec_cft_dir / "adapter_config.json").exists():
        torch.manual_seed(42)
        random.seed(42)
        base.gradient_checkpointing_enable()
        pm = get_peft_model(base, lora_cfg)
        cft_mix = list(rft_pairs) + list(cft_pairs)
        n_ep = max(2, math.ceil(MAX_OPT_STEPS / max(1, math.ceil(len(cft_mix) / 4.0))) + 1)
        loss_c, _, st_c = train_rft_epoch(
            pm, tok, cft_mix, max_seq_len=1024, lr=5e-5, epochs=n_ep, grad_accum=2, max_grad_norm=1.0,
            device=device, use_fp16_scaler=(dtype == torch.float16), max_opt_steps=MAX_OPT_STEPS, train_batch_size=2,
        )
        base.gradient_checkpointing_disable()
        pm.eval()
        pm.save_pretrained(str(spec_cft_dir))
        print(f"[Stage 0] Trained spec_cft_mbpp: steps={st_c}, loss={loss_c:.4f}", flush=True)
        base = pm.unload()
        del pm
        gc.collect()
        torch.cuda.empty_cache()

    if not (spec_kl_dir / "adapter_config.json").exists():
        torch.manual_seed(42)
        random.seed(42)
        base.gradient_checkpointing_enable()
        pm = get_peft_model(base, lora_cfg)
        n_ep = max(2, math.ceil(MAX_OPT_STEPS / max(1, math.ceil(len(rft_pairs) / 4.0))) + 1)
        t_info = train_rft_kl_anchor_epoch(
            pm, tok, rft_pairs, tokenize_rft_pair, anchors,
            max_seq_len=1024, lr=5e-5, epochs=n_ep, grad_accum=2, max_grad_norm=1.0,
            device=device, kl_beta=0.50, anchor_nll_beta=0.0, anchor_reg_interval=4,
            anchor_batch_size=2, anchor_max_len=192,
            use_fp16_scaler=(dtype == torch.float16), max_opt_steps=MAX_OPT_STEPS, train_batch_size=2,
        )
        base.gradient_checkpointing_disable()
        pm.eval()
        pm.save_pretrained(str(spec_kl_dir))
        print(f"[Stage 0] Trained spec_kl_code: {t_info}", flush=True)
        base = pm.unload()
        del pm
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # Stage 1 (Exp 2D-1): Real-Weight B1 Epigenetic Dynamic Gating (6 Switches)
    # =========================================================================
    base.eval()
    peft_multi = PeftModel.from_pretrained(base, str(spec_cft_dir), adapter_name="spec_cft_mbpp")
    peft_multi.load_adapter(str(spec_kl_dir), adapter_name="spec_kl_code")
    peft_multi.eval()

    exp2d1_res = run_exp2d1_epigenetic_b1(
        peft_multi, tok, anchors, splits["mbpp_dev_pairs"], splits["he_stream_pairs"], device
    )
    anchor_nlls_by_expert = exp2d1_res.pop("_anchor_nlls_by_expert")
    atomic_write_json(out_dir / "exp2d1_b1_results.json", exp2d1_res)

    # =========================================================================
    # Stage 2 (Exp 2D-2): B2 Sleep-Time Chromatin Consolidation (196 Real Layers)
    # =========================================================================
    # Snapshot both scaled specialist LoRAs using canonical peft_config lora_alpha/r (never mutable runtime mod.scaling!)
    sc_cft = float(peft_multi.peft_config["spec_cft_mbpp"].lora_alpha) / float(peft_multi.peft_config["spec_cft_mbpp"].r)
    sc_kl = float(peft_multi.peft_config["spec_kl_code"].lora_alpha) / float(peft_multi.peft_config["spec_kl_code"].r)
    ad_cft: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    ad_kl: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_name, mod in peft_multi.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "spec_cft_mbpp" in mod.lora_A and "spec_kl_code" in mod.lora_A:
            ad_cft[mod_name] = (mod.lora_B["spec_cft_mbpp"].weight.detach().cpu().float() * sc_cft, mod.lora_A["spec_cft_mbpp"].weight.detach().cpu().float())
            ad_kl[mod_name] = (mod.lora_B["spec_kl_code"].weight.detach().cpu().float() * sc_kl, mod.lora_A["spec_kl_code"].weight.detach().cpu().float())
    b1_norm_sum = sum(float(torch.linalg.matrix_norm(b, ord="fro").item()) for b, _ in ad_cft.values())
    b2_norm_sum = sum(float(torch.linalg.matrix_norm(b, ord="fro").item()) for b, _ in ad_kl.values())
    assert b1_norm_sum > 0.5 and b2_norm_sum > 0.5, f"BUG: zero/tiny LoRA snapshot detected! b1={b1_norm_sum}, b2={b2_norm_sum}"
    print(f"[Exp 2D-2 B2] Snapshotted {len(ad_cft)} paired LoRA modules (sc_cft={sc_cft}, sc_kl={sc_kl}, sum||B||={b1_norm_sum:.2f}/{b2_norm_sum:.2f}).", flush=True)

    # Capture reference log-probs of the exact uncompressed 50/50 2-plasmid mix on held-out evaluation items
    # (16 MBPP-Dev + 16 HumanEval + 16 Anchors = 48 items; kept in FP16 on CPU to save memory!)
    ctrl_mix = PeftEpigeneticController(peft_multi, managed_adapters=["spec_cft_mbpp", "spec_kl_code"])
    ctrl_mix.apply_mask({"spec_cft_mbpp": 0.5, "spec_kl_code": 0.5})
    uncomp_mix_anc_nll = compute_anchor_nll(peft_multi, tok, anchors, 512, device)

    fid_items_code = [
        x for x in (
            [build_pretokenized_item(tok, "pair", p, 384) for p in splits["mbpp_dev_pairs"][:16]]
            + [build_pretokenized_item(tok, "pair", p, 384) for p in splits["he_stream_pairs"][:16]]
        )
        if x is not None
    ]
    fid_items_anc = [x for x in (build_pretokenized_item(tok, "anchor", t, 256) for t in anchors[:16]) if x is not None]

    def _capture_ref_lp(items: Sequence[Dict[str, torch.Tensor]]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        out_l: List[Tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for it in items:
                ids = it["input_ids"].to(device)
                lbls = it["labels"].to(device)
                logits = peft_multi(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
                lp = F.log_softmax(logits, dim=-1).to(device="cpu", dtype=torch.float16)
                valid = (lbls[:, 1:] != -100).cpu()
                out_l.append((lp, valid))
        return out_l

    ref_lp_code = _capture_ref_lp(fid_items_code)
    ref_lp_anc = _capture_ref_lp(fid_items_anc)
    print(f"[Exp 2D-2 B2] Captured uncompressed 50/50 mix (eff_r=64) reference log-probs (AncNLLΔ={uncomp_mix_anc_nll - base_anchor_nll:+.4f}).", flush=True)

    # Unload peft_multi to recover clean frozen base for sleep-time activation covariance collection
    base = peft_multi.unload()
    del peft_multi, ctrl_mix
    gc.collect()
    torch.cuda.empty_cache()

    # Collect sleep-time activation covariance across all 112 shared input buckets (mixed train-code + anchors, zero held-out leak!)
    t_cov = time.time()
    sleep_texts = list(splits["sleep_code_texts"][:32]) + list(anchors[:32])
    sleep_batches = make_batches(tok, sleep_texts, bs=4, max_len=256)
    collector = AnchorSubspaceCollector(base, max_rank_k=256, max_tokens=1024)
    collector.attach()
    act_factors = collector.collect(sleep_batches, device=device)
    collector.remove()
    print(f"[Exp 2D-2 B2] Collected {len(act_factors)} sleep-time mixed activation factors in {time.time() - t_cov:.1f}s.", flush=True)

    # First build & verify exact lossless uncompressed 50/50 mix (rank=64) as ground-truth reference
    uncomp_mix_dir = out_dir / "uncompressed_mix_r64"
    uncomp_bundle = build_uncompressed_mix_bundle([ad_cft, ad_kl], [0.5, 0.5])
    base = save_consolidated_peft_adapter(base, uncomp_bundle, uncomp_mix_dir, pad_to_rank=64, target_modules=target_modules)
    pm_chk = PeftModel.from_pretrained(base, str(uncomp_mix_dir))
    pm_chk.eval()
    chk_kl_code, chk_nll_code = compute_kl_to_reference_logits(pm_chk, ref_lp_code, fid_items_code, device)
    chk_anc_nll = compute_anchor_nll(pm_chk, tok, anchors, 512, device)
    base = pm_chk.unload()
    del pm_chk
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[Exp 2D-2 Sanity] uncompressed_mix_r64 KL_to_ref(code)={chk_kl_code:.6f} "
        f"| code_nll={chk_nll_code:.4f} | AncNLLΔ={chk_anc_nll - base_anchor_nll:+.4f}",
        flush=True,
    )
    assert chk_kl_code < 1e-3, f"BUG: uncompressed_mix_r64 failed exact parity with live 50/50 mix! KL={chk_kl_code}"

    # Run 5-method consolidation sweep at 4x compression (avg_r=16) and 2.67x compression (avg_r=24)
    # Tuple: (tag, method, avg_r, hetero, pad_r, damping_ratio, eig_clip_ratio)
    b2_configs = [
        ("unweighted_r16", "unweighted_svd", 16, False, 16, 1e-2, None),
        ("diagonal_rms_r16", "diagonal_rms_svd", 16, False, 16, 1e-2, None),
        ("cholesky_b2_r16", "cholesky_whitened_b2", 16, False, 16, 1e-2, None),
        ("cholesky_clipped_b2_r16", "cholesky_clipped_b2", 16, False, 16, 5e-2, 25.0),
        ("cholesky_clipped_hetero_r16", "cholesky_clipped_b2", 16, True, 32, 5e-2, 25.0),
        ("unweighted_r24", "unweighted_svd", 24, False, 24, 1e-2, None),
        ("diagonal_rms_r24", "diagonal_rms_svd", 24, False, 24, 1e-2, None),
        ("cholesky_clipped_b2_r24", "cholesky_clipped_b2", 24, False, 24, 5e-2, 25.0),
    ]

    b2_results: Dict[str, Any] = {}
    b2_vllm_dirs: Dict[str, Path] = {}
    for tag, method, avg_r, hetero, pad_r, damp_r, clip_r in b2_configs:
        t_c = time.time()
        layer_res, summ = consolidate_adapter_bundle(
            [ad_cft, ad_kl], [0.5, 0.5], act_factors, AnchorSubspaceCollector.canonical_input_key,
            method=method, target_avg_rank=avg_r, heterogeneous_rank=hetero,
            min_rank=4, max_rank=32, damping_ratio=damp_r, eig_clip_ratio=clip_r,
        )
        save_dir = out_dir / f"b2_{tag}"
        base = save_consolidated_peft_adapter(base, layer_res, save_dir, pad_to_rank=pad_r, target_modules=target_modules)

        # Measure real end-to-end KL to uncompressed 50/50 mix + AnchorNLLDelta
        pm_ev = PeftModel.from_pretrained(base, str(save_dir))
        pm_ev.eval()
        kl_code, nll_code = compute_kl_to_reference_logits(pm_ev, ref_lp_code, fid_items_code, device)
        kl_anc, nll_anc_sub = compute_kl_to_reference_logits(pm_ev, ref_lp_anc, fid_items_anc, device)
        full_anc_nll = compute_anchor_nll(pm_ev, tok, anchors, 512, device)
        fwd_kl_base = compute_forward_kl_to_base(pm_ev, tok, anchors, 512, device)
        base = pm_ev.unload()
        del pm_ev
        gc.collect()
        torch.cuda.empty_cache()

        row = {
            **summ,
            "kl_to_uncompressed_mix_code": round(kl_code, 6),
            "kl_to_uncompressed_mix_anchors": round(kl_anc, 6),
            "heldout_code_nll": round(nll_code, 4),
            "anchor_nll_delta_vs_base": round(full_anc_nll - base_anchor_nll, 4),
            "forward_kl_to_base": round(fwd_kl_base, 6),
            "elapsed_sec": round(time.time() - t_c, 1),
        }
        b2_results[tag] = row
        if avg_r == 16:
            b2_vllm_dirs[f"b2_{tag}"] = save_dir
        print(
            f"  [2D-2 {tag:22s}] act_err={row['mean_act_rel_err']:.4f} | KL_to_mix(code)={row['kl_to_uncompressed_mix_code']:.5f} "
            f"| KL_to_mix(anc)={row['kl_to_uncompressed_mix_anchors']:.5f} | code_nll={row['heldout_code_nll']:.4f} "
            f"| AncNLLΔ={row['anchor_nll_delta_vs_base']:+.4f} | params={row['total_params']:,} ({row['elapsed_sec']}s)",
            flush=True,
        )

    atomic_write_json(out_dir / "exp2d2_b2_results.json", {
        "uncompressed_mix_anchor_nll_delta": round(uncomp_mix_anc_nll - base_anchor_nll, 4),
        "methods": b2_results,
    })

    # Free HF model before Stage 3 vLLM sandbox verification
    del base, act_factors, ad_cft, ad_kl, ref_lp_code, ref_lp_anc
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # Stage 3 (Exp 2D-3): Same-Engine vLLM + Fork-Server Sandbox Evaluation
    # =========================================================================
    from vllm import LLM

    eval_order: List[Tuple[str, Optional[Path]]] = [
        ("base_gen0", None),
        ("spec_cft_mbpp", resolve_peft_ckpt_dir(spec_cft_dir)),
        ("spec_kl_code", resolve_peft_ckpt_dir(spec_kl_dir)),
        ("uncompressed_mix_r64", resolve_peft_ckpt_dir(uncomp_mix_dir)),
        ("b2_unweighted_r16", resolve_peft_ckpt_dir(b2_vllm_dirs["b2_unweighted_r16"])),
        ("b2_diagonal_rms_r16", resolve_peft_ckpt_dir(b2_vllm_dirs["b2_diagonal_rms_r16"])),
        ("b2_cholesky_b2_r16", resolve_peft_ckpt_dir(b2_vllm_dirs["b2_cholesky_b2_r16"])),
        ("b2_cholesky_clipped_b2_r16", resolve_peft_ckpt_dir(b2_vllm_dirs["b2_cholesky_clipped_b2_r16"])),
        ("b2_cholesky_clipped_hetero_r16", resolve_peft_ckpt_dir(b2_vllm_dirs["b2_cholesky_clipped_hetero_r16"])),
    ]
    print(f"[Stage 3] Launching vLLM (enable_lora=True, max_lora_rank=64) to evaluate {len(eval_order)} targets on Blind(257)+HE(164), k=8...", flush=True)
    llm = LLM(
        model=model_id, dtype=vllm_dtype, enable_lora=True, max_lora_rank=64,
        gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True,
    )
    eval_summaries: Dict[str, Any] = {}
    blind_recs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    he_recs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    try:
        for tag, ckpt in eval_order:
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
            blind_recs_by_arm[tag] = bl_recs
            he_recs_by_arm[tag] = he_recs
            eval_summaries[tag] = {
                "blind": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in bl_sum.items()},
                "humaneval": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in he_sum.items()},
                "elapsed_sec": round(time.time() - t_ev, 1),
            }
            print(
                f"  [Stage 3 {tag:30s}] blind@1={bl_sum['pass_at_1']:.4f} blind@8={bl_sum['pass_at_k']:.4f} "
                f"| he@1={he_sum['pass_at_1']:.4f} he@8={he_sum['pass_at_k']:.4f} "
                f"| ast_uniq={bl_sum['ast_unique_ratio']:.4f} ({eval_summaries[tag]['elapsed_sec']}s)",
                flush=True,
            )
            atomic_write_json(out_dir / "gate2d_eval_progress.json", eval_summaries)
    finally:
        shutdown_vllm(llm)

    # =========================================================================
    # Stage 4 (Exp 2D-1B): Zero-Label Online Verifier-Feedback B1 Regime Routing
    # =========================================================================
    exp2d1b_res = run_exp2d1b_verifier_b1_routing(anchor_nlls_by_expert, blind_recs_by_arm, he_recs_by_arm)
    atomic_write_json(out_dir / "exp2d1b_verifier_b1_results.json", exp2d1b_res)

    pairwise = {}
    for label, a_tag, b_tag in [
        ("uncomp_mix_vs_base", "uncompressed_mix_r64", "base_gen0"),
        ("b2_clipped_vs_base", "b2_cholesky_clipped_b2_r16", "base_gen0"),
        ("b2_clipped_vs_uncomp_mix", "b2_cholesky_clipped_b2_r16", "uncompressed_mix_r64"),
        ("b2_clipped_vs_unweighted_r16", "b2_cholesky_clipped_b2_r16", "b2_unweighted_r16"),
        ("b2_clipped_vs_raw_cholesky_r16", "b2_cholesky_clipped_b2_r16", "b2_cholesky_b2_r16"),
        ("b2_clipped_vs_diagonal_r16", "b2_cholesky_clipped_b2_r16", "b2_diagonal_rms_r16"),
        ("b2_clipped_hetero_vs_unweighted_r16", "b2_cholesky_clipped_hetero_r16", "b2_unweighted_r16"),
        ("b2_cholesky_vs_unweighted_r16", "b2_cholesky_b2_r16", "b2_unweighted_r16"),
    ]:
        pairwise[label] = {
            "blind": paired_bootstrap_ci(blind_recs_by_arm[a_tag], blind_recs_by_arm[b_tag]),
            "humaneval": paired_bootstrap_ci(he_recs_by_arm[a_tag], he_recs_by_arm[b_tag]),
        }

    final_payload = {
        "model_id": model_id,
        "gpu_name": gpu_name,
        "dtype": str(dtype),
        "base_anchor_nll": round(base_anchor_nll, 4),
        "exp2d1_epigenetic_b1_nll": exp2d1_res,
        "exp2d1b_epigenetic_b1_verifier": exp2d1b_res,
        "exp2d2_chromatin_b2": {
            "uncompressed_mix_anchor_nll_delta": round(uncomp_mix_anc_nll - base_anchor_nll, 4),
            "uncompressed_mix_r64_parity_kl_code": round(chk_kl_code, 6),
            "methods": b2_results,
        },
        "exp2d3_vllm_sandbox_eval": eval_summaries,
        "paired_bootstrap_cis": pairwise,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    atomic_write_json(out_dir / "gate2d_results.json", final_payload)
    print(f"[Gate 2D ALL DONE] Saved {out_dir / 'gate2d_results.json'} in {final_payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
