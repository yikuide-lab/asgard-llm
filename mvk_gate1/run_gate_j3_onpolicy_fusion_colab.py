#!/usr/bin/env python3
"""Asgard-JEPA (V4) Gate J3: On-Policy RFT+CFT x Mean-Pool InfoNCE + Frozen-Core Self-Audit Fusion Suite (Colab L4).

Directly answers the two highest-leverage V4 scientific questions under matched optimizer budget
(333 opt steps, r=32, alpha=64, lr=5e-5, eff_bs=4) and identical Gate 1/2C zero-overlap splits:

  1. On-Policy JEPA Synergy (`arm_J3_rft_cft_infonce_2b` vs Gate 2C Champion `arm_C_rft_cft_2b`):
     Does adding collapse-free Mean-Pool Symmetric InfoNCE (`lbd=0.20, tau=0.1, LD=0.5`, applied
     strictly on clean RFT Prompt<->Code pairs) on top of On-Policy RFT + CFT + Gate 2B Soft
     Surgery improve Blind@1 / HumanEval@1 / AST diversity while maintaining ~0 Anchor NLL drift
     and >90% Dev-43 Prompt<->Code retrieval?
  2. Decoupled Audit Mechanism A/B (`Frozen-Core Self-Audit` vs `Active-LoRA Self-LogProb`):
     On both On-Policy champions' `k=8` blind candidate pools, does scoring with the UNMODIFIED
     frozen base core (`__base_core__`) beat scoring with the active fine-tuned LoRA's own
     `mean_logprob` (proving Overconfidence Immunity on OOD HumanEval), and can On-Policy +
     Frozen-Core Self-Audit break the `0.75+` zero-execution barrier on a 1.5B model?
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_jepa_j2 import (  # noqa: E402
    compute_ast_majority_scores,
    evaluate_reranker_scores,
    paired_bootstrap_rerank_diff,
    zscore_within_task,
)
from asgard_purify_2b import (  # noqa: E402
    AnchorSubspaceCollector,
    compute_nullspace_shrink_weights,
)
from mvk_self_boost import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
    compute_anchor_nll,
    default_anchors,
    evaluate_tasks,
    tokenize_rft_pair,
)
from run_gate_j1_blind_colab import (  # noqa: E402
    _apply_gate2b_soft_surgery_peft,
    _compute_base_weights_sha256,
    _encode_mean_pool,
    _eval_dev_retrieval,
    _get_backbone_and_lm_head,
    paired_bootstrap_ci,
)


def _train_onpolicy_rft_cft_arm(
    peft_model: nn.Module,
    tokenizer: Any,
    mixed_pairs: Sequence[Tuple[str, str]],
    clean_rft_pairs: Sequence[Tuple[str, str]],
    max_opt_steps: int = 333,
    batch_size: int = 4,
    lr: float = 5e-5,
    max_seq_len: int = 1024,
    jepa_lambda: float = 0.0,
    infonce_tau: float = 0.1,
    jepa_every: int = 2,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cuda"),
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    @brief Train an On-Policy RFT+CFT LoRA arm for exact `max_opt_steps` with optional Mean-Pool
           Symmetric InfoNCE applied strictly on clean `(Prompt, Code)` RFT pairs (zero CFT noise).
    @param mixed_pairs [IN] Combined On-Policy RFT + real-failure CFT `(prompt, response)` pairs.
    @param clean_rft_pairs [IN] Clean `(prompt, code)` RFT pairs used exclusively for InfoNCE batches.
    @param max_opt_steps [IN] Exact optimizer step budget (matches Gate 2C `333` steps).
    @invariant Identical NTP optimization trajectory seed & budget across control (`lbd=0`) and JEPA (`lbd>0`).
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rng_jepa = random.Random(seed + 17)
    backbone, lm_head = _get_backbone_and_lm_head(peft_model)
    hidden_size = int(lm_head.in_features)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]

    warmup_steps = max(1, int(0.08 * max_opt_steps))
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, max_opt_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_scaler = bool(device.type == "cuda" and compute_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if hasattr(peft_model, "gradient_checkpointing_enable"):
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    peft_model.train()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    opt_steps = 0
    jepa_batches = 0
    ce_hist: List[float] = []
    jepa_hist: List[float] = []
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"

    pool_list = list(mixed_pairs)
    clean_list = list(clean_rft_pairs)
    try:
        while opt_steps < max_opt_steps:
            rng.shuffle(pool_list)
            for s_idx in range(0, len(pool_list) - batch_size + 1, batch_size):
                if opt_steps >= max_opt_steps:
                    break
                batch = pool_list[s_idx : s_idx + batch_size]
                opt.zero_grad(set_to_none=True)
                inv_b = 1.0 / float(len(batch))

                # 1. Exact response-token FP32 CE accumulated item-by-item (low peak VRAM)
                for p_txt, r_txt in batch:
                    tok_pair = tokenize_rft_pair(tokenizer, p_txt, r_txt, max_seq_len=max_seq_len)
                    if tok_pair is None:
                        continue
                    ids_list, lbl_list = tok_pair
                    ids = torch.tensor([ids_list], dtype=torch.long, device=device)
                    lbl = torch.tensor([lbl_list], dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                        h = backbone(input_ids=ids, use_cache=False).last_hidden_state
                        h_shift = h[:, :-1, :].reshape(-1, hidden_size)
                        t_shift = lbl[:, 1:].reshape(-1)
                        valid = t_shift != -100
                        if not bool(valid.any()):
                            continue
                        logits = F.linear(h_shift[valid], lm_head.weight, lm_head.bias).float()
                        ce_loss = F.cross_entropy(logits, t_shift[valid])
                    scaler.scale(ce_loss * inv_b).backward()
                    ce_hist.append(float(ce_loss.item()))

                # 2. Optional collapse-free Mean-Pool Symmetric InfoNCE strictly on clean RFT pairs
                if jepa_lambda > 0.0 and len(clean_list) >= batch_size and (opt_steps % jepa_every == 0):
                    j_batch = rng_jepa.sample(clean_list, batch_size)
                    p_texts = [p for p, _ in j_batch]
                    c_texts = [c for _, c in j_batch]
                    ep_j = tokenizer(p_texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
                    ec_j = tokenizer(c_texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
                    with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                        hp = _encode_mean_pool(backbone, ep_j["input_ids"].to(device), ep_j["attention_mask"].to(device)).float()
                        hc = _encode_mean_pool(backbone, ec_j["input_ids"].to(device), ec_j["attention_mask"].to(device)).float()
                        hpn = F.normalize(hp, dim=-1)
                        hcn = F.normalize(hc, dim=-1)
                        logits_j = (hpn @ hcn.T) / float(infonce_tau)
                        labels_j = torch.arange(logits_j.shape[0], device=device)
                        j_loss = 0.5 * (F.cross_entropy(logits_j, labels_j) + F.cross_entropy(logits_j.T, labels_j))
                    scaler.scale(jepa_lambda * j_loss).backward()
                    jepa_hist.append(float(j_loss.item()))
                    jepa_batches += 1

                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt_steps += 1
    finally:
        tokenizer.padding_side = orig_side

    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if device.type == "cuda" else 0.0
    if hasattr(peft_model, "gradient_checkpointing_disable"):
        peft_model.gradient_checkpointing_disable()
    peft_model.eval()
    return {
        "opt_steps": opt_steps,
        "jepa_batches": jepa_batches,
        "train_sec": train_sec,
        "peak_vram_gib": peak_vram_gib,
        "final_train_ce": round(float(np.mean(ce_hist[-32:])), 4) if ce_hist else 0.0,
        "final_jepa_loss": round(float(np.mean(jepa_hist[-8:])), 4) if jepa_hist else None,
    }


@torch.no_grad()
def _score_mean_logprob_pool(
    model: nn.Module,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    compute_dtype: torch.dtype,
    device: torch.device,
    max_seq_len: int = 640,
    batch_size: int = 8,
) -> List[np.ndarray]:
    """
    @brief Compute exact length-normalized conditional response `mean_logprob` for every candidate
           in `records` under `model` (either frozen `__base_core__` or active fine-tuned LoRA).
    @param model [IN] Frozen base CausalLM or PeftModel (read-only).
    @param records [IN] Candidate pool records with `prompt` and `samples[*]`.
    @invariant Computes `lm_head` logits strictly on response positions; zero weight mutation.
    """
    backbone, lm_head = _get_backbone_and_lm_head(model)
    model.eval()
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))

    flat_items: List[Tuple[List[int], List[int]]] = []
    counts: List[int] = []
    for r in records:
        p_txt = str(r["prompt"])
        samps = r["samples"]
        counts.append(len(samps))
        for smp in samps:
            resp = str(smp.get("raw") or f"```python\n{smp.get('code', '')}\n```")
            tp = tokenize_rft_pair(tokenizer, p_txt, resp, max_seq_len=max_seq_len)
            if tp is None:
                ids = tokenizer.encode(p_txt, add_special_tokens=True)[: max_seq_len - 4]
                r_ids = tokenizer.encode(resp, add_special_tokens=False)[: max(2, max_seq_len - len(ids))]
                if not r_ids:
                    r_ids = [int(tokenizer.eos_token_id or 0)]
                flat_items.append((ids + r_ids, [-100] * len(ids) + r_ids))
            else:
                flat_items.append(tp)

    n_total = len(flat_items)
    mean_logps = np.zeros(n_total, dtype=np.float64)
    for s in range(0, n_total, batch_size):
        chunk = flat_items[s : s + batch_size]
        bsz = len(chunk)
        ml = max(len(x[0]) for x in chunk)
        ids_t = torch.full((bsz, ml), pad_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((bsz, ml), dtype=torch.long, device=device)
        lbl_t = torch.full((bsz, ml), -100, dtype=torch.long, device=device)
        for bi, (ids_l, lbl_l) in enumerate(chunk):
            L = len(ids_l)
            ids_t[bi, :L] = torch.tensor(ids_l, dtype=torch.long, device=device)
            mask_t[bi, :L] = 1
            lbl_t[bi, :L] = torch.tensor(lbl_l, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            h_last = backbone(input_ids=ids_t, attention_mask=mask_t, use_cache=False).last_hidden_state

        for bi in range(bsz):
            L = len(chunk[bi][0])
            shift_lbl = lbl_t[bi, 1:L]
            valid_shift = shift_lbl != -100
            if bool(valid_shift.any()):
                h_pred = h_last[bi, : L - 1][valid_shift]
                logits = F.linear(h_pred, lm_head.weight, lm_head.bias).float()
                nll_sum = float(F.cross_entropy(logits, shift_lbl[valid_shift], reduction="sum").item())
                mean_logps[s + bi] = -nll_sum / float(int(valid_shift.sum().item()))
            else:
                mean_logps[s + bi] = -1e4

    out: List[np.ndarray] = []
    off = 0
    for k in counts:
        out.append(mean_logps[off : off + k])
        off += k
    return out


def _audit_pool(
    records: Sequence[Dict[str, Any]],
    frozen_logp: Sequence[np.ndarray],
    active_logp: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    @brief Evaluate `Frozen-Core Self-Audit` vs `Active-LoRA Self-LogProb`, `AST Majority`, and
           parameter-free z-score fusions with paired task-level bootstrap 95% CIs.
    @invariant Strips private `_per_task_*` fields before returning JSON-ready summary.
    """
    labels = [np.array([1.0 if bool(s.get("passed")) else 0.0 for s in r["samples"]], dtype=np.float64) for r in records]
    code_lens = [np.array([float(len(str(s.get("code", "")))) for s in r["samples"]], dtype=np.float64) for r in records]
    ast_scores = [
        compute_ast_majority_scores(
            [str(s.get("code", "")) for s in r["samples"]],
            [str(s.get("ast_fp", "")) for s in r["samples"]],
        )
        for r in records
    ]

    score_map: Dict[str, List[np.ndarray]] = {
        "ast_majority": ast_scores,
        "frozen_core_self_audit": list(frozen_logp),
        "fuse_ast_frozen": [zscore_within_task(a) + zscore_within_task(b) for a, b in zip(ast_scores, frozen_logp)],
    }
    if active_logp is not None:
        score_map["active_lora_self_logp"] = list(active_logp)
        score_map["fuse_active_frozen"] = [
            zscore_within_task(a) + zscore_within_task(b) for a, b in zip(active_logp, frozen_logp)
        ]
        score_map["fuse_ast_active_frozen"] = [
            zscore_within_task(a) + zscore_within_task(b) + zscore_within_task(c)
            for a, b, c in zip(ast_scores, active_logp, frozen_logp)
        ]

    raw_res = {name: evaluate_reranker_scores(sc, labels, code_lens) for name, sc in score_map.items()}
    ref_mean = raw_res["frozen_core_self_audit"]["_per_task_mean"]
    ref_frozen = raw_res["frozen_core_self_audit"]["_per_task_top1"]
    ref_active = raw_res["active_lora_self_logp"]["_per_task_top1"] if active_logp is not None else None

    out: Dict[str, Any] = {}
    for name, res in raw_res.items():
        top1 = res["_per_task_top1"]
        clean = {k: v for k, v in res.items() if not k.startswith("_")}
        clean["vs_mean_p1"] = paired_bootstrap_rerank_diff(top1, ref_mean, n_boot=2000, seed=2026)
        clean["vs_frozen_core"] = paired_bootstrap_rerank_diff(top1, ref_frozen, n_boot=2000, seed=2026)
        if ref_active is not None:
            clean["vs_active_lora"] = paired_bootstrap_rerank_diff(top1, ref_active, n_boot=2000, seed=2026)
        out[name] = clean
    return {"summary": out, "per_task_frozen_top1": ref_frozen, "per_task_mean": ref_mean}


def _self_test() -> None:
    """
    @brief Deterministic CPU smoke test verifying On-Policy RFT+CFT + InfoNCE loop,
           frozen vs active logprob scoring, and paired bootstrap audit tables.
    @invariant Zero external downloads or CUDA required.
    """
    torch.manual_seed(2026)

    class _MiniLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 24):
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(vocab, d)
            self.model.proj = nn.Linear(d, d, bias=False)
            self.lm_head = nn.Linear(d, vocab, bias=False)

            def _fwd(input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
                h = self.model.proj(self.model.embed(input_ids))
                return type("Out", (), {"last_hidden_state": h})()

            self.model.forward = _fwd

    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "right"
        chat_template = None

        def encode(self, txt: str, add_special_tokens: bool = True) -> List[int]:
            return [((ord(c) % 58) + 2) for c in txt[:40]] or [2]

        def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 64):
            if isinstance(texts, str):
                texts = [texts]
            rows = [self.encode(t)[:max_length] for t in texts]
            ml = max(len(r) for r in rows)
            ids = [r + [0] * (ml - len(r)) for r in rows]
            mask = [[1] * len(r) + [0] * (ml - len(r)) for r in rows]
            return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

    tok = _MiniTok()
    clean_rft = [(f"Write f_{i}(x)", f"```python\ndef f_{i}(x): return x + {i}\n```") for i in range(8)]
    mixed = clean_rft + [(f"Repair f_{i}(x)\nStderr: Error", f"```python\ndef f_{i}(x): return x + {i}\n```") for i in range(4)]

    m_c = _MiniLM()
    st_c = _train_onpolicy_rft_cft_arm(
        m_c, tok, mixed, clean_rft, max_opt_steps=4, batch_size=4, lr=1e-3, max_seq_len=64,
        jepa_lambda=0.0, compute_dtype=torch.float32, device=torch.device("cpu"), seed=2026,
    )
    m_j3 = _MiniLM()
    st_j3 = _train_onpolicy_rft_cft_arm(
        m_j3, tok, mixed, clean_rft, max_opt_steps=4, batch_size=4, lr=1e-3, max_seq_len=64,
        jepa_lambda=0.20, jepa_every=2, compute_dtype=torch.float32, device=torch.device("cpu"), seed=2026,
    )
    assert st_c["opt_steps"] == 4 and st_c["jepa_batches"] == 0
    assert st_j3["opt_steps"] == 4 and st_j3["jepa_batches"] == 2

    recs = [
        {
            "task_id": f"t_{i}",
            "prompt": f"Write f_{i}(x)",
            "samples": [
                {"raw": f"```python\ndef f_{i}(x): return x + {i}\n```", "code": f"def f_{i}(x): return x + {i}", "passed": True, "ast_fp": ""},
                {"raw": f"```python\ndef f_{i}(x): return x - {i}\n```", "code": f"def f_{i}(x): return x - {i}", "passed": False, "ast_fp": ""},
            ],
        }
        for i in range(4)
    ]
    sc_f = _score_mean_logprob_pool(m_c, tok, recs, torch.float32, torch.device("cpu"), max_seq_len=64, batch_size=4)
    sc_a = _score_mean_logprob_pool(m_j3, tok, recs, torch.float32, torch.device("cpu"), max_seq_len=64, batch_size=4)
    aud = _audit_pool(recs, sc_f, sc_a)
    assert "frozen_core_self_audit" in aud["summary"] and "active_lora_self_logp" in aud["summary"]
    assert "vs_active_lora" in aud["summary"]["frozen_core_self_audit"]
    print("[Gate J3-0 PASS] On-Policy RFT+CFT (+InfoNCE) loop, frozen-vs-active logprob scorer & bootstrap audit verified on CPU.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Asgard-JEPA Gate J3 On-Policy Fusion & Decoupled Self-Audit Suite")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU self-test and exit")
    parser.add_argument("--cum-state", default="/content/asgard_j3/cum_state.json")
    parser.add_argument("--out-dir", default="/content/asgard_j3/out")
    parser.add_argument("--max-opt-steps", type=int, default=333)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--jepa-lambda", type=float, default=0.20)
    parser.add_argument("--eval-k", type=int, default=8)
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from asgard_digest_2c import build_cft_critique_pairs, partition_foraging_tasks
    from mvk_self_boost import extract_python_code, run_sandbox_batch_fast
    from run_gate2c_colab import load_exact_gate1_splits, shutdown_vllm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "Gate J3 requires a CUDA GPU!"

    gpu_name = torch.cuda.get_device_name(0)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    vllm_dtype = "bfloat16" if cc_major >= 8 else "half"
    device = torch.device("cuda")
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    print(f"[Gate J3] GPU={gpu_name} (cc={cc_major}) | dtype={compute_dtype} | model={model_id}", flush=True)

    # 1. Load exact Gate 1/2C zero-overlap splits & Gate 1 cumulative On-Policy RFT pool
    train_tasks, dev_tasks, blind_tasks, he_tasks, train_gold_code, _ = load_exact_gate1_splits(out_dir)
    forbidden_ids = {t.task_id for t in dev_tasks} | {t.task_id for t in blind_tasks} | {t.task_id for t in he_tasks}
    train_prompt_by_tid = {t.task_id: t.prompt for t in train_tasks}

    state_json = json.loads(Path(args.cum_state).read_text(encoding="utf-8"))
    cum_pool: Dict[str, Any] = state_json.get("cumulative_pool", {})
    clean_rft_pairs: List[Tuple[str, str]] = []
    for tid, bucket in cum_pool.items():
        if tid in train_prompt_by_tid:
            sols = list(bucket.values()) if isinstance(bucket, dict) else list(bucket)
            for resp in sols:
                resp_str = str(resp).strip()
                if not resp_str.startswith("```"):
                    resp_str = f"```python\n{resp_str}\n```"
                clean_rft_pairs.append((train_prompt_by_tid[tid], resp_str))
    assert len(clean_rft_pairs) >= 500, f"Unexpectedly few On-Policy RFT pairs: {len(clean_rft_pairs)}"

    san_val = load_dataset("google-research-datasets/mbpp", "sanitized")["validation"]
    dev_gold_map = {f"mbpp_{r['task_id']}": str(r.get("code", "")).strip() for r in san_val}
    dev_pairs: List[Tuple[str, str]] = [
        (t.prompt, f"```python\n{dev_gold_map[t.task_id]}\n```")
        for t in dev_tasks
        if t.task_id in dev_gold_map and dev_gold_map[t.task_id]
    ]

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # =========================================================================
    # STAGE 1: Active Failure Foraging on Train=421 ONLY -> Real-Failure CFT Pool
    # =========================================================================
    print("\n[Stage 1] Scanning Train=421 (k=4) via vLLM to build real-failure CFT pairs...", flush=True)
    llm_scan = LLM(
        model=model_id, dtype=vllm_dtype, enable_lora=False,
        gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True,
    )
    try:
        tr_sum, tr_recs = evaluate_tasks(
            None, tok, train_tasks, num_k=4, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4, vllm_llm=llm_scan,
        )
    finally:
        shutdown_vllm(llm_scan)

    part = partition_foraging_tasks(tr_recs, forbidden_task_ids=forbidden_ids)
    # Sandbox-verify train gold only as fallback for CFT tasks not in cum_pool
    gold_jobs = {
        (idx, train_gold_code[t.task_id].strip()): (train_gold_code[t.task_id].strip(), t.test_code)
        for idx, t in enumerate(train_tasks)
        if train_gold_code.get(t.task_id, "").strip()
    }
    gold_key_to_tid = {(idx, train_gold_code[t.task_id].strip()): t.task_id for idx, t in enumerate(train_tasks) if train_gold_code.get(t.task_id, "").strip()}
    sbx_workers = min(8, max(2, os.cpu_count() or 2))
    gold_sb_res = run_sandbox_batch_fast(gold_jobs, timeout_sec=3.0, workers=sbx_workers)
    verified_gold_by_tid = {gold_key_to_tid[k]: train_gold_code[gold_key_to_tid[k]] for k, r in gold_sb_res.items() if r.passed}

    verified_fix_by_tid: Dict[str, str] = {}
    for t in train_tasks:
        bucket = cum_pool.get(t.task_id)
        if bucket:
            raw_resp = next(iter(bucket.values())) if isinstance(bucket, dict) else bucket[0]
            verified_fix_by_tid[t.task_id] = extract_python_code(str(raw_resp))
        elif t.task_id in verified_gold_by_tid:
            verified_fix_by_tid[t.task_id] = verified_gold_by_tid[t.task_id]

    all_cft_pairs, cft_stats = build_cft_critique_pairs(
        tr_recs, prompt_by_tid=train_prompt_by_tid, verified_code_by_tid=verified_fix_by_tid,
        forbidden_task_ids=forbidden_ids, max_per_task=2,
    )
    rng_data = random.Random(2026)
    rng_data.shuffle(all_cft_pairs)
    cft_budget_pairs = [tuple(x) for x in all_cft_pairs[: min(len(all_cft_pairs), 333)]]
    rft_cft_pairs = list(clean_rft_pairs) + cft_budget_pairs
    print(
        f"[Stage 1 Done] Train scan@1={tr_sum['pass_at_1']:.4f} | failed_traces={part.total_failed_traces} | "
        f"clean_RFT={len(clean_rft_pairs)} + CFT={len(cft_budget_pairs)} => total={len(rft_cft_pairs)}",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: Train Matched On-Policy Arms (`C_rft_cft_2b` vs `J3_rft_cft_infonce_2b`)
    # =========================================================================
    print("\n[Stage 2] Loading frozen base & training matched On-Policy arms (333 steps + Gate 2B)...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=compute_dtype, low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    base_sha_init = _compute_base_weights_sha256(base)
    anchors = default_anchors()
    base_anc_nll = compute_anchor_nll(base, tok, anchors, 256, device)
    base_dev_ret = _eval_dev_retrieval(base, tok, dev_pairs)

    orig_side = tok.padding_side
    tok.padding_side = "right"
    anc_batches = []
    for s in range(0, len(anchors), 4):
        enc = tok(anchors[s : s + 4], return_tensors="pt", padding=True, truncation=True, max_length=256)
        anc_batches.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
    tok.padding_side = orig_side

    col = AnchorSubspaceCollector(base, max_rank_k=128, max_tokens=1024)
    col.attach()
    anchor_factors = col.collect(anc_batches, device=device)
    col.remove()
    shrink_map = {ckey: compute_nullspace_shrink_weights(fac, mode="soft", damping_lambda=1.0)[0] for ckey, fac in anchor_factors.items()}

    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    arm_meta: Dict[str, Any] = {}
    adapter_dirs: Dict[str, Path] = {}
    for arm_name, j_lbd in [("arm_C_rft_cft", 0.0), ("arm_J3_rft_cft_infonce", float(args.jepa_lambda))]:
        print(f"\n  [Stage 2] Training {arm_name} (jepa_lambda={j_lbd}, max_steps={args.max_opt_steps})...", flush=True)
        torch.manual_seed(2026)
        peft_m = get_peft_model(base, lora_cfg)
        tr_stats = _train_onpolicy_rft_cft_arm(
            peft_m, tok, rft_cft_pairs, clean_rft_pairs,
            max_opt_steps=args.max_opt_steps, batch_size=4, lr=args.lr, max_seq_len=1024,
            jepa_lambda=j_lbd, infonce_tau=0.1, jepa_every=2, compute_dtype=compute_dtype, device=device, seed=2026,
        )
        raw_anc = compute_anchor_nll(peft_m, tok, anchors, 256, device)
        raw_ret = _eval_dev_retrieval(peft_m, tok, dev_pairs)

        surg_stats = _apply_gate2b_soft_surgery_peft(peft_m, anchor_factors, shrink_map)
        pur_tag = f"{arm_name}_2b"
        pur_dir = out_dir / pur_tag
        peft_m.save_pretrained(str(pur_dir))
        pur_anc = compute_anchor_nll(peft_m, tok, anchors, 256, device)
        pur_ret = _eval_dev_retrieval(peft_m, tok, dev_pairs)
        adapter_dirs[pur_tag] = pur_dir
        arm_meta[pur_tag] = {
            **tr_stats,
            "jepa_lambda": j_lbd,
            "raw_anchor_nll_delta": round(raw_anc - base_anc_nll, 5),
            "raw_dev_retrieval": raw_ret,
            "gate2b_surgery": surg_stats,
            "anchor_nll_delta": round(pur_anc - base_anc_nll, 5),
            "dev_retrieval": pur_ret,
        }
        print(
            f"    [{pur_tag}] {tr_stats['train_sec']}s peak={tr_stats['peak_vram_gib']}GiB | "
            f"AncNLLd: raw={raw_anc - base_anc_nll:+.4f} -> 2B={pur_anc - base_anc_nll:+.4f} | "
            f"DevRet R@1: raw={raw_ret['recall_at_1']:.3f} -> 2B={pur_ret['recall_at_1']:.3f} (margin={pur_ret['retrieval_margin']:+.4f})",
            flush=True,
        )
        base = peft_m.unload()
        del peft_m
        gc.collect()
        torch.cuda.empty_cache()

    base_sha_mid = _compute_base_weights_sha256(base)
    assert base_sha_init == base_sha_mid, "FROZEN BASE CORE MUTATION DETECTED!"
    del base, anchor_factors, shrink_map
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: Same-Engine vLLM Blind Eval (MBPP-Blind 257 & HumanEval 164, k=8)
    # =========================================================================
    eval_order: List[Tuple[str, Optional[Path]]] = [
        ("base_gen0", None),
        ("arm_C_rft_cft_2b", adapter_dirs["arm_C_rft_cft_2b"]),
        ("arm_J3_rft_cft_infonce_2b", adapter_dirs["arm_J3_rft_cft_infonce_2b"]),
    ]
    print(f"\n[Stage 3] Launching vLLM (dtype={vllm_dtype}, k={args.eval_k}) for {len(eval_order)} targets...", flush=True)
    llm = LLM(
        model=model_id, dtype=vllm_dtype, enable_lora=True, max_lora_rank=32,
        gpu_memory_utilization=0.72, max_model_len=1024, enforce_eager=True,
    )
    gen_summaries: Dict[str, Any] = {}
    blind_recs_map: Dict[str, List[Dict[str, Any]]] = {}
    he_recs_map: Dict[str, List[Dict[str, Any]]] = {}
    try:
        for tag, ckpt_path in eval_order:
            t_ev = time.time()
            lora_arg = str(ckpt_path) if ckpt_path is not None else None
            bl_sum, bl_recs = evaluate_tasks(
                None, tok, blind_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4,
                vllm_llm=llm, lora_path=lora_arg,
            )
            he_sum, he_recs = evaluate_tasks(
                None, tok, he_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4,
                vllm_llm=llm, lora_path=lora_arg,
            )
            atomic_write_jsonl(out_dir / f"{tag}_blind_samples.jsonl", bl_recs)
            atomic_write_jsonl(out_dir / f"{tag}_humaneval_samples.jsonl", he_recs)
            blind_recs_map[tag] = bl_recs
            he_recs_map[tag] = he_recs
            gen_summaries[tag] = {
                "blind": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in bl_sum.items()},
                "humaneval": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in he_sum.items()},
                "elapsed_sec": round(time.time() - t_ev, 1),
            }
            print(
                f"  [Stage 3 {tag:26s}] Blind@1={bl_sum['pass_at_1']:.4f} (@8={bl_sum['pass_at_k']:.4f}, ASTu={bl_sum['ast_unique_ratio']:.4f}) | "
                f"HE@1={he_sum['pass_at_1']:.4f} (@8={he_sum['pass_at_k']:.4f}, ASTu={he_sum['ast_unique_ratio']:.4f})",
                flush=True,
            )
    finally:
        shutdown_vllm(llm)

    # =========================================================================
    # STAGE 4: Decoupled Audit A/B (`Frozen-Core Self-Audit` vs `Active-LoRA Self-LogProb`)
    # =========================================================================
    print("\n[Stage 4] Running Frozen-Core Self-Audit vs Active-LoRA Self-LogProb across all 3 pools...", flush=True)
    base2 = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=compute_dtype, low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).to(device)
    base2.eval()
    for p in base2.parameters():
        p.requires_grad_(False)
    base_sha_final = _compute_base_weights_sha256(base2)
    assert base_sha_init == base_sha_final, "FROZEN BASE CORE MUTATION DETECTED ON RELOAD!"

    # 4A: Frozen-Core (`__base_core__`) scores every candidate across all 3 pools
    frozen_bl_scores: Dict[str, List[np.ndarray]] = {}
    frozen_he_scores: Dict[str, List[np.ndarray]] = {}
    for tag, _ in eval_order:
        frozen_bl_scores[tag] = _score_mean_logprob_pool(base2, tok, blind_recs_map[tag], compute_dtype, device)
        frozen_he_scores[tag] = _score_mean_logprob_pool(base2, tok, he_recs_map[tag], compute_dtype, device)

    # 4B: Active-LoRA Self-LogProb scores its OWN candidates (direct A/B vs Frozen-Core!)
    active_bl_scores: Dict[str, Optional[List[np.ndarray]]] = {"base_gen0": None}
    active_he_scores: Dict[str, Optional[List[np.ndarray]]] = {"base_gen0": None}
    for tag, ckpt_path in eval_order:
        if ckpt_path is None:
            continue
        pm = PeftModel.from_pretrained(base2, str(ckpt_path))
        active_bl_scores[tag] = _score_mean_logprob_pool(pm, tok, blind_recs_map[tag], compute_dtype, device)
        active_he_scores[tag] = _score_mean_logprob_pool(pm, tok, he_recs_map[tag], compute_dtype, device)
        base2 = pm.unload()
        del pm
        gc.collect()

    del base2
    gc.collect()
    torch.cuda.empty_cache()

    audit_matrix: Dict[str, Any] = {}
    frozen_top1_bl: Dict[str, List[float]] = {}
    frozen_top1_he: Dict[str, List[float]] = {}
    for tag, _ in eval_order:
        aud_bl = _audit_pool(blind_recs_map[tag], frozen_bl_scores[tag], active_bl_scores[tag])
        aud_he = _audit_pool(he_recs_map[tag], frozen_he_scores[tag], active_he_scores[tag])
        audit_matrix[tag] = {
            "mbpp_blind_257": aud_bl["summary"],
            "humaneval_164": aud_he["summary"],
        }
        frozen_top1_bl[tag] = aud_bl["per_task_frozen_top1"]
        frozen_top1_he[tag] = aud_he["per_task_frozen_top1"]

    # Cross-arm paired task-level bootstrap CIs (raw Pass@1 AND post-Frozen-Core-Audit Rerank@1!)
    cross_arm_cis = {
        "raw_pass_at_1": {
            "C_2b_vs_base": {
                "blind": paired_bootstrap_ci(blind_recs_map["arm_C_rft_cft_2b"], blind_recs_map["base_gen0"]),
                "humaneval": paired_bootstrap_ci(he_recs_map["arm_C_rft_cft_2b"], he_recs_map["base_gen0"]),
            },
            "J3_2b_vs_base": {
                "blind": paired_bootstrap_ci(blind_recs_map["arm_J3_rft_cft_infonce_2b"], blind_recs_map["base_gen0"]),
                "humaneval": paired_bootstrap_ci(he_recs_map["arm_J3_rft_cft_infonce_2b"], he_recs_map["base_gen0"]),
            },
            "J3_2b_vs_C_2b": {
                "blind": paired_bootstrap_ci(blind_recs_map["arm_J3_rft_cft_infonce_2b"], blind_recs_map["arm_C_rft_cft_2b"]),
                "humaneval": paired_bootstrap_ci(he_recs_map["arm_J3_rft_cft_infonce_2b"], he_recs_map["arm_C_rft_cft_2b"]),
            },
        },
        "frozen_core_audited_rerank_at_1": {
            "C_2b_audited_vs_base_audited": {
                "blind": paired_bootstrap_rerank_diff(frozen_top1_bl["arm_C_rft_cft_2b"], frozen_top1_bl["base_gen0"]),
                "humaneval": paired_bootstrap_rerank_diff(frozen_top1_he["arm_C_rft_cft_2b"], frozen_top1_he["base_gen0"]),
            },
            "J3_2b_audited_vs_base_audited": {
                "blind": paired_bootstrap_rerank_diff(frozen_top1_bl["arm_J3_rft_cft_infonce_2b"], frozen_top1_bl["base_gen0"]),
                "humaneval": paired_bootstrap_rerank_diff(frozen_top1_he["arm_J3_rft_cft_infonce_2b"], frozen_top1_he["base_gen0"]),
            },
            "J3_2b_audited_vs_C_2b_audited": {
                "blind": paired_bootstrap_rerank_diff(frozen_top1_bl["arm_J3_rft_cft_infonce_2b"], frozen_top1_bl["arm_C_rft_cft_2b"]),
                "humaneval": paired_bootstrap_rerank_diff(frozen_top1_he["arm_J3_rft_cft_infonce_2b"], frozen_top1_he["arm_C_rft_cft_2b"]),
            },
        },
    }

    report = {
        "gate": "Gate_J3_OnPolicy_RFT_CFT_InfoNCE_FrozenCore_SelfAudit",
        "model_id": model_id,
        "gpu_name": gpu_name,
        "compute_dtype": str(compute_dtype),
        "eval_k": args.eval_k,
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "base_sha256_zero_mutation": bool(base_sha_init == base_sha_final),
        "base_sha256_prefix": base_sha_final[:16],
        "base_anchor_nll": round(base_anc_nll, 5),
        "base_dev_retrieval": base_dev_ret,
        "dataset_summary": {
            "clean_rft_pairs": len(clean_rft_pairs),
            "cft_pairs": len(cft_budget_pairs),
            "total_train_pairs": len(rft_cft_pairs),
            "cft_stats": cft_stats,
        },
        "arm_training_meta": arm_meta,
        "generation_summaries": gen_summaries,
        "audit_matrix": audit_matrix,
        "cross_arm_bootstrap_cis": cross_arm_cis,
    }
    res_path = out_dir / "gate_j3_onpolicy_fusion_results.json"
    atomic_write_json(res_path, report)

    print("\n================ GATE J3 ON-POLICY FUSION & SELF-AUDIT SUMMARY ================", flush=True)
    for tag, splits in audit_matrix.items():
        for sp_name, methods in splits.items():
            ref = methods["frozen_core_self_audit"]
            print(f"\n[{tag} / {sp_name}] Mean@1={ref['mean_pass_at_1']:.4f} | Oracle@8={ref['oracle_pass_at_k']:.4f}", flush=True)
            for m_name, m in methods.items():
                cm = m["vs_mean_p1"]
                cf = m["vs_frozen_core"]
                print(
                    f"  {m_name:24s} | R@1={m['rerank_pass_at_1']:.4f} | vsMean {cm['diff']:+.4f} [{cm['ci_lo']:+.4f},{cm['ci_hi']:+.4f}] p={cm['p_two_sided']:.4f} | "
                    f"vsFrozen {cf['diff']:+.4f} p={cf['p_two_sided']:.4f} | AUROC={m['intra_problem_auroc']:.4f}",
                    flush=True,
                )
    print(f"\n[Gate J3 COMPLETE] Total elapsed={report['total_elapsed_sec']}s | Saved: {res_path}", flush=True)


if __name__ == "__main__":
    main()
