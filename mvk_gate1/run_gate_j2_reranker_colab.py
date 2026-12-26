#!/usr/bin/env python3
"""Asgard-JEPA (V4) Gate J2: 1-Step Zero-Execution Latent Reranker & Hard-Negative Falsification Suite (Colab L4/T4).

Directly tests and falsifies 3 distinct JEPA reranking hypotheses on untouched blind code benchmarks
(`MBPP-Blind N=257, k=8` & `HumanEval N=164, k=8`) across TWO generator pools (`base_gen0` & `B5_2b`),
against two strong zero-execution baselines (`AST Majority Vote` & `Length-Normalized Mean LogProb`):

  - H1 (`B5_cross_infonce_cos`): Does Gate J1's cross-problem Mean-Pool InfoNCE (`Dev-43 R@1=95.4%`)
    transfer to intra-problem Pass-vs-Fail candidate reranking?
  - H2 (`B6_hardneg_infonce_cos`): Does adding `MBPP-Train` intra-problem Fail candidates as explicit
    Hard Negatives into dual-encoder InfoNCE (+ Gate 2B surgery) overcome dual-encoder limits?
  - H3 (`J2_joint_latent_verifier`): Does a compact (~0.8-1.2M param) 1-step (d=1) SIGReg-regularized
    Latent Outcome Verifier operating strictly on FROZEN base hidden states (sharing the single
    forward pass of `mean_logprob`, ZERO base weight mutation) significantly beat `mean_pass@1`,
    `AST Majority Vote`, and `mean_logprob` (both standalone and via parameter-free z-score fusion)?

Zero-Leakage & Audit Guarantees:
  - Training data strictly from `MBPP-Train` (421 tasks); model selection strictly on `MBPP-Dev` (43 tasks).
  - `MBPP-Blind` (257 tasks) & `HumanEval` (164 tasks) are NEVER seen during training or selection.
  - Reports paired task-level bootstrap 95% CIs + two-sided p-values, mixed-task intra-problem AUROC,
    within-task code length Spearman bias, and bit-exact frozen base SHA-256 integrity.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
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
    LatentOutcomeVerifier1Step,
    compute_ast_majority_scores,
    evaluate_reranker_scores,
    paired_bootstrap_rerank_diff,
    predict_verifier_scores,
    train_latent_verifier_1step,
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
    format_prompt,
    tokenize_rft_pair,
)
from run_gate_j1_blind_colab import (  # noqa: E402
    _apply_gate2b_soft_surgery_peft,
    _compute_base_weights_sha256,
    _encode_mean_pool,
    _eval_dev_retrieval,
    _get_backbone_and_lm_head,
    _train_j1_arm,
)


def _train_b6_hardneg_arm(
    peft_model: nn.Module,
    tokenizer: Any,
    train_triples: Sequence[Tuple[str, str, List[str]]],
    jepa_lambda: float = 0.25,
    infonce_tau: float = 0.1,
    epochs: int = 2,
    batch_size: int = 4,
    jepa_every: int = 2,
    lr: float = 1e-4,
    max_seq_len: int = 512,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cuda"),
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    @brief Train `arm_B6_hardneg_infonce`: identical NTP SFT + Mean-Pool InfoNCE augmented with
           explicit intra-problem sandbox-failed candidates as Hard Negatives (`P_i vs {C_pos_j} U {C_hardneg_i}`).
    @param train_triples [IN] List of `(prompt, pos_code, [hard_neg_codes])` strictly from `MBPP-Train`.
    @invariant Zero leakage from Dev/Blind/HumanEval; exact same step budget as `arm_B5_cross_infonce`.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    backbone, lm_head = _get_backbone_and_lm_head(peft_model)
    hidden_size = int(lm_head.in_features)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]

    total_opt_steps = epochs * (len(train_triples) // batch_size)
    warmup_steps = max(1, int(0.1 * total_opt_steps))
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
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
    hardneg_used = 0
    ce_hist: List[float] = []
    jepa_hist: List[float] = []
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        for _ep in range(epochs):
            order = list(train_triples)
            rng.shuffle(order)
            for s_idx in range(0, len(order) - batch_size + 1, batch_size):
                batch = order[s_idx : s_idx + batch_size]
                opt.zero_grad(set_to_none=True)
                inv_b = 1.0 / float(len(batch))

                for p_txt, c_pos, _ in batch:
                    tok_pair = tokenize_rft_pair(tokenizer, p_txt, c_pos, max_seq_len=max_seq_len)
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

                if jepa_lambda > 0.0 and (opt_steps % jepa_every == 0):
                    p_texts = [p for p, _, _ in batch]
                    c_pos_texts = [c for _, c, _ in batch]
                    # Sample up to 1 distinct hard-negative failed code per item in batch
                    c_neg_texts: List[str] = []
                    for _, _, negs in batch:
                        if negs:
                            c_neg_texts.append(rng.choice(negs))
                            hardneg_used += 1
                    all_c_texts = c_pos_texts + c_neg_texts
                    ep_j = tokenizer(p_texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
                    ec_j = tokenizer(all_c_texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
                    with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                        hp = _encode_mean_pool(backbone, ep_j["input_ids"].to(device), ep_j["attention_mask"].to(device)).float()
                        hc_all = _encode_mean_pool(backbone, ec_j["input_ids"].to(device), ec_j["attention_mask"].to(device)).float()
                        hpn = F.normalize(hp, dim=-1)
                        hcn_all = F.normalize(hc_all, dim=-1)
                        bsz = hpn.shape[0]
                        # Prompt -> (Positives + Intra-Problem Hard Negatives) InfoNCE
                        logits_p2c = (hpn @ hcn_all.T) / float(infonce_tau)
                        labels_j = torch.arange(bsz, device=device)
                        loss_p2c = F.cross_entropy(logits_p2c, labels_j)
                        # Symmetric Positive-Code -> Prompt InfoNCE
                        logits_c2p = (hcn_all[:bsz] @ hpn.T) / float(infonce_tau)
                        loss_c2p = F.cross_entropy(logits_c2p, labels_j)
                        j_loss = 0.5 * (loss_p2c + loss_c2p)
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
        "hardneg_samples_used": hardneg_used,
        "train_sec": train_sec,
        "peak_vram_gib": peak_vram_gib,
        "final_train_ce": round(float(np.mean(ce_hist[-32:])), 4) if ce_hist else 0.0,
        "final_jepa_loss": round(float(np.mean(jepa_hist[-8:])), 4) if jepa_hist else None,
    }


@torch.no_grad()
def _score_dual_encoder_pool(
    model: nn.Module,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    compute_dtype: torch.dtype,
    device: torch.device,
    batch_size: int = 16,
) -> List[np.ndarray]:
    """
    @brief Score every `(prompt, code_i)` pair in `records` via dual-encoder mean-pool cosine similarity.
    @param model [IN] Frozen base or PeftModel (read-only).
    @param records [IN] Candidate pool JSONL records with `prompt` and `samples[*]["code"]`.
    @invariant Uses identical formatting (````python\\n{code}\\n````) to Gate J1 retrieval audit.
    """
    backbone, _ = _get_backbone_and_lm_head(model)
    model.eval()
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    out_scores: List[np.ndarray] = []
    try:
        # 1. Batch-encode all prompts once
        prompts = [str(r["prompt"]) for r in records]
        p_vecs: List[torch.Tensor] = []
        for s in range(0, len(prompts), batch_size):
            ep = tokenizer(prompts[s : s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                hp = _encode_mean_pool(backbone, ep["input_ids"].to(device), ep["attention_mask"].to(device)).float()
            p_vecs.append(F.normalize(hp, dim=-1).cpu())
        P_all = torch.cat(p_vecs, dim=0)  # [N_tasks, D]

        # 2. Batch-encode all candidate codes flattened
        flat_codes: List[str] = []
        counts: List[int] = []
        for r in records:
            samps = r["samples"]
            counts.append(len(samps))
            for smp in samps:
                code = str(smp.get("code", "")).strip()
                flat_codes.append(f"```python\n{code}\n```")

        c_vecs: List[torch.Tensor] = []
        for s in range(0, len(flat_codes), batch_size):
            ec = tokenizer(flat_codes[s : s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                hc = _encode_mean_pool(backbone, ec["input_ids"].to(device), ec["attention_mask"].to(device)).float()
            c_vecs.append(F.normalize(hc, dim=-1).cpu())
        C_all = torch.cat(c_vecs, dim=0)  # [sum_k, D]

        offset = 0
        for ti, k in enumerate(counts):
            pv = P_all[ti]  # [D]
            cv = C_all[offset : offset + k]  # [k, D]
            sc = (cv @ pv).numpy().astype(np.float64)
            out_scores.append(sc)
            offset += k
    finally:
        tokenizer.padding_side = orig_side
    return out_scores


@torch.no_grad()
def _extract_joint_logp_and_latents(
    base_model: nn.Module,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    compute_dtype: torch.dtype,
    device: torch.device,
    mid_layer_idx: int = 14,
    max_seq_len: int = 640,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """
    @brief Run ONE single frozen-base forward pass per `(prompt, raw_candidate)` to jointly extract:
           (1) `mean_logprob` & `sum_logprob` over exact response tokens,
           (2) mid-layer (`mid_layer_idx`) response mean-pooled hidden vector `h_mid`,
           (3) final-layer response mean-pooled hidden vector `h_last_mean`,
           (4) final-layer last response token hidden vector `h_last_tok`.
    @param base_model [IN] Strictly frozen base CausalLM (read-only).
    @param records [IN] Candidate pool records.
    @invariant Zero extra forward passes beyond `mean_logprob` scoring; zero base weight mutation.
    """
    backbone, lm_head = _get_backbone_and_lm_head(base_model)
    base_model.eval()
    layers = getattr(backbone, "layers", None)
    n_layers = len(layers) if layers is not None else 0
    mid_cap: Dict[str, torch.Tensor] = {}

    def _mid_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        mid_cap["h"] = h.detach()

    hook_handle = None
    if layers is not None and 0 <= mid_layer_idx < n_layers:
        hook_handle = layers[mid_layer_idx].register_forward_hook(_mid_hook)

    # Pre-tokenize all (prompt, raw_response) pairs using exact Gate 1/2C prompt-response boundary
    flat_items: List[Tuple[List[int], List[int], int]] = []  # (ids, labels, resp_len)
    counts: List[int] = []
    labels_per_task: List[np.ndarray] = []
    code_lens_per_task: List[np.ndarray] = []
    ast_scores_per_task: List[np.ndarray] = []
    syntax_valid_per_task: List[np.ndarray] = []

    for r in records:
        p_txt = str(r["prompt"])
        samps = r["samples"]
        counts.append(len(samps))
        labels_per_task.append(np.array([1.0 if bool(s.get("passed")) else 0.0 for s in samps], dtype=np.float64))
        codes = [str(s.get("code", "")) for s in samps]
        fps = [str(s.get("ast_fp", "")) for s in samps]
        code_lens_per_task.append(np.array([float(len(c)) for c in codes], dtype=np.float64))
        ast_sc = compute_ast_majority_scores(codes, fps)
        ast_scores_per_task.append(ast_sc)
        syntax_valid_per_task.append((ast_sc > 0.0).astype(np.float64))
        for smp in samps:
            resp = str(smp.get("raw") or f"```python\n{smp.get('code', '')}\n```")
            tp = tokenize_rft_pair(tokenizer, p_txt, resp, max_seq_len=max_seq_len)
            if tp is None:
                # Fallback minimal sequence if truncated completely
                ids = tokenizer.encode(p_txt, add_special_tokens=True)[: max_seq_len - 4]
                r_ids = tokenizer.encode(resp, add_special_tokens=False)[: max(2, max_seq_len - len(ids))]
                if not r_ids:
                    r_ids = [int(tokenizer.eos_token_id or 0)]
                ids_all = ids + r_ids
                lbl_all = [-100] * len(ids) + r_ids
                flat_items.append((ids_all, lbl_all, len(r_ids)))
            else:
                ids_all, lbl_all = tp
                r_cnt = sum(1 for v in lbl_all if v != -100)
                flat_items.append((ids_all, lbl_all, max(1, r_cnt)))

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    n_total = len(flat_items)
    hidden_size = int(lm_head.in_features)

    mean_logps = np.zeros(n_total, dtype=np.float64)
    sum_logps = np.zeros(n_total, dtype=np.float64)
    feat_last = np.zeros((n_total, hidden_size * 2), dtype=np.float32)
    feat_multi = np.zeros((n_total, hidden_size * 3), dtype=np.float32)

    try:
        for s in range(0, n_total, batch_size):
            chunk = flat_items[s : s + batch_size]
            bsz = len(chunk)
            ml = max(len(x[0]) for x in chunk)
            ids_t = torch.full((bsz, ml), pad_id, dtype=torch.long, device=device)
            mask_t = torch.zeros((bsz, ml), dtype=torch.long, device=device)
            lbl_t = torch.full((bsz, ml), -100, dtype=torch.long, device=device)
            for bi, (ids_l, lbl_l, _) in enumerate(chunk):
                L = len(ids_l)
                ids_t[bi, :L] = torch.tensor(ids_l, dtype=torch.long, device=device)
                mask_t[bi, :L] = 1
                lbl_t[bi, :L] = torch.tensor(lbl_l, dtype=torch.long, device=device)

            mid_cap.clear()
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                out = backbone(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
                h_last = out.last_hidden_state  # [B, ml, D]
                h_mid = mid_cap.get("h", h_last)

            for bi in range(bsz):
                L = len(chunk[bi][0])
                lbl_row = lbl_t[bi, :L]
                resp_mask = lbl_row != -100
                if not bool(resp_mask.any()):
                    resp_mask = torch.zeros(L, dtype=torch.bool, device=device)
                    resp_mask[-1] = True

                # Exact response-token log-probabilities via lm_head only on shifted response positions (tiny VRAM!)
                shift_lbl = lbl_t[bi, 1:L]
                valid_shift = shift_lbl != -100
                if bool(valid_shift.any()):
                    h_pred = h_last[bi, : L - 1][valid_shift]
                    logits = F.linear(h_pred, lm_head.weight, lm_head.bias).float()
                    nll_sum = float(F.cross_entropy(logits, shift_lbl[valid_shift], reduction="sum").item())
                    n_tok = int(valid_shift.sum().item())
                    sum_logps[s + bi] = -nll_sum
                    mean_logps[s + bi] = -nll_sum / float(max(n_tok, 1))
                else:
                    sum_logps[s + bi] = -1e4
                    mean_logps[s + bi] = -1e4

                # Hidden pooling strictly over response tokens (zero contamination from prompt padding)
                h_l_resp = h_last[bi, :L][resp_mask].float()
                h_m_resp = h_mid[bi, :L][resp_mask].float()
                v_last_mean = h_l_resp.mean(dim=0)
                v_last_tok = h_l_resp[-1]
                v_mid_mean = h_m_resp.mean(dim=0)

                feat_last[s + bi] = torch.cat([v_last_mean, v_last_tok], dim=-1).cpu().numpy()
                feat_multi[s + bi] = torch.cat([v_mid_mean, v_last_mean, v_last_tok], dim=-1).cpu().numpy()
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    # Slice back into per-task lists
    mean_lp_tasks, sum_lp_tasks, fl_tasks, fm_tasks = [], [], [], []
    off = 0
    for k in counts:
        mean_lp_tasks.append(mean_logps[off : off + k])
        sum_lp_tasks.append(sum_logps[off : off + k])
        fl_tasks.append(feat_last[off : off + k])
        fm_tasks.append(feat_multi[off : off + k])
        off += k

    return {
        "labels": labels_per_task,
        "code_lens": code_lens_per_task,
        "ast_majority": ast_scores_per_task,
        "syntax_valid": syntax_valid_per_task,
        "mean_logprob": mean_lp_tasks,
        "sum_logprob": sum_lp_tasks,
        "feat_last": fl_tasks,
        "feat_multi": fm_tasks,
    }


def _evaluate_suite(
    score_map: Dict[str, List[np.ndarray]],
    labels: Sequence[np.ndarray],
    code_lens: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """
    @brief Evaluate all rerankers + paired task-level bootstrap 95% CIs vs `mean_p1`, `mean_logprob`, `ast_majority`.
    @invariant Strips private `_per_task_*` arrays before JSON serialization.
    """
    raw_res: Dict[str, Dict[str, Any]] = {}
    for name, sc_list in score_map.items():
        raw_res[name] = evaluate_reranker_scores(sc_list, labels, code_lens)

    ref_mean = next(iter(raw_res.values()))["_per_task_mean"]
    ref_logp = raw_res["mean_logprob"]["_per_task_top1"]
    ref_ast = raw_res["ast_majority"]["_per_task_top1"]

    summary: Dict[str, Any] = {}
    for name, res in raw_res.items():
        top1 = res["_per_task_top1"]
        clean = {k: v for k, v in res.items() if not k.startswith("_")}
        clean["vs_mean_p1"] = paired_bootstrap_rerank_diff(top1, ref_mean, n_boot=2000, seed=2026)
        clean["vs_mean_logprob"] = paired_bootstrap_rerank_diff(top1, ref_logp, n_boot=2000, seed=2026)
        clean["vs_ast_majority"] = paired_bootstrap_rerank_diff(top1, ref_ast, n_boot=2000, seed=2026)
        summary[name] = clean
    return summary


def _self_test() -> None:
    """
    @brief Fast CPU smoke test verifying `_train_b6_hardneg_arm`, `_score_dual_encoder_pool`,
           `_extract_joint_logp_and_latents`, `train_latent_verifier_1step`, and `_evaluate_suite`.
    @invariant Zero downloads, zero CUDA required; asserts finite outputs and metric contracts.
    """
    torch.manual_seed(2026)

    class _MiniLayer(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.lin = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _MiniLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 24):
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_MiniLayer(d), _MiniLayer(d)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

            def _fwd(input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
                h = self.model.embed(input_ids)
                for lyr in self.model.layers:
                    h = lyr(h)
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
    m = _MiniLM()
    triples = [
        (f"Write f_{i}(x)", f"```python\ndef f_{i}(x): return x + {i}\n```", [f"```python\ndef f_{i}(x): return x - {i}\n```"])
        for i in range(8)
    ]
    st = _train_b6_hardneg_arm(
        m, tok, triples, epochs=1, batch_size=4, jepa_every=1, lr=1e-3, max_seq_len=64,
        compute_dtype=torch.float32, device=torch.device("cpu"), seed=2026,
    )
    assert st["opt_steps"] == 2 and st["hardneg_samples_used"] >= 4

    recs = [
        {
            "task_id": f"t_{i}",
            "prompt": f"Write f_{i}(x)",
            "samples": [
                {"raw": f"```python\ndef f_{i}(x): return x + {i}\n```", "code": f"def f_{i}(x): return x + {i}", "passed": True, "ast_fp": ""},
                {"raw": f"```python\ndef f_{i}(x): return x - {i}\n```", "code": f"def f_{i}(x): return x - {i}", "passed": False, "ast_fp": ""},
                {"raw": f"```python\ndef f_{i}(x): return x + {i}\n```", "code": f"def f_{i}(x): return x + {i}", "passed": True, "ast_fp": ""},
                {"raw": "def broken(", "code": "def broken(", "passed": False, "ast_fp": ""},
            ],
        }
        for i in range(6)
    ]
    dual_sc = _score_dual_encoder_pool(m, tok, recs, torch.float32, torch.device("cpu"), batch_size=4)
    ext = _extract_joint_logp_and_latents(m, tok, recs, torch.float32, torch.device("cpu"), mid_layer_idx=0, max_seq_len=64, batch_size=4)
    assert len(dual_sc) == 6 and ext["feat_multi"][0].shape == (4, 72)

    v_multi, meta = train_latent_verifier_1step(
        ext["feat_multi"][:4], ext["labels"][:4], ext["feat_multi"][4:], ext["labels"][4:],
        hidden_dim=16, epochs=3, batch_tasks=4, device=torch.device("cpu"),
    )
    j2_sc = predict_verifier_scores(v_multi, ext["feat_multi"][4:], device=torch.device("cpu"))
    suite = _evaluate_suite(
        {
            "ast_majority": ext["ast_majority"][4:],
            "mean_logprob": ext["mean_logprob"][4:],
            "dual_cos": dual_sc[4:],
            "J2_pure_multi": j2_sc,
            "fuse_logp_j2": [zscore_within_task(a) + zscore_within_task(b) for a, b in zip(ext["mean_logprob"][4:], j2_sc)],
        },
        ext["labels"][4:],
        ext["code_lens"][4:],
    )
    assert "J2_pure_multi" in suite and "vs_mean_logprob" in suite["J2_pure_multi"]
    print(f"[Gate J2-0 PASS] B6 hardneg loop, joint 1-pass extractor, 1-step verifier (n_params={meta['n_params']}) & bootstrap suite verified on CPU.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Asgard-JEPA Gate J2 1-Step Latent Reranker Falsification Suite")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU self-test and exit")
    parser.add_argument("--out-dir", default="/content/asgard_j2/out")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-k", type=int, default=8)
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from run_gate2c_colab import load_exact_gate1_splits, shutdown_vllm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "Gate J2 requires a CUDA GPU!"

    gpu_name = torch.cuda.get_device_name(0)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    vllm_dtype = "bfloat16" if cc_major >= 8 else "half"
    device = torch.device("cuda")
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    print(f"[Gate J2] GPU={gpu_name} (cc={cc_major}) | dtype={compute_dtype} | model={model_id}", flush=True)

    # 1. Load exact zero-overlap splits (Train=421, Dev=43, Blind=257, HumanEval=164)
    train_tasks, dev_tasks, blind_tasks, he_tasks, train_gold_code, _ = load_exact_gate1_splits(out_dir)
    train_pairs: List[Tuple[str, str]] = [
        (t.prompt, f"```python\n{train_gold_code[t.task_id]}\n```")
        for t in train_tasks
        if t.task_id in train_gold_code and train_gold_code[t.task_id].strip()
    ]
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
    # STAGE 1: vLLM Pool-1 Sampling (`base_gen0` on Train/Dev/Blind/HumanEval)
    # =========================================================================
    print(f"\n[Stage 1] Sampling Pool-1 (`base_gen0`, k={args.eval_k}) on Train/Dev/Blind/HumanEval...", flush=True)
    llm = LLM(
        model=model_id,
        dtype=vllm_dtype,
        enable_lora=False,
        gpu_memory_utilization=0.72,
        max_model_len=1024,
        enforce_eager=True,
    )
    try:
        tr_sum, base_train_recs = evaluate_tasks(
            None, tok, train_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4, vllm_llm=llm,
        )
        dv_sum, base_dev_recs = evaluate_tasks(
            None, tok, dev_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4, vllm_llm=llm,
        )
        bl_sum, base_blind_recs = evaluate_tasks(
            None, tok, blind_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4, vllm_llm=llm,
        )
        he_sum, base_he_recs = evaluate_tasks(
            None, tok, he_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4, vllm_llm=llm,
        )
    finally:
        shutdown_vllm(llm)

    atomic_write_jsonl(out_dir / "base_gen0_dev_samples.jsonl", base_dev_recs)
    atomic_write_jsonl(out_dir / "base_gen0_blind_samples.jsonl", base_blind_recs)
    atomic_write_jsonl(out_dir / "base_gen0_humaneval_samples.jsonl", base_he_recs)
    print(
        f"[Stage 1 Done] base_gen0: Train@1={tr_sum['pass_at_1']:.4f} (@8={tr_sum['pass_at_k']:.4f}) | "
        f"Dev@1={dv_sum['pass_at_1']:.4f} | Blind@1={bl_sum['pass_at_1']:.4f} (@8={bl_sum['pass_at_k']:.4f}) | "
        f"HE@1={he_sum['pass_at_1']:.4f} (@8={he_sum['pass_at_k']:.4f})",
        flush=True,
    )

    # Build strict Train-only Hard-Negative triples for B6 from `base_train_recs`
    fail_map: Dict[str, List[str]] = {}
    for rec in base_train_recs:
        fails = []
        seen = set()
        for smp in rec["samples"]:
            if not bool(smp.get("passed")):
                c = str(smp.get("code", "")).strip()
                if c and c not in seen:
                    seen.add(c)
                    fails.append(f"```python\n{c}\n```")
        fail_map[str(rec["task_id"])] = fails

    train_triples: List[Tuple[str, str, List[str]]] = [
        (t.prompt, f"```python\n{train_gold_code[t.task_id]}\n```", fail_map.get(t.task_id, []))
        for t in train_tasks
        if t.task_id in train_gold_code and train_gold_code[t.task_id].strip()
    ]
    n_with_hn = sum(1 for _, _, negs in train_triples if len(negs) > 0)
    print(f"[Stage 1] Built {len(train_triples)} Train triples ({n_with_hn} tasks with intra-problem Hard Negatives)", flush=True)

    # =========================================================================
    # STAGE 2: Train Dual-Encoder B5 (Cross-InfoNCE) & B6 (HardNeg-InfoNCE) + Gate 2B
    # =========================================================================
    print("\n[Stage 2] Loading frozen base & training B5 (Cross-InfoNCE) & B6 (HardNeg-InfoNCE) + Gate 2B...", flush=True)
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
        r=32, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # Arm B5: exact Gate J1 Cross-Problem Mean-Pool InfoNCE + Gate 2B
    torch.manual_seed(2026)
    peft_b5 = get_peft_model(base, lora_cfg)
    b5_tr = _train_j1_arm(
        peft_b5, tok, train_pairs, jepa_mode="mean_infonce", jepa_lambda=0.25, sigreg_weight=0.0,
        infonce_tau=0.1, epochs=args.epochs, batch_size=4, jepa_every=2, lr=args.lr, max_seq_len=512,
        compute_dtype=compute_dtype, device=device, seed=2026,
    )
    b5_surg = _apply_gate2b_soft_surgery_peft(peft_b5, anchor_factors, shrink_map)
    b5_dir = out_dir / "arm_B5_mean_infonce_2b"
    peft_b5.save_pretrained(str(b5_dir))
    b5_anc = compute_anchor_nll(peft_b5, tok, anchors, 256, device)
    b5_ret = _eval_dev_retrieval(peft_b5, tok, dev_pairs)
    print(f"  [B5_2b] {b5_tr['train_sec']}s | AncNLLd={b5_anc - base_anc_nll:+.4f} | DevRet={b5_ret}", flush=True)
    # Score Pool-1 (base_gen0) with B5_2b immediately while loaded
    b5_scores_p1_dev = _score_dual_encoder_pool(peft_b5, tok, base_dev_recs, compute_dtype, device)
    b5_scores_p1_bl = _score_dual_encoder_pool(peft_b5, tok, base_blind_recs, compute_dtype, device)
    b5_scores_p1_he = _score_dual_encoder_pool(peft_b5, tok, base_he_recs, compute_dtype, device)
    base = peft_b5.unload()
    del peft_b5
    gc.collect()
    torch.cuda.empty_cache()

    # Arm B6: Intra-Problem Hard-Negative InfoNCE + Gate 2B
    torch.manual_seed(2026)
    peft_b6 = get_peft_model(base, lora_cfg)
    b6_tr = _train_b6_hardneg_arm(
        peft_b6, tok, train_triples, jepa_lambda=0.25, infonce_tau=0.1, epochs=args.epochs,
        batch_size=4, jepa_every=2, lr=args.lr, max_seq_len=512, compute_dtype=compute_dtype, device=device, seed=2026,
    )
    b6_surg = _apply_gate2b_soft_surgery_peft(peft_b6, anchor_factors, shrink_map)
    b6_dir = out_dir / "arm_B6_hardneg_infonce_2b"
    peft_b6.save_pretrained(str(b6_dir))
    b6_anc = compute_anchor_nll(peft_b6, tok, anchors, 256, device)
    b6_ret = _eval_dev_retrieval(peft_b6, tok, dev_pairs)
    print(f"  [B6_2b] {b6_tr['train_sec']}s | AncNLLd={b6_anc - base_anc_nll:+.4f} | DevRet={b6_ret}", flush=True)
    # Score Pool-1 (base_gen0) with B6_2b immediately while loaded
    b6_scores_p1_dev = _score_dual_encoder_pool(peft_b6, tok, base_dev_recs, compute_dtype, device)
    b6_scores_p1_bl = _score_dual_encoder_pool(peft_b6, tok, base_blind_recs, compute_dtype, device)
    b6_scores_p1_he = _score_dual_encoder_pool(peft_b6, tok, base_he_recs, compute_dtype, device)
    base = peft_b6.unload()
    del peft_b6, anchor_factors, shrink_map
    gc.collect()
    torch.cuda.empty_cache()

    # Score Pool-1 with Frozen Base Dual-Encoder + Extract 1-Pass Frozen Joint Features (`mean_logprob` + `h_mid/h_last`)
    print("\n[Stage 3] Extracting 1-pass frozen-base logprob + multi-layer latents on Pool-1 (`base_gen0`)...", flush=True)
    t_ext = time.time()
    base_dual_p1_dev = _score_dual_encoder_pool(base, tok, base_dev_recs, compute_dtype, device)
    base_dual_p1_bl = _score_dual_encoder_pool(base, tok, base_blind_recs, compute_dtype, device)
    base_dual_p1_he = _score_dual_encoder_pool(base, tok, base_he_recs, compute_dtype, device)

    p1_tr_ext = _extract_joint_logp_and_latents(base, tok, base_train_recs, compute_dtype, device, mid_layer_idx=14)
    p1_dv_ext = _extract_joint_logp_and_latents(base, tok, base_dev_recs, compute_dtype, device, mid_layer_idx=14)
    p1_bl_ext = _extract_joint_logp_and_latents(base, tok, base_blind_recs, compute_dtype, device, mid_layer_idx=14)
    p1_he_ext = _extract_joint_logp_and_latents(base, tok, base_he_recs, compute_dtype, device, mid_layer_idx=14)
    print(f"[Stage 3 Done] Pool-1 extraction finished in {time.time() - t_ext:.1f}s", flush=True)

    # Train 1-Step Detached Joint Latent Outcome Verifiers strictly on Train (selected strictly on Dev-43!)
    print("\n[Stage 4] Training 1-Step SIGReg Latent Verifiers (`J2_linear_multi`, `J2_pure_last`, `J2_pure_multi`) on MBPP-Train...", flush=True)
    ver_lin, meta_lin = train_latent_verifier_1step(
        p1_tr_ext["feat_multi"], p1_tr_ext["labels"], p1_dv_ext["feat_multi"], p1_dv_ext["labels"],
        hidden_dim=0, dropout=0.35, lr=1e-3, weight_decay=1e-1, epochs=40, batch_tasks=16,
        bce_weight=0.25, sigreg_weight=0.0, margin=0.2, seed=2026, device=device,
    )
    ver_last, meta_last = train_latent_verifier_1step(
        p1_tr_ext["feat_last"], p1_tr_ext["labels"], p1_dv_ext["feat_last"], p1_dv_ext["labels"],
        hidden_dim=128, dropout=0.35, lr=5e-4, weight_decay=5e-2, epochs=40, batch_tasks=16,
        bce_weight=0.25, sigreg_weight=0.05, margin=0.2, seed=2026, device=device,
    )
    ver_multi, meta_multi = train_latent_verifier_1step(
        p1_tr_ext["feat_multi"], p1_tr_ext["labels"], p1_dv_ext["feat_multi"], p1_dv_ext["labels"],
        hidden_dim=128, dropout=0.35, lr=5e-4, weight_decay=5e-2, epochs=40, batch_tasks=16,
        bce_weight=0.25, sigreg_weight=0.05, margin=0.2, seed=2026, device=device,
    )
    print(f"  [J2_linear_multi] params={meta_lin['n_params']} | best_ep={meta_lin['best_epoch']} | Dev={meta_lin['best_dev_metrics']['rerank_pass_at_1']:.4f} (AUROC={meta_lin['best_dev_metrics']['intra_problem_auroc']:.4f})", flush=True)
    print(f"  [J2_pure_last   ] params={meta_last['n_params']} | best_ep={meta_last['best_epoch']} | Dev={meta_last['best_dev_metrics']['rerank_pass_at_1']:.4f} (AUROC={meta_last['best_dev_metrics']['intra_problem_auroc']:.4f})", flush=True)
    print(f"  [J2_pure_multi  ] params={meta_multi['n_params']} | best_ep={meta_multi['best_epoch']} | Dev={meta_multi['best_dev_metrics']['rerank_pass_at_1']:.4f} (AUROC={meta_multi['best_dev_metrics']['intra_problem_auroc']:.4f})", flush=True)

    # Save compact standalone 1-step verifier weights (~4 MB) for local RTX 4060 Gate 4 integration!
    torch.save(
        {
            "model_id": model_id,
            "mid_layer_idx": 14,
            "ver_lin_state": {k: v.cpu() for k, v in ver_lin.state_dict().items()},
            "ver_lin_meta": meta_lin,
            "ver_last_state": {k: v.cpu() for k, v in ver_last.state_dict().items()},
            "ver_last_meta": meta_last,
            "ver_multi_state": {k: v.cpu() for k, v in ver_multi.state_dict().items()},
            "ver_multi_meta": meta_multi,
        },
        str(out_dir / "j2_latent_verifiers.pt"),
    )

    # Free PyTorch base before vLLM Pool-2 sampling (`arm_B5_mean_infonce_2b`)
    base_sha_mid = _compute_base_weights_sha256(base)
    assert base_sha_init == base_sha_mid, "FROZEN BASE CORE MUTATION DETECTED!"
    del base, p1_tr_ext
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 5: vLLM Pool-2 Cross-Generator Sampling (`arm_B5_mean_infonce_2b`)
    # =========================================================================
    print(f"\n[Stage 5] Sampling Pool-2 (`arm_B5_mean_infonce_2b`, k={args.eval_k}) on Dev/Blind/HumanEval...", flush=True)
    llm2 = LLM(
        model=model_id,
        dtype=vllm_dtype,
        enable_lora=True,
        max_lora_rank=32,
        gpu_memory_utilization=0.72,
        max_model_len=1024,
        enforce_eager=True,
    )
    try:
        b5_dv_sum, b5_dev_recs = evaluate_tasks(
            None, tok, dev_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4,
            vllm_llm=llm2, lora_path=str(b5_dir),
        )
        b5_bl_sum, b5_blind_recs = evaluate_tasks(
            None, tok, blind_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4,
            vllm_llm=llm2, lora_path=str(b5_dir),
        )
        b5_he_sum, b5_he_recs = evaluate_tasks(
            None, tok, he_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
            temperature=0.6, top_p=0.95, timeout_sec=3.0, device=device, sample_chunk_k=4,
            vllm_llm=llm2, lora_path=str(b5_dir),
        )
    finally:
        shutdown_vllm(llm2)

    atomic_write_jsonl(out_dir / "b5_2b_dev_samples.jsonl", b5_dev_recs)
    atomic_write_jsonl(out_dir / "b5_2b_blind_samples.jsonl", b5_blind_recs)
    atomic_write_jsonl(out_dir / "b5_2b_humaneval_samples.jsonl", b5_he_recs)
    print(
        f"[Stage 5 Done] B5_2b: Dev@1={b5_dv_sum['pass_at_1']:.4f} | "
        f"Blind@1={b5_bl_sum['pass_at_1']:.4f} (@8={b5_bl_sum['pass_at_k']:.4f}) | "
        f"HE@1={b5_he_sum['pass_at_1']:.4f} (@8={b5_he_sum['pass_at_k']:.4f})",
        flush=True,
    )

    # =========================================================================
    # STAGE 6: Score Pool-2 (`B5_2b`) with Frozen Base + B5 + B6 + J2 Verifiers
    # =========================================================================
    print("\n[Stage 6] Scoring Pool-2 (`B5_2b`) with Frozen Base + B5 + B6 + J2 Verifiers...", flush=True)
    from peft import PeftModel

    base2 = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=compute_dtype, low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).to(device)
    base2.eval()
    for p in base2.parameters():
        p.requires_grad_(False)
    base_sha_final = _compute_base_weights_sha256(base2)
    assert base_sha_init == base_sha_final, "FROZEN BASE CORE MUTATION DETECTED ON RELOAD!"

    base_dual_p2_bl = _score_dual_encoder_pool(base2, tok, b5_blind_recs, compute_dtype, device)
    base_dual_p2_he = _score_dual_encoder_pool(base2, tok, b5_he_recs, compute_dtype, device)
    p2_bl_ext = _extract_joint_logp_and_latents(base2, tok, b5_blind_recs, compute_dtype, device, mid_layer_idx=14)
    p2_he_ext = _extract_joint_logp_and_latents(base2, tok, b5_he_recs, compute_dtype, device, mid_layer_idx=14)

    pm_b5 = PeftModel.from_pretrained(base2, str(b5_dir))
    b5_scores_p2_bl = _score_dual_encoder_pool(pm_b5, tok, b5_blind_recs, compute_dtype, device)
    b5_scores_p2_he = _score_dual_encoder_pool(pm_b5, tok, b5_he_recs, compute_dtype, device)
    base2 = pm_b5.unload()
    del pm_b5
    gc.collect()

    pm_b6 = PeftModel.from_pretrained(base2, str(b6_dir))
    b6_scores_p2_bl = _score_dual_encoder_pool(pm_b6, tok, b5_blind_recs, compute_dtype, device)
    b6_scores_p2_he = _score_dual_encoder_pool(pm_b6, tok, b5_he_recs, compute_dtype, device)
    base2 = pm_b6.unload()
    del pm_b6, base2
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 7: Assemble Complete Blind Evaluation Matrix & Paired Bootstrap CIs
    # =========================================================================
    def _build_score_dict(
        ext: Dict[str, Any],
        base_dual: List[np.ndarray],
        b5_dual: List[np.ndarray],
        b6_dual: List[np.ndarray],
    ) -> Dict[str, List[np.ndarray]]:
        j2_lin = predict_verifier_scores(ver_lin, ext["feat_multi"], device=device)
        j2_last = predict_verifier_scores(ver_last, ext["feat_last"], device=device)
        j2_multi = predict_verifier_scores(ver_multi, ext["feat_multi"], device=device)
        mlogp = ext["mean_logprob"]
        ast_s = ext["ast_majority"]
        return {
            "syntax_valid_only": ext["syntax_valid"],
            "ast_majority": ast_s,
            "sum_logprob": ext["sum_logprob"],
            "mean_logprob": mlogp,
            "base_dual_cos": base_dual,
            "B5_cross_infonce_cos": b5_dual,
            "B6_hardneg_infonce_cos": b6_dual,
            "J2_linear_multi": j2_lin,
            "J2_pure_last": j2_last,
            "J2_pure_multi": j2_multi,
            "fuse_logp_B5": [zscore_within_task(a) + zscore_within_task(b) for a, b in zip(mlogp, b5_dual)],
            "fuse_logp_J2lin": [zscore_within_task(a) + zscore_within_task(b) for a, b in zip(mlogp, j2_lin)],
            "fuse_logp_J2multi": [zscore_within_task(a) + zscore_within_task(b) for a, b in zip(mlogp, j2_multi)],
            "fuse_ast_logp": [zscore_within_task(a) + zscore_within_task(b) for a, b in zip(ast_s, mlogp)],
            "fuse_ast_logp_J2lin": [
                zscore_within_task(a) + zscore_within_task(b) + zscore_within_task(c)
                for a, b, c in zip(ast_s, mlogp, j2_lin)
            ],
            "fuse_ast_logp_J2multi": [
                zscore_within_task(a) + zscore_within_task(b) + zscore_within_task(c)
                for a, b, c in zip(ast_s, mlogp, j2_multi)
            ],
        }

    eval_matrix = {
        "pool1_base_gen0": {
            "dev_43": _evaluate_suite(
                _build_score_dict(p1_dv_ext, base_dual_p1_dev, b5_scores_p1_dev, b6_scores_p1_dev),
                p1_dv_ext["labels"], p1_dv_ext["code_lens"],
            ),
            "mbpp_blind_257": _evaluate_suite(
                _build_score_dict(p1_bl_ext, base_dual_p1_bl, b5_scores_p1_bl, b6_scores_p1_bl),
                p1_bl_ext["labels"], p1_bl_ext["code_lens"],
            ),
            "humaneval_164": _evaluate_suite(
                _build_score_dict(p1_he_ext, base_dual_p1_he, b5_scores_p1_he, b6_scores_p1_he),
                p1_he_ext["labels"], p1_he_ext["code_lens"],
            ),
        },
        "pool2_b5_2b": {
            "mbpp_blind_257": _evaluate_suite(
                _build_score_dict(p2_bl_ext, base_dual_p2_bl, b5_scores_p2_bl, b6_scores_p2_bl),
                p2_bl_ext["labels"], p2_bl_ext["code_lens"],
            ),
            "humaneval_164": _evaluate_suite(
                _build_score_dict(p2_he_ext, base_dual_p2_he, b5_scores_p2_he, b6_scores_p2_he),
                p2_he_ext["labels"], p2_he_ext["code_lens"],
            ),
        },
    }

    report = {
        "gate": "Gate_J2_1Step_Latent_Reranker_Falsification",
        "model_id": model_id,
        "gpu_name": gpu_name,
        "compute_dtype": str(compute_dtype),
        "eval_k": args.eval_k,
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "base_sha256_zero_mutation": bool(base_sha_init == base_sha_final),
        "base_sha256_prefix": base_sha_final[:16],
        "base_anchor_nll": round(base_anc_nll, 5),
        "base_dev_retrieval": base_dev_ret,
        "pool_generation_summaries": {
            "base_gen0": {"train": tr_sum, "dev": dv_sum, "blind": bl_sum, "humaneval": he_sum},
            "b5_2b": {"dev": b5_dv_sum, "blind": b5_bl_sum, "humaneval": b5_he_sum},
        },
        "dual_encoder_training": {
            "arm_B5_cross_infonce_2b": {**b5_tr, "gate2b_surgery": b5_surg, "anchor_nll_delta": round(b5_anc - base_anc_nll, 5), "dev_retrieval": b5_ret},
            "arm_B6_hardneg_infonce_2b": {**b6_tr, "gate2b_surgery": b6_surg, "anchor_nll_delta": round(b6_anc - base_anc_nll, 5), "dev_retrieval": b6_ret},
        },
        "latent_verifiers_1step": {
            "J2_linear_multi": meta_lin,
            "J2_pure_last": meta_last,
            "J2_pure_multi": meta_multi,
        },
        "eval_matrix": eval_matrix,
    }
    res_path = out_dir / "gate_j2_reranker_results.json"
    atomic_write_json(res_path, report)

    # Print crisp audit summary
    print("\n================ GATE J2 ZERO-EXECUTION RERANKER AUDIT ================", flush=True)
    for pool_name, splits in eval_matrix.items():
        for sp_name, methods in splits.items():
            if sp_name == "dev_43":
                continue
            ref = next(iter(methods.values()))
            print(f"\n[{pool_name} / {sp_name}] Mean@1={ref['mean_pass_at_1']:.4f} | Oracle@8={ref['oracle_pass_at_k']:.4f} | Mixed={ref['n_mixed_tasks']}/{ref['n_tasks']}", flush=True)
            for m_name, m_val in methods.items():
                ci_m = m_val["vs_mean_p1"]
                ci_l = m_val["vs_mean_logprob"]
                print(
                    f"  {m_name:24s} | Rerank@1={m_val['rerank_pass_at_1']:.4f} "
                    f"(vsMean {ci_m['diff']:+.4f} [{ci_m['ci_lo']:+.4f},{ci_m['ci_hi']:+.4f}] p={ci_m['p_two_sided']:.4f} | "
                    f"vsLogP {ci_l['diff']:+.4f} p={ci_l['p_two_sided']:.4f}) | "
                    f"AUROC={m_val['intra_problem_auroc']:.4f} | len_rho={m_val['mean_within_task_len_spearman']:+.3f}",
                    flush=True,
                )
    print(f"\n[Gate J2 COMPLETE] Total elapsed={report['total_elapsed_sec']}s | Saved: {res_path}", flush=True)


if __name__ == "__main__":
    main()
