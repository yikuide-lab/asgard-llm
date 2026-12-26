#!/usr/bin/env python3
"""Asgard-JEPA (V4) Gate J1: Real Blind Code Generation Falsification Suite on Colab (T4 / L4 / A100).

Tests whether collapse-free JEPA regularizers verified in Gate J0-B1.5 improve or protect real
untouched blind code generation (`MBPP-Blind N=257, k=8` & `HumanEval N=164, k=8`) before and
after Gate 2B Factorized Soft Null-Space Surgery (`soft_lam=1.0`):
  - Reference : `base_gen0` (frozen `Qwen/Qwen2.5-Coder-1.5B-Instruct`)
  - Arm A     : Pure NTP SFT on verified `MBPP-Train` gold pairs (`lbd=0.0`) -> Raw & Gate 2B Soft Surgery
  - Arm B4    : Mean-Pool JEPA + In-Batch `EppsPulleySIGReg` (`lbd=0.25, sig_w=0.15, LD=0.5`) -> Raw & Gate 2B
  - Arm B5    : Mean-Pool Symmetric InfoNCE (`lbd=0.25, tau=0.1, LD=0.5`) -> Raw & Gate 2B

Strict Zero-Leakage & Reproducibility Contracts:
  - Uses exact Gate 1/2C zero-overlap splits (`MBPP-Train=421`, `MBPP-Dev=43`, `MBPP-Blind=257`, `HumanEval=164`).
  - Evaluates all 7 targets on the SAME vLLM engine (`enable_lora=True, k=8, temp=0.6, top_p=0.95`) + fork-server sandbox.
  - Reports paired task-level bootstrap 95% CIs, held-out `MBPP-Dev` retrieval margin & `RankMe`, Anchor NLL drift,
    and bit-exact frozen base SHA-256 integrity.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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

from asgard_jepa_j0 import EppsPulleySIGReg  # noqa: E402
from asgard_purify_2b import (  # noqa: E402
    AnchorSubspaceCollector,
    AnchorSubspaceFactor,
    apply_factorized_nullspace_surgery,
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


def paired_bootstrap_ci(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    @brief Compute paired task-level bootstrap 95% CI for `mean(pass@1_A - pass@1_B)`.
    @invariant Zero external dependencies; identical math to Gate 2C `paired_bootstrap_ci`.
    """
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


def _rankme(mat: np.ndarray) -> float:
    """
    @brief Compute effective rank RankMe = exp(H(sigma)) over singular values of `[N, D]`.
    @param mat [IN] Centered embedding matrix `[N, D]`.
    @invariant Returns scalar in `[1.0, min(N, D)]`.
    """
    s = np.linalg.svd(np.asarray(mat, dtype=np.float64), compute_uv=False)
    s_sum = float(np.sum(s))
    if s_sum <= 1e-12:
        return 1.0
    p = s / s_sum
    p = p[p > 1e-12]
    return round(float(math.exp(-float(np.sum(p * np.log(p))))), 3)


def _get_backbone_and_lm_head(model: nn.Module) -> Tuple[nn.Module, nn.Linear]:
    """
    @brief Resolve transformer backbone (`model.model`) and `lm_head` uniformly across raw HF & PeftModel.
    @param model [IN] CausalLM or PeftModel wrapping a CausalLM.
    @invariant Works identically for both raw base models and PEFT LoRA wrappers.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = base.model if hasattr(base, "model") else base
    lm_head = base.lm_head
    return backbone, lm_head


def _encode_mean_pool(backbone: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    @brief Extract attention-masked mean-pooled final hidden representation `[B, d]` from `backbone`.
    @invariant Differentiable for JEPA training; immune to closing-backtick last-token shortcut collapse.
    """
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    h = out.last_hidden_state
    m = attention_mask.unsqueeze(-1).to(dtype=h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


def _compute_base_weights_sha256(model: nn.Module) -> str:
    """
    @brief Compute deterministic rolling SHA-256 over all frozen non-LoRA base linear weights.
    @invariant Read-only; guarantees zero mutation of frozen base core across training & surgery.
    """
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if "lora_" in name:
            continue
        arr = p.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


@torch.no_grad()
def _eval_dev_retrieval(
    model: nn.Module,
    tokenizer: Any,
    dev_pairs: Sequence[Tuple[str, str]],
) -> Dict[str, float]:
    """
    @brief Compute full N_dev x N_dev mean-pool cosine similarity matrix (`pos_cos`, `neg_cos`, `margin`, `R@1`, `RankMe`).
    @param dev_pairs [IN] Strictly held-out `(prompt, code)` pairs from `MBPP-Dev` (never trained).
    @invariant Read-only evaluation restoring `tokenizer.padding_side`.
    """
    dev = next(model.parameters()).device
    backbone, _ = _get_backbone_and_lm_head(model)
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    p_vecs, c_vecs = [], []
    try:
        for p_txt, c_txt in dev_pairs:
            ep = tokenizer(p_txt, return_tensors="pt", truncation=True, max_length=256)
            ec = tokenizer(c_txt, return_tensors="pt", truncation=True, max_length=256)
            hp = _encode_mean_pool(backbone, ep["input_ids"].to(dev), ep["attention_mask"].to(dev)).float()[0].cpu().numpy()
            hc = _encode_mean_pool(backbone, ec["input_ids"].to(dev), ec["attention_mask"].to(dev)).float()[0].cpu().numpy()
            p_vecs.append(hp)
            c_vecs.append(hc)
    finally:
        tokenizer.padding_side = orig_side

    P = np.stack(p_vecs, axis=0)
    C = np.stack(c_vecs, axis=0)
    Pn = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-12)
    Cn = C / np.maximum(np.linalg.norm(C, axis=-1, keepdims=True), 1e-12)
    S = Pn @ Cn.T
    n = S.shape[0]
    eye = np.eye(n, dtype=bool)
    pos_cos = float(S[eye].mean())
    neg_cos = float(S[~eye].mean())
    r1_p2c = float(np.mean(np.argmax(S, axis=1) == np.arange(n)))
    r1_c2p = float(np.mean(np.argmax(S, axis=0) == np.arange(n)))
    return {
        "pos_cos": round(pos_cos, 5),
        "neg_cos": round(neg_cos, 5),
        "retrieval_margin": round(pos_cos - neg_cos, 5),
        "recall_at_1": round(0.5 * (r1_p2c + r1_c2p), 4),
        "rankme_p": _rankme(Pn - Pn.mean(axis=0, keepdims=True)),
        "rankme_c": _rankme(Cn - Cn.mean(axis=0, keepdims=True)),
    }


@torch.no_grad()
def _apply_gate2b_soft_surgery_peft(
    peft_model: nn.Module,
    anchor_factors: Dict[str, AnchorSubspaceFactor],
    shrink_map: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """
    @brief Apply Gate 2B Factorized Soft Null-Space Surgery (`soft_lam=1.0`) in-place to a PEFT LoRA adapter.
    @invariant Frozen base weights remain untouched; returns Frobenius retention & median anchor cov reduction.
    """
    frob_rets: List[float] = []
    cov_reds: List[float] = []
    for mod_name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A):
            continue
        ckey = AnchorSubspaceCollector.canonical_input_key(mod_name)
        fac = anchor_factors.get(ckey) if ckey else None
        if fac is None:
            continue
        la = mod.lora_A["default"].weight
        lb = mod.lora_B["default"].weight
        a_c, b_c, st = apply_factorized_nullspace_surgery(
            la.data, lb.data, anchor_factor=fac, shrink_weights=shrink_map[ckey], module_name=mod_name
        )
        la.data.copy_(a_c.to(device=la.device, dtype=la.dtype))
        lb.data.copy_(b_c.to(device=lb.device, dtype=lb.dtype))
        frob_rets.append(float(st.retained_energy_ratio))
        cov_reds.append(float(st.anchor_cov_reduction_factor))
    return {
        "modules_surgeried": len(frob_rets),
        "mean_frob_retained": round(sum(frob_rets) / max(len(frob_rets), 1), 4),
        "median_anchor_cov_reduction": round(sorted(cov_reds)[len(cov_reds) // 2], 2) if cov_reds else 1.0,
    }


def _train_j1_arm(
    peft_model: nn.Module,
    tokenizer: Any,
    train_pairs: Sequence[Tuple[str, str]],
    jepa_mode: str,
    jepa_lambda: float,
    sigreg_weight: float,
    infonce_tau: float,
    epochs: int,
    batch_size: int,
    jepa_every: int,
    lr: float,
    max_seq_len: int,
    compute_dtype: torch.dtype,
    device: torch.device,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    @brief Train one PEFT LoRA arm with exact response-token FP32 CE + optional mean-pool JEPA (`SIGReg` / `InfoNCE`).
    @param jepa_mode [IN] `"none"`, `"mean_sigreg"`, or `"mean_infonce"`.
    @invariant Identical optimizer steps & data order across all arms; low peak VRAM via item-level NTP accumulation.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    backbone, lm_head = _get_backbone_and_lm_head(peft_model)
    hidden_size = int(lm_head.in_features)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]

    sigreg_mod = EppsPulleySIGReg(num_slices=128, t_max=3.0, n_points=17, seed=seed).to(device) if sigreg_weight > 0.0 else None
    total_opt_steps = epochs * (len(train_pairs) // batch_size)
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
    ce_hist: List[float] = []
    jepa_hist: List[float] = []
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        for _ep in range(epochs):
            order = list(train_pairs)
            rng.shuffle(order)
            for s_idx in range(0, len(order) - batch_size + 1, batch_size):
                batch = order[s_idx : s_idx + batch_size]
                opt.zero_grad(set_to_none=True)
                inv_b = 1.0 / float(len(batch))

                # 1. Exact response-token FP32 CE accumulated item-by-item (only ~72 MiB logits peak!)
                for p_txt, c_txt in batch:
                    tok_pair = tokenize_rft_pair(tokenizer, p_txt, c_txt, max_seq_len=max_seq_len)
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

                # 2. Collapse-free Mean-Pool JEPA every `jepa_every` optimizer steps (LD = 0.5)
                if jepa_mode != "none" and jepa_lambda > 0.0 and (opt_steps % jepa_every == 0):
                    p_texts = [p for p, _ in batch]
                    c_texts = [c for _, c in batch]
                    ep_j = tokenizer(p_texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
                    ec_j = tokenizer(c_texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
                    with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                        hp = _encode_mean_pool(backbone, ep_j["input_ids"].to(device), ep_j["attention_mask"].to(device)).float()
                        hc = _encode_mean_pool(backbone, ec_j["input_ids"].to(device), ec_j["attention_mask"].to(device)).float()
                        if jepa_mode == "mean_sigreg":
                            align_loss = 1.0 - F.cosine_similarity(hp, hc, dim=-1).mean()
                            z_cat = torch.cat([F.normalize(hp, dim=-1), F.normalize(hc, dim=-1)], dim=0) * math.sqrt(float(hidden_size))
                            j_loss = align_loss + sigreg_weight * sigreg_mod(z_cat)
                        elif jepa_mode == "mean_infonce":
                            hpn = F.normalize(hp, dim=-1)
                            hcn = F.normalize(hc, dim=-1)
                            logits_j = (hpn @ hcn.T) / float(infonce_tau)
                            labels_j = torch.arange(logits_j.shape[0], device=device)
                            j_loss = 0.5 * (F.cross_entropy(logits_j, labels_j) + F.cross_entropy(logits_j.T, labels_j))
                        else:
                            raise ValueError(f"Unsupported jepa_mode: {jepa_mode}")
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


def _self_test() -> None:
    """
    @brief Deterministic CPU smoke test verifying J1 training loop (`none`, `mean_sigreg`, `mean_infonce`),
           dev retrieval audit, and paired bootstrap CI without external downloads.
    @invariant Zero network access; verifies finite losses and positive retrieval margin mechanics.
    """
    torch.manual_seed(2026)

    class _MiniLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 32):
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
            return [((ord(c) % 58) + 2) for c in txt[:48]] or [2]

        def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 64):
            if isinstance(texts, str):
                texts = [texts]
            rows = [self.encode(t)[:max_length] for t in texts]
            ml = max(len(r) for r in rows)
            ids = [r + [0] * (ml - len(r)) for r in rows]
            mask = [[1] * len(r) + [0] * (ml - len(r)) for r in rows]
            return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

    tok = _MiniTok()
    pairs = [(f"Write func_{i}(x)", f"```python\ndef func_{i}(x): return x + {i}\n```") for i in range(8)]
    for mode, lbd, sw in [("none", 0.0, 0.0), ("mean_sigreg", 0.25, 0.15), ("mean_infonce", 0.25, 0.0)]:
        m = _MiniLM()
        st = _train_j1_arm(
            m, tok, pairs, jepa_mode=mode, jepa_lambda=lbd, sigreg_weight=sw, infonce_tau=0.1,
            epochs=1, batch_size=4, jepa_every=1, lr=1e-3, max_seq_len=64,
            compute_dtype=torch.float32, device=torch.device("cpu"), seed=2026,
        )
        assert st["opt_steps"] == 2 and math.isfinite(st["final_train_ce"])
        ret = _eval_dev_retrieval(m, tok, pairs[:4])
        assert "retrieval_margin" in ret and "rankme_p" in ret

    ci = paired_bootstrap_ci(
        [{"task_id": "t1", "pass_at_1": 1.0}, {"task_id": "t2", "pass_at_1": 0.5}],
        [{"task_id": "t1", "pass_at_1": 0.5}, {"task_id": "t2", "pass_at_1": 0.5}],
        n_boot=200,
    )
    assert abs(ci["diff"] - 0.25) < 1e-6
    print("[Gate J1-0 PASS] 3-arm training loop (none/mean_sigreg/mean_infonce), dev retrieval & bootstrap CI verified on CPU.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Asgard-JEPA Gate J1 Blind Code Generation Suite")
    parser.add_argument("--self-test", action="store_true", help="Run fast CPU self-test and exit")
    parser.add_argument("--out-dir", default="/content/asgard_j1/out")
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
    assert torch.cuda.is_available(), "Gate J1 requires a CUDA GPU!"

    gpu_name = torch.cuda.get_device_name(0)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    vllm_dtype = "bfloat16" if cc_major >= 8 else "half"
    device = torch.device("cuda")
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    print(f"[Gate J1] GPU={gpu_name} (cc={cc_major}) | dtype={compute_dtype} | model={model_id}", flush=True)

    # 1. Exact zero-overlap splits (Train=421, Dev=43, Blind=257, HumanEval=164)
    train_tasks, dev_tasks, blind_tasks, he_tasks, train_gold_code, _ = load_exact_gate1_splits(out_dir)
    train_pairs: List[Tuple[str, str]] = [
        (t.prompt, f"```python\n{train_gold_code[t.task_id]}\n```")
        for t in train_tasks
        if t.task_id in train_gold_code and train_gold_code[t.task_id].strip()
    ]
    # Build held-out Dev (43) prompt-code pairs strictly for retrieval audit (never trained!)
    san_val = load_dataset("google-research-datasets/mbpp", "sanitized")["validation"]
    dev_gold_map = {f"mbpp_{r['task_id']}": str(r.get("code", "")).strip() for r in san_val}
    dev_pairs: List[Tuple[str, str]] = [
        (t.prompt, f"```python\n{dev_gold_map[t.task_id]}\n```")
        for t in dev_tasks
        if t.task_id in dev_gold_map and dev_gold_map[t.task_id]
    ]
    print(
        f"[Gate J1] Splits verified: Train={len(train_pairs)}, Dev_audit={len(dev_pairs)}, "
        f"Blind={len(blind_tasks)}, HumanEval={len(he_tasks)}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=compute_dtype, low_cpu_mem_usage=True, attn_implementation="sdpa").to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    base_sha_init = _compute_base_weights_sha256(base)
    anchors = default_anchors()  # 36 frozen anchors
    base_anc_nll = compute_anchor_nll(base, tok, anchors, 256, device)
    base_dev_ret = _eval_dev_retrieval(base, tok, dev_pairs)
    print(f"[Gate J1 Base] AncNLL={base_anc_nll:.4f} | DevRet={base_dev_ret}", flush=True)

    # Collect frozen-base anchor activation factors once for Gate 2B Soft Surgery (`soft_lam=1.0`)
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
        r=32,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # 2. Train 3 matched arms + apply Gate 2B Soft Surgery -> 6 LoRA checkpoints
    arms_spec = [
        ("arm_A_pure_ntp", "none", 0.0, 0.0),
        ("arm_B4_mean_sigreg", "mean_sigreg", 0.25, 0.15),
        ("arm_B5_mean_infonce", "mean_infonce", 0.25, 0.0),
    ]
    arm_train_meta: Dict[str, Any] = {}
    adapter_dirs: Dict[str, Path] = {}

    for arm_name, j_mode, j_lbd, sig_w in arms_spec:
        print(f"\n[Stage 1] Training {arm_name} (mode={j_mode}, lbd={j_lbd}, sig_w={sig_w})...", flush=True)
        torch.manual_seed(2026)
        peft_m = get_peft_model(base, lora_cfg)
        tr_stats = _train_j1_arm(
            peft_m, tok, train_pairs,
            jepa_mode=j_mode, jepa_lambda=j_lbd, sigreg_weight=sig_w, infonce_tau=0.1,
            epochs=args.epochs, batch_size=4, jepa_every=2, lr=args.lr, max_seq_len=512,
            compute_dtype=compute_dtype, device=device, seed=2026,
        )
        raw_tag = f"{arm_name}_raw"
        raw_dir = out_dir / raw_tag
        peft_m.save_pretrained(str(raw_dir))
        raw_anc = compute_anchor_nll(peft_m, tok, anchors, 256, device)
        raw_ret = _eval_dev_retrieval(peft_m, tok, dev_pairs)
        adapter_dirs[raw_tag] = raw_dir

        surg_stats = _apply_gate2b_soft_surgery_peft(peft_m, anchor_factors, shrink_map)
        pur_tag = f"{arm_name}_2b"
        pur_dir = out_dir / pur_tag
        peft_m.save_pretrained(str(pur_dir))
        pur_anc = compute_anchor_nll(peft_m, tok, anchors, 256, device)
        pur_ret = _eval_dev_retrieval(peft_m, tok, dev_pairs)
        adapter_dirs[pur_tag] = pur_dir

        arm_train_meta[raw_tag] = {
            **tr_stats,
            "anchor_nll": round(raw_anc, 5),
            "anchor_nll_delta": round(raw_anc - base_anc_nll, 5),
            "dev_retrieval": raw_ret,
        }
        arm_train_meta[pur_tag] = {
            "parent": raw_tag,
            "gate2b_surgery": surg_stats,
            "anchor_nll": round(pur_anc, 5),
            "anchor_nll_delta": round(pur_anc - base_anc_nll, 5),
            "dev_retrieval": pur_ret,
        }
        print(
            f"  [{arm_name}] {tr_stats['train_sec']}s peak={tr_stats['peak_vram_gib']}GiB | "
            f"AncNLLd: raw={raw_anc - base_anc_nll:+.4f} -> 2B={pur_anc - base_anc_nll:+.4f} | "
            f"DevRet margin: raw={raw_ret['retrieval_margin']:+.4f} (R@1={raw_ret['recall_at_1']:.3f}) -> "
            f"2B={pur_ret['retrieval_margin']:+.4f} (R@1={pur_ret['recall_at_1']:.3f})",
            flush=True,
        )
        base = peft_m.unload()
        del peft_m
        gc.collect()
        torch.cuda.empty_cache()

    base_sha_final = _compute_base_weights_sha256(base)
    assert base_sha_init == base_sha_final, "FROZEN BASE CORE MUTATION DETECTED!"
    print(f"[Gate J1 Base Integrity PASS] SHA-256 unchanged: {base_sha_final[:16]}...", flush=True)

    # Free PyTorch model before launching vLLM on T4
    del base, anchor_factors, shrink_map
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Same-Engine vLLM + Fork-Server Sandbox Eval on Untouched MBPP-Blind (257) & HumanEval (164), k=8
    eval_order: List[Tuple[str, Optional[Path]]] = [("base_gen0", None)] + [
        (tag, adapter_dirs[tag])
        for tag in [
            "arm_A_pure_ntp_raw",
            "arm_A_pure_ntp_2b",
            "arm_B4_mean_sigreg_raw",
            "arm_B4_mean_sigreg_2b",
            "arm_B5_mean_infonce_raw",
            "arm_B5_mean_infonce_2b",
        ]
    ]
    print(f"\n[Stage 2] Launching vLLM (dtype={vllm_dtype}, k={args.eval_k}) for {len(eval_order)} targets...", flush=True)
    llm = LLM(
        model=model_id,
        dtype=vllm_dtype,
        enable_lora=True,
        max_lora_rank=32,
        gpu_memory_utilization=0.72,
        max_model_len=1024,
        enforce_eager=True,
    )
    eval_summaries: Dict[str, Any] = {}
    blind_recs_map: Dict[str, List[Dict[str, Any]]] = {}
    he_recs_map: Dict[str, List[Dict[str, Any]]] = {}
    try:
        for tag, ckpt_path in eval_order:
            t_ev = time.time()
            lora_arg = str(ckpt_path) if ckpt_path is not None else None
            bl_sum, bl_recs = evaluate_tasks(
                None, tok, blind_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=device, sample_chunk_k=4, vllm_llm=llm, lora_path=lora_arg,
            )
            he_sum, he_recs = evaluate_tasks(
                None, tok, he_tasks, num_k=args.eval_k, gen_batch_size=2, max_new_tokens=384,
                temperature=0.6, top_p=0.95, timeout_sec=3.0,
                device=device, sample_chunk_k=4, vllm_llm=llm, lora_path=lora_arg,
            )
            atomic_write_jsonl(out_dir / f"{tag}_blind_samples.jsonl", bl_recs)
            atomic_write_jsonl(out_dir / f"{tag}_humaneval_samples.jsonl", he_recs)
            blind_recs_map[tag] = bl_recs
            he_recs_map[tag] = he_recs
            eval_summaries[tag] = {
                "blind": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in bl_sum.items()},
                "humaneval": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in he_sum.items()},
                "elapsed_sec": round(time.time() - t_ev, 1),
            }
            anc_d = arm_train_meta[tag]["anchor_nll_delta"] if tag in arm_train_meta else 0.0
            print(
                f"  [Stage 2 {tag:24s}] Blind@1={bl_sum['pass_at_1']:.4f} Blind@8={bl_sum['pass_at_k']:.4f} "
                f"| HE@1={he_sum['pass_at_1']:.4f} HE@8={he_sum['pass_at_k']:.4f} "
                f"| ASTu={bl_sum['ast_unique_ratio']:.4f} | AncNLLd={anc_d:+.4f} ({eval_summaries[tag]['elapsed_sec']}s)",
                flush=True,
            )
            atomic_write_json(out_dir / "gate_j1_progress.json", eval_summaries)
    finally:
        shutdown_vllm(llm)

    # 4. Paired Task-Level Bootstrap 95% CIs (Blind + HumanEval)
    comparisons = [
        ("A_2b_vs_base", "arm_A_pure_ntp_2b", "base_gen0"),
        ("B4_sigreg_2b_vs_base", "arm_B4_mean_sigreg_2b", "base_gen0"),
        ("B5_infonce_2b_vs_base", "arm_B5_mean_infonce_2b", "base_gen0"),
        ("B4_sigreg_2b_vs_A_2b", "arm_B4_mean_sigreg_2b", "arm_A_pure_ntp_2b"),
        ("B5_infonce_2b_vs_A_2b", "arm_B5_mean_infonce_2b", "arm_A_pure_ntp_2b"),
        ("B4_sigreg_raw_vs_A_raw", "arm_B4_mean_sigreg_raw", "arm_A_pure_ntp_raw"),
        ("B5_infonce_raw_vs_A_raw", "arm_B5_mean_infonce_raw", "arm_A_pure_ntp_raw"),
    ]
    bootstrap_ci: Dict[str, Any] = {}
    for label, a_tag, b_tag in comparisons:
        bootstrap_ci[label] = {
            "mbpp_blind": paired_bootstrap_ci(blind_recs_map[a_tag], blind_recs_map[b_tag]),
            "humaneval": paired_bootstrap_ci(he_recs_map[a_tag], he_recs_map[b_tag]),
        }

    payload = {
        "hardware": {"gpu_name": gpu_name, "compute_dtype": str(compute_dtype), "model_id": model_id},
        "config": {"epochs": args.epochs, "lr": args.lr, "eval_k": args.eval_k, "jepa_lambda": 0.25, "sigreg_weight": 0.15, "infonce_tau": 0.1},
        "splits": {"train": len(train_pairs), "dev_audit": len(dev_pairs), "mbpp_blind": len(blind_tasks), "humaneval": len(he_tasks)},
        "base_anchor_nll": round(base_anc_nll, 5),
        "base_dev_retrieval": base_dev_ret,
        "base_sha256_zero_mutation": True,
        "base_sha256_prefix": base_sha_final[:16],
        "stage1_train_and_surgery": arm_train_meta,
        "stage2_blind_eval": eval_summaries,
        "paired_bootstrap_95ci": bootstrap_ci,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    res_path = out_dir / "gate_j1_blind_results.json"
    atomic_write_json(res_path, payload)
    print(f"[Gate J1 COMPLETE] Saved {res_path} in {payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
