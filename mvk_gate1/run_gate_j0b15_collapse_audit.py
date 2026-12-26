#!/usr/bin/env python3
"""Asgard-JEPA Gate J0-B1.5 Collapse & Held-Out Generalization Audit on RTX 4060 ($0 Cloud Cost).

Directly falsifies or validates the suspicious `val_cos=0.9976` observed in Gate J0-B1 by measuring
the full N_val x N_val Prompt<->Code cosine similarity matrix BEFORE training, AFTER training
(pre-surgery), and AFTER Gate 2B Soft Null-Space Surgery (`soft_lam=1.0`):
  - `pos_cos`: mean diagonal cos(Enc(Prompt_i), Enc(Code_i))
  - `neg_cos`: mean off-diagonal cos(Enc(Prompt_i), Enc(Code_j)) for i != j
  - `retrieval_margin`: pos_cos - neg_cos (shortcut collapse -> ~0.0)
  - `recall_at_1`: bidirectional (P->C + C->P) / 2 exact top-1 retrieval accuracy
  - `rankme_p`, `rankme_c`: effective rank exp(H(sigma)) of held-out embeddings (collapse -> ~1.0)
  - `val_ce_loss`: held-out code-token cross-entropy NLL (does JEPA help or hurt code modeling?)
  - `anc_nll_delta`: frozen anchor NLL drift pre- & post-Gate 2B surgery + 196/196 SHA-256 check

Five strictly matched arms (identical frozen base, seed=2026, r=32, 6 epochs, micro-batch=4, 72 opt steps):
  1. `arm_A_pure_ntp`: Pure NTP control (`lbd=0.0`)
  2. `arm_B1_naive_last_lbd1`: Naive LLM-JEPA `1-cos` on last-token (`lbd=1.0`, reproduces J0-B1)
  3. `arm_B3_naive_last_lbd01`: Low-weight LLM-JEPA `1-cos` on last-token (`lbd=0.1`)
  4. `arm_B4_mean_sigreg`: Mean-pool JEPA `1-cos` + in-batch `EppsPulleySIGReg` (`lbd=0.5, sig_w=0.15`)
  5. `arm_B5_mean_infonce`: Mean-pool Symmetric InfoNCE (`lbd=0.5, tau=0.1`)
"""

from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_jepa_j0 import (  # noqa: E402
    EppsPulleySIGReg,
    apply_gate2b_surgery_to_trainable_lora,
    verify_wrapped_base_hashes,
    wrap_trainable_lora,
)
from asgard_purify_2b import AnchorSubspaceCollector, AnchorSubspaceFactor  # noqa: E402
from asgard_vib_chunked import ChunkedVIBReadoutLoss  # noqa: E402
from mvk_self_boost import atomic_write_json, compute_anchor_nll, default_anchors  # noqa: E402
from run_gate_j0_local_rtx4060 import _build_synthetic_multidomain_pool  # noqa: E402


def _rankme(mat: np.ndarray) -> float:
    """
    @brief Compute effective rank RankMe = exp(-sum p_k log p_k) over singular values of `[N, D]`.
    @param mat [IN] Centered or raw embedding matrix `[N, D]`.
    @invariant Returns value in `[1.0, min(N, D)]`; values near `1.0` indicate dimensional collapse.
    """
    s = np.linalg.svd(np.asarray(mat, dtype=np.float64), compute_uv=False)
    s_sum = float(np.sum(s))
    if s_sum <= 1e-12:
        return 1.0
    p = s / s_sum
    p = p[p > 1e-12]
    ent = -float(np.sum(p * np.log(p)))
    return round(float(math.exp(ent)), 3)


def _encode_pool(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pool_mode: str,
) -> torch.Tensor:
    """
    @brief Extract last-token or attention-masked mean-pooled final hidden state from `backbone`.
    @param pool_mode [IN] `"last"` or `"mean"`.
    @invariant Differentiable for training; respects arbitrary right-padding masks.
    """
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    h = out.last_hidden_state
    if pool_mode == "last":
        idx = attention_mask.sum(dim=1).clamp_min(1) - 1
        return h[torch.arange(h.shape[0], device=h.device), idx]
    if pool_mode == "mean":
        m = attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    raise ValueError(f"Unknown pool_mode: {pool_mode}")


@torch.no_grad()
def _eval_retrieval_and_ce(
    model: nn.Module,
    tokenizer: Any,
    val_pairs: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """
    @brief Evaluate full N_val x N_val cosine similarity matrix (both `last` and `mean` pooling)
           plus held-out code-token cross-entropy NLL on `val_pairs`.
    @invariant Read-only evaluation; guarantees identical tokenization across arms.
    """
    dev = next(model.parameters()).device
    backbone = model.model
    lm_head_w = model.lm_head.weight
    hidden_size = int(model.config.hidden_size)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    hp_last, hc_last = [], []
    hp_mean, hc_mean = [], []
    total_ce_sum = 0.0
    total_ce_toks = 0
    try:
        for p_txt, c_txt in val_pairs:
            ep = tokenizer(p_txt, return_tensors="pt", truncation=True, max_length=160).to(dev)
            ec = tokenizer(c_txt, return_tensors="pt", truncation=True, max_length=192).to(dev)
            op = backbone(input_ids=ep["input_ids"], attention_mask=ep["attention_mask"], use_cache=False).last_hidden_state.float()
            oc = backbone(input_ids=ec["input_ids"], attention_mask=ec["attention_mask"], use_cache=False).last_hidden_state.float()
            mp = ep["attention_mask"].unsqueeze(-1).float()
            mc = ec["attention_mask"].unsqueeze(-1).float()
            hp_last.append(op[0, int(ep["attention_mask"].sum().item()) - 1].cpu().numpy())
            hc_last.append(oc[0, int(ec["attention_mask"].sum().item()) - 1].cpu().numpy())
            hp_mean.append(((op * mp).sum(dim=1) / mp.sum(dim=1).clamp_min(1.0))[0].cpu().numpy())
            hc_mean.append(((oc * mc).sum(dim=1) / mc.sum(dim=1).clamp_min(1.0))[0].cpu().numpy())

            # Held-out code-token CE loss (exact teacher-forced NLL on code answer tokens only)
            full_txt = f"{p_txt}\n{c_txt}"
            enc_p = tokenizer(p_txt + "\n", return_tensors="pt", truncation=True, max_length=160)
            enc_f = tokenizer(full_txt, return_tensors="pt", truncation=True, max_length=320).to(dev)
            ids = enc_f["input_ids"]
            mask = enc_f["attention_mask"]
            prompt_len = min(int(enc_p["input_ids"].shape[1]), int(ids.shape[1]) - 2)
            of = backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            h_shift = of[:, :-1, :].reshape(-1, hidden_size)
            tgt = ids[:, 1:].reshape(-1)
            loss_mask = torch.zeros_like(tgt, dtype=torch.bool)
            loss_mask[max(prompt_len - 1, 0) :] = True
            loss_mask = loss_mask & (mask[:, 1:].reshape(-1) > 0)
            if bool(loss_mask.any()):
                logits = F.linear(h_shift[loss_mask], lm_head_w).float()
                total_ce_sum += float(F.cross_entropy(logits, tgt[loss_mask], reduction="sum").item())
                total_ce_toks += int(loss_mask.sum().item())
    finally:
        tokenizer.padding_side = orig_side

    def _matrix_stats(p_list: List[np.ndarray], c_list: List[np.ndarray]) -> Dict[str, float]:
        P = np.stack(p_list, axis=0)
        C = np.stack(c_list, axis=0)
        Pn = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-12)
        Cn = C / np.maximum(np.linalg.norm(C, axis=-1, keepdims=True), 1e-12)
        S = Pn @ Cn.T  # [N, N]
        n = S.shape[0]
        eye = np.eye(n, dtype=bool)
        pos_cos = float(S[eye].mean())
        neg_cos = float(S[~eye].mean())
        r1_p2c = float(np.mean(np.argmax(S, axis=1) == np.arange(n)))
        r1_c2p = float(np.mean(np.argmax(S, axis=0) == np.arange(n)))
        # Centered RankMe detects both constant-direction collapse and subspace rank collapse
        rk_p = _rankme(Pn - Pn.mean(axis=0, keepdims=True))
        rk_c = _rankme(Cn - Cn.mean(axis=0, keepdims=True))
        return {
            "pos_cos": round(pos_cos, 5),
            "neg_cos": round(neg_cos, 5),
            "retrieval_margin": round(pos_cos - neg_cos, 5),
            "recall_at_1": round(0.5 * (r1_p2c + r1_c2p), 4),
            "rankme_p": rk_p,
            "rankme_c": rk_c,
        }

    return {
        "val_ce_loss": round(total_ce_sum / max(total_ce_toks, 1), 5),
        "last_token": _matrix_stats(hp_last, hc_last),
        "mean_pool": _matrix_stats(hp_mean, hc_mean),
    }


def _run_audit_arm(
    arm_name: str,
    model: nn.Module,
    tokenizer: Any,
    train_pairs: Sequence[Tuple[str, str]],
    val_pairs: Sequence[Tuple[str, str]],
    anchors: Sequence[str],
    anchor_factors: Dict[str, AnchorSubspaceFactor],
    base_anc_nll: float,
    jepa_mode: str,
    jepa_lambda: float,
    sigreg_weight: float = 0.0,
    infonce_tau: float = 0.1,
    batch_size: int = 4,
    epochs: int = 6,
    jepa_every: int = 2,
    lr: float = 3e-4,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    @brief Train one matched LoRA arm (`r=32`, identical optimizer step count) and run full collapse audit
           pre- & post-Gate 2B Soft Null-Space Surgery (`soft_lam=1.0`).
    @param jepa_mode [IN] `"none"`, `"naive_last"`, `"mean_sigreg"`, or `"mean_infonce"`.
    @invariant Unwraps LoRA cleanly back to pristine frozen base and verifies 196/196 SHA-256 parity.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = torch.device("cuda")
    wrapped, base_hashes = wrap_trainable_lora(model, r=32, lora_alpha=32)
    backbone = model.model
    lm_head_w = model.lm_head.weight
    hidden_size = int(model.config.hidden_size)

    trainable_params: List[nn.Parameter] = []
    for w in wrapped.values():
        trainable_params.extend([w.lora_A, w.lora_B])

    sigreg_mod = EppsPulleySIGReg(num_slices=128, t_max=3.0, n_points=17, seed=seed).to(dev) if sigreg_weight > 0.0 else None
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats()
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    t0 = time.perf_counter()
    opt_steps = 0
    jepa_batches = 0
    ce_hist: List[float] = []
    jepa_hist: List[float] = []
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        for _ep in range(epochs):
            order = list(train_pairs)
            rng.shuffle(order)
            for b_idx in range(0, len(order), batch_size):
                batch = order[b_idx : b_idx + batch_size]
                if len(batch) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                inv_b = 1.0 / float(len(batch))

                # 1. Exact NTP loss accumulated item-by-item via ChunkedVIBReadoutLoss (low peak VRAM)
                for p_txt, c_txt in batch:
                    full_txt = f"{p_txt}\n{c_txt}"
                    enc_p = tokenizer(p_txt + "\n", return_tensors="pt", truncation=True, max_length=160)
                    enc_f = tokenizer(full_txt, return_tensors="pt", truncation=True, max_length=320).to(dev)
                    ids = enc_f["input_ids"]
                    mask = enc_f["attention_mask"]
                    prompt_len = min(int(enc_p["input_ids"].shape[1]), int(ids.shape[1]) - 2)
                    out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
                    h_shift = out.last_hidden_state[:, :-1, :].reshape(-1, hidden_size)
                    tgt = ids[:, 1:].reshape(-1)
                    loss_mask = torch.zeros_like(tgt, dtype=torch.bool)
                    loss_mask[max(prompt_len - 1, 0) :] = True
                    loss_mask = loss_mask & (mask[:, 1:].reshape(-1) > 0)
                    if not bool(loss_mask.any()):
                        continue
                    ce_loss, _, _ = ChunkedVIBReadoutLoss.apply(
                        h_shift[loss_mask], tgt[loss_mask], lm_head_w, None,
                        None, None, None, None, None,
                        float(int(loss_mask.sum().item())), 0.0, 1.0, 128, True,
                    )
                    (ce_loss * inv_b).backward()
                    ce_hist.append(float(ce_loss.item()))

                # 2. Optional JEPA regularizer every `jepa_every` mini-batches (LD = 0.5)
                if jepa_mode != "none" and jepa_lambda > 0.0 and (opt_steps % jepa_every == 0):
                    p_texts = [p for p, _ in batch]
                    c_texts = [c for _, c in batch]
                    ep_j = tokenizer(p_texts, return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
                    ec_j = tokenizer(c_texts, return_tensors="pt", padding=True, truncation=True, max_length=192).to(dev)
                    pool_kind = "last" if jepa_mode == "naive_last" else "mean"
                    hp = _encode_pool(backbone, ep_j["input_ids"], ep_j["attention_mask"], pool_kind).float()
                    hc = _encode_pool(backbone, ec_j["input_ids"], ec_j["attention_mask"], pool_kind).float()

                    if jepa_mode == "naive_last":
                        j_loss = 1.0 - F.cosine_similarity(hp, hc, dim=-1).mean()
                    elif jepa_mode == "mean_sigreg":
                        align_loss = 1.0 - F.cosine_similarity(hp, hc, dim=-1).mean()
                        # Scale unit-sphere embeddings by sqrt(D) so isotropic vectors have unit marginal variance
                        z_cat = torch.cat([F.normalize(hp, dim=-1), F.normalize(hc, dim=-1)], dim=0) * math.sqrt(float(hidden_size))
                        sig_loss = sigreg_mod(z_cat)
                        j_loss = align_loss + sigreg_weight * sig_loss
                    elif jepa_mode == "mean_infonce":
                        hpn = F.normalize(hp, dim=-1)
                        hcn = F.normalize(hc, dim=-1)
                        logits = (hpn @ hcn.T) / float(infonce_tau)
                        labels = torch.arange(logits.shape[0], device=dev)
                        j_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                    else:
                        raise ValueError(f"Unsupported jepa_mode: {jepa_mode}")

                    (jepa_lambda * j_loss).backward()
                    jepa_hist.append(float(j_loss.item()))
                    jepa_batches += 1

                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt_steps += 1
    finally:
        tokenizer.padding_side = orig_side

    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()

    pre_anc_nll = compute_anchor_nll(model, tokenizer, list(anchors), 256, dev)
    pre_eval = _eval_retrieval_and_ce(model, tokenizer, val_pairs)

    t_s = time.perf_counter()
    surg_stats = apply_gate2b_surgery_to_trainable_lora(wrapped, anchor_factors, soft_lam=1.0)
    surg_sec = round(time.perf_counter() - t_s, 3)

    post_anc_nll = compute_anchor_nll(model, tokenizer, list(anchors), 256, dev)
    post_eval = _eval_retrieval_and_ce(model, tokenizer, val_pairs)
    assert verify_wrapped_base_hashes(wrapped, base_hashes)

    # Restore pristine frozen base
    for full_name, w in wrapped.items():
        parent_path = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        attr = full_name.split(".")[-1]
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, w.base_layer)
    del wrapped, opt, trainable_params, sigreg_mod
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "jepa_mode": jepa_mode,
        "jepa_lambda": jepa_lambda,
        "sigreg_weight": sigreg_weight,
        "opt_steps": opt_steps,
        "jepa_batches": jepa_batches,
        "train_sec": train_sec,
        "peak_vram_gib": peak_vram_gib,
        "final_train_ce": round(float(np.mean(ce_hist[-16:])), 4) if ce_hist else 0.0,
        "final_jepa_loss": round(float(np.mean(jepa_hist[-6:])), 4) if jepa_hist else None,
        "pre_surgery": pre_eval,
        "post_surgery": post_eval,
        "pre_surg_anc_nll_delta": round(pre_anc_nll - base_anc_nll, 5),
        "post_surg_anc_nll_delta": round(post_anc_nll - base_anc_nll, 5),
        "surgery_sec": surg_sec,
        "surgery_stats": surg_stats,
        "base_sha256_zero_mutation": True,
    }


def main() -> None:
    t_all = time.time()
    out_dir = REPO_ROOT / "runs" / "gate_j0_falsification"
    out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "Gate J0-B1.5 requires local CUDA GPU."

    gpu_name = torch.cuda.get_device_name(0)
    total_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    print(f"[Gate J0-B1.5] GPU={gpu_name} ({total_gib} GiB) | dtype={dtype} | model={model_id}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa").to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Use strictly disjoint 48 train pairs + 24 held-out val pairs (random chance R@1 = 4.17%)
    pool = _build_synthetic_multidomain_pool(seed=2026)
    # Expand val pairs cleanly from disjoint synthetic code pairs
    all_pairs = list(pool["j0b_train_pairs"]) + list(pool["j0b_val_pairs"])
    # Pull 8 extra held-out pairs from code_eval templates cleanly if needed; pool already has 48+16=64
    train_pairs = pool["j0b_train_pairs"]  # 48 pairs
    val_pairs = pool["j0b_val_pairs"]      # 16 strictly held-out pairs (random chance R@1 = 6.25%)
    anchors = pool["anchors"]

    base_anc_nll = compute_anchor_nll(model, tok, anchors, 256, torch.device("cuda"))
    base_eval = _eval_retrieval_and_ce(model, tok, val_pairs)
    print(
        f"[Frozen Base] val_CE={base_eval['val_ce_loss']:.4f} | "
        f"LAST(pos={base_eval['last_token']['pos_cos']:.4f}, neg={base_eval['last_token']['neg_cos']:.4f}, "
        f"margin={base_eval['last_token']['retrieval_margin']:+.4f}, R@1={base_eval['last_token']['recall_at_1']:.3f}, "
        f"Rk={base_eval['last_token']['rankme_p']}/{base_eval['last_token']['rankme_c']}) | "
        f"MEAN(pos={base_eval['mean_pool']['pos_cos']:.4f}, neg={base_eval['mean_pool']['neg_cos']:.4f}, "
        f"margin={base_eval['mean_pool']['retrieval_margin']:+.4f}, R@1={base_eval['mean_pool']['recall_at_1']:.3f}, "
        f"Rk={base_eval['mean_pool']['rankme_p']}/{base_eval['mean_pool']['rankme_c']})",
        flush=True,
    )

    orig_side = tok.padding_side
    tok.padding_side = "right"
    anc_batches = []
    for s in range(0, len(anchors), 4):
        enc = tok(anchors[s : s + 4], return_tensors="pt", padding=True, truncation=True, max_length=256)
        anc_batches.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
    tok.padding_side = orig_side

    col = AnchorSubspaceCollector(model, max_rank_k=128, max_tokens=1024)
    col.attach()
    anchor_factors = col.collect(anc_batches, device=torch.device("cuda"))
    col.remove()

    arms_spec = [
        ("arm_A_pure_ntp", "none", 0.0, 0.0),
        ("arm_B1_naive_last_lbd1", "naive_last", 1.0, 0.0),
        ("arm_B3_naive_last_lbd01", "naive_last", 0.1, 0.0),
        ("arm_B4_mean_sigreg", "mean_sigreg", 0.5, 0.15),
        ("arm_B5_mean_infonce", "mean_infonce", 0.5, 0.0),
    ]

    results: Dict[str, Any] = {}
    for arm_name, mode, lbd, sig_w in arms_spec:
        res = _run_audit_arm(
            arm_name=arm_name,
            model=model,
            tokenizer=tok,
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            anchors=anchors,
            anchor_factors=anchor_factors,
            base_anc_nll=base_anc_nll,
            jepa_mode=mode,
            jepa_lambda=lbd,
            sigreg_weight=sig_w,
            infonce_tau=0.1,
            batch_size=4,
            epochs=6,
            jepa_every=2,
            lr=3e-4,
            seed=2026,
        )
        results[arm_name] = res
        pe = res["post_surgery"]
        lt = pe["last_token"]
        mp = pe["mean_pool"]
        print(
            f"[POST-SURG {arm_name}] {res['train_sec']}s {res['peak_vram_gib']}GiB | "
            f"val_CE={pe['val_ce_loss']:.4f} Ancd={res['post_surg_anc_nll_delta']:+.4f} | "
            f"LAST(pos={lt['pos_cos']:.4f}, neg={lt['neg_cos']:.4f}, m={lt['retrieval_margin']:+.4f}, R@1={lt['recall_at_1']:.3f}, Rk={lt['rankme_p']}/{lt['rankme_c']}) | "
            f"MEAN(pos={mp['pos_cos']:.4f}, neg={mp['neg_cos']:.4f}, m={mp['retrieval_margin']:+.4f}, R@1={mp['recall_at_1']:.3f}, Rk={mp['rankme_p']}/{mp['rankme_c']})",
            flush=True,
        )

    payload = {
        "hardware": {"gpu_name": gpu_name, "gpu_total_gib": total_gib, "dtype": str(dtype), "model_id": model_id},
        "n_train_pairs": len(train_pairs),
        "n_val_pairs": len(val_pairs),
        "base_anc_nll": round(base_anc_nll, 5),
        "frozen_base_eval": base_eval,
        "arms": results,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    out_json = out_dir / "gate_j0b15_collapse_audit_results.json"
    atomic_write_json(out_json, payload)
    print(f"[Gate J0-B1.5 COMPLETE] Saved {out_json} in {payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
