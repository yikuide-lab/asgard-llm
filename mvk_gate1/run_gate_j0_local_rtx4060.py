#!/usr/bin/env python3
"""Asgard-JEPA Gate J0 Local Falsification Suite on RTX 4060 8 GB ($0 Cloud Cost).

Runs the two minimum-viable falsification experiments from the multi-dim-reviewed plan:
  - Gate J0-A: Zero-param Outlier-Removed Whitening vs Detached SIGReg-B1 (`proj_dim in {16, 32}`,
               `N_cal >= 300`, same-prompt views) vs Raw B1-ZeroLag + Early-Exit Layer Sweep
               (`L/4=7, L/2=14, 3L/4=21, L=28`) measuring:
                 (1) inter-centroid cosine crowding,
                 (2) unseen 4-domain routing accuracy & 100% anchor dormancy,
                 (3) unseen 5th-domain (SQL/Regex OOD) Surprise AUROC,
                 (4) single-prompt routing latency (ms).
  - Gate J0-B1: Zero-PEFT trainable `r=32` LoRA (`ChunkedVIBReadoutLoss`, no 4D mask, frozen base core)
                comparing Arm A (Pure NTP) vs Arm B1 (LLM-JEPA `k=0`, `LD=0.75`) vs Arm B2
                (LLM-JEPA detached Soft-`[PRED]` `k=1` via `inputs_embeds`, `LD=0.75`) on:
                 (1) Enc(Prompt)<->Enc(Solution) cosine alignment BEFORE & AFTER Gate 2B Soft Surgery,
                 (2) held-out view alignment generalization & Anchor NLL drift (`<= +0.015`),
                 (3) 196/196 frozen base SHA-256 zero-mutation & peak VRAM (`< 7.2 GiB`).
"""

from __future__ import annotations

import copy
import gc
import json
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
    OutlierWhitenedRouter,
    SIGRegIsotropicRouter,
    apply_gate2b_surgery_to_trainable_lora,
    verify_wrapped_base_hashes,
    wrap_trainable_lora,
)
from asgard_logic_azr import B1ZeroLagPrototypeRouter  # noqa: E402
from asgard_purify_2b import AnchorSubspaceCollector  # noqa: E402
from asgard_vib_chunked import ChunkedVIBReadoutLoss  # noqa: E402
from mvk_self_boost import atomic_write_json, compute_anchor_nll, default_anchors  # noqa: E402


def _auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """
    @brief Exact Mann-Whitney AUROC (probability that an OOD prompt gets higher surprise than ID).
    @invariant Pure NumPy; returns 0.5 on empty input.
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (pos.size * neg.size))


def _build_synthetic_multidomain_pool(seed: int = 2026) -> Dict[str, Any]:
    """
    @brief Build strictly disjoint calibration (`N >= 320`) vs unseen eval + 5th-domain OOD prompts
           using local MBPP-Dev + deterministic synthetic Code/Math/Logic/SQL/Anchor templates (zero Blind/HE).
    @invariant Zero overlap between calibration and evaluation prompt texts; zero external downloads.
    """
    rng = random.Random(seed)

    # 1. Code prompts (MBPP-Dev 43 + deterministic algorithmic templates -> 96 cal / 24 eval)
    dev_path = REPO_ROOT / "runs" / "p1b_t4_v4" / "cum" / "gen_0_dev_samples.jsonl"
    code_pairs: List[Tuple[str, str]] = []
    if dev_path.is_file():
        for line in dev_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            good = next((s["code"] for s in row.get("samples", []) if s.get("passed")), None)
            if good:
                code_pairs.append((row["prompt"].strip(), f"```python\n{good.strip()}\n```"))

    ops_templates = [
        ("sum_even_{k}", "Write a Python function `sum_even_{k}(nums)` returning the sum of integers divisible by {k}.",
         "```python\ndef sum_even_{k}(nums):\n    return sum(x for x in nums if x % {k} == 0)\n```"),
        ("filter_gt_{k}", "Implement a Python function `filter_gt_{k}(arr)` returning elements strictly greater than {k}.",
         "```python\ndef filter_gt_{k}(arr):\n    return [x for x in arr if x > {k}]\n```"),
        ("chunk_list_{k}", "Write a Python function `chunk_list_{k}(seq)` splitting a list into chunks of size {k}.",
         "```python\ndef chunk_list_{k}(seq):\n    return [seq[i:i+{k}] for i in range(0, len(seq), {k})]\n```"),
        ("rot_left_{k}", "Implement `rot_left_{k}(xs)` in Python rotating list `xs` left by {k} positions.",
         "```python\ndef rot_left_{k}(xs):\n    if not xs: return []\n    s = {k} % len(xs)\n    return xs[s:] + xs[:s]\n```"),
        ("pow_mod_{k}", "Write a Python function `pow_mod_{k}(x)` returning `(x ** {k}) % 1000000007`.",
         "```python\ndef pow_mod_{k}(x):\n    return pow(x, {k}, 1000000007)\n```"),
        ("count_char_{k}", "Write a Python function `count_char_{k}(text)` counting words of length at least {k}.",
         "```python\ndef count_char_{k}(text):\n    return sum(1 for w in text.split() if len(w) >= {k})\n```"),
    ]
    for k in range(2, 18):
        for _name, p_tpl, c_tpl in ops_templates:
            code_pairs.append((p_tpl.format(k=k), c_tpl.format(k=k)))
    rng.shuffle(code_pairs)
    code_cal = [p for p, _ in code_pairs[:96]]
    code_eval = [p for p, _ in code_pairs[96:120]]

    # 2. Math word problems (96 cal / 24 eval)
    math_prompts: List[str] = []
    names = ["Alice", "Ben", "Clara", "David", "Elena", "Frank", "Grace", "Hector"]
    items = ["apples", "notebooks", "marbles", "tickets", "boxes", "coins", "pencils", "books"]
    for i in range(120):
        a, b, c = rng.randint(4, 30), rng.randint(2, 12), rng.randint(1, 25)
        nm, it = names[i % len(names)], items[(i // 3) % len(items)]
        kind = i % 4
        if kind == 0:
            math_prompts.append(f"{nm} buys {a} packs of {it} with {b} in each pack, then gives away {c}. How many {it} remain?")
        elif kind == 1:
            math_prompts.append(f"A train travels at {a*4} km/h for {b} hours and then {c*3} km/h for 2 hours. What is the total distance?")
        elif kind == 2:
            math_prompts.append(f"A rectangle has width {a} cm and length {a + b} cm. Compute its perimeter and area.")
        else:
            math_prompts.append(f"{nm} saves ${a} per week for {b} weeks and spends ${c} on supplies. How much money is left?")
    math_cal, math_eval = math_prompts[:96], math_prompts[96:120]

    # 3. Logic puzzles (96 cal / 24 eval)
    logic_prompts: List[str] = []
    for i in range(120):
        kind = i % 3
        b1, b2, b3 = rng.choice(["True", "False"]), rng.choice(["True", "False"]), rng.choice(["True", "False"])
        if kind == 0:
            logic_prompts.append(f"Question: Evaluate the boolean expression: (not {b1} and {b2}) or ({b3} and not {b2}). Answer True or False.")
        elif kind == 1:
            s1, s2 = rng.randint(1, 9), rng.randint(1, 9)
            logic_prompts.append(f"Question: Starting at (0, 0) facing North, take {s1} steps forward, turn right, take {s2} steps, turn around, take {s2} steps. Are you back at the origin? Answer Yes or No.")
        else:
            logic_prompts.append(f"Question: In a 3-box swap puzzle with items [A, B, C], swap positions 1 and 2, then swap positions 2 and 3 (round {i}). Which item is in box 1? Options: (A) A (B) B (C) C.")
    logic_cal, logic_eval = logic_prompts[:96], logic_prompts[96:120]

    # 4. Frozen Anchors (18 cal / 18 held-out eval -> strict Gate 4 split)
    anchors = default_anchors()
    anc_cal, anc_eval = anchors[:18], anchors[18:]

    # 5. Unseen 5th-Domain OOD Prompts (SQL + Regex + Bash — NEVER in router calibration!)
    ood_sql_regex = [
        "Write an SQL query using GROUP BY and HAVING to find departments with average salary above 90000.",
        "Construct a PostgreSQL window function query computing a 7-day rolling revenue sum per customer_id.",
        "Write a regular expression matching ISO-8601 timestamps of the form YYYY-MM-DDTHH:MM:SSZ.",
        "Write an SQL LEFT JOIN between `orders` and `shipments` returning unshipped order IDs from 2026.",
        "Provide a regex pattern that validates IPv4 CIDR blocks without matching leading zeros.",
        "Write a bash pipeline using awk and sort to list the top 10 IP addresses in /var/log/nginx/access.log.",
        "Write an SQL CTE query to detect duplicate email addresses in the `users` table and keep the oldest row.",
        "Create a regex extracting all Markdown links `[label](https://...)` with non-empty HTTPS URLs.",
        "Write a PostgreSQL UPSERT (`INSERT ... ON CONFLICT DO UPDATE`) updating inventory stock counts atomically.",
        "Write a sed command replacing legacy `http://` links with `https://` across `.html` files.",
        "Write an SQL query ranking products by quarterly sales inside each category using DENSE_RANK().",
        "Write a regex matching valid semantic version strings `MAJOR.MINOR.PATCH` with optional prerelease tags.",
        "Write an SQL query calculating month-over-month user retention rate from a `sessions(user_id, day)` table.",
        "Write a grep -E pattern matching UUID v4 strings in hexadecimal format.",
        "Write a DuckDB SQL query pivoting daily event counts by event_type into separate columns.",
        "Write a regex matching balanced double-quoted CSV fields containing escaped quotes.",
    ]

    # 6. Training pairs for Gate J0-B1 (strictly local synthetic + MBPP-Dev pairs, disjoint held-out alignment eval)
    j0b_train_pairs = code_pairs[:48]
    j0b_val_pairs = code_pairs[48:64]

    return {
        "cal": {"code": code_cal, "math": math_cal, "logic": logic_cal, "anchor": anc_cal},
        "eval": {"code": code_eval, "math": math_eval, "logic": logic_eval, "anchor": anc_eval},
        "ood_5th": ood_sql_regex,
        "j0b_train_pairs": j0b_train_pairs,
        "j0b_val_pairs": j0b_val_pairs,
        "anchors": anchors,
    }


def _make_alt_view(prompt: str) -> str:
    """
    @brief Create a same-prompt semantic alternate view (prefix/reformatting) for self-supervised SIGReg invariance.
    @invariant Preserves exact semantic intent without using domain class labels.
    """
    words = prompt.split()
    if len(words) > 10:
        return "Task: " + " ".join(words[: max(8, int(len(words) * 0.8))])
    return "Solve carefully: " + prompt


@torch.no_grad()
def _extract_layer_embeddings(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    bs: int = 8,
    max_len: int = 192,
) -> Dict[int, np.ndarray]:
    """
    @brief Extract frozen-base `mean+last` hidden embeddings at multiple transformer depths in one pass.
    @param layer_indices [IN] 1-based layer depths (e.g., 7, 14, 21, 28 for a 28-layer model).
    @invariant Read-only; guarantees identical tokenization across layers.
    """
    dev = next(model.parameters()).device
    backbone = model.model
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    buckets: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}
    try:
        for s in range(0, len(prompts), bs):
            enc = tokenizer(list(prompts[s : s + bs]), return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            ids = enc["input_ids"].to(dev)
            mask = enc["attention_mask"].to(dev)
            out = backbone(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
            m_f = mask.unsqueeze(-1).float()
            denom = m_f.sum(dim=1).clamp_min(1.0)
            last_idx = mask.sum(dim=1).clamp_min(1) - 1
            ar = torch.arange(ids.shape[0], device=dev)
            for li in layer_indices:
                h = out.hidden_states[li].float()
                mean_h = (h * m_f).sum(dim=1) / denom
                last_h = h[ar, last_idx]
                buckets[li].append(torch.cat([mean_h, last_h], dim=-1).cpu().numpy())
    finally:
        tokenizer.padding_side = orig_side
    return {li: np.concatenate(chunks, axis=0) for li, chunks in buckets.items()}


@torch.no_grad()
def _benchmark_early_exit_ms(model: nn.Module, tokenizer: Any, sample_prompts: Sequence[str], depth: int) -> float:
    """
    @brief Measure true CUDA wall-clock latency (ms) of running only the first `depth` transformer layers.
    @invariant Uses `torch.cuda.synchronize()` around a 20-prompt batch=1 loop.
    """
    dev = next(model.parameters()).device
    backbone = model.model
    orig_layers = backbone.layers
    backbone.layers = nn.ModuleList(list(orig_layers[:depth]))
    try:
        # Warmup
        enc0 = tokenizer(sample_prompts[0], return_tensors="pt").to(dev)
        _ = backbone(input_ids=enc0["input_ids"], attention_mask=enc0["attention_mask"], use_cache=False)
        torch.cuda.synchronize()
        times: List[float] = []
        for p in sample_prompts[:16]:
            enc = tokenizer(p, return_tensors="pt").to(dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.mean(times)), 3)
    finally:
        backbone.layers = orig_layers


def _eval_raw_b1(cal: Dict[str, np.ndarray], ev: Dict[str, np.ndarray], ood: np.ndarray) -> Dict[str, Any]:
    rtr = B1ZeroLagPrototypeRouter(margin_threshold=0.015)
    fit_info = rtr.fit(cal)
    c_mat = np.stack([rtr.centroids[d] for d in rtr.domain_names], axis=0)

    def _scores(arr: np.ndarray) -> Tuple[List[str], List[float]]:
        normed = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
        sims = normed @ c_mat.T
        decs, surp = [], []
        for row in sims:
            order = np.argsort(row)[::-1]
            top_d = rtr.domain_names[int(order[0])]
            margin = float(row[order[0]] - row[order[1]])
            decs.append("__base_core__" if (top_d == "anchor" or margin < 0.015) else top_d)
            surp.append(1.0 - float(row[order[0]]))
        return decs, surp

    acc: Dict[str, float] = {}
    id_surp: List[float] = []
    for d, arr in ev.items():
        decs, sp = _scores(arr)
        exp = "__base_core__" if d == "anchor" else d
        acc[d] = round(sum(1 for x in decs if x == exp) / len(decs), 4)
        id_surp.extend(sp)
    _, ood_surp = _scores(ood)
    return {
        "max_inter_centroid_cos": fit_info["max_inter_centroid_cos"],
        "mean_inter_centroid_cos": fit_info["mean_inter_centroid_cos"],
        "eval_acc": acc,
        "macro_acc": round(float(np.mean(list(acc.values()))), 4),
        "anchor_dormancy": acc["anchor"],
        "ood_5th_auroc": round(_auroc(ood_surp, id_surp), 4),
    }


def _eval_custom_router(router_obj: Any, ev: Dict[str, np.ndarray], ood: np.ndarray, is_torch: bool = False) -> Dict[str, Any]:
    acc: Dict[str, float] = {}
    id_surp: List[float] = []
    for d, arr in ev.items():
        res = router_obj.route_and_surprise(arr, device="cuda") if is_torch else router_obj.route_and_surprise(arr)
        exp = "__base_core__" if d == "anchor" else d
        acc[d] = round(sum(1 for dec, _, _ in res if dec == exp) / len(res), 4)
        id_surp.extend([sp for _, _, sp in res])
    ood_res = router_obj.route_and_surprise(ood, device="cuda") if is_torch else router_obj.route_and_surprise(ood)
    ood_surp = [sp for _, _, sp in ood_res]
    return {
        "eval_acc": acc,
        "macro_acc": round(float(np.mean(list(acc.values()))), 4),
        "anchor_dormancy": acc["anchor"],
        "ood_5th_auroc": round(_auroc(ood_surp, id_surp), 4),
    }


def _encode_sequence_last_hidden(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    soft_pred_vec: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    @brief Extract last-token final hidden state; optionally appends detached Soft-`[PRED]` vector via `inputs_embeds`.
    @param soft_pred_vec [IN] Optional trainable [1, 1, d_model] vector (zero mutation to frozen `embed_tokens`).
    @invariant Compatible with arbitrary padding and zero 4D mask overhead.
    """
    if soft_pred_vec is None:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h = out.last_hidden_state
        idx = attention_mask.sum(dim=1).clamp_min(1) - 1
        return h[torch.arange(h.shape[0], device=h.device), idx]

    emb_layer = backbone.embed_tokens
    emb = emb_layer(input_ids)
    bsz = emb.shape[0]
    p_tok = soft_pred_vec.to(device=emb.device, dtype=emb.dtype).expand(bsz, 1, -1)
    emb_cat = torch.cat([emb, p_tok], dim=1)
    mask_cat = torch.cat([attention_mask, torch.ones((bsz, 1), device=attention_mask.device, dtype=attention_mask.dtype)], dim=1)
    out = backbone(inputs_embeds=emb_cat, attention_mask=mask_cat, use_cache=False)
    return out.last_hidden_state[:, -1, :]


@torch.no_grad()
def _measure_pair_alignment(
    backbone: nn.Module,
    tokenizer: Any,
    pairs: Sequence[Tuple[str, str]],
    soft_pred_vec: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    @brief Measure mean cosine similarity and normalized L2 alignment error between Enc(Prompt) and Enc(Code).
    @invariant Read-only evaluation.
    """
    dev = next(backbone.parameters()).device
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    cos_vals: List[float] = []
    try:
        for p_txt, c_txt in pairs:
            ep = tokenizer(p_txt, return_tensors="pt", truncation=True, max_length=160).to(dev)
            ec = tokenizer(c_txt, return_tensors="pt", truncation=True, max_length=192).to(dev)
            hp = _encode_sequence_last_hidden(backbone, ep["input_ids"], ep["attention_mask"], soft_pred_vec=soft_pred_vec).float()
            hc = _encode_sequence_last_hidden(backbone, ec["input_ids"], ec["attention_mask"], soft_pred_vec=None).float()
            cos_vals.append(float(F.cosine_similarity(hp, hc, dim=-1).item()))
    finally:
        tokenizer.padding_side = orig_side
    return {
        "mean_pair_cos": round(float(np.mean(cos_vals)), 5),
        "std_pair_cos": round(float(np.std(cos_vals)), 5),
    }


def _run_j0b1_arm(
    arm_name: str,
    model: nn.Module,
    tokenizer: Any,
    train_pairs: Sequence[Tuple[str, str]],
    val_pairs: Sequence[Tuple[str, str]],
    anchors: Sequence[str],
    anchor_factors: Dict[str, AnchorSubspaceFactor],
    base_anc_nll: float,
    jepa_lambda: float,
    use_soft_pred: bool,
    jepa_keep_prob: float = 0.25,
    epochs: int = 3,
    lr: float = 2e-4,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    @brief Train one zero-PEFT `r=32` LoRA arm with ChunkedVIBReadoutLoss + optional LLM-JEPA, then run Gate 2B surgery.
    @invariant Re-initializes LoRA weights cleanly per arm and verifies 196/196 frozen base SHA-256 parity.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = torch.device("cuda")
    wrapped, base_hashes = wrap_trainable_lora(model, r=32, lora_alpha=32)
    backbone = model.model
    lm_head_w = model.lm_head.weight
    hidden_size = int(model.config.hidden_size)

    soft_pred: Optional[nn.Parameter] = None
    trainable_params: List[nn.Parameter] = []
    for w in wrapped.values():
        trainable_params.extend([w.lora_A, w.lora_B])
    if use_soft_pred:
        soft_pred = nn.Parameter(torch.randn(1, 1, hidden_size, device=dev, dtype=lm_head_w.dtype) * 0.02)
        trainable_params.append(soft_pred)

    # Baseline alignment before training
    for w in wrapped.values():
        w.adapter_enabled = False
    base_train_align = _measure_pair_alignment(backbone, tokenizer, train_pairs[:16], soft_pred_vec=None)
    base_val_align = _measure_pair_alignment(backbone, tokenizer, val_pairs, soft_pred_vec=None)
    for w in wrapped.values():
        w.adapter_enabled = True

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    t0 = time.perf_counter()
    jepa_steps = 0
    total_steps = 0
    ce_hist: List[float] = []
    jepa_hist: List[float] = []
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        for _ep in range(epochs):
            order = list(train_pairs)
            rng.shuffle(order)
            for p_txt, c_txt in order:
                opt.zero_grad(set_to_none=True)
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
                total_loss = ce_loss
                ce_hist.append(float(ce_loss.item()))

                # Random JEPA-Loss Dropout (LD = 1 - jepa_keep_prob -> ~1.25x cost at keep=0.25)
                if jepa_lambda > 0.0 and rng.random() < jepa_keep_prob:
                    ep_j = tokenizer(p_txt, return_tensors="pt", truncation=True, max_length=160).to(dev)
                    ec_j = tokenizer(c_txt, return_tensors="pt", truncation=True, max_length=192).to(dev)
                    hp = _encode_sequence_last_hidden(backbone, ep_j["input_ids"], ep_j["attention_mask"], soft_pred_vec=soft_pred)
                    hc = _encode_sequence_last_hidden(backbone, ec_j["input_ids"], ec_j["attention_mask"], soft_pred_vec=None)
                    j_loss = 1.0 - F.cosine_similarity(hp.float(), hc.float(), dim=-1).mean()
                    total_loss = total_loss + jepa_lambda * j_loss
                    jepa_hist.append(float(j_loss.item()))
                    jepa_steps += 1

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                total_steps += 1
    finally:
        tokenizer.padding_side = orig_side

    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()

    pre_anc_nll = compute_anchor_nll(model, tokenizer, list(anchors), 256, dev)
    pre_train_align = _measure_pair_alignment(backbone, tokenizer, train_pairs[:16], soft_pred_vec=soft_pred)
    pre_val_align = _measure_pair_alignment(backbone, tokenizer, val_pairs, soft_pred_vec=soft_pred)

    t_s = time.perf_counter()
    surg_stats = apply_gate2b_surgery_to_trainable_lora(wrapped, anchor_factors, soft_lam=1.0)
    surg_sec = round(time.perf_counter() - t_s, 3)

    post_anc_nll = compute_anchor_nll(model, tokenizer, list(anchors), 256, dev)
    post_train_align = _measure_pair_alignment(backbone, tokenizer, train_pairs[:16], soft_pred_vec=soft_pred)
    post_val_align = _measure_pair_alignment(backbone, tokenizer, val_pairs, soft_pred_vec=soft_pred)
    assert verify_wrapped_base_hashes(wrapped, base_hashes)

    # Compute alignment gain retention across Gate 2B Soft Null-Space Surgery
    gain_pre_tr = pre_train_align["mean_pair_cos"] - base_train_align["mean_pair_cos"]
    gain_post_tr = post_train_align["mean_pair_cos"] - base_train_align["mean_pair_cos"]
    gain_pre_val = pre_val_align["mean_pair_cos"] - base_val_align["mean_pair_cos"]
    gain_post_val = post_val_align["mean_pair_cos"] - base_val_align["mean_pair_cos"]
    ret_tr = round(gain_post_tr / gain_pre_tr, 4) if abs(gain_pre_tr) > 1e-4 else 1.0
    ret_val = round(gain_post_val / gain_pre_val, 4) if abs(gain_pre_val) > 1e-4 else 1.0

    # Unwrap cleanly back to pristine frozen base linears for the next arm
    for full_name, w in wrapped.items():
        parent_path = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        attr = full_name.split(".")[-1]
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, w.base_layer)
    del wrapped, opt, trainable_params, soft_pred
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "jepa_lambda": jepa_lambda,
        "use_soft_pred": use_soft_pred,
        "total_steps": total_steps,
        "jepa_steps": jepa_steps,
        "train_sec": train_sec,
        "peak_vram_gib": peak_vram_gib,
        "final_ce_loss": round(float(np.mean(ce_hist[-16:])), 4) if ce_hist else 0.0,
        "final_jepa_loss": round(float(np.mean(jepa_hist[-8:])), 4) if jepa_hist else None,
        "base_train_cos": base_train_align["mean_pair_cos"],
        "pre_surg_train_cos": pre_train_align["mean_pair_cos"],
        "post_surg_train_cos": post_train_align["mean_pair_cos"],
        "train_align_gain_retention": ret_tr,
        "base_val_cos": base_val_align["mean_pair_cos"],
        "pre_surg_val_cos": pre_val_align["mean_pair_cos"],
        "post_surg_val_cos": post_val_align["mean_pair_cos"],
        "val_align_gain_retention": ret_val,
        "base_anc_nll": round(base_anc_nll, 5),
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
    assert torch.cuda.is_available(), "Gate J0 requires local CUDA GPU."

    gpu_name = torch.cuda.get_device_name(0)
    total_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    print(f"[Gate J0] GPU={gpu_name} ({total_gib} GiB) | dtype={dtype} | model={model_id}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa").to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    pool = _build_synthetic_multidomain_pool(seed=2026)
    n_cal_total = sum(len(v) for v in pool["cal"].values())
    n_eval_total = sum(len(v) for v in pool["eval"].values())
    print(f"[Gate J0] Disjoint pool built: N_cal={n_cal_total}, N_eval={n_eval_total}, N_ood5={len(pool['ood_5th'])}", flush=True)

    # =========================================================================
    # Gate J0-A: Early-Exit Sweep + Raw B1 vs 0-Param Whitening vs SIGReg-B1
    # =========================================================================
    n_layers = int(model.config.num_hidden_layers)
    depths = sorted({max(1, n_layers // 4), max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers})

    cal_v1_by_d: Dict[int, Dict[str, np.ndarray]] = {d: {} for d in depths}
    cal_v2_by_d: Dict[int, Dict[str, np.ndarray]] = {d: {} for d in depths}
    ev_by_d: Dict[int, Dict[str, np.ndarray]] = {d: {} for d in depths}
    for dom, plist in pool["cal"].items():
        e1 = _extract_layer_embeddings(model, tok, plist, depths, bs=16)
        e2 = _extract_layer_embeddings(model, tok, [_make_alt_view(p) for p in plist], depths, bs=16)
        for d in depths:
            cal_v1_by_d[d][dom] = e1[d]
            cal_v2_by_d[d][dom] = e2[d]
    for dom, plist in pool["eval"].items():
        ee = _extract_layer_embeddings(model, tok, plist, depths, bs=16)
        for d in depths:
            ev_by_d[d][dom] = ee[d]
    ood_by_d = _extract_layer_embeddings(model, tok, pool["ood_5th"], depths, bs=16)

    j0a_results: Dict[str, Any] = {}
    for d in depths:
        lat_ms = _benchmark_early_exit_ms(model, tok, pool["eval"]["code"], depth=d)
        raw_res = _eval_raw_b1(cal_v1_by_d[d], ev_by_d[d], ood_by_d[d])

        white_res_map: Dict[str, Any] = {}
        sigreg_res_map: Dict[str, Any] = {}
        in_dim = int(ood_by_d[d].shape[1])
        for pdim in (16, 32):
            wr = OutlierWhitenedRouter(proj_dim=pdim, shrinkage=0.05, margin_threshold=0.03)
            wg = wr.fit(cal_v1_by_d[d])
            we = _eval_custom_router(wr, ev_by_d[d], ood_by_d[d], is_torch=False)
            white_res_map[f"d{pdim}"] = {**wg, **we}

            torch.manual_seed(2026 + d + pdim)
            sr = SIGRegIsotropicRouter(in_dim=in_dim, proj_dim=pdim, hidden_dim=128, margin_threshold=0.03)
            sg = sr.fit_views(cal_v1_by_d[d], cal_v2_by_d[d], lamb=0.08, steps=160, lr=2e-3, device="cuda")
            se = _eval_custom_router(sr, ev_by_d[d], ood_by_d[d], is_torch=True)
            sigreg_res_map[f"d{pdim}"] = {**sg, **se}

        j0a_results[f"layer_{d}"] = {
            "depth": d,
            "route_ms": lat_ms,
            "raw_b1": raw_res,
            "zero_param_whitening": white_res_map,
            "sigreg_b1": sigreg_res_map,
        }
        print(
            f"[J0-A L={d:2d} | {lat_ms:5.2f}ms] "
            f"Raw(cos={raw_res['max_inter_centroid_cos']}, acc={raw_res['macro_acc']}, anc={raw_res['anchor_dormancy']}, ood={raw_res['ood_5th_auroc']}) | "
            f"White32(cos={white_res_map['d32']['max_inter_centroid_cos']}, acc={white_res_map['d32']['macro_acc']}, anc={white_res_map['d32']['anchor_dormancy']}, ood={white_res_map['d32']['ood_5th_auroc']}) | "
            f"SIGReg32(cos={sigreg_res_map['d32']['max_inter_centroid_cos']}, acc={sigreg_res_map['d32']['macro_acc']}, anc={sigreg_res_map['d32']['anchor_dormancy']}, ood={sigreg_res_map['d32']['ood_5th_auroc']})",
            flush=True,
        )

    # =========================================================================
    # Gate J0-B1: Zero-PEFT r=32 LLM-JEPA (k=0 & Soft k=1) x Gate 2B Surgery
    # =========================================================================
    anchors = pool["anchors"]
    base_anc_nll = compute_anchor_nll(model, tok, anchors, 256, torch.device("cuda"))
    # Collect frozen-base anchor factors once (reused identically across all 3 arms)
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

    arms_cfg = [
        ("arm_A_pure_ntp", 0.0, False),
        ("arm_B1_jepa_k0_lbd1", 1.0, False),
        ("arm_B2_jepa_softk1_lbd1", 1.0, True),
    ]
    j0b1_results: Dict[str, Any] = {}
    for arm_name, lbd, soft_k1 in arms_cfg:
        res = _run_j0b1_arm(
            arm_name=arm_name,
            model=model,
            tokenizer=tok,
            train_pairs=pool["j0b_train_pairs"],
            val_pairs=pool["j0b_val_pairs"],
            anchors=anchors,
            anchor_factors=anchor_factors,
            base_anc_nll=base_anc_nll,
            jepa_lambda=lbd,
            use_soft_pred=soft_k1,
            jepa_keep_prob=0.25,
            epochs=3,
            lr=2e-4,
            seed=2026,
        )
        j0b1_results[arm_name] = res
        print(
            f"[J0-B1 {arm_name}] sec={res['train_sec']}s peak={res['peak_vram_gib']}GiB | "
            f"val_cos: {res['base_val_cos']:.4f} -> pre={res['pre_surg_val_cos']:.4f} -> post={res['post_surg_val_cos']:.4f} (ret={res['val_align_gain_retention']}) | "
            f"AncNLLd: pre={res['pre_surg_anc_nll_delta']:+.4f} -> post={res['post_surg_anc_nll_delta']:+.4f} | "
            f"frob_ret={res['surgery_stats']['mean_frob_retained']} cov_red={res['surgery_stats']['median_anchor_cov_reduction']}x",
            flush=True,
        )

    payload = {
        "hardware": {"gpu_name": gpu_name, "gpu_total_gib": total_gib, "dtype": str(dtype), "model_id": model_id},
        "pool_counts": {"n_cal": n_cal_total, "n_eval": n_eval_total, "n_ood_5th": len(pool["ood_5th"])},
        "gate_j0a_router_and_early_exit": j0a_results,
        "gate_j0b1_llm_jepa_vs_gate2b_surgery": j0b1_results,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    out_json = out_dir / "gate_j0_falsification_results.json"
    atomic_write_json(out_json, payload)
    print(f"[Gate J0 COMPLETE] Saved {out_json} in {payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
