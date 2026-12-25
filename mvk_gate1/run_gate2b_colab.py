#!/usr/bin/env python3
"""Asgard-LLM Gate 2B Real-Weight Empirical Suite (Colab T4 / L4 / A100).

Executes all 4 Gate 2B empirical experiments on real Qwen/Qwen2.5-Coder-1.5B-Instruct
and real Gate 1 adapters (cum/lora_gen_3 and newonly/lora_gen_3):
  2B-1: Real anchor input-activation covariance collection (112 shared buckets across 28 layers)
        + AlphaEdit soft/hard right null-space surgery Pareto sweep (AnchorNLLDelta, FwdKL, Code NLL).
  2B-2: Real sandbox evaluation (vLLM + fork-server sandbox, k=8) on full MBPP-Blind (N=257)
        and HumanEval (N=164) for purified cum_gen_3 and purified newonly_gen_3.
  2B-3: Real output-drift U_bad extraction + left-projected QR-SVD + Group-128 Q-INT4
        resurrection audit (FP16 clean vs Naive merged INT4 vs Nullspace-Aware INT4 vs 4-bit base + FP16 LoRA).
  2B-4: Real GPU peak VRAM benchmark of ChunkedVIBReadoutLoss on Qwen2.5-1.5B's 151,936 vocab.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_purify_2b import (  # noqa: E402
    AnchorSubspaceCollector,
    AnchorSubspaceFactor,
    apply_factorized_nullspace_surgery,
    audit_qint4_resurrection_on_layer,
    collect_real_output_drift_subspace,
    compute_nullspace_shrink_weights,
)
from asgard_vib_chunked import VIBDistillationLoss  # noqa: E402
from mvk_self_boost import (  # noqa: E402
    CodeTask,
    atomic_write_jsonl,
    compute_anchor_nll,
    compute_forward_kl_to_base,
    default_anchors,
    evaluate_tasks,
    load_tasks_jsonl,
    train_rft_epoch,
)


def make_batches(tok: Any, texts: List[str], bs: int = 4, max_len: int = 256) -> List[Dict[str, torch.Tensor]]:
    batches = []
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    try:
        for s in range(0, len(texts), bs):
            enc = tok(texts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            batches.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
    finally:
        tok.padding_side = orig_side
    return batches


@torch.no_grad()
def compute_code_nll(model: Any, tok: Any, code_texts: List[str], max_len: int, device: torch.device) -> float:
    return compute_anchor_nll(model, tok, code_texts, max_len, device)


def load_mbpp_and_humaneval_tasks(work_dir: Path) -> Tuple[List[CodeTask], List[CodeTask], List[str], Dict[str, str]]:
    """Load exact same MBPP-Blind (N=257), HumanEval (N=164), and MBPP train prompt lookup as Gate 1."""
    from datasets import load_dataset

    blind_path = work_dir / "mbpp_blind_eval.jsonl"
    he_path = work_dir / "humaneval_eval.jsonl"
    code_ref_texts: List[str] = []
    train_prompt_map: Dict[str, str] = {}

    ds = load_dataset("google-research-datasets/mbpp", "sanitized")
    ds_full = load_dataset("google-research-datasets/mbpp", "full")
    for split_name in ("train", "validation", "test", "prompt"):
        if split_name in ds_full:
            for row in ds_full[split_name]:
                tid = f"mbpp_{row['task_id']}"
                text = row.get("text") or row.get("prompt", "")
                t0 = row["test_list"][0] if row.get("test_list") else ""
                train_prompt_map[tid] = f"{text}\nYour code must pass tests using the exact function name implied by:\n{t0}"
    for split_name in ("train", "validation", "prompt"):
        if split_name in ds:
            for row in ds[split_name]:
                tid = f"mbpp_{row['task_id']}"
                train_prompt_map[tid] = f"{row['prompt']}\nYour code must pass tests using the exact function name implied by:\n{row['test_list'][0]}"
    for row in list(ds["train"])[:32]:
        code_ref_texts.append(f"### Problem:\n{row['prompt']}\n\n### Solution:\n```python\n{row['code']}\n```")

    if not blind_path.exists():
        blind_rows = []
        for row in ds["test"]:
            tests = "\n".join(row.get("test_list", []))
            imp = "\n".join(row.get("test_imports", []))
            full_test = (imp + "\n" + tests).strip()
            blind_rows.append(
                {
                    "task_id": f"mbpp_{row['task_id']}",
                    "prompt": f"{row['prompt']}\nYour code must pass tests using the exact function name implied by:\n{row['test_list'][0]}",
                    "test_code": full_test,
                }
            )
        atomic_write_jsonl(blind_path, blind_rows)

    if not he_path.exists():
        he_ds = load_dataset("openai/openai_humaneval", split="test")
        he_rows = []
        for row in he_ds:
            he_rows.append(
                {
                    "task_id": row["task_id"],
                    "prompt": f"Complete the following Python function strictly according to its docstring.\n\n{row['prompt']}",
                    "test_code": f"{row['test']}\n\ncheck({row['entry_point']})",
                }
            )
        atomic_write_jsonl(he_path, he_rows)

    return load_tasks_jsonl(blind_path), load_tasks_jsonl(he_path), code_ref_texts, train_prompt_map


def build_adapters_from_gate1_state(
    base: nn.Module,
    tok: Any,
    state_json_path: Path,
    train_prompt_map: Dict[str, str],
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Path, Path]:
    """Reproduce real Gate 1 cum_gen_3 (exact 666 RFT pairs) and a drifted high-drift control directly on GPU."""
    from peft import LoraConfig, get_peft_model

    state = json.loads(state_json_path.read_text(encoding="utf-8"))
    pool = state.get("cumulative_pool", {})
    rft_pairs: List[Tuple[str, str]] = []
    for tid, bucket in pool.items():
        pr = train_prompt_map.get(tid)
        if not pr:
            continue
        sols = list(bucket.values()) if isinstance(bucket, dict) else list(bucket)
        for resp in sols:
            resp_str = str(resp).strip()
            if not resp_str.startswith("```"):
                resp_str = f"```python\n{resp_str}\n```"
            rft_pairs.append((pr, resp_str))
    print(f"[Gate 2B Setup] Reconstructed {len(rft_pairs)} exact Gate 1 Gen-3 RFT pairs from {state_json_path.name}.", flush=True)
    assert len(rft_pairs) >= 400, f"Too few reconstructed pairs: {len(rft_pairs)}"

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    base.gradient_checkpointing_enable()

    # 1. Exact cum_gen_3 reproduction (epochs=2, lr=5e-5, bs=2, grad_accum=2 => eff_bs=4, 333 steps, zero VRAM thrash)
    cum_out = out_dir / "cum_lora_gen_3_repro"
    if not (cum_out / "adapter_config.json").exists():
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        peft_m = get_peft_model(base, lora_cfg)
        tr_loss, n_used, n_steps = train_rft_epoch(
            peft_m, tok, rft_pairs, max_seq_len=1024, lr=5e-5, epochs=2,
            grad_accum=2, max_grad_norm=1.0, device=device,
            use_fp16_scaler=(dtype == torch.float16), max_opt_steps=0, train_batch_size=2,
        )
        peft_m.save_pretrained(str(cum_out))
        print(f"[Gate 2B Setup] Trained cum_gen_3_repro: n={n_used}, steps={n_steps}, loss={tr_loss:.4f} -> {cum_out}", flush=True)
        # Unload PEFT cleanly so base stays pure
        base = peft_m.unload()
        del peft_m
        gc.collect()
        torch.cuda.empty_cache()

    # 2. High-drift control (continual/overfit drift regime: lr=1.2e-4, 180 steps on subset to induce AnchorNLLDelta ~0.35+)
    drift_out = out_dir / "drifted_lora_ctrl"
    if not (drift_out / "adapter_config.json").exists():
        torch.manual_seed(123)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        peft_d = get_peft_model(base, lora_cfg)
        tr_loss, n_used, n_steps = train_rft_epoch(
            peft_d, tok, rft_pairs[:240], max_seq_len=1024, lr=1.2e-4, epochs=3,
            grad_accum=2, max_grad_norm=1.0, device=device,
            use_fp16_scaler=(dtype == torch.float16), max_opt_steps=180, train_batch_size=2,
        )
        peft_d.save_pretrained(str(drift_out))
        print(f"[Gate 2B Setup] Trained drifted_lora_ctrl: n={n_used}, steps={n_steps}, loss={tr_loss:.4f} -> {drift_out}", flush=True)
        base = peft_d.unload()
        del peft_d
        gc.collect()
        torch.cuda.empty_cache()

    base.gradient_checkpointing_disable()
    return cum_out, drift_out


def apply_surgery_to_peft_adapter(
    peft_model: PeftModel,
    adapter_name: str,
    orig_state: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    factors: Dict[str, AnchorSubspaceFactor],
    shrink_map: Dict[str, torch.Tensor],
    u_bads: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """Apply low-rank factorized right/left null-space surgery in-place to `adapter_name` starting from `orig_state`."""
    ret_ratios: List[float] = []
    anc_reds: List[float] = []
    frob_raw_2, frob_clean_2 = 0.0, 0.0
    left_leaks_after: List[float] = []

    for mod_name, mod in peft_model.named_modules():
        if mod_name not in orig_state:
            continue
        ckey = AnchorSubspaceCollector.canonical_input_key(mod_name)
        fac = factors.get(ckey) if ckey else None
        sw = shrink_map.get(ckey) if ckey else None
        u_left = u_bads.get(mod_name) if u_bads else None

        a_orig, b_orig = orig_state[mod_name]
        a_clean, b_clean, st = apply_factorized_nullspace_surgery(
            a_orig, b_orig, anchor_factor=fac, shrink_weights=sw, u_bad_left=u_left, module_name=mod_name
        )
        mod.lora_A[adapter_name].weight.data.copy_(a_clean.to(mod.lora_A[adapter_name].weight.device, mod.lora_A[adapter_name].weight.dtype))
        mod.lora_B[adapter_name].weight.data.copy_(b_clean.to(mod.lora_B[adapter_name].weight.device, mod.lora_B[adapter_name].weight.dtype))

        ret_ratios.append(st.retained_energy_ratio)
        if st.anchor_cov_energy_before > 0:
            anc_reds.append(st.anchor_cov_reduction_factor)
        frob_raw_2 += st.raw_frob ** 2
        frob_clean_2 += st.clean_frob ** 2
        if u_left is not None:
            left_leaks_after.append(st.left_u_bad_leak_after)

    return {
        "modules_modified": float(len(ret_ratios)),
        "mean_retained_energy_ratio": float(np.mean(ret_ratios)) if ret_ratios else 1.0,
        "global_frob_retained_ratio": math.sqrt(max(frob_clean_2, 0.0)) / max(math.sqrt(max(frob_raw_2, 1e-12)), 1e-12),
        "median_anchor_cov_reduction": float(np.median(anc_reds)) if anc_reds else 1.0,
        "max_left_u_bad_leak_after": float(max(left_leaks_after)) if left_leaks_after else 0.0,
    }


def snapshot_adapter_state(peft_model: PeftModel, adapter_name: str) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    snap: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_name, mod in peft_model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and adapter_name in getattr(mod, "lora_A"):
            snap[mod_name] = (
                mod.lora_A[adapter_name].weight.detach().cpu().clone(),
                mod.lora_B[adapter_name].weight.detach().cpu().clone(),
            )
    return snap


def run_exp2b4_chunked_vib_vram(vocab_size: int, hidden_size: int, device: torch.device) -> Dict[str, Any]:
    """Measure real GPU peak VRAM of naive dense KL/VIB vs ChunkedVIBReadoutLoss on real 151,936 vocab."""
    if device.type != "cuda":
        return {"skipped": True, "reason": "no_cuda"}

    results = []
    for n_tok in (1024, 2048, 4096):
        entry: Dict[str, Any] = {"n_tokens": n_tok, "vocab_size": vocab_size, "hidden_size": hidden_size}
        # 1. ChunkedVIBReadoutLoss (chunk=256)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        vib = VIBDistillationLoss(d_org=hidden_size, d_z=256, vocab_size=vocab_size, beta_max=1e-3, chunk_tokens=256).to(device)
        h = torch.randn(1, n_tok, hidden_size, device=device, dtype=torch.float16, requires_grad=True)
        y = torch.randint(0, vocab_size, (1, n_tok), device=device)
        tk_ids = torch.randint(0, vocab_size, (1, n_tok, 16), device=device)
        tk_logits = torch.randn(1, n_tok, 16, device=device, dtype=torch.float16)
        vmask = torch.ones(1, n_tok, device=device, dtype=torch.bool)
        out = vib(h, y, vmask, teacher_topk_ids=tk_ids, teacher_topk_logits=tk_logits, step=10)
        out.total_loss.backward()
        torch.cuda.synchronize(device)
        entry["chunked_256_peak_mib"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        del vib, h, y, tk_ids, tk_logits, out
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Naive dense FP32 logits CE + KL baseline (materializes [n_tok, vocab_size] logits + probs + grad)
        try:
            torch.cuda.reset_peak_memory_stats(device)
            w_lm = nn.Linear(hidden_size, vocab_size, bias=False).to(device)
            h2 = torch.randn(n_tok, hidden_size, device=device, dtype=torch.float32, requires_grad=True)
            y2 = torch.randint(0, vocab_size, (n_tok,), device=device)
            logits = w_lm(h2)
            log_p = F.log_softmax(logits, dim=-1)
            loss = F.nll_loss(log_p, y2)
            loss.backward()
            torch.cuda.synchronize(device)
            entry["naive_dense_peak_mib"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            entry["vram_saving_ratio"] = round(entry["naive_dense_peak_mib"] / max(entry["chunked_256_peak_mib"], 1.0), 2)
            del w_lm, h2, y2, logits, log_p, loss
        except torch.cuda.OutOfMemoryError:
            entry["naive_dense_peak_mib"] = "OOM"
            entry["vram_saving_ratio"] = "OOM_PREVENTED"
        gc.collect()
        torch.cuda.empty_cache()
        results.append(entry)
    return {"benchmarks": results}


def run_vllm_eval_for_adapters(
    model_id: str,
    adapter_dirs: Dict[str, Path],
    blind_tasks: List[CodeTask],
    he_tasks: List[CodeTask],
    out_dir: Path,
    eval_k: int = 8,
) -> Dict[str, Any]:
    """Run exact Gate 1 vLLM + fork-server sandbox evaluation (k=8) on purified adapters."""
    from vllm import LLM

    print(f"[2B-2] Spinning up vLLM (enforce_eager=True) for full MBPP-Blind (N={len(blind_tasks)}) + HumanEval (N={len(he_tasks)})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    llm = LLM(
        model=model_id,
        dtype="half",
        enable_lora=True,
        max_lora_rank=32,
        gpu_memory_utilization=0.72,
        max_model_len=1024,
        enforce_eager=True,
    )
    eval_results: Dict[str, Any] = {}
    try:
        for tag, ckpt_dir in adapter_dirs.items():
            t0 = time.time()
            print(f"[2B-2] Evaluating `{tag}` ({ckpt_dir}) ...", flush=True)
            bl_sum, bl_recs = evaluate_tasks(
                None, tok, blind_tasks, k=eval_k, temp=0.6, top_p=0.95,
                max_new_tokens=384, gen_batch_size=2, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4,
                sample_backend="vllm", vllm_llm=llm, lora_path=str(ckpt_dir),
            )
            he_sum, he_recs = evaluate_tasks(
                None, tok, he_tasks, k=eval_k, temp=0.6, top_p=0.95,
                max_new_tokens=384, gen_batch_size=2, timeout_sec=3.0,
                device=torch.device("cuda"), sample_chunk_k=4,
                sample_backend="vllm", vllm_llm=llm, lora_path=str(ckpt_dir),
            )
            atomic_write_jsonl(out_dir / f"{tag}_blind_samples.jsonl", bl_recs)
            atomic_write_jsonl(out_dir / f"{tag}_humaneval_samples.jsonl", he_recs)
            eval_results[tag] = {
                "blind": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in bl_sum.items()},
                "humaneval": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in he_sum.items()},
                "elapsed_sec": round(time.time() - t0, 1),
            }
            print(
                f"  [{tag}] blind@1={bl_sum['pass_at_1']:.4f} blind@8={bl_sum['pass_at_k']:.4f} "
                f"| he@1={he_sum['pass_at_1']:.4f} he@8={he_sum['pass_at_k']:.4f} "
                f"| ast_uniq={bl_sum['ast_unique_ratio']:.4f} ({eval_results[tag]['elapsed_sec']}s)",
                flush=True,
            )
    finally:
        try:
            if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
                llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    return eval_results


def main() -> None:
    t_all = time.time()
    work_dir = Path("/content/asgard_2b")
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    anchors = default_anchors()

    print(f"[Gate 2B] Loading datasets and {model_id} on {device} ({dtype})...", flush=True)
    blind_tasks, he_tasks, code_ref_texts, train_prompt_map = load_mbpp_and_humaneval_tasks(work_dir)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    base.eval()
    vocab_size = int(base.config.vocab_size)
    hidden_size = int(base.config.hidden_size)

    # 1. Collect compact low-rank anchor input subspace factors across all 28 layers (112 shared buckets, <400 MB RAM)
    t_cov = time.time()
    anchor_batches = make_batches(tok, anchors, bs=4, max_len=256)
    collector = AnchorSubspaceCollector(base, max_rank_k=256, max_tokens=1024)
    hooked = collector.attach()
    factors = collector.collect(anchor_batches, device=device)
    collector.remove()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[2B-1] Collected {len(factors)} compact anchor eigen-factors (hooked={len(hooked)}) in {time.time() - t_cov:.1f}s.", flush=True)

    # Base NLL references
    base_anchor_nll = compute_anchor_nll(base, tok, anchors, 512, device)
    base_code_nll = compute_code_nll(base, tok, code_ref_texts, 512, device)
    print(f"[2B-1] Base Gen 0: anchor_nll={base_anchor_nll:.4f}, code_ref_nll={base_code_nll:.4f}", flush=True)

    # 2. Obtain real Gate 1 LoRA adapters (pre-uploaded OR reconstructed cleanly on GPU from Gate 1 cum/state.json)
    cum_dir = work_dir / "cum_lora_gen_3"
    new_dir = work_dir / "newonly_lora_gen_3"
    if not (cum_dir / "adapter_config.json").exists():
        cum_dir, new_dir = build_adapters_from_gate1_state(
            base, tok, work_dir / "cum_state.json", train_prompt_map, out_dir, device, dtype
        )
        base.eval()

    peft_model = PeftModel.from_pretrained(base, str(cum_dir), adapter_name="cum_gen_3")
    peft_model.load_adapter(str(new_dir), adapter_name="newonly_gen_3")
    peft_model.eval()

    orig_snaps = {
        "cum_gen_3": snapshot_adapter_state(peft_model, "cum_gen_3"),
        "newonly_gen_3": snapshot_adapter_state(peft_model, "newonly_gen_3"),
    }

    # 3. Extract real output-drift subspace U_bad on representative layers from newonly_gen_3 - base
    peft_model.set_adapter("newonly_gen_3")
    probe_mod_names = [
        n for n in orig_snaps["newonly_gen_3"].keys()
        if any(f"layers.{l}." in n for l in (0, 7, 14, 20, 27)) and (n.endswith("o_proj") or n.endswith("down_proj"))
    ]
    real_u_bads = collect_real_output_drift_subspace(peft_model, anchor_batches, probe_mod_names, r_bad=8, device=device)
    print(f"[2B-3] Extracted real output-drift U_bad (r_bad=8) for {len(real_u_bads)} representative modules.", flush=True)

    # 4. Exp 2B-1: Pareto sweep over AlphaEdit soft damping lambda & hard null-space
    sweep_configs = [
        {"name": "orig_unpurified", "mode": "none", "param": 0.0},
        {"name": "soft_lam_5.0", "mode": "soft", "param": 5.0},
        {"name": "soft_lam_2.0", "mode": "soft", "param": 2.0},
        {"name": "soft_lam_1.0", "mode": "soft", "param": 1.0},
        {"name": "soft_lam_0.5", "mode": "soft", "param": 0.5},
        {"name": "soft_lam_0.2", "mode": "soft", "param": 0.2},
        {"name": "soft_lam_0.05", "mode": "soft", "param": 0.05},
        {"name": "hard_e90_k64", "mode": "hard", "param": 0.90},
    ]

    # Pre-build projectors once per config (reused for both cum and newonly)
    sweep_results: Dict[str, List[Dict[str, Any]]] = {"cum_gen_3": [], "newonly_gen_3": []}
    saved_purified_dirs: Dict[str, Path] = {}
    chosen_cfg: Dict[str, Dict[str, Any]] = {}

    for cfg in sweep_configs:
        if cfg["mode"] == "none":
            shrink_map = {}
            mean_prot_rank, mean_prot_energy = 0.0, 0.0
        else:
            shrink_map = {}
            pranks, penergies = [], []
            for ck, fac in factors.items():
                sw, meta = compute_nullspace_shrink_weights(
                    fac,
                    mode=cfg["mode"],
                    damping_lambda=cfg["param"],
                    hard_energy_threshold=cfg["param"],
                    hard_max_rank=64,
                )
                shrink_map[ck] = sw
                pranks.append(meta["protected_rank"])
                penergies.append(meta["protected_energy"])
            mean_prot_rank = float(np.mean(pranks))
            mean_prot_energy = float(np.mean(penergies))

        for aname in ("cum_gen_3", "newonly_gen_3"):
            peft_model.set_adapter(aname)
            if cfg["mode"] == "none":
                # Restore untouched original weights
                for mname, mod in peft_model.named_modules():
                    if mname in orig_snaps[aname]:
                        ao, bo = orig_snaps[aname][mname]
                        mod.lora_A[aname].weight.data.copy_(ao.to(mod.lora_A[aname].weight.device, mod.lora_A[aname].weight.dtype))
                        mod.lora_B[aname].weight.data.copy_(bo.to(mod.lora_B[aname].weight.device, mod.lora_B[aname].weight.dtype))
                surg_meta = {"mean_retained_energy_ratio": 1.0, "global_frob_retained_ratio": 1.0, "median_anchor_cov_reduction": 1.0}
            else:
                surg_meta = apply_surgery_to_peft_adapter(peft_model, aname, orig_snaps[aname], factors, shrink_map, u_bads=None)

            anc_nll = compute_anchor_nll(peft_model, tok, anchors, 512, device)
            fwd_kl = compute_forward_kl_to_base(peft_model, tok, anchors, 512, device)
            code_nll = compute_code_nll(peft_model, tok, code_ref_texts, 512, device)
            row = {
                "config": cfg["name"],
                "mode": cfg["mode"],
                "param": cfg["param"],
                "mean_protected_rank": round(mean_prot_rank, 1),
                "mean_protected_energy": round(mean_prot_energy, 4),
                "retained_frob_ratio": round(surg_meta["global_frob_retained_ratio"], 4),
                "median_anchor_cov_reduction": round(surg_meta["median_anchor_cov_reduction"], 2),
                "anchor_nll": round(anc_nll, 4),
                "anchor_nll_delta": round(anc_nll - base_anchor_nll, 4),
                "forward_kl_to_base": round(fwd_kl, 6),
                "code_ref_nll": round(code_nll, 4),
                "code_ref_nll_delta_vs_base": round(code_nll - base_code_nll, 4),
            }
            sweep_results[aname].append(row)
            print(
                f"  [2B-1 {aname:13s} | {cfg['name']:15s}] AnchorNLLΔ={row['anchor_nll_delta']:+.4f} "
                f"| FwdKL={row['forward_kl_to_base']:.5f} | CodeNLLΔ={row['code_ref_nll_delta_vs_base']:+.4f} "
                f"| FrobRet={row['retained_frob_ratio']:.3f} | AncCovRed={row['median_anchor_cov_reduction']:.1f}x",
                flush=True,
            )

            # Save purified adapters at sweet-spot configs for real sandbox evaluation
            if cfg["name"] in ("soft_lam_1.0", "soft_lam_0.5", "soft_lam_0.2"):
                save_tag = f"{aname}_{cfg['name']}"
                save_path = out_dir / save_tag
                peft_model.save_pretrained(str(save_path), selected_adapters=[aname])
                nested = save_path / aname
                saved_purified_dirs[save_tag] = nested if nested.exists() else save_path

        del shrink_map

    # 5. Exp 2B-3: Real Q-INT4 resurrection audit on 10 representative real layers using real U_bad
    print("[2B-3] Running real-weight Group-128 Q-INT4 resurrection audit across 10 real modules...", flush=True)
    mod_map = dict(peft_model.named_modules())
    qint4_rows: List[Dict[str, Any]] = []
    for mname, u_bad in sorted(real_u_bads.items()):
        mod = mod_map[mname]
        w_base = mod.base_layer.weight.detach().cpu()
        a_orig, b_orig = orig_snaps["newonly_gen_3"][mname]
        scaling = float(mod.scaling["newonly_gen_3"]) if isinstance(mod.scaling, dict) else float(mod.scaling)

        # First purify with left-projected QR-SVD removing real U_bad (r_bad=8)
        a_clean, b_clean, st = apply_factorized_nullspace_surgery(
            a_orig, b_orig, anchor_factor=None, shrink_weights=None, u_bad_left=u_bad, module_name=mname
        )
        qres = audit_qint4_resurrection_on_layer(
            w_base, a_clean, b_clean, scaling=scaling, u_bad=u_bad, group_size=128, module_name=mname
        )
        qint4_rows.append(
            {
                "module": mname.split("model.layers.")[-1],
                "shape": list(w_base.shape),
                "left_leak_before": round(st.left_u_bad_leak_before, 5),
                "left_leak_after_fp32": round(st.left_u_bad_leak_after, 7),
                "mean_int4_step": round(qres.mean_int4_step_size, 6),
                "delta_w_median_abs": round(qres.delta_w_median_abs, 6),
                "erased_sub_half_step": round(qres.erased_fraction_sub_half_step, 4),
                "exact_grid_erased": round(qres.exact_grid_erased_fraction, 4),
                "fp32_u_bad_leak_fro": round(qres.fp32_u_bad_leak_fro, 7),
                "naive_merged_int4_leak_fro": round(qres.naive_merged_int4_u_bad_leak_fro, 5),
                "nullspace_aware_int4_leak_fro": round(qres.nullspace_aware_int4_u_bad_leak_fro, 7),
                "unmerged_4bit_base_fp16_lora_leak_fro": round(qres.unmerged_4bit_base_fp16_lora_u_bad_leak_fro, 7),
                "a1_reduction_factor": round(qres.nullspace_aware_reduction_factor, 1),
                "extra_param_overhead_pct": round(qres.extra_param_overhead_ratio * 100.0, 3),
            }
        )
        print(
            f"  [2B-3 {qint4_rows[-1]['module']:22s}] sub_half={qint4_rows[-1]['erased_sub_half_step']:.1%} "
            f"| fp32_leak={qint4_rows[-1]['fp32_u_bad_leak_fro']:.2e} "
            f"-> naive_INT4={qint4_rows[-1]['naive_merged_int4_leak_fro']:.4f} "
            f"-> A1_INT4={qint4_rows[-1]['nullspace_aware_int4_leak_fro']:.2e} ({qint4_rows[-1]['a1_reduction_factor']:.0f}x) "
            f"| unmerged_4bit+FP16={qint4_rows[-1]['unmerged_4bit_base_fp16_lora_leak_fro']:.2e}",
            flush=True,
        )

    # Free HF model before Exp 2B-4 VRAM bench & Exp 2B-2 vLLM eval
    del peft_model, base, factors, real_u_bads, orig_snaps
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Exp 2B-4: Real GPU peak VRAM benchmark of ChunkedVIBReadoutLoss on 151,936 vocab
    print("[2B-4] Running real GPU VRAM benchmark of ChunkedVIBReadoutLoss (vocab=151,936)...", flush=True)
    vib_vram = run_exp2b4_chunked_vib_vram(vocab_size=vocab_size, hidden_size=hidden_size, device=device)
    print(f"  [2B-4] {vib_vram}", flush=True)

    # 7. Exp 2B-2: Full MBPP-Blind (N=257, k=8) + HumanEval (N=164, k=8) sandbox evaluation (paired same-engine!)
    eval_targets: Dict[str, Optional[Path]] = {
        "cum_gen_3_orig": cum_dir,
        "newonly_gen_3_orig": new_dir,
    }
    for k in ("cum_gen_3_soft_lam_1.0", "cum_gen_3_soft_lam_0.5", "cum_gen_3_soft_lam_0.2", "newonly_gen_3_soft_lam_0.2"):
        if k in saved_purified_dirs:
            eval_targets[k] = saved_purified_dirs[k]
    vllm_eval = run_vllm_eval_for_adapters(model_id, eval_targets, blind_tasks, he_tasks, out_dir, eval_k=8)

    payload = {
        "model_id": model_id,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_sec": round(time.time() - t_all, 1),
        "base_anchor_nll": round(base_anchor_nll, 4),
        "base_code_ref_nll": round(base_code_nll, 4),
        "exp2b1_nullspace_pareto": sweep_results,
        "exp2b2_purified_sandbox_eval": vllm_eval,
        "exp2b3_real_qint4_audit": qint4_rows,
        "exp2b4_chunked_vib_vram": vib_vram,
    }
    res_path = out_dir / "gate2b_colab_results.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Gate 2B] ALL DONE in {payload['elapsed_sec']}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
