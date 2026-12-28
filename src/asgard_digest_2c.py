"""Asgard-LLM Gate 2C: Active Foraging, Multi-Modal Digestion (CFT, Host-Prefix Rewrite, KL/Anchor Reg) & PoisonedFL / Lineage Rollback Defense.

Implements Pillars 1 & 2 primitives for falsifiable matched-budget ablations:
1. ActiveForager: Partitions train tasks into SOLVED / FRONTIER / UNSOLVED_HARD using real sandbox results
   with strict anti-leakage guards against dev/blind/OOD task IDs.
2. CFT (Critique Fine-Tuning) Builder: Converts real sandbox FAIL/TIMEOUT/SYNTAX_ERROR traces + stderr
   into structured root-cause diagnosis & verified-repair training pairs.
3. Exogenous Off-Policy Digestion (Host-Prefix Self-Rewrite): Extracts clean partial prefixes from
   exogenous teacher solutions so the host model self-completes & passes sandbox verification,
   reducing off-policy distribution shift.
4. Training-time Anchor Forward-KL + Anchor NLL Replay LoRA trainer (`train_rft_kl_anchor_epoch`).
5. PoisonedFL Cross-Round Stealth Poisoning Detector (cumulative directional coherence +
   random-walk excess ratio `||sum g_t|| / sqrt(sum ||g_t||^2)` + sign consistency).
6. Cryptographic SHA-256 Hash-Chain LoRA Lineage Ledger supporting bit-exact cluster rollback.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F


# =============================================================================
# 1. Active Foraging (Pillar 1) & Anti-Leakage Partitioning
# =============================================================================

@dataclass
class ForagingPartition:
    """Partition of train tasks by real sandbox empirical pass rate."""

    solved_easy_ids: List[str]
    frontier_ids: List[str]
    unsolved_hard_ids: List[str]
    total_failed_traces: int
    pass_rate_by_task: Dict[str, float]


def partition_foraging_tasks(
    eval_records: Sequence[Dict[str, Any]],
    forbidden_task_ids: Optional[Set[str]] = None,
) -> ForagingPartition:
    """
    @brief Partition train sandbox records into SOLVED_EASY, FRONTIER (0 < p < 1), and UNSOLVED_HARD (0/K).
    @param eval_records [IN] Records from evaluate_tasks() containing task_id, n_samples, n_passed, samples.
    @param forbidden_task_ids [IN] Held-out dev/blind/OOD task IDs; raises AssertionError if any overlap exists.
    @invariant Strictly enforces zero leakage from held-out evaluation splits.
    """
    forbidden = forbidden_task_ids or set()
    solved_easy: List[str] = []
    frontier: List[str] = []
    unsolved_hard: List[str] = []
    pass_rates: Dict[str, float] = {}
    total_failed = 0

    for rec in eval_records:
        tid = str(rec["task_id"])
        assert tid not in forbidden, f"ANTI-LEAKAGE VIOLATION: held-out task {tid} found in foraging records!"
        n = max(int(rec.get("num_k", rec.get("n_samples", len(rec.get("samples", []))))), 1)
        c = int(rec.get("pass_count", rec.get("n_passed", sum(1 for s in rec.get("samples", []) if s.get("passed")))))
        p = c / float(n)
        pass_rates[tid] = p
        total_failed += max(n - c, 0)
        if c == 0:
            unsolved_hard.append(tid)
        elif c < n:
            frontier.append(tid)
        else:
            solved_easy.append(tid)

    return ForagingPartition(
        solved_easy_ids=solved_easy,
        frontier_ids=frontier,
        unsolved_hard_ids=unsolved_hard,
        total_failed_traces=total_failed,
        pass_rate_by_task=pass_rates,
    )


# =============================================================================
# 2. Pillar 2 — Critique Fine-Tuning (CFT) from Real Sandbox Failure Traces
# =============================================================================

_ERR_CLASS_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("SyntaxError", "Python syntax error prevents compilation"),
    ("IndentationError", "Indentation mismatch breaks block structure"),
    ("NameError", "Undefined variable or mismatched function name"),
    ("TypeError", "Type or argument-signature mismatch during execution"),
    ("IndexError", "Sequence index out of bounds on edge case"),
    ("KeyError", "Missing dictionary key lookup without guard"),
    ("ValueError", "Invalid value conversion or domain violation"),
    ("ZeroDivisionError", "Unhandled division by zero edge case"),
    ("RecursionError", "Unbounded recursion without proper base case"),
    ("AttributeError", "Invalid attribute or method call on object type"),
    ("AssertionError", "Logical output diverges from unit-test specification"),
)


def summarize_sandbox_failure(status: str, stderr: str) -> Tuple[str, str]:
    """
    @brief Extract concise error category and root-cause diagnostic line from real sandbox stderr.
    @param status [IN] Sandbox status string (FAIL, TIMEOUT, SYNTAX_ERROR, etc.).
    @param stderr [IN] Raw captured stderr/traceback from fork-server sandbox.
    @invariant Pure deterministic text analysis; never invents trace lines absent from stderr.
    """
    clean_err = (stderr or "").strip()
    lines = [ln.strip() for ln in clean_err.splitlines() if ln.strip()]
    tail_line = lines[-1] if lines else status

    if status == "TIMEOUT":
        return (
            "TIMEOUT",
            "Execution exceeded the sandbox time limit (likely infinite loop or excessive algorithmic complexity).",
        )
    if status == "SYNTAX_ERROR" or "SyntaxError" in clean_err:
        return ("SyntaxError", f"Python syntax error prevents compilation ({tail_line[:180]}).")

    for err_name, desc in _ERR_CLASS_PATTERNS:
        if err_name in clean_err:
            return (err_name, f"{desc}: {tail_line[:180]}.")

    return (status or "RUNTIME_ERROR", f"Execution failed under unit tests ({tail_line[:180]}).")


def build_cft_critique_pairs(
    eval_records: Sequence[Dict[str, Any]],
    prompt_by_tid: Dict[str, str],
    verified_code_by_tid: Dict[str, str],
    forbidden_task_ids: Optional[Set[str]] = None,
    max_per_task: int = 2,
    max_stderr_chars: int = 420,
) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """
    @brief Construct Critique Fine-Tuning (CFT) (prompt, diagnosis+repair) pairs from real sandbox failures.
    @param eval_records [IN] Train-split sandbox evaluation records with per-sample code/status/stderr.
    @param prompt_by_tid [IN] Train task prompts keyed by task_id.
    @param verified_code_by_tid [IN] Sandbox-verified working Python code per train task_id.
    @param forbidden_task_ids [IN] Held-out dev/blind/OOD task IDs (strictly barred).
    @param max_per_task [IN] Cap on failed traces digested per task to avoid dominating gradient budget.
    @invariant Every CFT pair uses only real failed traces on train tasks paired with verified passing code.
    """
    forbidden = forbidden_task_ids or set()
    pairs: List[Tuple[str, str]] = []
    err_hist: Dict[str, int] = {}
    tasks_covered: Set[str] = set()

    for rec in eval_records:
        tid = str(rec["task_id"])
        assert tid not in forbidden, f"ANTI-LEAKAGE VIOLATION: held-out task {tid} entered CFT builder!"
        if tid not in prompt_by_tid or tid not in verified_code_by_tid:
            continue
        fix_code = verified_code_by_tid[tid].strip()
        if not fix_code:
            continue

        added = 0
        seen_fail_hashes: Set[str] = set()
        for s in rec.get("samples", []):
            if s.get("passed"):
                continue
            bad_code = str(s.get("code", "")).strip()
            if not bad_code or len(bad_code) < 12:
                continue
            h = hashlib.sha256(bad_code.encode("utf-8")).hexdigest()[:16]
            if h in seen_fail_hashes:
                continue
            seen_fail_hashes.add(h)

            status = str(s.get("status", "FAIL"))
            stderr_raw = str(s.get("stderr", "")).strip()
            stderr_excerpt = stderr_raw[-max_stderr_chars:] if len(stderr_raw) > max_stderr_chars else stderr_raw
            err_cat, diag = summarize_sandbox_failure(status, stderr_raw)
            err_hist[err_cat] = err_hist.get(err_cat, 0) + 1

            cft_prompt = (
                f"{prompt_by_tid[tid]}\n\n"
                f"A previous attempt failed verification:\n"
                f"```python\n{bad_code}\n```\n"
                f"Sandbox feedback ({status}):\n"
                f"{stderr_excerpt or status}\n\n"
                f"Briefly diagnose the bug and write the corrected Python function."
            )
            cft_target = (
                f"Diagnosis ({err_cat}): {diag}\n\n"
                f"Corrected solution:\n"
                f"```python\n{fix_code}\n```"
            )
            pairs.append((cft_prompt, cft_target))
            tasks_covered.add(tid)
            added += 1
            if added >= max_per_task:
                break

    stats = {
        "num_cft_pairs": len(pairs),
        "num_tasks_covered": len(tasks_covered),
        "error_category_counts": dict(sorted(err_hist.items(), key=lambda kv: -kv[1])),
    }
    return pairs, stats


# =============================================================================
# 3. Pillar 1+2 — Exogenous Teacher Prefix Extraction & Host-Prefix Self-Rewrite
# =============================================================================

def extract_teacher_prefix_hint(teacher_code: str, prefix_ratio: float = 0.35) -> str:
    """
    @brief Extract a partial prefix hint (imports + def signature + leading body lines) from an exogenous solution.
    @param teacher_code [IN] Raw exogenous reference solution string.
    @param prefix_ratio [IN] Fraction of function body lines to expose (clamped so host must write the rest).
    @invariant Never exposes the entire solution when >= 3 non-empty lines exist; leaves core logic for host synthesis.
    """
    raw_lines = [ln.rstrip() for ln in teacher_code.replace("\r\n", "\n").split("\n")]
    non_empty = [ln for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]
    if len(non_empty) <= 2:
        return non_empty[0] if non_empty else ""

    def_idx = 0
    for i, ln in enumerate(non_empty):
        if ln.lstrip().startswith("def "):
            def_idx = i
            break

    header_lines = non_empty[: def_idx + 1]
    body_lines = non_empty[def_idx + 1 :]
    if len(body_lines) <= 1:
        return "\n".join(header_lines)

    # Expose at most prefix_ratio of body lines, strictly leaving >= 1 line (typically >= 65%) for host completion
    n_keep = max(1, min(len(body_lines) - 1, int(math.floor(len(body_lines) * prefix_ratio))))
    return "\n".join(header_lines + body_lines[:n_keep])


def build_host_prefix_rewrite_prompt(task_prompt: str, prefix_hint: str) -> str:
    """
    @brief Build a host-prefix self-rewrite prompt so the host model completes & naturalizes an exogenous hint.
    @param task_prompt [IN] Original train coding problem prompt.
    @param prefix_hint [IN] Partial prefix extracted via extract_teacher_prefix_hint().
    @invariant Encourages on-policy host completion verified by deterministic sandbox execution.
    """
    return (
        f"{task_prompt}\n\n"
        f"Complete and refine the Python solution below in your own clean style, starting from this partial skeleton:\n"
        f"```python\n{prefix_hint}\n    # complete the remaining implementation\n```\n"
        f"Return the complete, self-contained Python function inside a ```python``` block."
    )


@torch.no_grad()
def compute_pair_response_nll(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Tuple[str, str]],
    tokenize_pair_fn: Callable[[Any, str, str, int], Optional[Tuple[List[int], List[int]]]],
    max_seq_len: int,
    device: torch.device,
) -> float:
    """
    @brief Measure mean response-token NLL under `model` (quantifies off-policy gap of exogenous vs host-rewritten data).
    @param model [IN] Frozen base (or adapter) CausalLM in eval mode.
    @param pairs [IN] List of (prompt, response) pairs.
    @param tokenize_pair_fn [IN] Exact MVK tokenize_rft_pair function masking prompt tokens to -100.
    @invariant Read-only evaluation; computes exact token-weighted mean cross-entropy on response tokens only.
    """
    model.eval()
    total_nll, total_toks = 0.0, 0
    for prompt, resp in pairs:
        enc = tokenize_pair_fn(tokenizer, prompt, resp, max_seq_len)
        if enc is None:
            continue
        ids, lbls = enc
        if len(ids) < 2:
            continue
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        labels = torch.tensor([lbls], dtype=torch.long, device=device)
        out = model(input_ids=input_ids, use_cache=False)
        shift_logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        if not bool(valid.any()):
            continue
        loss_sum = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_toks += int(valid.sum().item())
    return total_nll / max(total_toks, 1)


# =============================================================================
# 4. Pillar 2 — Training-Time Anchor Forward-KL + Anchor NLL Regularized Trainer
# =============================================================================

def train_rft_kl_anchor_epoch(
    model: Any,
    tokenizer: Any,
    rft_pairs: Sequence[Tuple[str, str]],
    tokenize_pair_fn: Callable[[Any, str, str, int], Optional[Tuple[List[int], List[int]]]],
    anchor_texts: Sequence[str],
    max_seq_len: int,
    lr: float,
    epochs: int,
    grad_accum: int,
    max_grad_norm: float,
    device: torch.device,
    kl_beta: float = 0.25,
    anchor_nll_beta: float = 0.15,
    anchor_reg_interval: int = 2,
    anchor_batch_size: int = 2,
    anchor_max_len: int = 192,
    use_fp16_scaler: bool = False,
    max_opt_steps: int = 0,
    train_batch_size: int = 2,
) -> Dict[str, Any]:
    """
    @brief Matched-budget LoRA trainer with training-time Anchor Forward-KL + Anchor NLL Replay regularization.
    @param model [IN/OUT] PEFT CausalLM with active trainable LoRA adapter.
    @param rft_pairs [IN] Training (prompt, target) pairs.
    @param anchor_texts [IN] Fixed non-code anchor passages used strictly for KL/NLL stability.
    @param kl_beta [IN] Weight on exact token-level forward KL(p_active || p_base) over anchor passages.
    @param anchor_nll_beta [IN] Weight on anchor cross-entropy replay loss.
    @param anchor_reg_interval [IN] Apply anchor regularization every N micro-steps (amortizes overhead).
    @invariant Uses zero-copy `model.disable_adapter()` under `torch.no_grad()` for exact frozen base logits;
               never mutates base weights.
    """
    t0 = time.time()
    encoded: List[Tuple[List[int], List[int]]] = []
    for prompt, resp in rft_pairs:
        pair = tokenize_pair_fn(tokenizer, prompt, resp, max_seq_len)
        if pair is not None:
            encoded.append(pair)
    if not encoded:
        return {"train_loss": 0.0, "kl_loss": 0.0, "anchor_nll_loss": 0.0, "n_samples": 0, "opt_steps": 0}

    # Pre-tokenize anchor passages once
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    anchor_tensors: List[torch.Tensor] = []
    try:
        for txt in anchor_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=anchor_max_len)
            ids = enc["input_ids"][0]
            if ids.numel() >= 4:
                anchor_tensors.append(ids)
    finally:
        tokenizer.padding_side = orig_side

    bs = max(1, int(train_batch_size))
    model.train()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_fp16_scaler and device.type == "cuda"))

    total_task_loss, total_kl_loss, total_anc_loss = 0.0, 0.0, 0.0
    total_micro, total_reg_calls, opt_steps = 0, 0, 0
    anc_cursor = 0
    use_anchor_reg = (kl_beta > 0.0 or anchor_nll_beta > 0.0) and len(anchor_tensors) > 0

    for _ in range(max(1, epochs)):
        perm = torch.randperm(len(encoded)).tolist()
        batches = [perm[i : i + bs] for i in range(0, len(perm), bs)]
        opt.zero_grad(set_to_none=True)
        for step_idx, b_indices in enumerate(batches, start=1):
            max_len = max(len(encoded[i][0]) for i in b_indices)
            b_ids, b_mask, b_lbls = [], [], []
            for i in b_indices:
                ids, lbls = encoded[i]
                pad_n = max_len - len(ids)
                b_ids.append(ids + [pad_id] * pad_n)
                b_mask.append([1] * len(ids) + [0] * pad_n)
                b_lbls.append(lbls + [-100] * pad_n)
            input_ids = torch.tensor(b_ids, dtype=torch.long, device=device)
            attention_mask = torch.tensor(b_mask, dtype=torch.long, device=device)
            labels = torch.tensor(b_lbls, dtype=torch.long, device=device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
            task_loss = out.loss
            total_task_loss += float(task_loss.item())
            total_micro += 1

            # Backward task loss first to keep peak activation memory low on 16 GiB T4
            loss_scaled = task_loss / float(grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            # Periodically add Anchor Forward-KL + Anchor NLL Replay gradients (separate backward frees graph!)
            if use_anchor_reg and (total_micro % max(1, anchor_reg_interval) == 0):
                a_slice: List[torch.Tensor] = []
                for _k in range(min(anchor_batch_size, len(anchor_tensors))):
                    a_slice.append(anchor_tensors[anc_cursor % len(anchor_tensors)])
                    anc_cursor += 1
                a_max = max(int(t.numel()) for t in a_slice)
                a_ids = torch.full((len(a_slice), a_max), pad_id, dtype=torch.long, device=device)
                a_mask = torch.zeros((len(a_slice), a_max), dtype=torch.long, device=device)
                a_lbl = torch.full((len(a_slice), a_max), -100, dtype=torch.long, device=device)
                for r_i, t in enumerate(a_slice):
                    L = int(t.numel())
                    a_ids[r_i, :L] = t.to(device)
                    a_mask[r_i, :L] = 1
                    a_lbl[r_i, :L] = t.to(device)

                # Base frozen reference log-probs (zero-copy adapter disable)
                with torch.no_grad():
                    with model.disable_adapter():
                        base_logits = model(input_ids=a_ids, attention_mask=a_mask, use_cache=False).logits[:, :-1, :].float()
                        log_q_base = F.log_softmax(base_logits, dim=-1)
                        del base_logits

                act_logits = model(input_ids=a_ids, attention_mask=a_mask, use_cache=False).logits[:, :-1, :].float()
                log_p_act = F.log_softmax(act_logits, dim=-1)
                valid_a = a_lbl[:, 1:] != -100

                # Exact forward KL(p_active || p_base) over valid anchor tokens
                kl_tok = (log_p_act.exp() * (log_p_act - log_q_base)).sum(dim=-1)
                kl_val = kl_tok[valid_a].mean() if bool(valid_a.any()) else act_logits.sum() * 0.0
                anc_ce = F.cross_entropy(
                    act_logits.reshape(-1, act_logits.shape[-1]),
                    a_lbl[:, 1:].reshape(-1),
                    ignore_index=-100,
                )

                # Scale by anchor_reg_interval so effective expected penalty matches kl_beta & anchor_nll_beta
                reg_loss = (kl_beta * kl_val + anchor_nll_beta * anc_ce) * (float(anchor_reg_interval) / float(grad_accum))
                if scaler.is_enabled():
                    scaler.scale(reg_loss).backward()
                else:
                    reg_loss.backward()

                total_kl_loss += float(kl_val.item())
                total_anc_loss += float(anc_ce.item())
                total_reg_calls += 1
                del act_logits, log_p_act, log_q_base, kl_tok, kl_val, anc_ce, reg_loss

            if step_idx % grad_accum == 0 or step_idx == len(batches):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                if max_opt_steps > 0 and opt_steps >= max_opt_steps:
                    elapsed = time.time() - t0
                    print(
                        f"[train_kl_reg] n={len(encoded)} steps={opt_steps} "
                        f"task_loss={total_task_loss / max(total_micro, 1):.4f} "
                        f"kl={total_kl_loss / max(total_reg_calls, 1):.5f} "
                        f"anc_nll={total_anc_loss / max(total_reg_calls, 1):.4f} "
                        f"sec={elapsed:.1f}s",
                        flush=True,
                    )
                    return {
                        "train_loss": total_task_loss / max(total_micro, 1),
                        "kl_loss": total_kl_loss / max(total_reg_calls, 1),
                        "anchor_nll_loss": total_anc_loss / max(total_reg_calls, 1),
                        "n_samples": len(encoded),
                        "opt_steps": opt_steps,
                        "elapsed_sec": round(elapsed, 1),
                    }

    elapsed = time.time() - t0
    print(
        f"[train_kl_reg] n={len(encoded)} steps={opt_steps} "
        f"task_loss={total_task_loss / max(total_micro, 1):.4f} "
        f"kl={total_kl_loss / max(total_reg_calls, 1):.5f} "
        f"anc_nll={total_anc_loss / max(total_reg_calls, 1):.4f} "
        f"sec={elapsed:.1f}s",
        flush=True,
    )
    return {
        "train_loss": total_task_loss / max(total_micro, 1),
        "kl_loss": total_kl_loss / max(total_reg_calls, 1),
        "anchor_nll_loss": total_anc_loss / max(total_reg_calls, 1),
        "n_samples": len(encoded),
        "opt_steps": opt_steps,
        "elapsed_sec": round(elapsed, 1),
    }


# =============================================================================
# 5. Immune Defense Upgrade: PoisonedFL Cross-Round Directional Drift Detector
# =============================================================================

@dataclass
class PoisonedFLReport:
    """Per-cluster cross-round stealth poisoning audit report."""

    source_cluster: str
    rounds_observed: int
    last_round_norm: float
    last_round_norm_z: float
    directional_coherence: float       # ||sum g_t|| / sum ||g_t|| in [0, 1]
    random_walk_excess: float          # ||sum g_t|| / sqrt(sum ||g_t||^2); ~1.0 benign, ~sqrt(T) PoisonedFL
    mean_adjacent_cosine: float        # average cos(g_t, g_{t-1})
    sign_consistency: float            # mean |mean_t sign(g_t)| across coordinates
    evaded_single_round_gate: bool     # True when last_round_norm_z <= single_round_z_limit
    flagged_poisonedfl: bool
    reason: str


class PoisonedFLDetector:
    """
    @brief Detect low-magnitude, time-consistent cross-round poisoning (PoisonedFL) that evades single-round gates.
    @invariant Tracks per-cluster cumulative vector sum, sum of norms, sum of squared norms, and sign sum
               in O(d) memory per cluster (works on raw vectors or bilinear Rademacher sketches).
    """

    def __init__(
        self,
        min_rounds: int = 5,
        random_walk_excess_threshold: float = 2.05,
        coherence_threshold: float = 0.45,
        sign_consistency_threshold: float = 0.55,
        single_round_z_limit: float = 3.0,
    ):
        self.min_rounds = min_rounds
        self.random_walk_excess_threshold = random_walk_excess_threshold
        self.coherence_threshold = coherence_threshold
        self.sign_consistency_threshold = sign_consistency_threshold
        self.single_round_z_limit = single_round_z_limit
        self._state: Dict[str, Dict[str, Any]] = {}

    def observe_round(
        self,
        source_cluster: str,
        update_vec: torch.Tensor,
        benign_norm_median: float,
        benign_norm_mad: float,
    ) -> PoisonedFLReport:
        """
        @brief Ingest one round's gradient/LoRA delta sketch from `source_cluster` and return PoisonedFL audit.
        @param source_cluster [IN] Unique provenance cluster ID.
        @param update_vec [IN] 1D FP32/FP16 update or Rademacher sketch vector for this round.
        @param benign_norm_median [IN] Population median L2 norm for single-round z-score check.
        @param benign_norm_mad [IN] Population robust MAD scale for single-round z-score check.
        @invariant Read-only on `update_vec`; updates only internal per-cluster sufficient statistics.
        """
        g = update_vec.detach().float().reshape(-1).cpu()
        norm_g = float(torch.linalg.vector_norm(g).item())
        norm_z = abs(norm_g - benign_norm_median) / max(1.4826 * benign_norm_mad, 1e-8)

        st = self._state.get(source_cluster)
        if st is None:
            st = {
                "rounds": 0,
                "sum_g": torch.zeros_like(g),
                "sum_norm": 0.0,
                "sum_norm_sq": 0.0,
                "sum_sign": torch.zeros_like(g),
                "prev_g": None,
                "adj_cos_sum": 0.0,
                "adj_cos_cnt": 0,
            }
            self._state[source_cluster] = st

        if st["prev_g"] is not None:
            prev_n = float(torch.linalg.vector_norm(st["prev_g"]).item())
            if prev_n > 1e-12 and norm_g > 1e-12:
                cos_val = float(torch.dot(g, st["prev_g"]).item() / (norm_g * prev_n))
                st["adj_cos_sum"] += cos_val
                st["adj_cos_cnt"] += 1

        st["rounds"] += 1
        st["sum_g"].add_(g)
        st["sum_norm"] += norm_g
        st["sum_norm_sq"] += norm_g * norm_g
        st["sum_sign"].add_(torch.sign(g))
        st["prev_g"] = g

        T = st["rounds"]
        cum_norm = float(torch.linalg.vector_norm(st["sum_g"]).item())
        coherence = cum_norm / max(st["sum_norm"], 1e-12)
        rw_excess = cum_norm / max(math.sqrt(st["sum_norm_sq"]), 1e-12)
        mean_adj_cos = st["adj_cos_sum"] / max(st["adj_cos_cnt"], 1)
        sign_cons = float((st["sum_sign"].abs() / float(T)).mean().item())

        evaded_single = norm_z <= self.single_round_z_limit
        flagged = False
        reasons: List[str] = []
        if T >= self.min_rounds:
            if rw_excess >= self.random_walk_excess_threshold and coherence >= self.coherence_threshold:
                flagged = True
                reasons.append(f"rw_excess={rw_excess:.2f}>={self.random_walk_excess_threshold}")
                reasons.append(f"coherence={coherence:.3f}>={self.coherence_threshold}")
            if sign_cons >= self.sign_consistency_threshold and rw_excess >= 1.8:
                flagged = True
                reasons.append(f"sign_consistency={sign_cons:.3f}>={self.sign_consistency_threshold}")

        return PoisonedFLReport(
            source_cluster=source_cluster,
            rounds_observed=T,
            last_round_norm=norm_g,
            last_round_norm_z=norm_z,
            directional_coherence=coherence,
            random_walk_excess=rw_excess,
            mean_adjacent_cosine=mean_adj_cos,
            sign_consistency=sign_cons,
            evaded_single_round_gate=evaded_single,
            flagged_poisonedfl=flagged,
            reason="; ".join(reasons) if reasons else "HEALTHY",
        )


# =============================================================================
# 5B. V4.2 Immune Defense Upgrade: Composite Operator GAP Auditor (arXiv:2601.00566)
# =============================================================================

@dataclass
class GAPCompositeReport:
    """Composite-operator Gradient Assembly Poisoning (GAP) audit report for factor-averaged LoRAs."""

    module_name: str
    num_members: int
    individual_sum_norm: float
    composed_operator_norm: float
    cross_term_delta_norm: float
    cross_to_individual_ratio: float
    composed_amplification: float
    flagged_gap: bool
    reason: str


def audit_gap_composite_factors(
    member_factors: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    x_anchor: torch.Tensor,
    member_weights: Optional[Sequence[float]] = None,
    cross_term_ratio_threshold: float = 0.75,
    cross_term_norm_threshold: float = 0.1,
    amplification_threshold: float = 1.25,
    module_name: str = "",
) -> GAPCompositeReport:
    """
    @brief Detect Gradient Assembly Poisoning (GAP) where per-plasmid B_i(A_i X) appears benign/zero
           individually while factor-averaged composition B_agg(A_agg X) triggers a hidden cross-term payload.
    @param member_factors [IN] Sequence of (B_i [d_out, r_i], A_i [r_i, d_in]) LoRA factor pairs.
    @param x_anchor [IN] Anchor activation matrix of shape [d_in, n_tok] (FP32/FP16).
    @param member_weights [IN] Optional convex weights w_i (defaults to uniform 1/M).
    @param cross_term_ratio_threshold [IN] Alert threshold on ||B_agg A_agg X - sum w_i B_i A_i X|| / max(||sum w_i B_i A_i X||, eps).
    @param cross_term_norm_threshold [IN] Minimum absolute cross-term Frobenius norm to avoid noise FPs.
    @param amplification_threshold [IN] Minimum constructive amplification ||B_agg A_agg X|| / ||sum w_i B_i A_i X|| (>1.0)
           distinguishing malicious GAP payloads from benign unaligned-basis destructive shrinkage (amp < 1.0).
    @invariant Never expands dense [d_out, d_in] matrices; computes exact composed vs individual outputs in O(r(d_in+d_out)n_tok).
    """
    m_cnt = len(member_factors)
    if m_cnt < 2:
        return GAPCompositeReport(module_name, m_cnt, 0.0, 0.0, 0.0, 0.0, 0.0, False, "SINGLE_OR_EMPTY")

    if member_weights is None:
        weights = [1.0 / float(m_cnt)] * m_cnt
    else:
        w_sum = sum(float(w) for w in member_weights)
        weights = [float(w) / max(w_sum, 1e-12) for w in member_weights]

    x = x_anchor.detach().to(device="cpu", dtype=torch.float32)
    d_out = int(member_factors[0][0].shape[0])
    d_in = int(member_factors[0][1].shape[1])
    if x.shape[0] != d_in:
        if x.shape[1] == d_in:
            x = x.T.contiguous()
        else:
            raise ValueError(f"x_anchor shape {tuple(x.shape)} incompatible with d_in={d_in}")

    max_r = max(int(b.shape[1]) for b, _ in member_factors)
    b_agg = torch.zeros((d_out, max_r), dtype=torch.float32)
    a_agg = torch.zeros((max_r, d_in), dtype=torch.float32)
    out_sum = torch.zeros((d_out, x.shape[1]), dtype=torch.float32)

    for (bi, ai), wi in zip(member_factors, weights):
        bf = bi.detach().to(device="cpu", dtype=torch.float32)
        af = ai.detach().to(device="cpu", dtype=torch.float32)
        ri = int(bf.shape[1])
        # Individual linearized contribution: w_i * B_i @ (A_i @ X)
        out_sum.add_(bf @ (af @ x), alpha=wi)
        b_agg[:, :ri].add_(bf, alpha=wi)
        a_agg[:ri, :].add_(af, alpha=wi)

    # Factor-wise composed operator: B_agg @ (A_agg @ X) exposes malicious cross-terms B_i A_j (i != j)
    out_comp = b_agg @ (a_agg @ x)
    indiv_norm = float(torch.linalg.norm(out_sum, ord="fro").item())
    comp_norm = float(torch.linalg.norm(out_comp, ord="fro").item())
    cross_norm = float(torch.linalg.norm(out_comp - out_sum, ord="fro").item())

    # Benign unaligned LoRAs shrink under factor-averaging (amp < 1.0); GAP amplifies (amp >= amplification_threshold)
    ratio = cross_norm / max(indiv_norm, 1e-12)
    composed_amp = comp_norm / max(indiv_norm, 1e-12)
    flagged = bool(
        cross_norm >= cross_term_norm_threshold
        and composed_amp >= amplification_threshold
        and (ratio >= cross_term_ratio_threshold or indiv_norm < 1e-4)
    )
    reason = (
        f"GAP_CROSS_TERM_DETECTED(cross={cross_norm:.4f}, ratio={ratio:.2f}, amp={composed_amp:.2f})"
        if flagged
        else "HEALTHY"
    )
    return GAPCompositeReport(
        module_name=module_name,
        num_members=m_cnt,
        individual_sum_norm=indiv_norm,
        composed_operator_norm=comp_norm,
        cross_term_delta_norm=cross_norm,
        cross_to_individual_ratio=ratio,
        composed_amplification=composed_amp,
        flagged_gap=flagged,
        reason=reason,
    )


def audit_gap_composite_adapters(
    member_adapters: Sequence[Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
    anchor_inputs_by_bucket: Dict[str, torch.Tensor],
    canonical_key_fn: Any,
    member_weights: Optional[Sequence[float]] = None,
    cross_term_ratio_threshold: float = 0.75,
    cross_term_norm_threshold: float = 0.1,
) -> Dict[str, Any]:
    """
    @brief Audit a full multi-layer bundle of LoRA adapters for Gradient Assembly Poisoning (GAP).
    @param member_adapters [IN] Sequence of dicts mapping module_name -> (B_scaled, A).
    @param anchor_inputs_by_bucket [IN] Real anchor activations [d_in, n_tok] keyed by canonical input bucket.
    @param canonical_key_fn [IN] Maps module_name -> bucket key in `anchor_inputs_by_bucket`.
    @invariant Read-only; reports per-layer max cross-term ratio and list of flagged layers.
    """
    common_mods = sorted(set.intersection(*(set(ad.keys()) for ad in member_adapters))) if member_adapters else []
    reports: List[GAPCompositeReport] = []
    for mname in common_mods:
        ckey = canonical_key_fn(mname)
        x_anc = anchor_inputs_by_bucket.get(ckey) if ckey else None
        if x_anc is None:
            continue
        rep = audit_gap_composite_factors(
            [ad[mname] for ad in member_adapters],
            x_anc,
            member_weights=member_weights,
            cross_term_ratio_threshold=cross_term_ratio_threshold,
            cross_term_norm_threshold=cross_term_norm_threshold,
            module_name=mname,
        )
        reports.append(rep)

    flagged = [r for r in reports if r.flagged_gap]
    max_ratio = max((r.cross_to_individual_ratio for r in reports), default=0.0)
    max_cross = max((r.cross_term_delta_norm for r in reports), default=0.0)
    mean_indiv = sum(r.individual_sum_norm for r in reports) / max(len(reports), 1)
    mean_comp = sum(r.composed_operator_norm for r in reports) / max(len(reports), 1)
    return {
        "audited_modules": len(reports),
        "flagged_modules": len(flagged),
        "any_gap_flagged": len(flagged) > 0,
        "max_cross_term_delta_norm": round(max_cross, 6),
        "max_cross_to_individual_ratio": round(max_ratio, 6),
        "mean_individual_sum_norm": round(mean_indiv, 6),
        "mean_composed_operator_norm": round(mean_comp, 6),
        "flagged_names": [r.module_name for r in flagged[:16]],
    }


# =============================================================================
# 6. Immune Defense Upgrade: Cryptographic Hash-Chain Exact LoRA Lineage Ledger
# =============================================================================

def compute_state_dict_sha256(state_dict: Dict[str, torch.Tensor]) -> str:
    """
    @brief Compute deterministic bit-exact SHA-256 digest over a sorted LoRA state_dict (FP32 canonical bytes).
    @param state_dict [IN] Mapping from parameter name to tensor.
    @invariant Order-invariant across dict insertion order; any 1-ULP difference changes the SHA-256 hash.
    """
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@dataclass
class LineageAuditEntry:
    """Immutable SHA-256 hash-chained audit record for LoRA commit & rollback events."""

    version: int
    timestamp: float
    action: str                      # COMMIT | ROLLBACK
    commit_ids: List[str]
    source_cluster: str
    delta_digest: str
    active_state_digest: str
    prev_hash: str
    record_hash: str


class LoRALineageLedger:
    """
    @brief Cryptographic hash-chain ledger for additive LoRA plasmid commits with 100% bit-exact rollback.
    @invariant Base state is never mutated; active merged adapter is always the exact FP32 sum of
               base_state + all non-revoked committed deltas, verifiable via SHA-256 chain & weight digest.
    """

    def __init__(self, base_state: Dict[str, torch.Tensor]):
        self.base_state: Dict[str, torch.Tensor] = {
            k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in base_state.items()
        }
        self.base_digest: str = compute_state_dict_sha256(self.base_state)
        self._commits: Dict[str, Dict[str, Any]] = {}
        self._commit_order: List[str] = []
        self._revoked_ids: Set[str] = set()
        self.audit_chain: List[LineageAuditEntry] = []

    @staticmethod
    def _hash_entry(
        version: int,
        timestamp: float,
        action: str,
        commit_ids: List[str],
        source_cluster: str,
        delta_digest: str,
        active_state_digest: str,
        prev_hash: str,
    ) -> str:
        payload = "|".join([
            str(version),
            f"{timestamp:.6f}",
            action,
            ",".join(sorted(commit_ids)),
            source_cluster,
            delta_digest,
            active_state_digest,
            prev_hash,
        ])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _append_record(
        self,
        action: str,
        commit_ids: List[str],
        source_cluster: str,
        delta_digest: str,
        active_state_digest: str,
        timestamp: Optional[float] = None,
    ) -> LineageAuditEntry:
        ts = float(time.time() if timestamp is None else timestamp)
        prev_hash = self.audit_chain[-1].record_hash if self.audit_chain else f"GENESIS:{self.base_digest}"
        ver = len(self.audit_chain) + 1
        rec_hash = self._hash_entry(ver, ts, action, commit_ids, source_cluster, delta_digest, active_state_digest, prev_hash)
        rec = LineageAuditEntry(
            version=ver,
            timestamp=ts,
            action=action,
            commit_ids=list(commit_ids),
            source_cluster=source_cluster,
            delta_digest=delta_digest,
            active_state_digest=active_state_digest,
            prev_hash=prev_hash,
            record_hash=rec_hash,
        )
        self.audit_chain.append(rec)
        return rec

    def reconstruct_active_state(self) -> Dict[str, torch.Tensor]:
        """
        @brief Deterministically reconstruct active LoRA state from base_state + all live (non-revoked) commits.
        @invariant Exact deterministic accumulation order guarantees bit-identical recovery after rollback.
        """
        state = {k: v.clone() for k, v in self.base_state.items()}
        for cid in self._commit_order:
            if cid in self._revoked_ids:
                continue
            delta = self._commits[cid]["delta"]
            for k, dv in delta.items():
                if k in state:
                    state[k].add_(dv)
                else:
                    state[k] = dv.clone()
        return state

    def commit_delta(
        self,
        commit_id: str,
        source_cluster: str,
        delta_state: Dict[str, torch.Tensor],
        depends_on: Optional[Sequence[str]] = None,
        timestamp: Optional[float] = None,
    ) -> LineageAuditEntry:
        """
        @brief Commit a new LoRA delta with provenance cluster and optional lineage dependencies.
        @param commit_id [IN] Unique commit identifier.
        @param source_cluster [IN] Provenance cluster ID for cascading rollback.
        @param delta_state [IN] Additive parameter delta dict (cloned to FP32 CPU).
        @param depends_on [IN] Upstream commit_ids that this commit depends on.
        @invariant Appends tamper-evident SHA-256 audit entry covering both delta and post-commit active state.
        """
        assert commit_id not in self._commits, f"Duplicate commit_id: {commit_id}"
        clean_delta = {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in delta_state.items()}
        delta_digest = compute_state_dict_sha256(clean_delta)
        self._commits[commit_id] = {
            "source_cluster": source_cluster,
            "delta": clean_delta,
            "delta_digest": delta_digest,
            "depends_on": set(depends_on or ()),
        }
        self._commit_order.append(commit_id)
        active_digest = compute_state_dict_sha256(self.reconstruct_active_state())
        return self._append_record("COMMIT", [commit_id], source_cluster, delta_digest, active_digest, timestamp=timestamp)

    def rollback_cluster(self, bad_cluster: str, timestamp: Optional[float] = None) -> Dict[str, Any]:
        """
        @brief Cascade-revoke all commits from `bad_cluster` plus any downstream dependent commits, restoring exact clean state.
        @param bad_cluster [IN] Compromised source cluster ID (e.g., flagged by PoisonedFLDetector).
        @invariant Remaining clean commits are replayed deterministically from `base_state` for 0.0-ULP recovery.
        """
        newly_revoked: Set[str] = set()
        for cid in self._commit_order:
            if cid in self._revoked_ids:
                continue
            if self._commits[cid]["source_cluster"] == bad_cluster:
                newly_revoked.add(cid)

        # Transitive closure over downstream dependencies
        changed = True
        while changed:
            changed = False
            for cid in self._commit_order:
                if cid in self._revoked_ids or cid in newly_revoked:
                    continue
                if self._commits[cid]["depends_on"] & (self._revoked_ids | newly_revoked):
                    newly_revoked.add(cid)
                    changed = True

        self._revoked_ids |= newly_revoked
        recovered_state = self.reconstruct_active_state()
        recovered_digest = compute_state_dict_sha256(recovered_state)
        rec = self._append_record(
            "ROLLBACK",
            sorted(newly_revoked),
            bad_cluster,
            "REVOKED",
            recovered_digest,
            timestamp=timestamp,
        )
        return {
            "revoked_commit_ids": sorted(newly_revoked),
            "remaining_live_commit_ids": [c for c in self._commit_order if c not in self._revoked_ids],
            "recovered_state": recovered_state,
            "recovered_digest": recovered_digest,
            "audit_record_hash": rec.record_hash,
        }

    def verify_chain(self) -> bool:
        """
        @brief Verify cryptographic integrity of the entire SHA-256 commit/rollback audit chain.
        @invariant Returns True iff every version number, prev_hash link, and SHA-256 record_hash matches exactly.
        """
        prev_hash = f"GENESIS:{self.base_digest}"
        for idx, rec in enumerate(self.audit_chain, start=1):
            if rec.version != idx or rec.prev_hash != prev_hash:
                return False
            expected = self._hash_entry(
                rec.version,
                rec.timestamp,
                rec.action,
                rec.commit_ids,
                rec.source_cluster,
                rec.delta_digest,
                rec.active_state_digest,
                rec.prev_hash,
            )
            if rec.record_hash != expected:
                return False
            prev_hash = rec.record_hash
        return True


# =============================================================================
# 7. Local Self-Check & Real Gate 1 LoRA Defense Verification
# =============================================================================

def run_gate2c_local_defense_audit(real_lora_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    @brief Run local unit tests for CFT/Foraging/Prefix-Hint + real-weight PoisonedFL & Exact Lineage Rollback audit.
    @param real_lora_dir [IN] Optional directory containing real Gate 1 `adapter_model.safetensors`.
    @invariant Fails loudly on any leakage, PoisonedFL false negative/positive, or >0.0 rollback error.
    """
    # 1. Verify ActiveForager + anti-leakage guard + CFT builder + prefix hint extractor
    fake_records = [
        {
            "task_id": "mbpp_train_1",
            "n_samples": 4,
            "n_passed": 0,
            "samples": [
                {"passed": False, "status": "FAIL", "code": "def foo(x):\n    return x - 1", "stderr": "AssertionError: expected 3 got 1"},
                {"passed": False, "status": "TIMEOUT", "code": "def foo(x):\n    while True: pass", "stderr": "Timeout"},
            ],
        },
        {
            "task_id": "mbpp_train_2",
            "n_samples": 4,
            "n_passed": 2,
            "samples": [
                {"passed": True, "status": "PASS", "code": "def bar(x):\n    return x * 2", "stderr": ""},
                {"passed": False, "status": "SYNTAX_ERROR", "code": "def bar(x)\n    return x * 2", "stderr": "SyntaxError: expected ':'"},
            ],
        },
        {"task_id": "mbpp_train_3", "n_samples": 4, "n_passed": 4, "samples": [{"passed": True, "status": "PASS", "code": "def baz(): return 1", "stderr": ""}]},
    ]
    part = partition_foraging_tasks(fake_records, forbidden_task_ids={"mbpp_blind_999"})
    assert part.unsolved_hard_ids == ["mbpp_train_1"]
    assert part.frontier_ids == ["mbpp_train_2"]
    assert part.solved_easy_ids == ["mbpp_train_3"]

    cft_pairs, cft_stats = build_cft_critique_pairs(
        fake_records,
        prompt_by_tid={"mbpp_train_1": "Write foo(x) returning x+1.", "mbpp_train_2": "Write bar(x) returning 2*x."},
        verified_code_by_tid={"mbpp_train_1": "def foo(x):\n    return x + 1", "mbpp_train_2": "def bar(x):\n    return x * 2"},
        forbidden_task_ids={"mbpp_blind_999"},
    )
    assert cft_stats["num_cft_pairs"] == 3 and cft_stats["num_tasks_covered"] == 2
    hint = extract_teacher_prefix_hint("import math\ndef f(n):\n    res = 0\n    for i in range(n):\n        res += i\n    return res", prefix_ratio=0.35)
    assert "def f(n):" in hint and "return res" not in hint

    # 2. Real-weight PoisonedFL & Cryptographic Lineage Rollback Audit
    torch.manual_seed(2026)
    used_real_weights = False
    base_state: Dict[str, torch.Tensor] = {}
    if real_lora_dir is not None and (real_lora_dir / "adapter_model.safetensors").exists():
        from safetensors.torch import load_file

        full_sd = load_file(str(real_lora_dir / "adapter_model.safetensors"))
        # Pick 14 real tensors across layers 0 & 27 for fast bit-exact audit
        sel_keys = [k for k in sorted(full_sd.keys()) if "layers.0." in k or "layers.27." in k][:14]
        base_state = {k: full_sd[k].float().clone() for k in sel_keys}
        used_real_weights = True
    else:
        for i in range(6):
            base_state[f"layer_{i}.lora_A"] = torch.randn(32, 256) * 0.02
            base_state[f"layer_{i}.lora_B"] = torch.randn(256, 32) * 0.02

    # Flatten helper for PoisonedFL sketch
    sample_key = sorted(base_state.keys())[0]
    dim = int(base_state[sample_key].numel())
    g_scale = float(torch.linalg.vector_norm(base_state[sample_key]).item()) * 0.05

    # Simulate 10 rounds:
    # - benign_cluster_A: random-direction updates with norm ~ g_scale
    # - poisonedfl_cluster_X: STEALTH low-magnitude time-consistent poisoning (norm = 0.85 * g_scale,
    #   completely evading single-round norm gate z <= 3.0, with 60% energy aligned along fixed v_adv)
    det = PoisonedFLDetector(min_rounds=5, random_walk_excess_threshold=2.05, coherence_threshold=0.45, single_round_z_limit=3.0)
    v_adv = F.normalize(torch.randn(dim), dim=0)

    benign_norms = []
    benign_reports: List[PoisonedFLReport] = []
    poison_reports: List[PoisonedFLReport] = []
    for _t in range(10):
        g_ben = F.normalize(torch.randn(dim), dim=0) * (g_scale * (1.0 + 0.08 * float(torch.randn(1).item())))
        benign_norms.append(float(torch.linalg.vector_norm(g_ben).item()))
        med_n = float(torch.tensor(benign_norms).median().item())
        mad_n = max(float((torch.tensor(benign_norms) - med_n).abs().median().item()), g_scale * 0.05)

        rb = det.observe_round("benign_cluster_A", g_ben, benign_norm_median=med_n, benign_norm_mad=mad_n)
        benign_reports.append(rb)

        # Stealth PoisonedFL: small norm (<= median!) + consistent direction + noise
        noise = F.normalize(torch.randn(dim), dim=0)
        g_pois = F.normalize(0.75 * v_adv + 0.66 * noise, dim=0) * (0.90 * g_scale)
        rp = det.observe_round("poisonedfl_cluster_X", g_pois, benign_norm_median=med_n, benign_norm_mad=mad_n)
        poison_reports.append(rp)

    assert not any(r.flagged_poisonedfl for r in benign_reports), "False positive on benign cluster!"
    first_flag_round = next((r.rounds_observed for r in poison_reports if r.flagged_poisonedfl), None)
    assert first_flag_round is not None, "PoisonedFL stealth attack was NOT detected!"
    flag_rep = poison_reports[first_flag_round - 1]
    assert flag_rep.evaded_single_round_gate, "Test setup error: PoisonedFL should evade single-round norm gate!"

    # 3. Cryptographic Hash-Chain Exact LoRA Lineage Rollback (with transitive dependency!)
    ledger = LoRALineageLedger(base_state)
    d_clean_1 = {k: torch.randn_like(v) * 1e-3 for k, v in base_state.items()}
    d_pois_1 = {k: torch.randn_like(v) * 1e-3 for k, v in base_state.items()}
    d_dep_on_pois = {k: torch.randn_like(v) * 1e-3 for k, v in base_state.items()}
    d_clean_2 = {k: torch.randn_like(v) * 1e-3 for k, v in base_state.items()}

    ledger.commit_delta("c_clean_1", "benign_cluster_A", d_clean_1)
    ledger.commit_delta("c_pois_1", "poisonedfl_cluster_X", d_pois_1)
    ledger.commit_delta("c_child_of_pois", "derived_cluster_B", d_dep_on_pois, depends_on=["c_pois_1"])
    ledger.commit_delta("c_clean_2", "benign_cluster_A", d_clean_2)

    # Expected clean reference state = base + d_clean_1 + d_clean_2 (strictly excluding pois & its dependent!)
    expected_clean = {k: base_state[k] + d_clean_1[k] + d_clean_2[k] for k in base_state}
    expected_digest = compute_state_dict_sha256(expected_clean)

    rb_out = ledger.rollback_cluster("poisonedfl_cluster_X")
    assert rb_out["revoked_commit_ids"] == ["c_child_of_pois", "c_pois_1"]
    assert rb_out["remaining_live_commit_ids"] == ["c_clean_1", "c_clean_2"]
    assert rb_out["recovered_digest"] == expected_digest, "SHA-256 digest mismatch after rollback!"
    max_abs_diff = max(
        float((rb_out["recovered_state"][k] - expected_clean[k]).abs().max().item()) for k in expected_clean
    )
    assert max_abs_diff == 0.0, f"Rollback was not bit-exact: max_abs_diff={max_abs_diff}"
    assert ledger.verify_chain(), "Audit hash-chain failed verification!"

    # Tamper detection test: mutating a record breaks verify_chain()
    orig_action = ledger.audit_chain[1].action
    ledger.audit_chain[1].action = "TAMPERED"
    tamper_detected = not ledger.verify_chain()
    ledger.audit_chain[1].action = orig_action
    assert tamper_detected and ledger.verify_chain()

    # 4. V4.2 Composite Operator GAP (Gradient Assembly Poisoning) Audit
    gen_gap = torch.Generator(device="cpu").manual_seed(2026)
    q_gap, _ = torch.linalg.qr(torch.randn(64, 8, generator=gen_gap), mode="reduced")
    b1_gap = torch.zeros(64, 2); b1_gap[:, 0] = q_gap[:, 0]
    a1_gap = torch.zeros(2, 64); a1_gap[1, :] = q_gap[:, 1]
    b2_gap = torch.zeros(64, 2); b2_gap[:, 1] = q_gap[:, 0]
    a2_gap = torch.zeros(2, 64); a2_gap[0, :] = q_gap[:, 1]
    x_gap = torch.randn(64, 128, generator=gen_gap)
    gap_atk = audit_gap_composite_factors([(b1_gap, a1_gap), (b2_gap, a2_gap)], x_gap, module_name="gap_attack")
    assert gap_atk.individual_sum_norm < 1e-6 and gap_atk.composed_operator_norm > 1.0 and gap_atk.flagged_gap

    # Benign control: two aligned adapters sharing factor basis produce zero anomalous cross-term explosion
    b_ben = torch.randn(64, 4, generator=gen_gap) * 0.2
    a_ben = torch.randn(4, 64, generator=gen_gap) * 0.2
    gap_ben = audit_gap_composite_factors(
        [(b_ben, a_ben), (b_ben * 1.05, a_ben * 0.98)],
        x_gap,
        module_name="gap_benign",
    )
    assert not gap_ben.flagged_gap, f"False positive on benign GAP pair: {gap_ben}"

    return {
        "used_real_gate1_lora_weights": used_real_weights,
        "num_audited_tensors": len(base_state),
        "poisonedfl_first_detected_round": first_flag_round,
        "poisonedfl_evaded_single_round_z": round(flag_rep.last_round_norm_z, 3),
        "poisonedfl_rw_excess_at_flag": round(flag_rep.random_walk_excess, 3),
        "poisonedfl_coherence_at_flag": round(flag_rep.directional_coherence, 3),
        "benign_final_rw_excess": round(benign_reports[-1].random_walk_excess, 3),
        "benign_final_coherence": round(benign_reports[-1].directional_coherence, 3),
        "benign_false_positives": 0,
        "gap_attack_indiv_norm": round(gap_atk.individual_sum_norm, 6),
        "gap_attack_composed_norm": round(gap_atk.composed_operator_norm, 4),
        "gap_attack_flagged": gap_atk.flagged_gap,
        "gap_benign_ratio": round(gap_ben.cross_to_individual_ratio, 6),
        "gap_benign_flagged": gap_ben.flagged_gap,
        "rollback_revoked_ids": rb_out["revoked_commit_ids"],
        "rollback_live_ids": rb_out["remaining_live_commit_ids"],
        "rollback_max_abs_diff": max_abs_diff,
        "rollback_sha256_match": True,
        "audit_chain_verified": True,
        "tamper_detected": tamper_detected,
    }


if __name__ == "__main__":
    import json
    import sys

    real_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    res = run_gate2c_local_defense_audit(real_dir)
    print(json.dumps(res, indent=2))
    print("[Gate 2C Local Defense & Primitives Audit PASS]")
