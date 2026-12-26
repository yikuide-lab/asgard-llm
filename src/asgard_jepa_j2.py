"""Asgard-JEPA (V4) Gate J2 Core Primitives: 1-Step Detached Joint Latent Outcome Verifier,
Intra-Problem Pairwise Ranking with Epps-Pulley SIGReg, and Anti-Bias Reranking Audit.

Strictly MIT / Apache-2.0 clean-room design grounded in:
  - LR-JEPA's 1-step (d=1) validity vs multi-step (d>=2) collapse on frozen LMs,
  - LeJEPA's Epps-Pulley SIGReg isotropic latent regularization (collapse immunity),
  - Asgard-LLM V3/V4 Frozen Base Core invariance (zero base-weight mutation; shares the
    exact single forward pass already needed for length-normalized logprob scoring).
"""

from __future__ import annotations

import ast
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asgard_jepa_j0 import EppsPulleySIGReg


class LatentOutcomeVerifier1Step(nn.Module):
    """
    @brief Compact (~0.4-1.2M param) 1-step (d=1) detached latent outcome verifier attached
           strictly on top of frozen LLM hidden states (zero base-core mutation).
    @param in_dim [IN] Input concatenated latent dimension (e.g. `2*D` or `3*D`).
    @param hidden_dim [IN] Bottleneck MLP hidden width (default `256`).
    @param dropout [IN] Dropout rate in hidden bottleneck for small-sample generalization.
    @invariant Operates exclusively on detached FP32 hidden vectors; exposes both scalar
               verification logit and pre-head latent embedding `z` for SIGReg regularization.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.in_norm = nn.LayerNorm(self.in_dim)
        self.drop = nn.Dropout(self.dropout_p)
        if self.hidden_dim > 0:
            self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
            self.act = nn.GELU()
            self.z_norm = nn.LayerNorm(self.hidden_dim)
            self.head = nn.Linear(self.hidden_dim, 1)
        else:
            # Ultra-compact linear 1-step probe (`hidden_dim=0`, ~D_in params) for overfitting control
            self.fc1 = None
            self.act = None
            self.z_norm = None
            self.head = nn.Linear(self.in_dim, 1)

    def forward_with_latent(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        @brief Compute verification logits `[...,]` and regularized bottleneck latent `z [..., hidden_dim]`.
        @param x [IN] Detached frozen-backbone latent features `[..., in_dim]`.
        @invariant Output `logits` has shape `x.shape[:-1]`; `z` has unit-scale LayerNorm geometry.
        """
        xf = x.float()
        h = self.in_norm(xf)
        if self.fc1 is not None and self.act is not None and self.z_norm is not None:
            # Apply LayerNorm strictly BEFORE Dropout so SIGReg sees clean representations
            # and train/eval LayerNorm variance is never skewed by dropout masking.
            z = self.z_norm(self.act(self.fc1(h)))
        else:
            z = h
        logits = self.head(self.drop(z)).squeeze(-1)
        return logits, z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        @brief Return scalar verification logits `[...,]` for candidate ranking.
        @param x [IN] Detached frozen-backbone latent features `[..., in_dim]`.
        @invariant Read-only during inference; identical output to `forward_with_latent(x)[0]`.
        """
        logits, _ = self.forward_with_latent(x)
        return logits


def compute_pairwise_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.0,
) -> Tuple[torch.Tensor, int]:
    """
    @brief Compute exact intra-problem Bradley-Terry / pairwise margin logistic loss over all
           `(pass, fail)` pairs inside one task's `k` candidates.
    @param scores [IN] 1D tensor `[K]` of candidate scores for one problem.
    @param labels [IN] 1D binary/bool tensor `[K]` (`1` = PASS, `0` = FAIL).
    @param margin [IN] Optional additive score margin (`softplus(-(s_pos - s_neg - margin))`).
    @invariant Returns `(zero_loss, 0)` cleanly when all candidates pass or all fail (no NaN).
    """
    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    n_pos = int(pos_mask.sum().item())
    n_neg = int(neg_mask.sum().item())
    if n_pos == 0 or n_neg == 0:
        return scores.sum() * 0.0, 0
    s_pos = scores[pos_mask].unsqueeze(1)  # [P, 1]
    s_neg = scores[neg_mask].unsqueeze(0)  # [1, N]
    diff = s_pos - s_neg - float(margin)
    loss = F.softplus(-diff).mean()
    return loss, n_pos * n_neg


def train_latent_verifier_1step(
    train_feats: Sequence[np.ndarray],
    train_labels: Sequence[np.ndarray],
    dev_feats: Sequence[np.ndarray],
    dev_labels: Sequence[np.ndarray],
    hidden_dim: int = 256,
    dropout: float = 0.25,
    lr: float = 5e-4,
    weight_decay: float = 3e-2,
    epochs: int = 35,
    batch_tasks: int = 16,
    bce_weight: float = 0.25,
    sigreg_weight: float = 0.05,
    margin: float = 0.2,
    seed: int = 2026,
    device: Optional[torch.device] = None,
) -> Tuple[LatentOutcomeVerifier1Step, Dict[str, Any]]:
    """
    @brief Train `LatentOutcomeVerifier1Step` strictly on `MBPP-Train` candidate pools and
           select the best checkpoint strictly on held-out `MBPP-Dev` intra-problem AUROC + Rerank@1.
    @param train_feats [IN] List of `[K, D_in]` float arrays per training task.
    @param train_labels [IN] List of `[K]` binary pass/fail arrays per training task.
    @param dev_feats [IN] Held-out validation task features (used ONLY for model selection).
    @param dev_labels [IN] Held-out validation pass/fail labels.
    @invariant Never touches Blind/HumanEval test tasks; restores best Dev state_dict before returning.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = int(train_feats[0].shape[-1])

    # Fit per-feature standardization strictly on training tasks (zero leakage from dev/test).
    all_tr = np.concatenate([np.asarray(f, dtype=np.float32) for f in train_feats], axis=0)
    feat_mean = all_tr.mean(axis=0, keepdims=True)
    feat_std = np.maximum(all_tr.std(axis=0, keepdims=True), 1e-5)

    def _norm(x: np.ndarray) -> torch.Tensor:
        arr = (np.asarray(x, dtype=np.float32) - feat_mean) / feat_std
        return torch.from_numpy(arr).to(device=dev, dtype=torch.float32)

    tr_x = [_norm(f) for f in train_feats]
    tr_y = [torch.tensor(y, dtype=torch.float32, device=dev) for y in train_labels]
    dv_x = [_norm(f) for f in dev_feats]

    model = LatentOutcomeVerifier1Step(in_dim=in_dim, hidden_dim=hidden_dim, dropout=dropout).to(dev)
    sigreg = EppsPulleySIGReg(num_slices=64, t_max=3.0, n_points=17, seed=seed).to(dev) if sigreg_weight > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)

    best_score = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_dev_metrics: Dict[str, float] = {}

    n_tasks = len(tr_x)
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tasks)
        for s in range(0, n_tasks, batch_tasks):
            batch_idx = order[s : s + batch_tasks]
            opt.zero_grad(set_to_none=True)
            rank_losses: List[torch.Tensor] = []
            bce_losses: List[torch.Tensor] = []
            z_list: List[torch.Tensor] = []
            for ti in batch_idx:
                logits, z = model.forward_with_latent(tr_x[int(ti)])
                y = tr_y[int(ti)]
                r_loss, n_pairs = compute_pairwise_ranking_loss(logits, y, margin=margin)
                if n_pairs > 0:
                    rank_losses.append(r_loss)
                bce_losses.append(F.binary_cross_entropy_with_logits(logits, y))
                z_list.append(z)
            if not rank_losses:
                continue
            loss = torch.stack(rank_losses).mean()
            if bce_weight > 0.0 and bce_losses:
                loss = loss + float(bce_weight) * torch.stack(bce_losses).mean()
            if sigreg is not None and sigreg_weight > 0.0 and z_list:
                z_cat = torch.cat(z_list, dim=0)
                if z_cat.shape[0] >= 8:
                    loss = loss + float(sigreg_weight) * sigreg(z_cat)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Select checkpoint strictly on held-out Dev (composite: 0.5 * rerank@1 + 0.5 * intra_auroc)
        model.eval()
        with torch.no_grad():
            dev_scores = [model(x).detach().cpu().numpy() for x in dv_x]
        dm = evaluate_reranker_scores(dev_scores, dev_labels)
        sel = 0.5 * dm["rerank_pass_at_1"] + 0.5 * dm["intra_problem_auroc"]
        if sel > best_score:
            best_score = sel
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_dev_metrics = dm

    model.load_state_dict(best_state)
    model.eval()
    # Attach train-fitted normalization buffers for clean standalone serialization & inference.
    model.register_buffer("feat_mean", torch.from_numpy(feat_mean.squeeze(0).astype(np.float32)).to(dev))
    model.register_buffer("feat_std", torch.from_numpy(feat_std.squeeze(0).astype(np.float32)).to(dev))
    n_params = sum(p.numel() for p in model.parameters())
    meta = {
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_dev_metrics": best_dev_metrics,
        "train_tasks": int(n_tasks),
        "train_mixed_tasks": int(sum(1 for y in train_labels if 0 < int(np.sum(y)) < len(y))),
    }
    return model, meta


@torch.no_grad()
def predict_verifier_scores(
    model: LatentOutcomeVerifier1Step,
    feats_per_task: Sequence[np.ndarray],
    device: Optional[torch.device] = None,
) -> List[np.ndarray]:
    """
    @brief Score each task's `[K, D_in]` candidate feature matrix using train-fitted standardization.
    @param model [IN] Trained `LatentOutcomeVerifier1Step` containing `feat_mean`/`feat_std` buffers.
    @param feats_per_task [IN] Sequence of `[K, D_in]` float arrays.
    @invariant Read-only inference; returns list of 1D float64 numpy arrays matching task count.
    """
    dev = device or next(model.parameters()).device
    model.eval()
    mean_b = getattr(model, "feat_mean")
    std_b = getattr(model, "feat_std")
    out: List[np.ndarray] = []
    for f in feats_per_task:
        x = torch.from_numpy(np.asarray(f, dtype=np.float32)).to(device=dev)
        xn = (x - mean_b) / std_b
        s = model(xn).detach().cpu().numpy().astype(np.float64)
        out.append(s)
    return out


def compute_ast_majority_scores(codes: Sequence[str], ast_fps: Optional[Sequence[str]] = None) -> np.ndarray:
    """
    @brief Compute deterministic zero-model AST-cluster frequency scores for one task's `K` candidates.
    @param codes [IN] Extracted Python code strings for `K` candidates.
    @param ast_fps [IN] Optional precomputed canonical AST fingerprints; computed via `ast.dump` if None.
    @invariant Syntax-invalid candidates receive score `0.0`; ties are broken deterministically by index.
    """
    fps: List[Optional[str]] = []
    for i, c in enumerate(codes):
        if ast_fps is not None and i < len(ast_fps) and ast_fps[i]:
            fp = str(ast_fps[i])
            if fp.startswith("SYNTAX_ERROR") or not c.strip():
                fps.append(None)
            else:
                fps.append(fp)
            continue
        if not c.strip():
            fps.append(None)
            continue
        try:
            fps.append(ast.dump(ast.parse(c), include_attributes=False))
        except SyntaxError:
            fps.append(None)

    counts: Dict[str, int] = {}
    for fp in fps:
        if fp is not None:
            counts[fp] = counts.get(fp, 0) + 1
    k = max(len(codes), 1)
    return np.array([float(counts[fp]) / float(k) if fp is not None else 0.0 for fp in fps], dtype=np.float64)


def zscore_within_task(scores: np.ndarray) -> np.ndarray:
    """
    @brief Parameter-free within-task z-score standardization for zero-tuning signal fusion.
    @param scores [IN] 1D score array `[K]` for one problem.
    @invariant Returns zeros if all scores are identical (std < 1e-9); never produces NaN/Inf.
    """
    arr = np.asarray(scores, dtype=np.float64)
    sd = float(np.std(arr))
    if sd < 1e-9:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / sd


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """
    @brief Compute exact average-tie Spearman rank correlation without scipy dependency.
    @invariant Returns `0.0` for constant arrays; strictly in `[-1.0, 1.0]`.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0

    def _ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(v, dtype=np.float64)
        sorted_v = v[order]
        i = 0
        n = len(v)
        while i < n:
            j = i + 1
            while j < n and sorted_v[j] == sorted_v[i]:
                j += 1
            avg_r = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_r
            i = j
        return ranks

    ra = _ranks(a)
    rb = _ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / denom) if denom > 1e-12 else 0.0


def evaluate_reranker_scores(
    scores_per_task: Sequence[np.ndarray],
    labels_per_task: Sequence[np.ndarray],
    code_lens_per_task: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    @brief Evaluate a zero-execution reranker with tie-safe expected top-1 Pass@1, mixed-task
           intra-problem pairwise AUROC, top-2 oracle coverage, and length-bias Spearman correlation.
    @param scores_per_task [IN] Sequence of `[K]` candidate score arrays per task.
    @param labels_per_task [IN] Sequence of `[K]` binary pass/fail arrays per task.
    @param code_lens_per_task [IN] Optional `[K]` character/token lengths for anti-bias audit.
    @invariant Exact tie handling averages pass rates across tied argmax candidates (no lucky index bias).
    """
    top1_vals: List[float] = []
    top2_vals: List[float] = []
    mean_vals: List[float] = []
    oracle_vals: List[float] = []
    intra_aurocs: List[float] = []
    mixed_top1_vals: List[float] = []
    mixed_mean_vals: List[float] = []
    len_corrs: List[float] = []

    for i, (sc_raw, lb_raw) in enumerate(zip(scores_per_task, labels_per_task)):
        sc = np.asarray(sc_raw, dtype=np.float64)
        lb = np.asarray(lb_raw, dtype=np.float64)
        if sc.size == 0:
            continue
        # Tie-safe expected Pass@1 over all candidates achieving max score within 1e-12
        mx = float(np.max(sc))
        tied = np.abs(sc - mx) <= 1e-12
        top1 = float(np.mean(lb[tied]))
        top1_vals.append(top1)

        # Top-2 hit rate (at least one passing in top-2 ranked candidates)
        order = np.argsort(-sc, kind="mergesort")
        top2 = 1.0 if float(np.max(lb[order[: min(2, len(order))]])) > 0.5 else 0.0
        top2_vals.append(top2)

        m_p1 = float(np.mean(lb))
        mean_vals.append(m_p1)
        oracle_vals.append(1.0 if float(np.max(lb)) > 0.5 else 0.0)

        # Intra-problem pairwise AUROC strictly on mixed-difficulty tasks (both Pass & Fail exist)
        pos_s = sc[lb > 0.5]
        neg_s = sc[lb <= 0.5]
        if pos_s.size > 0 and neg_s.size > 0:
            diff = pos_s[:, None] - neg_s[None, :]
            auroc = float(np.mean((diff > 1e-12).astype(np.float64) + 0.5 * (np.abs(diff) <= 1e-12).astype(np.float64)))
            intra_aurocs.append(auroc)
            mixed_top1_vals.append(top1)
            mixed_mean_vals.append(m_p1)

        if code_lens_per_task is not None:
            cl = np.asarray(code_lens_per_task[i], dtype=np.float64)
            if np.std(sc) > 1e-12 and np.std(cl) > 1e-12:
                len_corrs.append(_spearman_corr(sc, cl))

    return {
        "n_tasks": len(top1_vals),
        "n_mixed_tasks": len(intra_aurocs),
        "mean_pass_at_1": round(float(np.mean(mean_vals)), 4) if mean_vals else 0.0,
        "oracle_pass_at_k": round(float(np.mean(oracle_vals)), 4) if oracle_vals else 0.0,
        "rerank_pass_at_1": round(float(np.mean(top1_vals)), 4) if top1_vals else 0.0,
        "rerank_top2_hit": round(float(np.mean(top2_vals)), 4) if top2_vals else 0.0,
        "lift_vs_mean_p1": round(float(np.mean(top1_vals) - np.mean(mean_vals)), 4) if top1_vals else 0.0,
        "mixed_mean_p1": round(float(np.mean(mixed_mean_vals)), 4) if mixed_mean_vals else 0.0,
        "mixed_rerank_p1": round(float(np.mean(mixed_top1_vals)), 4) if mixed_top1_vals else 0.0,
        "intra_problem_auroc": round(float(np.mean(intra_aurocs)), 4) if intra_aurocs else 0.5,
        "mean_within_task_len_spearman": round(float(np.mean(len_corrs)), 4) if len_corrs else 0.0,
        "_per_task_top1": top1_vals,
        "_per_task_mean": mean_vals,
    }


def paired_bootstrap_rerank_diff(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    @brief Compute paired task-level bootstrap 95% CI and two-sided empirical p-value for `mean(A - B)`.
    @param vals_a [IN] Per-task top-1 (or expected pass@1) outcomes for reranker A.
    @param vals_b [IN] Per-task top-1 (or expected pass@1) outcomes for baseline B.
    @invariant Deterministic under `seed`; `p_two_sided <= 0.05` aligns with 95% CI excluding 0.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    assert a.shape == b.shape and a.size > 0
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    means = diffs[idx].mean(axis=1)
    p_le = float(np.mean(means <= 0.0))
    p_ge = float(np.mean(means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "diff": round(float(diffs.mean()), 4),
        "ci_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci_hi": round(float(np.percentile(means, 97.5)), 4),
        "p_two_sided": round(p_two, 4),
        "n_tasks": int(diffs.size),
    }


def _self_test() -> None:
    """
    @brief Deterministic CPU unit test verifying 1-step verifier training, SIGReg loss,
           tie-safe evaluation, AST majority vote, and paired bootstrap statistics.
    @invariant Zero external dependencies or GPU required.
    """
    rng = np.random.default_rng(2026)
    d = 32
    w_true = rng.normal(0.0, 1.0, size=(d,))
    w_true /= np.linalg.norm(w_true)

    def _make_pool(n_tasks: int, k: int = 8) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        fs, ls = [], []
        for _ in range(n_tasks):
            x = rng.normal(0.0, 1.0, size=(k, d)).astype(np.float32)
            signal = x @ w_true + rng.normal(0.0, 0.25, size=(k,))
            y = (signal > np.median(signal)).astype(np.float32)
            fs.append(x)
            ls.append(y)
        return fs, ls

    tr_f, tr_l = _make_pool(64)
    dv_f, dv_l = _make_pool(16)
    te_f, te_l = _make_pool(32)

    verifier, meta = train_latent_verifier_1step(
        tr_f, tr_l, dv_f, dv_l, hidden_dim=32, lr=2e-3, epochs=30, batch_tasks=16, seed=2026, device=torch.device("cpu")
    )
    preds = predict_verifier_scores(verifier, te_f, device=torch.device("cpu"))
    m = evaluate_reranker_scores(preds, te_l)
    ci = paired_bootstrap_rerank_diff(m["_per_task_top1"], m["_per_task_mean"], n_boot=500)
    assert m["rerank_pass_at_1"] > 0.85, f"Expected >0.85 on synthetic separable pool, got {m}"
    assert m["intra_problem_auroc"] > 0.85, f"Expected AUROC >0.85, got {m}"
    assert ci["ci_lo"] > 0.20, f"Expected statistically significant positive lift, got {ci}"

    ast_s = compute_ast_majority_scores(["def f(x): return x+1", "def f(y): return y+1", "def f(x): return x+1", "def f("])
    assert ast_s[0] == ast_s[2] and ast_s[0] > ast_s[1] and ast_s[3] == 0.0
    print(
        f"[Gate J2 Core PASS] n_params={meta['n_params']} | test_rerank@1={m['rerank_pass_at_1']:.4f} "
        f"(mean={m['mean_pass_at_1']:.4f}, lift={ci['diff']:+.4f}, 95%CI=[{ci['ci_lo']:+.4f},{ci['ci_hi']:+.4f}], "
        f"intra_AUROC={m['intra_problem_auroc']:.4f})"
    )


if __name__ == "__main__":
    _self_test()
