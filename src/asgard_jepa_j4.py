"""Asgard-JEPA (V4) Gate J4 Core Primitives: 27B Multi-Modal VL-JEPA Selective Latent Bridge,
MTP Lookahead Representation Probe, and Online Streaming Selective Decoding Gate.

Strictly MIT / Apache-2.0 clean-room design grounded in:
  - VL-JEPA (arXiv:2512.10942): non-generative latent semantic prediction (S_V, X_Q) -> S_hat_Y
    with bidirectional InfoNCE and streaming selective decoding triggered by latent shift;
  - Asgard-LLM Gate 3 Frozen Base Core invariants: zero mutation to frozen `model.visual`,
    DeltaNet `linear_attn`, `mtp.*`, or backbone weights (`AncNLLDelta === 0.0000`);
  - Asgard-JEPA Gate J0-J3 empirical laws: Mean-Pool aggregation (no last-token collapse),
    LayerNorm strictly before Dropout, and honest 0-parameter baseline comparisons.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asgard_jepa_j0 import EppsPulleySIGReg


class AsgardVLJEPABridge(nn.Module):
    """
    @brief Detached VL-JEPA cross-modal predictor bridging frozen VLM visual features S_V
           (and optional query embeddings S_Q) directly into the frozen 27B LLM target semantic
           space S_Y without invoking the 64-layer language backbone or autoregressive decoding.
    @param vis_dim [IN] Visual token/pooled feature width (e.g. `5120` from Qwen3.8-27B `model.visual`).
    @param txt_dim [IN] Target LLM semantic feature width (e.g. `5120` from `lang_model`).
    @param latent_dim [IN] Shared normalized JEPA alignment dimension (default `512`).
    @param hidden_dim [IN] Bottleneck MLP width (default `1024`).
    @param query_dim [IN] Optional query embedding width (`0` disables query conditioning).
    @param num_heads [IN] Cross-attention heads for sequence visual pooling (default `8`).
    @param dropout [IN] Dropout applied strictly after LayerNorm (Gate J2 stability fix).
    @invariant Operates exclusively on detached frozen features; never modifies host weights.
    """

    def __init__(
        self,
        vis_dim: int,
        txt_dim: int,
        latent_dim: int = 512,
        hidden_dim: int = 1024,
        query_dim: int = 0,
        num_heads: int = 8,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.query_dim = int(query_dim)

        # Visual input projection + optional Query-Conditioned Attentive Pooling for token sequences
        self.vis_in_norm = nn.LayerNorm(self.vis_dim)
        self.vis_proj = nn.Linear(self.vis_dim, self.hidden_dim)
        self.seed_query = nn.Parameter(torch.randn(1, 1, self.hidden_dim) * 0.02)
        if self.query_dim > 0:
            self.query_norm = nn.LayerNorm(self.query_dim)
            self.query_proj = nn.Linear(self.query_dim, self.hidden_dim)
        else:
            self.query_norm = None
            self.query_proj = None

        eff_heads = max(1, min(int(num_heads), self.hidden_dim // 32))
        while self.hidden_dim % eff_heads != 0 and eff_heads > 1:
            eff_heads -= 1
        self.attn_pool = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=eff_heads,
            dropout=float(dropout),
            batch_first=True,
        )

        # Predictor MLP with linear residual skip (gracefully handles both low-sample & complex regimes)
        self.pred_norm1 = nn.LayerNorm(self.hidden_dim)
        self.pred_fc1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.pred_act = nn.GELU()
        self.pred_norm2 = nn.LayerNorm(self.hidden_dim)
        self.pred_drop = nn.Dropout(float(dropout))
        self.pred_out = nn.Linear(self.hidden_dim, self.latent_dim)

        # Target Y-Encoder: strictly linear projection (VL-JEPA §3.1 recommends low-capacity / low-LR
        # target projection so the frozen 27B semantic geometry is preserved without small-sample overfitting)
        self.tgt_in_norm = nn.LayerNorm(self.txt_dim)
        self.tgt_drop = nn.Dropout(float(dropout))
        self.tgt_out = nn.Linear(self.txt_dim, self.latent_dim)

        # Learnable CLIP/VL-JEPA inverse temperature (initialized at ~14.3, clamped to [1.0, 50.0])
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_visual(
        self,
        vis_feats: torch.Tensor,
        query_feats: Optional[torch.Tensor] = None,
        vis_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        @brief Predict target semantic embedding S_hat_Y from frozen visual features (and optional query).
        @param vis_feats [IN] Frozen visual features `[B, d_v]` (pooled) or `[B, N_v, d_v]` (token sequence).
        @param query_feats [IN] Optional frozen query embedding `[B, d_q]`.
        @param vis_mask [IN] Optional boolean validity mask `[B, N_v]` (`True` = valid token).
        @invariant Returns `(z_unit [B, latent_dim], z_raw [B, latent_dim])` in FP32 with unit L2 norm on `z_unit`.
        """
        vf = self.vis_proj(self.vis_in_norm(vis_feats.float()))
        if query_feats is not None and self.query_proj is not None and self.query_norm is not None:
            q_vec = self.query_proj(self.query_norm(query_feats.float()))  # [B, H]
        else:
            q_vec = None

        if vf.ndim == 3:
            bsz = vf.shape[0]
            q_tok = self.seed_query.expand(bsz, 1, -1)
            if q_vec is not None:
                q_tok = q_tok + q_vec.unsqueeze(1)
            key_pad = (~vis_mask.bool()) if vis_mask is not None else None
            attn_out, _ = self.attn_pool(q_tok, vf, vf, key_padding_mask=key_pad, need_weights=False)
            if vis_mask is not None:
                w = vis_mask.float().unsqueeze(-1)
                mean_v = (vf * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            else:
                mean_v = vf.mean(dim=1)
            # Residual blend of query-attentive readout and stable mean-pool backbone
            h = attn_out.squeeze(1) + 0.5 * mean_v
        else:
            h = vf if q_vec is None else (vf + q_vec)

        h_res = self.pred_norm2(self.pred_act(self.pred_fc1(self.pred_norm1(h))))
        z_raw = self.pred_out(self.pred_drop(h + h_res))
        z_unit = F.normalize(z_raw, p=2, dim=-1, eps=1e-8)
        return z_unit, z_raw

    def encode_target(self, txt_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        @brief Project frozen 27B LLM target text embeddings into the shared JEPA latent space.
        @param txt_feats [IN] Frozen Mean-Pool target text hidden states `[B, d_t]`.
        @invariant Returns `(z_unit [B, latent_dim], z_raw [B, latent_dim])` in FP32.
        """
        h = self.tgt_in_norm(txt_feats.float())
        z_raw = self.tgt_out(self.tgt_drop(h))
        z_unit = F.normalize(z_raw, p=2, dim=-1, eps=1e-8)
        return z_unit, z_raw

    def target_parameters(self) -> List[nn.Parameter]:
        """
        @brief Return Target Y-Encoder parameters for applying VL-JEPA's reduced learning-rate multiplier.
        @invariant Disjoint from `predictor_parameters()`; union covers all trainable bridge parameters.
        """
        return list(self.tgt_in_norm.parameters()) + list(self.tgt_out.parameters())

    def predictor_parameters(self) -> List[nn.Parameter]:
        """
        @brief Return Predictor + temperature parameters (excluding Target Y-Encoder parameters).
        @invariant Disjoint from `target_parameters()`.
        """
        tgt_ids = {id(p) for p in self.target_parameters()}
        return [p for p in self.parameters() if id(p) not in tgt_ids]


def vl_jepa_symmetric_loss(
    pred_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    logit_scale: torch.Tensor,
    pred_raw: Optional[torch.Tensor] = None,
    tgt_raw: Optional[torch.Tensor] = None,
    sigreg_module: Optional[EppsPulleySIGReg] = None,
    sigreg_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    @brief Compute bidirectional symmetric InfoNCE alignment + optional post-projection SIGReg.
    @param pred_unit [IN] L2-normalized visual predictions `[B, D]`.
    @param tgt_unit [IN] L2-normalized target text embeddings `[B, D]`.
    @param logit_scale [IN] Scalar log-temperature parameter (clamped to `[1.0, 50.0]` after `exp`).
    @param sigreg_module [IN] Optional `EppsPulleySIGReg` regularizer applied strictly post-projection.
    @param sigreg_weight [IN] Weight on isotropic Gaussian anti-collapse penalty (default `0.0`).
    @invariant Never mutates inputs; numerically stable under small batch sizes (`B >= 2`).
    """
    bsz = int(pred_unit.shape[0])
    scale = logit_scale.exp().clamp(min=1.0, max=50.0)
    logits = (pred_unit @ tgt_unit.T) * scale  # [B, B]
    labels = torch.arange(bsz, device=logits.device, dtype=torch.long)
    loss_v2t = F.cross_entropy(logits, labels)
    loss_t2v = F.cross_entropy(logits.T, labels)
    nce = 0.5 * (loss_v2t + loss_t2v)

    reg_val = torch.zeros((), device=logits.device, dtype=torch.float32)
    if sigreg_module is not None and sigreg_weight > 0.0 and pred_raw is not None and tgt_raw is not None and bsz >= 4:
        reg_val = 0.5 * (sigreg_module(pred_raw) + sigreg_module(tgt_raw))

    total = nce + float(sigreg_weight) * reg_val
    with torch.no_grad():
        diag_cos = float((pred_unit * tgt_unit).sum(dim=-1).mean().item())
        off_mask = ~torch.eye(bsz, dtype=torch.bool, device=logits.device)
        off_cos = float((pred_unit @ tgt_unit.T)[off_mask].mean().item()) if bsz > 1 else 0.0
        r1_v2t = float((logits.argmax(dim=-1) == labels).float().mean().item())
        r1_t2v = float((logits.T.argmax(dim=-1) == labels).float().mean().item())
    return total, {
        "loss": float(total.item()),
        "nce": float(nce.item()),
        "sigreg": float(reg_val.item()),
        "pos_cos": diag_cos,
        "neg_cos": off_cos,
        "margin": diag_cos - off_cos,
        "batch_r1_v2t": r1_v2t,
        "batch_r1_t2v": r1_t2v,
        "scale": float(scale.item()),
    }


def compute_retrieval_metrics(
    query_emb: np.ndarray,
    gallery_emb: np.ndarray,
) -> Dict[str, Any]:
    """
    @brief Compute exact cross-modal retrieval metrics (R@1, R@5, MRR, diagonal/off-diagonal cosine).
    @param query_emb [IN] Query embeddings `[N, D]` (rows correspond 1-to-1 with `gallery_emb`).
    @param gallery_emb [IN] Gallery embeddings `[N, D]`.
    @invariant Pure NumPy FP32 evaluation; includes per-item hit arrays for exact paired bootstrap CIs.
    """
    q = np.asarray(query_emb, dtype=np.float32)
    g = np.asarray(gallery_emb, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    g = g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-8)
    sim = q @ g.T  # [N, N]
    n = sim.shape[0]
    order = np.argsort(-sim, axis=-1)
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == i)[0][0]) + 1
    r1_hits = (ranks == 1).astype(np.float64)
    r5_hits = (ranks <= min(5, n)).astype(np.float64)
    rr = 1.0 / ranks.astype(np.float64)
    diag = np.diag(sim)
    off = sim[~np.eye(n, dtype=bool)] if n > 1 else np.array([0.0], dtype=np.float32)
    return {
        "n": int(n),
        "r_at_1": round(float(r1_hits.mean()), 4),
        "r_at_5": round(float(r5_hits.mean()), 4),
        "mrr": round(float(rr.mean()), 4),
        "pos_cos_mean": round(float(diag.mean()), 4),
        "neg_cos_mean": round(float(off.mean()), 4),
        "cos_margin": round(float(diag.mean() - off.mean()), 4),
        "_r1_hits": r1_hits,
        "_rr": rr,
    }


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 4000,
    seed: int = 202604,
) -> Dict[str, float]:
    """
    @brief Compute exact paired bootstrap 95% confidence interval and two-sided sign-flip p-value for `mean(a - b)`.
    @param a [IN] Per-item scores of candidate arm `[N]`.
    @param b [IN] Per-item scores of baseline arm `[N]`.
    @invariant Deterministic under fixed `seed`; zero parametric normality assumptions.
    """
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = diff.shape[0]
    mean_d = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    # Two-sided paired permutation / sign-flip p-value
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.abs(perm_means) >= abs(mean_d) - 1e-12).mean())
    return {
        "delta": round(mean_d, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "p_value": round(p_val, 4),
    }


class MTPLookaheadBridge(nn.Module):
    """
    @brief Controlled 3-arm probe testing the falsifiable hypothesis H-MTP: whether fusing
           frozen Qwen3.8-27B `mtp.fc` lookahead hidden states (`h_mtp`) with `last_hidden_state`
           (`h_main`) improves next-segment semantic target prediction over `h_main` alone.
    @param d_model [IN] Backbone hidden dimension (e.g. `5120`).
    @param latent_dim [IN] Shared normalized prediction dimension (default `512`).
    @param mode [IN] `'main_only'`, `'mtp_only'`, or `'main_plus_mtp_gated'`.
    @invariant Read-only on frozen `h_main`, `h_mtp`, and `h_next`; bounded scalar gate initialized conservatively.
    """

    def __init__(self, d_model: int, latent_dim: int = 512, mode: str = "main_only", dropout: float = 0.15):
        super().__init__()
        assert mode in ("main_only", "mtp_only", "main_plus_mtp_gated"), f"Unknown mode: {mode}"
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)
        self.mode = mode
        self.norm_main = nn.LayerNorm(self.d_model)
        self.proj_main = nn.Linear(self.d_model, self.latent_dim)
        self.norm_mtp = nn.LayerNorm(self.d_model)
        self.proj_mtp = nn.Linear(self.d_model, self.latent_dim)
        # Learnable gate starts near 0.27 (`sigmoid(-1.0)`) so `main_plus_mtp_gated` starts close to `main_only`
        self.mtp_gate_logit = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.drop = nn.Dropout(float(dropout))
        self.tgt_norm = nn.LayerNorm(self.d_model)
        self.tgt_proj = nn.Linear(self.d_model, self.latent_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_prefix(self, h_main: torch.Tensor, h_mtp: torch.Tensor) -> torch.Tensor:
        """
        @brief Encode prefix `(h_main, h_mtp)` into unit-norm next-segment prediction vector.
        @param h_main [IN] Frozen prefix `last_hidden_state` summary `[B, d_model]`.
        @param h_mtp [IN] Frozen prefix `Qwen38MTPSidecar` lookahead hidden summary `[B, d_model]`.
        @invariant Output is L2-normalized `[B, latent_dim]` FP32.
        """
        if self.mode == "main_only":
            z = self.proj_main(self.drop(self.norm_main(h_main.float())))
        elif self.mode == "mtp_only":
            z = self.proj_mtp(self.drop(self.norm_mtp(h_mtp.float())))
        else:
            zm = self.proj_main(self.drop(self.norm_main(h_main.float())))
            zp = self.proj_mtp(self.drop(self.norm_mtp(h_mtp.float())))
            g = torch.sigmoid(self.mtp_gate_logit)
            z = zm + g * zp
        return F.normalize(z, p=2, dim=-1, eps=1e-8)

    def encode_next(self, h_next: torch.Tensor) -> torch.Tensor:
        """
        @brief Project frozen ground-truth continuation hidden state `h_next` into shared latent space.
        @param h_next [IN] Frozen next-segment hidden summary `[B, d_model]`.
        @invariant Output is L2-normalized `[B, latent_dim]` FP32.
        """
        z = self.tgt_proj(self.drop(self.tgt_norm(h_next.float())))
        return F.normalize(z, p=2, dim=-1, eps=1e-8)


def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    @brief Exact Mann-Whitney U / rank-based AUROC handling ties cleanly without sklearn dependency.
    @param scores [IN] Continuous anomaly/shift scores `[N]`.
    @param labels [IN] Binary event labels `[N]` (`1` = true semantic transition, `0` = stationary/nuisance).
    @invariant Returns `0.5` if only one class is present; strictly invariant to monotonic score scaling.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = (np.asarray(labels) > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and abs(s_sorted[j] - s_sorted[i]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


@dataclass
class SelectiveDecodingStreamResult:
    method: str
    threshold: float
    frame_shift_auroc: float
    total_frames: int
    total_decodes: int
    decode_reduction_x: float
    event_recall: float
    nuisance_false_trigger_rate: float
    mean_detection_delay_frames: float


def compute_stream_shift_scores(
    embeddings: np.ndarray,
    ema_alpha: float = 0.65,
    mode: str = "cosine_ema",
) -> np.ndarray:
    """
    @brief Compute strictly causal online semantic-shift scores for a continuous stream of frame embeddings.
    @param embeddings [IN] Frame representations `[T, D]` in temporal order.
    @param ema_alpha [IN] EMA smoothing weight for reference state (`0 < alpha <= 1`).
    @param mode [IN] `'cosine_ema'` (unit-norm cosine distance to smoothed previous state) or `'l2_delta'`.
    @invariant Strictly causal (`score[t]` depends only on frames `0..t`); `score[0] = 0.0`.
    """
    x = np.asarray(embeddings, dtype=np.float32)
    t_len = x.shape[0]
    scores = np.zeros(t_len, dtype=np.float64)
    if t_len <= 1:
        return scores
    if mode == "cosine_ema":
        xn = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        ref = xn[0].copy()
        for t in range(1, t_len):
            cos_sim = float(np.dot(xn[t], ref))
            scores[t] = max(0.0, 1.0 - cos_sim)
            ref = ema_alpha * xn[t] + (1.0 - ema_alpha) * ref
            ref = ref / max(float(np.linalg.norm(ref)), 1e-8)
    else:
        for t in range(1, t_len):
            scores[t] = float(np.linalg.norm(x[t] - x[t - 1]) / math.sqrt(max(1, x.shape[1])))
    return scores


def calibrate_selective_threshold(
    dev_streams: Sequence[Tuple[np.ndarray, np.ndarray]],
    target_event_recall: float = 0.90,
    ema_alpha: float = 0.65,
    mode: str = "cosine_ema",
    tolerance_frames: int = 1,
) -> float:
    """
    @brief Calibrate selective-decoding threshold `tau` strictly on Dev streams using the exact
           same causal online state-machine as evaluation (zero train/eval metric mismatch, zero
           blind-test leakage): selects the highest threshold achieving `event_recall >= target_event_recall`.
    @param dev_streams [IN] Sequence of `(embeddings [T, D], event_boundaries [T])` dev episodes.
    @param target_event_recall [IN] Minimum desired event capture rate on dev episodes (default `0.90`).
    @invariant Never inspects blind test streams; uses exact online stateful trigger dynamics.
    """
    cand_vals: List[float] = []
    for emb, _ev in dev_streams:
        sc = compute_stream_shift_scores(emb, ema_alpha=ema_alpha, mode=mode)
        if len(sc) > 1:
            cand_vals.extend(sc[1:].tolist())
    if not cand_vals:
        return 0.1
    lo = float(np.min(cand_vals))
    hi = float(np.max(cand_vals))
    grid = np.unique(np.concatenate([
        np.quantile(cand_vals, np.linspace(0.05, 0.98, 40)),
        np.linspace(lo * 0.5, hi, 40),
    ]))
    feasible: List[Tuple[float, float, float]] = []  # (tau, decode_reduction_x, event_recall)
    fallback_tau = float(grid[0])
    fallback_rec = -1.0
    for tau in grid:
        res = evaluate_selective_decoding_streams(
            dev_streams, float(tau), "_cal", ema_alpha=ema_alpha, mode=mode, tolerance_frames=tolerance_frames
        )
        if res.event_recall > fallback_rec:
            fallback_rec = res.event_recall
            fallback_tau = float(tau)
        if res.event_recall >= float(target_event_recall):
            feasible.append((float(tau), float(res.decode_reduction_x), float(res.event_recall)))
    if not feasible:
        return fallback_tau
    # Max-margin center among near-optimal reduction thresholds (avoids boundary-hugging recall drop on blind streams)
    max_red = max(x[1] for x in feasible)
    near_opt_taus = [x[0] for x in feasible if x[1] >= 0.95 * max_red]
    return float(0.5 * (min(near_opt_taus) + max(near_opt_taus)))


def evaluate_selective_decoding_streams(
    streams: Sequence[Tuple[np.ndarray, np.ndarray]],
    threshold: float,
    method_name: str,
    ema_alpha: float = 0.65,
    mode: str = "cosine_ema",
    tolerance_frames: int = 1,
    uniform_stride: Optional[int] = None,
) -> SelectiveDecodingStreamResult:
    """
    @brief Evaluate causal online selective decoding across blind multi-frame streams.
    @param streams [IN] Sequence of `(embeddings [T, D], event_boundaries [T])` episodes (`ev[0]=0`).
    @param threshold [IN] Calibrated trigger threshold `tau` (ignored when `uniform_stride` is set).
    @param method_name [IN] Method identifier for reporting.
    @param tolerance_frames [IN] Acceptable detection delay window `[0, tolerance_frames]` for an event.
    @param uniform_stride [IN] If set (`k >= 1`), runs non-adaptive uniform decoding every `k` frames.
    @invariant Frame 0 always decodes once to establish initial state; strictly causal online trigger.
    """
    all_scores: List[float] = []
    all_labels: List[int] = []
    total_frames = 0
    total_decodes = 0
    total_events = 0
    detected_events = 0
    delays: List[int] = []
    nuisance_frames = 0
    nuisance_triggers = 0

    for emb, ev in streams:
        ev_arr = (np.asarray(ev) > 0.5).astype(np.int64)
        t_len = int(emb.shape[0])
        total_frames += t_len
        sc = compute_stream_shift_scores(emb, ema_alpha=ema_alpha, mode=mode)
        all_scores.extend(sc[1:].tolist())
        all_labels.extend(ev_arr[1:].tolist())

        # Online stateful anchor-tracking trigger (exact VL-JEPA streaming semantics)
        triggers = np.zeros(t_len, dtype=np.int64)
        triggers[0] = 1
        if uniform_stride is not None:
            stride = max(1, int(uniform_stride))
            for t in range(stride, t_len, stride):
                triggers[t] = 1
        elif mode == "cosine_ema":
            xn = emb.astype(np.float32)
            xn = xn / np.maximum(np.linalg.norm(xn, axis=-1, keepdims=True), 1e-8)
            anchor = xn[0].copy()
            smooth = xn[0].copy()
            for t in range(1, t_len):
                smooth = ema_alpha * xn[t] + (1.0 - ema_alpha) * smooth
                smooth = smooth / max(float(np.linalg.norm(smooth)), 1e-8)
                dist = max(0.0, 1.0 - float(np.dot(smooth, anchor)))
                if dist > threshold:
                    triggers[t] = 1
                    anchor = xn[t].copy()
                    smooth = xn[t].copy()
        else:
            for t in range(1, t_len):
                if sc[t] > threshold:
                    triggers[t] = 1

        total_decodes += int(triggers.sum())

        event_indices = [t for t in range(1, t_len) if ev_arr[t] == 1]
        total_events += len(event_indices)
        for et in event_indices:
            hit_delay = None
            for d in range(0, tolerance_frames + 1):
                if et + d < t_len and triggers[et + d] == 1:
                    hit_delay = d
                    break
            if hit_delay is not None:
                detected_events += 1
                delays.append(hit_delay)

        for t in range(1, t_len):
            if ev_arr[t] == 0:
                nuisance_frames += 1
                if triggers[t] == 1:
                    nuisance_triggers += 1

    auroc = _compute_auroc(np.asarray(all_scores), np.asarray(all_labels))
    red_x = float(total_frames) / max(1, total_decodes)
    ev_rec = float(detected_events) / max(1, total_events)
    fpr = float(nuisance_triggers) / max(1, nuisance_frames)
    mean_delay = float(np.mean(delays)) if delays else float(tolerance_frames + 1)
    return SelectiveDecodingStreamResult(
        method=method_name,
        threshold=round(float(threshold), 6),
        frame_shift_auroc=round(auroc, 4),
        total_frames=int(total_frames),
        total_decodes=int(total_decodes),
        decode_reduction_x=round(red_x, 3),
        event_recall=round(ev_rec, 4),
        nuisance_false_trigger_rate=round(fpr, 4),
        mean_detection_delay_frames=round(mean_delay, 3),
    )


@dataclass
class SelectiveVisualDecision:
    """
    @brief Single-step online causal selective-decoding decision returned by `SelectiveVisualMonitor.step()`.
    @invariant Frame 0 always triggers `should_decode=True`; `decode_reduction_x = frames_seen / decodes_so_far`.
    """

    frame_index: int
    should_decode: bool
    shift_score: float
    threshold: float
    mode: str
    latency_ms: float
    frames_seen: int
    decodes_so_far: int
    decode_reduction_x: float


class SelectiveVisualMonitor:
    """
    @brief Online causal streaming visual monitor for Gate 4 Local Runtime (grounded in Gate J4-2/J4-3).
    @param mode [IN] `"raw_visual_mean"` (0-param Gate J4-3 winner: 5.88x reduction, 0% FP) or
                     `"vljepa_bridge"` (detached `AsgardVLJEPABridge` latent predictor).
    @param threshold [IN] Calibrated cosine-EMA shift threshold `tau` triggering LLM decode.
    @param ema_alpha [IN] Causal EMA smoothing weight in `(0, 1]` (default `0.65`).
    @param bridge [IN] Optional frozen `AsgardVLJEPABridge` instance (required when `mode="vljepa_bridge"`).
    @param device [IN] Execution device for `bridge` (defaults to bridge's current device or CPU).
    @invariant Read-only inference; never mutates host LLM weights or bridge parameters.
    """

    def __init__(
        self,
        mode: str = "raw_visual_mean",
        threshold: float = 0.163224,
        ema_alpha: float = 0.65,
        bridge: Optional[AsgardVLJEPABridge] = None,
        device: Optional[Union[str, torch.device]] = None,
        checkpoint_model_id: str = "",
        checkpoint_path: str = "",
    ):
        if mode not in ("raw_visual_mean", "vljepa_bridge"):
            raise ValueError(f"Unsupported SelectiveVisualMonitor mode: '{mode}'")
        if mode == "vljepa_bridge" and bridge is None:
            raise ValueError("mode='vljepa_bridge' requires a loaded AsgardVLJEPABridge instance.")
        self.mode = mode
        self.threshold = float(threshold)
        self.ema_alpha = float(ema_alpha)
        self.checkpoint_model_id = str(checkpoint_model_id)
        self.checkpoint_path = str(checkpoint_path)
        self.bridge: Optional[AsgardVLJEPABridge] = bridge
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        if self.bridge is not None:
            self.bridge.to(self.device)
            self.bridge.eval()
            for p in self.bridge.parameters():
                p.requires_grad_(False)
        self._anchor: Optional[np.ndarray] = None
        self._smooth: Optional[np.ndarray] = None
        self.frames_seen: int = 0
        self.decodes_so_far: int = 0

    @classmethod
    def from_bridge_checkpoint(
        cls,
        ckpt_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
        threshold: Optional[float] = None,
        ema_alpha: float = 0.65,
        mode: str = "vljepa_bridge",
    ) -> "SelectiveVisualMonitor":
        """
        @brief Load a saved Gate J4 `AsgardVLJEPABridge` checkpoint (`gate_j4_vljepa_bridge.pt`) into a monitor.
        @param ckpt_path [IN] Path to checkpoint saved by `run_gate_j4_27b_vljepa_colab.py`.
        @param device [IN] Target device (`"cuda"`, `"cpu"`, or None for auto).
        @param threshold [IN] Optional override for calibrated `selective_threshold_tau`.
        @invariant Restores exact bridge architecture & frozen weights in `eval()` mode.
        """
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"VL-JEPA bridge checkpoint not found: {p}")
        dev = torch.device(device) if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        cfg = dict(ck["config"])
        bridge = AsgardVLJEPABridge(**cfg)
        bridge.load_state_dict(ck["state_dict"], strict=True)
        tau = float(ck.get("selective_threshold_tau", 0.163224)) if threshold is None else float(threshold)
        return cls(
            mode=mode,
            threshold=tau,
            ema_alpha=ema_alpha,
            bridge=bridge,
            device=dev,
            checkpoint_model_id=str(ck.get("model_id", "")),
            checkpoint_path=str(p),
        )

    def reset(self) -> None:
        """
        @brief Reset online causal anchor/EMA state and stream counters for a new episode.
        @invariant Leaves loaded bridge weights and threshold unchanged.
        """
        self._anchor = None
        self._smooth = None
        self.frames_seen = 0
        self.decodes_so_far = 0

    @torch.no_grad()
    def encode_frame(
        self,
        vis_feats: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        query_feats: Optional[Union[np.ndarray, torch.Tensor, Sequence[Any]]] = None,
    ) -> np.ndarray:
        """
        @brief Encode one frame's visual features (`[D]` or `[N_v, D]`) into a unit-L2 latent vector `[D_out]`.
        @param vis_feats [IN] Pooled `[D]` or token-sequence `[N_v, D]` visual features.
        @param query_feats [IN] Optional query embedding `[D_q]` for `vljepa_bridge` mode.
        @invariant Always returns a finite 1D float32 numpy vector of unit L2 norm.
        """
        if self.mode == "raw_visual_mean":
            arr = vis_feats.detach().cpu().float().numpy() if isinstance(vis_feats, torch.Tensor) else np.asarray(vis_feats, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            vec = arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1)
            norm = float(np.linalg.norm(vec))
            return (vec / max(norm, 1e-8)).astype(np.float32)

        assert self.bridge is not None
        vt = vis_feats.detach() if isinstance(vis_feats, torch.Tensor) else torch.as_tensor(vis_feats, dtype=torch.float32)
        vt = vt.to(device=self.device, dtype=torch.float32)
        if vt.ndim == 1:
            vt = vt.unsqueeze(0)
        elif vt.ndim == 2:
            vt = vt.unsqueeze(0)
        qt = None
        if query_feats is not None:
            qt = query_feats.detach() if isinstance(query_feats, torch.Tensor) else torch.as_tensor(query_feats, dtype=torch.float32)
            qt = qt.to(device=self.device, dtype=torch.float32)
            if qt.ndim == 1:
                qt = qt.unsqueeze(0)
        z_unit, _ = self.bridge.encode_visual(vt, query_feats=qt)
        return z_unit[0].detach().cpu().numpy().astype(np.float32)

    def step(
        self,
        vis_feats: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        query_feats: Optional[Union[np.ndarray, torch.Tensor, Sequence[Any]]] = None,
    ) -> SelectiveVisualDecision:
        """
        @brief Process one incoming visual frame and decide causally whether to wake the LLM decoder.
        @param vis_feats [IN] Pooled `[D]` or token-sequence `[N_v, D]` visual features.
        @param query_feats [IN] Optional query embedding `[D_q]`.
        @invariant Exact online state-machine parity with `evaluate_selective_decoding_streams`.
        """
        t0 = time.perf_counter()
        x_t = self.encode_frame(vis_feats, query_feats=query_feats)
        frame_idx = self.frames_seen
        self.frames_seen += 1

        if self._anchor is None or self._smooth is None:
            self._anchor = x_t.copy()
            self._smooth = x_t.copy()
            self.decodes_so_far += 1
            should_decode = True
            dist = 0.0
        else:
            sm = self.ema_alpha * x_t + (1.0 - self.ema_alpha) * self._smooth
            sm = sm / max(float(np.linalg.norm(sm)), 1e-8)
            dist = max(0.0, 1.0 - float(np.dot(sm, self._anchor)))
            if dist > self.threshold:
                should_decode = True
                self.decodes_so_far += 1
                self._anchor = x_t.copy()
                self._smooth = x_t.copy()
            else:
                should_decode = False
                self._smooth = sm

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return SelectiveVisualDecision(
            frame_index=frame_idx,
            should_decode=should_decode,
            shift_score=round(float(dist), 6),
            threshold=round(float(self.threshold), 6),
            mode=self.mode,
            latency_ms=round(float(lat_ms), 4),
            frames_seen=self.frames_seen,
            decodes_so_far=self.decodes_so_far,
            decode_reduction_x=round(float(self.frames_seen) / max(1, self.decodes_so_far), 3),
        )

    @torch.no_grad()
    def score_against_targets(
        self,
        vis_feats: Union[np.ndarray, torch.Tensor, Sequence[Any]],
        target_text_feats: Union[np.ndarray, torch.Tensor],
        query_feats: Optional[Union[np.ndarray, torch.Tensor, Sequence[Any]]] = None,
    ) -> np.ndarray:
        """
        @brief Zero-decode cross-modal cosine similarity between one visual frame and `N` candidate text targets.
        @param vis_feats [IN] Single-frame visual features `[D]` or `[N_v, D]`.
        @param target_text_feats [IN] Candidate target hidden features `[N, txt_dim]`.
        @invariant Executes strictly in latent space (0 LLM decode layers).
        """
        z_v = self.encode_frame(vis_feats, query_feats=query_feats)
        if self.mode == "vljepa_bridge" and self.bridge is not None:
            tt = target_text_feats.detach() if isinstance(target_text_feats, torch.Tensor) else torch.as_tensor(target_text_feats, dtype=torch.float32)
            z_t, _ = self.bridge.encode_target(tt.to(device=self.device, dtype=torch.float32))
            t_np = z_t.detach().cpu().numpy().astype(np.float32)
        else:
            t_np = target_text_feats.detach().cpu().float().numpy() if isinstance(target_text_feats, torch.Tensor) else np.asarray(target_text_feats, dtype=np.float32)
            t_np = t_np / np.maximum(np.linalg.norm(t_np, axis=-1, keepdims=True), 1e-8)
        return (t_np @ z_v).astype(np.float32)

    def status_dict(self) -> Dict[str, Any]:
        """
        @brief Return JSON-serializable telemetry snapshot for `AsgardEndosymbioticRuntime.status_snapshot()`.
        @invariant Read-only accessor.
        """
        bridge_params = int(sum(p.numel() for p in self.bridge.parameters())) if self.bridge is not None else 0
        return {
            "mode": self.mode,
            "threshold": round(float(self.threshold), 6),
            "ema_alpha": round(float(self.ema_alpha), 4),
            "device": str(self.device),
            "bridge_params": bridge_params,
            "bridge_vis_dim": self.bridge.vis_dim if self.bridge is not None else None,
            "bridge_latent_dim": self.bridge.latent_dim if self.bridge is not None else None,
            "checkpoint_model_id": self.checkpoint_model_id,
            "frames_seen": self.frames_seen,
            "decodes_so_far": self.decodes_so_far,
            "decode_reduction_x": round(float(self.frames_seen) / max(1, self.decodes_so_far), 3) if self.frames_seen > 0 else 1.0,
        }


def run_local_gate_j4_unit_test() -> Dict[str, Any]:
    """
    @brief Self-contained CPU/GPU unit test verifying Gate J4 VL-JEPA Bridge convergence,
           MTP 3-arm probe invariants, and Selective Decoding stream advantage over pixel delta.
    @invariant Zero external model downloads; strict unweakened assertions on convergence & AUROC.
    """
    torch.manual_seed(202604)
    np.random.seed(202604)
    dev = torch.device("cpu")

    # 1. Verify AsgardVLJEPABridge (sequence visual tokens + query conditioning -> target text latent)
    n_train, n_test = 240, 48
    d_v, d_t, d_q, d_sem = 128, 128, 64, 16
    sem_all = F.normalize(torch.randn(n_train + n_test, d_sem), dim=-1)
    q_v, _ = torch.linalg.qr(torch.randn(d_v, d_sem), mode="reduced")
    q_t, _ = torch.linalg.qr(torch.randn(d_t, d_sem), mode="reduced")
    q_q, _ = torch.linalg.qr(torch.randn(d_q, d_sem), mode="reduced")

    # Visual sequence has 6 tokens: 2 informative semantic tokens + 4 nuisance distractor tokens
    # (Tests query-conditioned attentive pooling isolating signal tokens from distractors.)
    vis_seq = torch.randn(n_train + n_test, 6, d_v) * 0.08
    vis_seq[:, :2, :] += (sem_all @ q_v.T).unsqueeze(1) * 1.5
    txt_vec = (sem_all @ q_t.T) * 1.5 + torch.randn(n_train + n_test, d_t) * 0.05
    qry_vec = (sem_all @ q_q.T) * 1.2 + torch.randn(n_train + n_test, d_q) * 0.08

    bridge = AsgardVLJEPABridge(
        vis_dim=d_v, txt_dim=d_t, latent_dim=64, hidden_dim=128, query_dim=d_q, num_heads=4, dropout=0.10
    ).to(dev)
    sigreg = EppsPulleySIGReg(num_slices=32, n_points=17).to(dev)
    opt = torch.optim.AdamW(
        [
            {"params": bridge.predictor_parameters(), "lr": 3e-3},
            {"params": bridge.target_parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-2,
    )

    bridge.train()
    for _epoch in range(45):
        perm = torch.randperm(n_train)
        for s in range(0, n_train, 32):
            idx = perm[s : s + 32]
            if idx.numel() < 4:
                continue
            opt.zero_grad(set_to_none=True)
            pz, praw = bridge.encode_visual(vis_seq[idx], query_feats=qry_vec[idx])
            tz, traw = bridge.encode_target(txt_vec[idx])
            loss, _ = vl_jepa_symmetric_loss(pz, tz, bridge.logit_scale, praw, traw, sigreg, sigreg_weight=0.05)
            loss.backward()
            opt.step()

    bridge.eval()
    with torch.no_grad():
        pz_te, _ = bridge.encode_visual(vis_seq[n_train:], query_feats=qry_vec[n_train:])
        tz_te, _ = bridge.encode_target(txt_vec[n_train:])
    ret = compute_retrieval_metrics(pz_te.numpy(), tz_te.numpy())
    assert ret["r_at_1"] >= 0.90, f"VL-JEPA Bridge failed synthetic retrieval R@1={ret['r_at_1']}"

    # 2. Verify Selective Decoding Stream Gate under strong pixel nuisance (brightness/jitter) vs semantic shifts
    rng = np.random.default_rng(202604)
    def _make_streams(n_ep: int, t_len: int = 24) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]:
        pix_streams, jepa_streams = [], []
        for _ in range(n_ep):
            ev = np.zeros(t_len, dtype=np.int64)
            # 3 true semantic state transitions per 24-frame episode (~12.5% event density)
            cur_sem = rng.normal(size=d_sem).astype(np.float32)
            cur_sem /= max(float(np.linalg.norm(cur_sem)), 1e-8)
            pix_frames, jepa_frames = [], []
            for t in range(t_len):
                if t in (6, 13, 19):
                    ev[t] = 1
                    cur_sem = rng.normal(size=d_sem).astype(np.float32)
                    cur_sem /= max(float(np.linalg.norm(cur_sem)), 1e-8)
                # Pixel space suffers heavy nuisance illumination/jitter on stationary frames
                nuisance = rng.normal(scale=1.2, size=64).astype(np.float32)
                pix = np.concatenate([cur_sem[:16] * 0.4, nuisance[:48]])
                # VL-JEPA semantic stream is invariant to pixel nuisance (small noise only)
                jepa = cur_sem + rng.normal(scale=0.08, size=d_sem).astype(np.float32)
                pix_frames.append(pix)
                jepa_frames.append(jepa)
            pix_streams.append((np.stack(pix_frames), ev))
            jepa_streams.append((np.stack(jepa_frames), ev))
        return pix_streams, jepa_streams

    dev_pix, dev_jepa = _make_streams(8)
    test_pix, test_jepa = _make_streams(12)
    tau_pix = calibrate_selective_threshold(dev_pix, target_event_recall=0.90, mode="l2_delta")
    tau_jepa = calibrate_selective_threshold(dev_jepa, target_event_recall=0.90, mode="cosine_ema")
    res_pix = evaluate_selective_decoding_streams(test_pix, tau_pix, "pixel_l2_gate", mode="l2_delta")
    res_jepa = evaluate_selective_decoding_streams(test_jepa, tau_jepa, "vljepa_bridge_gate", mode="cosine_ema")
    assert res_jepa.frame_shift_auroc >= 0.95, f"VL-JEPA stream AUROC too low: {res_jepa.frame_shift_auroc}"
    assert res_jepa.event_recall >= 0.90, f"VL-JEPA event recall too low: {res_jepa.event_recall}"
    assert res_jepa.decode_reduction_x >= 3.0, f"VL-JEPA decode reduction too low: {res_jepa.decode_reduction_x}"
    assert res_jepa.frame_shift_auroc > res_pix.frame_shift_auroc + 0.25, "VL-JEPA failed to beat pixel nuisance baseline!"

    # 3. Verify MTPLookaheadBridge 3-arm harness + paired bootstrap
    h_main_all = torch.randn(120, 64)
    h_mtp_sig = torch.randn(120, 64)
    h_next_all = 0.6 * h_main_all + 0.8 * h_mtp_sig + 0.1 * torch.randn(120, 64)
    mtp_scores: Dict[str, Dict[str, Any]] = {}
    for mode in ("main_only", "mtp_only", "main_plus_mtp_gated"):
        probe = MTPLookaheadBridge(d_model=64, latent_dim=32, mode=mode, dropout=0.05)
        popt = torch.optim.AdamW(probe.parameters(), lr=5e-3, weight_decay=1e-2)
        for _ in range(40):
            popt.zero_grad(set_to_none=True)
            zp = probe.encode_prefix(h_main_all[:90], h_mtp_sig[:90])
            zn = probe.encode_next(h_next_all[:90])
            loss, _ = vl_jepa_symmetric_loss(zp, zn, probe.logit_scale)
            loss.backward()
            popt.step()
        probe.eval()
        with torch.no_grad():
            zp_t = probe.encode_prefix(h_main_all[90:], h_mtp_sig[90:]).numpy()
            zn_t = probe.encode_next(h_next_all[90:]).numpy()
        mtp_scores[mode] = compute_retrieval_metrics(zp_t, zn_t)
    ci_mtp = paired_bootstrap_ci(mtp_scores["main_plus_mtp_gated"]["_r1_hits"], mtp_scores["main_only"]["_r1_hits"])
    assert mtp_scores["main_plus_mtp_gated"]["r_at_1"] > mtp_scores["main_only"]["r_at_1"], "MTP fusion failed sanity lift!"

    # 4. Verify SelectiveVisualMonitor online API + checkpoint roundtrip in both modes
    import tempfile

    mon_raw = SelectiveVisualMonitor(mode="raw_visual_mean", threshold=0.25, ema_alpha=0.65)
    e0 = np.eye(16, dtype=np.float32)[0]
    e1 = np.eye(16, dtype=np.float32)[1]
    d0 = mon_raw.step(e0)
    d1 = mon_raw.step(e0 + 0.01 * e1)
    d2 = mon_raw.step(e1)
    assert d0.should_decode is True and d1.should_decode is False and d2.should_decode is True
    assert d2.frames_seen == 3 and d2.decodes_so_far == 2

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "test_bridge.pt"
        torch.save(
            {
                "state_dict": bridge.state_dict(),
                "config": {"vis_dim": d_v, "txt_dim": d_t, "latent_dim": 64, "hidden_dim": 128, "query_dim": d_q, "num_heads": 4, "dropout": 0.10},
                "selective_threshold_tau": float(tau_jepa),
                "model_id": "synthetic-unit",
            },
            ckpt_p,
        )
        mon_br = SelectiveVisualMonitor.from_bridge_checkpoint(ckpt_p, device="cpu")
        bd0 = mon_br.step(vis_seq[n_train], query_feats=qry_vec[n_train])
        bd1 = mon_br.step(vis_seq[n_train], query_feats=qry_vec[n_train])
        assert bd0.should_decode is True and bd1.should_decode is False and bd1.shift_score < 1e-4
        sims = mon_br.score_against_targets(vis_seq[n_train], txt_vec[n_train : n_train + 8], query_feats=qry_vec[n_train])
        assert int(np.argmax(sims)) == 0, f"SelectiveVisualMonitor zero-decode top-1 mismatch: {sims}"

    return {
        "vljepa_synthetic_retrieval": {k: v for k, v in ret.items() if not k.startswith("_")},
        "selective_decoding_pixel": res_pix.__dict__,
        "selective_decoding_vljepa": res_jepa.__dict__,
        "mtp_3arm_r1": {m: mtp_scores[m]["r_at_1"] for m in mtp_scores},
        "mtp_fused_vs_main_ci": ci_mtp,
        "monitor_bridge_status": mon_br.status_dict(),
    }


if __name__ == "__main__":
    import json

    summary = run_local_gate_j4_unit_test()
    print(json.dumps(summary, indent=2))
    print("[Gate J4 Local VL-JEPA + MTP + Selective Decoding Unit Audit PASS]")
