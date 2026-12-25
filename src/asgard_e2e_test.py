from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# PART 1: 防投毒免疫模块（含 Review 全部 5 项修补）
# =============================================================================

class TrustTier(Enum):
    TIER_1_DETERMINISTIC = 1
    TIER_2_SIGNED_AUTH = 2
    TIER_3_OPEN_FEEDBACK = 3


class ImmuneState(Enum):
    QUARANTINE = "QUARANTINE"
    SHADOW = "SHADOW"
    COMMITTED = "COMMITTED"
    REJECTED = "REJECTED"
    ROLLED_BACK = "ROLLED_BACK"


@dataclass
class DefenseConfig:
    weiszfeld_max_iter: int = 50
    weiszfeld_tol: float = 1e-5
    weiszfeld_eps: float = 1e-8

    spectral_top_k: int = 4
    spectral_mad_z: float = 3.5
    dist_mad_z: float = 3.5
    spectral_min_samples: int = 6
    spectral_coherence_var_ratio: float = 0.15

    shadow_min_age_sec: float = 3 * 86400.0
    tier1_shadow_min_age_sec: float = 300.0
    shadow_min_checks: int = 20
    max_flip_rate: float = 0.15
    min_independent_clusters: int = 4
    min_red_team_passes: int = 2

    max_cycle_churn_ratio: float = 0.05
    max_kl_drift: float = 0.05
    max_canary_loss_delta: float = 0.02


@dataclass
class ImmuneCandidate:
    entry_id: str
    grad: torch.Tensor
    trust_tier: TrustTier
    source_cluster_id: str
    source_signature: str
    created_at: float
    reputation_weight: float = 1.0

    state: ImmuneState = ImmuneState.QUARANTINE
    state_entered_at: Optional[float] = None
    suspicious_flag: bool = False
    verified_by_trusted_tier: bool = False
    confirming_clusters: Set[str] = field(default_factory=set)

    shadow_checks: int = 0
    shadow_flips: int = 0
    red_team_passes: int = 0
    spectral_score: float = 0.0
    max_axis_z: float = 0.0
    dist_score: float = 0.0
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.state_entered_at is None:
            self.state_entered_at = self.created_at
        if self.trust_tier == TrustTier.TIER_3_OPEN_FEEDBACK:
            self.suspicious_flag = True
        else:
            self.verified_by_trusted_tier = True
            self.confirming_clusters.add(self.source_cluster_id)


@dataclass
class AuditRecord:
    version_id: int
    timestamp: float
    action: str
    entry_ids: List[str]
    source_clusters: List[str]
    dependent_plasmid_ids: List[str]
    prev_hash: str
    record_hash: str


def _weighted_coordinate_median(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    sorted_vals, idx = torch.sort(x, dim=0)
    sorted_w = w[idx]
    cum_w = torch.cumsum(sorted_w, dim=0)
    half = torch.full((x.shape[1], 1), 0.5 * float(w.sum().item()), device=x.device, dtype=x.dtype)
    med_idx = torch.searchsorted(cum_w.T.contiguous(), half).squeeze(1).clamp(max=x.shape[0] - 1)
    return sorted_vals[med_idx, torch.arange(x.shape[1], device=x.device)]


def weiszfeld_geometric_median(
    grads: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    max_iter: int = 50,
    tol: float = 1e-5,
    eps: float = 1e-8,
) -> torch.Tensor:
    if grads.ndim != 2 or grads.shape[0] == 0:
        raise ValueError("grads must be a non-empty 2D tensor [N, d].")
    orig_dtype = grads.dtype
    x = grads.detach().to(dtype=torch.float32)
    n = x.shape[0]
    if n == 1:
        return x[0].to(dtype=orig_dtype)

    if weights is None:
        w = torch.ones(n, device=x.device, dtype=torch.float32)
    else:
        w = weights.detach().to(device=x.device, dtype=torch.float32).clamp_min(0.0)
        if float(w.sum().item()) <= eps:
            raise ValueError("Sum of weights must be positive.")

    y = _weighted_coordinate_median(x, w)

    for _ in range(max_iter):
        diff = x - y.unsqueeze(0)
        dists = torch.norm(diff, p=2, dim=1)
        zero_mask = dists <= eps
        pos_mask = ~zero_mask
        if not torch.any(pos_mask):
            break

        inv_w = w[pos_mask] / dists[pos_mask]
        t_pos = (inv_w.unsqueeze(1) * x[pos_mask]).sum(dim=0) / inv_w.sum()

        if not torch.any(zero_mask):
            y_new = t_pos
        else:
            eta = w[zero_mask].sum()
            r_vec = (inv_w.unsqueeze(1) * diff[pos_mask]).sum(dim=0)
            r_norm = torch.norm(r_vec, p=2)
            if r_norm <= eta:
                break
            gamma = torch.clamp(eta / r_norm, min=0.0, max=1.0)
            y_new = (1.0 - gamma) * t_pos + gamma * y

        if torch.norm(y_new - y, p=2) <= tol * (torch.norm(y, p=2) + 1.0):
            y = y_new
            break
        y = y_new

    return y.to(dtype=orig_dtype)


@dataclass
class SpectralDetectionResult:
    g_robust: torch.Tensor
    spectral_scores: torch.Tensor
    max_axis_z: torch.Tensor
    dist_scores: torch.Tensor
    flagged_mask: torch.Tensor
    top_k_energy_ratio: float
    flagged_cosine_coherence: float


class SpectralAnomalyDetector:
    def __init__(self, config: DefenseConfig):
        self.config = config

    @staticmethod
    def _mad_stats(values: torch.Tensor, min_scale: float = 1e-6) -> Tuple[float, float]:
        med = torch.median(values)
        mad = torch.median(torch.abs(values - med))
        scale = max(1.4826 * float(mad.item()), 0.05 * abs(float(med.item())), min_scale)
        return float(med.item()), scale

    def detect(
        self,
        ref_grads: torch.Tensor,
        cand_grads: torch.Tensor,
        ref_weights: Optional[torch.Tensor] = None,
        cand_weights: Optional[torch.Tensor] = None,
    ) -> SpectralDetectionResult:
        device = cand_grads.device
        cand_x = cand_grads.detach().to(dtype=torch.float32)
        m = ref_grads.shape[0]
        if cand_x.shape[0] == 0:
            empty = torch.empty(0, device=device)
            return SpectralDetectionResult(empty, empty, empty, empty, torch.empty(0, dtype=torch.bool, device=device), 0.0, 0.0)

        cw = cand_weights.to(device=device, dtype=torch.float32) if cand_weights is not None else torch.ones(cand_x.shape[0], device=device, dtype=torch.float32)
        if m > 0:
            ref_x = ref_grads.detach().to(device=device, dtype=torch.float32)
            rw = ref_weights.to(device=device, dtype=torch.float32) if ref_weights is not None else torch.ones(m, device=device, dtype=torch.float32)
            all_x = torch.cat([ref_x, cand_x], dim=0)
            all_w = torch.cat([rw, cw], dim=0)
        else:
            ref_x, rw = cand_x, cw
            all_x, all_w = cand_x, cw

        center_x, center_w = (ref_x, rw) if m >= 4 else (all_x, all_w)
        g_robust = weiszfeld_geometric_median(
            center_x, weights=center_w,
            max_iter=self.config.weiszfeld_max_iter, tol=self.config.weiszfeld_tol, eps=self.config.weiszfeld_eps,
        )

        centered = all_x - g_robust.unsqueeze(0)
        dists = torch.norm(centered, p=2, dim=1)
        n_total = all_x.shape[0]
        base_slice = slice(0, m) if m >= 4 else slice(0, n_total)

        dist_med, dist_scale = self._mad_stats(dists[base_slice])
        dist_flag = dists[m:] > (dist_med + self.config.dist_mad_z * dist_scale)

        if n_total < self.config.spectral_min_samples:
            zeros = torch.zeros(cand_x.shape[0], device=device)
            return SpectralDetectionResult(g_robust, zeros, zeros, dists[m:], dist_flag, 0.0, 0.0)

        _, s_vals, vh = torch.linalg.svd(centered, full_matrices=False)
        k = min(self.config.spectral_top_k, s_vals.numel())
        proj = centered @ vh[:k].T
        spectral_scores = torch.norm(proj, p=2, dim=1)

        total_energy = (s_vals ** 2).sum().clamp_min(1e-12)
        top_k_energy_ratio = float(((s_vals[:k] ** 2).sum() / total_energy).item())

        spec_med, spec_scale = self._mad_stats(spectral_scores[base_slice])
        norm_spec_flag = spectral_scores[m:] > (spec_med + self.config.spectral_mad_z * spec_scale)

        base_proj = proj[base_slice]
        axis_med = torch.median(base_proj, dim=0).values
        axis_mad = torch.median(torch.abs(base_proj - axis_med), dim=0).values
        norm_floor = max(0.05 * float(torch.median(dists[base_slice]).item()), 1e-6)
        axis_scale = torch.clamp(1.4826 * axis_mad, min=norm_floor)
        max_axis_z_cand = (torch.abs(proj[m:] - axis_med) / axis_scale).max(dim=1).values

        axis_spec_flag = (max_axis_z_cand > self.config.spectral_mad_z) & (top_k_energy_ratio >= self.config.spectral_coherence_var_ratio)
        flagged_mask = dist_flag | norm_spec_flag | axis_spec_flag

        coherence = 0.0
        flagged_vecs = centered[m:][flagged_mask]
        if flagged_vecs.shape[0] >= 2:
            normed = F.normalize(flagged_vecs, p=2, dim=1, eps=1e-12)
            sim = (normed @ normed.T).abs()
            off_diag = ~torch.eye(sim.shape[0], dtype=torch.bool, device=device)
            coherence = float(sim[off_diag].mean().item())

        return SpectralDetectionResult(g_robust, spectral_scores[m:], max_axis_z_cand, dists[m:], flagged_mask, top_k_energy_ratio, coherence)


def _compute_record_hash(
    version_id: int, timestamp: float, action: str,
    entry_ids: List[str], source_clusters: List[str], dependent_plasmid_ids: List[str], prev_hash: str,
) -> str:
    payload = "|".join([
        str(version_id), f"{timestamp:.6f}", action,
        ",".join(sorted(entry_ids)), ",".join(sorted(source_clusters)),
        ",".join(sorted(dependent_plasmid_ids)), prev_hash,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ShadowQuarantineManager:
    def __init__(self, config: DefenseConfig, innate_anchor_digest: str, initial_committed: Optional[List[ImmuneCandidate]] = None):
        self.config = config
        self.detector = SpectralAnomalyDetector(config)
        self.innate_anchor_digest = innate_anchor_digest

        self.quarantine: Dict[str, ImmuneCandidate] = {}
        self.shadow: Dict[str, ImmuneCandidate] = {}
        self.committed: Dict[str, ImmuneCandidate] = {}
        self.archive: Dict[str, ImmuneCandidate] = {}

        self.plasmid_lineage: Dict[str, Set[str]] = {}
        self.audit_log: List[AuditRecord] = []

        if initial_committed:
            for item in initial_committed:
                item.state = ImmuneState.COMMITTED
                self.committed[item.entry_id] = item

    def _append_audit(self, timestamp: float, action: str, entry_ids: List[str], source_clusters: List[str], dependent_plasmid_ids: List[str]) -> AuditRecord:
        prev_hash = self.audit_log[-1].record_hash if self.audit_log else "GENESIS"
        version_id = len(self.audit_log) + 1
        rec_hash = _compute_record_hash(version_id, timestamp, action, entry_ids, source_clusters, dependent_plasmid_ids, prev_hash)
        rec = AuditRecord(version_id, timestamp, action, entry_ids, source_clusters, dependent_plasmid_ids, prev_hash, rec_hash)
        self.audit_log.append(rec)
        return rec

    def verify_audit_chain(self) -> bool:
        prev_hash = "GENESIS"
        for idx, rec in enumerate(self.audit_log, start=1):
            if rec.version_id != idx or rec.prev_hash != prev_hash:
                return False
            expected = _compute_record_hash(rec.version_id, rec.timestamp, rec.action, rec.entry_ids, rec.source_clusters, rec.dependent_plasmid_ids, rec.prev_hash)
            if rec.record_hash != expected:
                return False
            prev_hash = rec.record_hash
        return True

    def _required_clusters(self, cand: ImmuneCandidate) -> int:
        return 1 if cand.trust_tier == TrustTier.TIER_1_DETERMINISTIC else self.config.min_independent_clusters

    def _get_committed_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.committed:
            return torch.empty(0), torch.empty(0)
        items = list(self.committed.values())
        return torch.stack([c.grad for c in items], dim=0), torch.tensor([c.reputation_weight for c in items], device=items[0].grad.device)

    def _reject(self, pool: Dict[str, ImmuneCandidate], entry_id: str, reason: str) -> None:
        cand = pool.pop(entry_id)
        cand.state = ImmuneState.REJECTED
        cand.notes.append(reason)
        self.archive[entry_id] = cand

    def submit_candidate(self, cand: ImmuneCandidate) -> None:
        cand.state = ImmuneState.QUARANTINE
        cand.state_entered_at = cand.created_at
        self.quarantine[cand.entry_id] = cand

    def record_shadow_observation(self, entry_id: str, would_flip_decision: bool) -> None:
        cand = self.shadow.get(entry_id)
        if cand is None:
            return
        cand.shadow_checks += 1
        cand.shadow_flips += int(would_flip_decision)
        min_probe = max(10, self.config.shadow_min_checks // 2)
        if cand.shadow_checks >= min_probe:
            flip_rate = cand.shadow_flips / cand.shadow_checks
            if flip_rate > self.config.max_flip_rate:
                self._reject(self.shadow, entry_id, f"Excessive shadow flip rate: {flip_rate:.2%}")

    def record_red_team_result(self, entry_id: str, passed: bool) -> None:
        cand = self.shadow.get(entry_id)
        if cand is None:
            return
        if passed:
            cand.red_team_passes += 1
        else:
            self._reject(self.shadow, entry_id, "Failed red-team probe.")

    def run_evolution_cycle(
        self, now: float, current_innate_digest: str,
        kl_drift_fn: Callable[[torch.Tensor], float],
        canary_loss_delta_fn: Callable[[torch.Tensor], float],
    ) -> Dict[str, object]:
        report: Dict[str, object] = {"promoted_to_shadow": [], "committed": [], "rejected": [], "circuit_broken": False}
        if current_innate_digest != self.innate_anchor_digest:
            self._append_audit(now, "CIRCUIT_BREAK", [], ["INNATE_DIGEST_MISMATCH"], [])
            report["circuit_broken"] = True
            return report

        ref_grads, ref_weights = self._get_committed_tensors()
        screenable = [c for c in self.quarantine.values() if not c.suspicious_flag and c.verified_by_trusted_tier]
        if screenable:
            q_grads = torch.stack([c.grad for c in screenable], dim=0)
            q_weights = torch.tensor([c.reputation_weight for c in screenable], device=q_grads.device)
            det = self.detector.detect(ref_grads, q_grads, ref_weights, q_weights)
            for idx, cand in enumerate(screenable):
                cand.spectral_score = float(det.spectral_scores[idx].item())
                cand.max_axis_z = float(det.max_axis_z[idx].item())
                cand.dist_score = float(det.dist_scores[idx].item())
                if bool(det.flagged_mask[idx].item()):
                    self._reject(self.quarantine, cand.entry_id, f"Spectral flag (axis_z={cand.max_axis_z:.2f})")
                    report["rejected"].append(cand.entry_id)
                elif len(cand.confirming_clusters) >= self._required_clusters(cand):
                    self.quarantine.pop(cand.entry_id)
                    cand.state = ImmuneState.SHADOW
                    cand.state_entered_at = now
                    self.shadow[cand.entry_id] = cand
                    report["promoted_to_shadow"].append(cand.entry_id)

        ready: List[ImmuneCandidate] = []
        for cand in list(self.shadow.values()):
            min_age = self.config.tier1_shadow_min_age_sec if cand.trust_tier == TrustTier.TIER_1_DETERMINISTIC else self.config.shadow_min_age_sec
            if (
                (now - (cand.state_entered_at or cand.created_at)) >= min_age
                and cand.shadow_checks >= self.config.shadow_min_checks
                and (cand.shadow_flips / max(cand.shadow_checks, 1)) <= self.config.max_flip_rate
                and cand.red_team_passes >= self.config.min_red_team_passes
                and len(cand.confirming_clusters) >= self._required_clusters(cand)
            ):
                ready.append(cand)

        if not ready:
            return report

        r_grads = torch.stack([c.grad for c in ready], dim=0)
        r_weights = torch.tensor([c.reputation_weight for c in ready], device=r_grads.device)
        recheck = self.detector.detect(ref_grads, r_grads, ref_weights, r_weights)
        clean_ready = []
        for idx, cand in enumerate(ready):
            if bool(recheck.flagged_mask[idx].item()):
                self._reject(self.shadow, cand.entry_id, "Failed pre-commit joint spectral recheck.")
                report["rejected"].append(cand.entry_id)
            else:
                clean_ready.append(cand)
        if not clean_ready:
            return report

        max_add = max(1, int(len(self.committed) * self.config.max_cycle_churn_ratio)) if self.committed else len(clean_ready)
        batch = clean_ready[:max_add]
        batch_grads = torch.stack([c.grad for c in batch], dim=0)
        if kl_drift_fn(batch_grads) > self.config.max_kl_drift or canary_loss_delta_fn(batch_grads) > self.config.max_canary_loss_delta:
            self._append_audit(now, "CIRCUIT_BREAK", [c.entry_id for c in batch], sorted({c.source_cluster_id for c in batch}), [])
            report["circuit_broken"] = True
            return report

        committed_ids, clusters = [], set()
        for cand in batch:
            self.shadow.pop(cand.entry_id)
            cand.state = ImmuneState.COMMITTED
            cand.state_entered_at = now
            self.committed[cand.entry_id] = cand
            committed_ids.append(cand.entry_id)
            clusters.add(cand.source_cluster_id)
        self._append_audit(now, "COMMIT", committed_ids, sorted(clusters), [])
        report["committed"] = committed_ids
        return report

    def rollback_by_source_cluster(self, bad_cluster_id: str, now: float) -> Dict[str, List[str]]:
        purged_pending: List[str] = []
        for pool in (self.quarantine, self.shadow):
            for eid, cand in list(pool.items()):
                if cand.source_cluster_id == bad_cluster_id:
                    pool.pop(eid)
                    cand.state = ImmuneState.ROLLED_BACK
                    cand.notes.append(f"Purged pending from compromised cluster: {bad_cluster_id}")
                    self.archive[eid] = cand
                    purged_pending.append(eid)

        revoked_ids: Set[str] = set()
        for entry_id, cand in list(self.committed.items()):
            cand.confirming_clusters.discard(bad_cluster_id)
            if cand.source_cluster_id == bad_cluster_id or len(cand.confirming_clusters) < self._required_clusters(cand):
                self.committed.pop(entry_id)
                cand.state = ImmuneState.ROLLED_BACK
                cand.notes.append(f"Rolled back committed from compromised cluster: {bad_cluster_id}")
                self.archive[entry_id] = cand
                revoked_ids.add(entry_id)

        affected_plasmids = [pid for pid, deps in self.plasmid_lineage.items() if deps & revoked_ids]
        if revoked_ids or purged_pending:
            self._append_audit(now, "ROLLBACK", sorted(revoked_ids | set(purged_pending)), [bad_cluster_id], sorted(affected_plasmids))

        return {
            "purged_pending_entries": sorted(purged_pending),
            "rolled_back_entries": sorted(revoked_ids),
            "affected_plasmids_to_unload": sorted(affected_plasmids),
        }

    def get_robust_immune_gradient(self) -> torch.Tensor:
        ref_grads, ref_weights = self._get_committed_tensors()
        if ref_grads.shape[0] == 0:
            raise RuntimeError("Committed immune library is empty.")
        return weiszfeld_geometric_median(
            ref_grads, weights=ref_weights,
            max_iter=self.config.weiszfeld_max_iter, tol=self.config.weiszfeld_tol, eps=self.config.weiszfeld_eps,
        )


# =============================================================================
# PART 2: 消化模块（VIB、零空间清洗、有效秩、双线性投影、准入适配器）
# =============================================================================

def effective_rank_from_singular_values(s_vals: torch.Tensor, eps: float = 1e-12) -> float:
    s = s_vals.detach().to(dtype=torch.float32).clamp_min(0.0)
    total = s.sum()
    if float(total.item()) <= eps:
        return 0.0
    p = s / total
    p = p[p > eps]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def lora_effective_rank(b: torch.Tensor, a: torch.Tensor) -> float:
    """不展开满矩阵 B @ A，利用 QR-SVD 技巧计算质粒权重有效秩（补齐跨模块导入契约）。"""
    b_f = b.detach().to(dtype=torch.float32)
    a_f = a.detach().to(device=b_f.device, dtype=torch.float32)
    if b_f.shape[1] == 0 or a_f.shape[0] == 0:
        return 0.0
    _, r_b = torch.linalg.qr(b_f, mode="reduced")
    _, r_a = torch.linalg.qr(a_f.T, mode="reduced")
    return effective_rank_from_singular_values(torch.linalg.svdvals(r_b @ r_a.T))


@dataclass
class VIBLossOutput:
    total_loss: torch.Tensor
    task_ce: torch.Tensor
    soft_kl: torch.Tensor
    bottleneck_kl: torch.Tensor
    align_loss: torch.Tensor
    beta_used: float


class VIBDistillationLoss(nn.Module):
    def __init__(
        self, d_org: int, d_z: int, vocab_size: int,
        beta_max: float = 1e-2, warmup_steps: int = 500, free_bits_per_dim: float = 0.02,
        soft_kl_weight: float = 0.5, soft_kl_temp: float = 2.0, align_weight: float = 1.0,
        detach_z_for_student: bool = True,
    ):
        super().__init__()
        self.d_z = d_z
        self.beta_max = beta_max
        self.warmup_steps = max(1, warmup_steps)
        self.free_bits_per_dim = free_bits_per_dim
        self.soft_kl_weight = soft_kl_weight
        self.soft_kl_temp = soft_kl_temp
        self.align_weight = align_weight
        self.detach_z_for_student = detach_z_for_student

        self.enc_norm = nn.LayerNorm(d_org)
        self.enc_mu = nn.Linear(d_org, d_z)
        self.enc_logvar = nn.Linear(d_org, d_z)
        self.vib_readout = nn.Linear(d_z, vocab_size)

    def current_beta(self, step: int) -> float:
        return self.beta_max * min(1.0, max(0.0, step / float(self.warmup_steps)))

    def forward(
        self, h_org: torch.Tensor, y_verified: torch.Tensor, valid_mask: torch.Tensor, step: int,
        student_z: Optional[torch.Tensor] = None, teacher_logits: Optional[torch.Tensor] = None,
    ) -> VIBLossOutput:
        mask = valid_mask.to(dtype=torch.float32)
        denom = mask.sum().clamp_min(1.0)
        zero = h_org.new_zeros(())
        if float(mask.sum().item()) == 0.0:
            return VIBLossOutput(zero, zero, zero, zero, zero, self.current_beta(step))

        x = self.enc_norm(h_org)
        mu = self.enc_mu(x)
        logvar = self.enc_logvar(x).clamp(min=-10.0, max=4.0)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        z_logits = self.vib_readout(z)

        ce_per_tok = F.cross_entropy(z_logits.transpose(1, 2), y_verified, reduction="none")
        task_ce = (ce_per_tok * mask).sum() / denom

        if teacher_logits is not None and self.soft_kl_weight > 0.0:
            t = self.soft_kl_temp
            kl_tok = F.kl_div(F.log_softmax(z_logits / t, dim=-1), F.softmax(teacher_logits.detach() / t, dim=-1), reduction="none").sum(dim=-1) * (t * t)
            soft_kl = (kl_tok * mask).sum() / denom
        else:
            soft_kl = zero

        kl_per_tok_dim = 0.5 * (mu.pow(2) + torch.exp(logvar) - 1.0 - logvar)
        kl_dim_mean = (kl_per_tok_dim * mask.unsqueeze(-1)).sum(dim=(0, 1)) / denom
        bottleneck_kl = torch.clamp(kl_dim_mean, min=self.free_bits_per_dim).sum()

        if student_z is not None and self.align_weight > 0.0:
            target_z = z.detach() if self.detach_z_for_student else z
            cos_dist = 1.0 - F.cosine_similarity(student_z, target_z, dim=-1, eps=1e-8)
            mse_tok = F.mse_loss(student_z, target_z, reduction="none").mean(dim=-1)
            align_loss = ((cos_dist + mse_tok) * mask).sum() / denom
        else:
            align_loss = zero

        beta = self.current_beta(step)
        total = task_ce + self.soft_kl_weight * soft_kl + beta * bottleneck_kl + self.align_weight * align_loss
        return VIBLossOutput(total, task_ce, soft_kl, bottleneck_kl, align_loss, beta)


@dataclass
class BiasSubspaceBasis:
    layer_name: str
    u_bad: torch.Tensor
    basis_digest: str
    version_tag: str


def compute_tensor_digest(t: torch.Tensor, tag: str) -> str:
    cpu_t = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    h = hashlib.sha256()
    h.update(f"{tag}|{tuple(cpu_t.shape)}|".encode("utf-8"))
    h.update(cpu_t.numpy().tobytes())
    return h.hexdigest()


def extract_orthonormal_bias_basis(
    layer_name: str, pos_acts: torch.Tensor, neg_acts: torch.Tensor,
    version_tag: str, max_rank: int = 4, energy_threshold: float = 0.90,
) -> BiasSubspaceBasis:
    diffs = (pos_acts - neg_acts).detach().to(dtype=torch.float32)
    _, s_vals, vh = torch.linalg.svd(diffs, full_matrices=False)
    energies = s_vals.pow(2)
    cum_ratio = torch.cumsum(energies, dim=0) / energies.sum().clamp_min(1e-12)
    energy_k = int(torch.searchsorted(cum_ratio, torch.tensor(energy_threshold, device=s_vals.device)).item()) + 1
    r_bad = min(max_rank, energy_k, int(s_vals.numel()))
    u_bad = vh[:r_bad].T.contiguous()
    return BiasSubspaceBasis(layer_name, u_bad, compute_tensor_digest(u_bad, f"{layer_name}:{version_tag}"), version_tag)


def _lora_frobenius_norm(b: torch.Tensor, a: torch.Tensor) -> float:
    return float(torch.sqrt(((b.T @ b) * (a @ a.T)).sum().clamp_min(0.0)).item())


@dataclass
class SanitizedLoRAResult:
    b_clean: torch.Tensor
    a_clean: torch.Tensor
    kept_rank: int
    raw_norm: float
    clean_norm: float
    retained_energy_ratio: float
    max_nullspace_leakage: float
    over_projected: bool


def sanitize_lora_factors(
    b_raw: torch.Tensor, a_raw: torch.Tensor, u_bad: torch.Tensor, max_rank_k: int,
    sv_tol: float = 1e-6, cum_energy_keep: float = 0.95, min_retained_energy_ratio: float = 0.30,
) -> SanitizedLoRAResult:
    orig_dtype = b_raw.dtype
    b = b_raw.detach().to(dtype=torch.float32)
    a = a_raw.detach().to(dtype=torch.float32)
    u = u_bad.detach().to(device=b.device, dtype=torch.float32)

    raw_norm = _lora_frobenius_norm(b, a)
    if raw_norm <= 1e-12:
        return SanitizedLoRAResult(b_raw.new_zeros((b.shape[0], 0)), a_raw.new_zeros((0, a.shape[1])), 0, 0.0, 0.0, 0.0, 0.0, True)

    if u.shape[1] > 0:
        eye = torch.eye(u.shape[1], device=u.device, dtype=torch.float32)
        if float(((u.T @ u) - eye).abs().max().item()) > 1e-4:
            u, _ = torch.linalg.qr(u, mode="reduced")
        b_proj = b - u @ (u.T @ b)
    else:
        b_proj = b

    q_b, r_b = torch.linalg.qr(b_proj, mode="reduced")
    q_a, r_a = torch.linalg.qr(a.T, mode="reduced")
    u_m, s_m, vh_m = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)

    n_valid = int((s_m > sv_tol).sum().item())
    if n_valid == 0:
        return SanitizedLoRAResult(b_raw.new_zeros((b.shape[0], 0)), a_raw.new_zeros((0, a.shape[1])), 0, raw_norm, 0.0, 0.0, 0.0, True)

    energies = s_m[:n_valid].pow(2)
    cum_ratio = torch.cumsum(energies, dim=0) / energies.sum().clamp_min(1e-12)
    energy_k = int(torch.searchsorted(cum_ratio, torch.tensor(cum_energy_keep, device=s_m.device)).item()) + 1
    k = min(max_rank_k, energy_k, n_valid)

    sqrt_s = torch.sqrt(s_m[:k])
    b_clean_f32 = q_b @ (u_m[:, :k] * sqrt_s.unsqueeze(0))
    a_clean_f32 = (sqrt_s.unsqueeze(1) * vh_m[:k, :]) @ q_a.T
    if u.shape[1] > 0:
        b_clean_f32 = b_clean_f32 - u @ (u.T @ b_clean_f32)

    clean_norm = float(torch.sqrt(s_m[:k].pow(2).sum()).item())
    retained = clean_norm / max(raw_norm, 1e-12)
    leakage = float((u.T @ b_clean_f32).abs().max().item()) if u.shape[1] > 0 else 0.0

    return SanitizedLoRAResult(
        b_clean=b_clean_f32.to(dtype=orig_dtype), a_clean=a_clean_f32.to(dtype=orig_dtype),
        kept_rank=k, raw_norm=raw_norm, clean_norm=clean_norm,
        retained_energy_ratio=retained, max_nullspace_leakage=leakage,
        over_projected=(retained < min_retained_energy_ratio),
    )


class BilinearRademacherProjector:
    def __init__(self, layer_shapes: Dict[str, Tuple[int, int]], proj_dim_per_layer: int = 128, global_seed: int = 20261222):
        self.layer_shapes = dict(sorted(layer_shapes.items()))
        self.proj_dim_per_layer = proj_dim_per_layer
        self.global_seed = global_seed
        desc = [f"{global_seed}|{proj_dim_per_layer}"] + [f"{k}:{v[0]}x{v[1]}" for k, v in self.layer_shapes.items()]
        self.schema_digest = hashlib.sha256(";".join(desc).encode("utf-8")).hexdigest()

    def _make_factors(self, layer_name: str, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        d_out, d_in = self.layer_shapes[layer_name]
        p = self.proj_dim_per_layer
        s_u = int.from_bytes(hashlib.sha256(f"{self.global_seed}|{layer_name}|U".encode()).digest()[:8], "big") % (2**63 - 1)
        s_v = int.from_bytes(hashlib.sha256(f"{self.global_seed}|{layer_name}|V".encode()).digest()[:8], "big") % (2**63 - 1)
        u = (torch.randint(0, 2, (p, d_out), generator=torch.Generator().manual_seed(s_u), dtype=torch.int8) * 2 - 1).to(device=device, dtype=torch.float32)
        v = (torch.randint(0, 2, (d_in, p), generator=torch.Generator().manual_seed(s_v), dtype=torch.int8) * 2 - 1).to(device=device, dtype=torch.float32)
        return u, v

    def project_dense_grads(self, grads_by_layer: Dict[str, torch.Tensor]) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.proj_dim_per_layer)
        chunks = []
        for name in self.layer_shapes:
            g = grads_by_layer[name].detach().to(dtype=torch.float32)
            u, v = self._make_factors(name, g.device)
            chunks.append(((u @ g) * v.T).sum(dim=1) * scale)
        return torch.cat(chunks, dim=0)

    def project_lora_deltas(self, lora_by_layer: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.proj_dim_per_layer)
        chunks = []
        for name in self.layer_shapes:
            b, a = lora_by_layer[name]
            b_f, a_f = b.detach().to(dtype=torch.float32), a.detach().to(dtype=torch.float32)
            u, v = self._make_factors(name, b_f.device)
            chunks.append(((u @ b_f) * (a_f @ v).T).sum(dim=1) * scale)
        return torch.cat(chunks, dim=0)


@dataclass
class AdmissionConfig:
    eps_innate: float = 0.01
    eps_adaptive: float = 0.02
    eps_ece: float = 0.005
    max_delta_norm: float = 2.0
    max_nullspace_leakage: float = 1e-4


@dataclass
class AdmissionDecision:
    admitted: bool
    reason: str
    delta_innate: float = 0.0
    delta_adaptive: float = 0.0
    delta_norm: float = 0.0
    ece_delta: float = 0.0
    immune_version: int = 0


class ImmuneAdmissionAdapter:
    def __init__(
        self, immune_mgr: ShadowQuarantineManager, projector: BilinearRademacherProjector,
        innate_grad_proj: torch.Tensor, trusted_bias_digests: Dict[str, str],
        entry_domains: Dict[str, str], admission_cfg: AdmissionConfig,
    ):
        self.mgr = immune_mgr
        self.projector = projector
        self.innate_grad_proj = innate_grad_proj.detach().to(dtype=torch.float32)
        self.trusted_bias_digests = dict(trusted_bias_digests)
        self.entry_domains = dict(entry_domains)
        self.cfg = admission_cfg
        self.active_plasmids: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}

    def _scoped_committed_ids(self, domain: str) -> Set[str]:
        return {eid for eid in self.mgr.committed if self.entry_domains.get(eid, "global") in (domain, "global")}

    def evaluate_and_admit(
        self, plasmid_id: str, domain: str,
        sanitized_by_layer: Dict[str, SanitizedLoRAResult],
        bias_bases: Dict[str, BiasSubspaceBasis],
        current_innate_digest: str,
        eval_ece_delta_fn: Callable[[Dict[str, Tuple[torch.Tensor, torch.Tensor]]], float],
        now: float,
    ) -> AdmissionDecision:
        if current_innate_digest != self.mgr.innate_anchor_digest:
            return AdmissionDecision(False, "Innate anchor digest mismatch.")
        if not self.mgr.verify_audit_chain():
            return AdmissionDecision(False, "Audit chain verification failed.")

        lora_clean: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_name, basis in bias_bases.items():
            if self.trusted_bias_digests.get(layer_name) != basis.basis_digest:
                return AdmissionDecision(False, f"Tampered bias basis on {layer_name}.")
        for layer_name, res in sanitized_by_layer.items():
            if res.over_projected:
                return AdmissionDecision(False, f"Layer {layer_name} over-projected (retained={res.retained_energy_ratio:.2%}).")
            if res.max_nullspace_leakage > self.cfg.max_nullspace_leakage:
                return AdmissionDecision(False, f"Layer {layer_name} nullspace leakage {res.max_nullspace_leakage:.2e}.")
            lora_clean[layer_name] = (res.b_clean, res.a_clean)

        delta_proj = self.projector.project_lora_deltas(lora_clean)
        delta_norm = float(torch.norm(delta_proj, p=2).item())
        if delta_norm > self.cfg.max_delta_norm:
            return AdmissionDecision(False, f"Delta norm {delta_norm:.3f} exceeds trust region.", delta_norm=delta_norm)

        delta_innate = float(torch.dot(self.innate_grad_proj.to(delta_proj.device), delta_proj).item())
        if delta_innate > self.cfg.eps_innate:
            return AdmissionDecision(False, f"Innate influence violation ({delta_innate:.4f}).", delta_innate=delta_innate, delta_norm=delta_norm)

        g_adaptive = self.mgr.get_robust_immune_gradient().to(device=delta_proj.device, dtype=torch.float32)
        delta_adaptive = float(torch.dot(g_adaptive, delta_proj).item())
        if delta_adaptive > self.cfg.eps_adaptive:
            return AdmissionDecision(False, f"Adaptive influence violation ({delta_adaptive:.4f}).", delta_innate=delta_innate, delta_adaptive=delta_adaptive, delta_norm=delta_norm)

        ece_delta = float(eval_ece_delta_fn(lora_clean))
        if ece_delta > self.cfg.eps_ece:
            return AdmissionDecision(False, f"ECE regression (+{ece_delta:.4f}).", delta_innate=delta_innate, delta_adaptive=delta_adaptive, delta_norm=delta_norm, ece_delta=ece_delta)

        scoped_deps = self._scoped_committed_ids(domain)
        self.active_plasmids[plasmid_id] = lora_clean
        self.mgr.plasmid_lineage[plasmid_id] = scoped_deps
        rec = self.mgr._append_audit(
            timestamp=now, action="PLASMID_ADMIT",
            entry_ids=sorted(scoped_deps),
            source_clusters=[f"schema:{self.projector.schema_digest[:12]}"],
            dependent_plasmid_ids=[plasmid_id],
        )
        return AdmissionDecision(True, "Admitted.", delta_innate, delta_adaptive, delta_norm, ece_delta, rec.version_id)

    def cascade_rollback_cluster(self, bad_cluster_id: str, now: float) -> Dict[str, List[str]]:
        rb = self.mgr.rollback_by_source_cluster(bad_cluster_id, now)
        unloaded = [pid for pid in rb["affected_plasmids_to_unload"] if self.active_plasmids.pop(pid, None) is not None]
        rb["unloaded_active_plasmids"] = sorted(unloaded)
        return rb


# =============================================================================
# PART 3: 自举熔断监控模块
# =============================================================================

def wasserstein_1d(samples_p: torch.Tensor, samples_q: torch.Tensor, n_grid: int = 128) -> float:
    p, q = samples_p.detach().float().flatten(), samples_q.detach().float().flatten()
    grid = torch.linspace(0.0, 1.0, n_grid, device=p.device)
    return float((torch.quantile(p, grid) - torch.quantile(q.to(p.device), grid)).abs().mean().item())


class BreakerState(Enum):
    HEALTHY = "HEALTHY"
    DAMPEN = "DAMPEN"
    ROLLBACK = "ROLLBACK"
    EXOGENOUS_INGEST = "EXOGENOUS_INGEST"


@dataclass
class GenMetrics:
    generation: int
    sem_entropy_samples: torch.Tensor
    mtp_kl_mean: float
    plasmid_erank: float
    activation_erank: float
    mean_anisotropy: float
    ece: float
    brier: float
    oer: float
    vendi_norm: float
    pass_at_1: float
    pass_at_k: float
    tail_nll: float
    gen_kl_to_base: float
    self_test_pass_rate: float
    ext_test_pass_rate: float
    innate_loss_delta: float

    @property
    def exploration_gap(self) -> float:
        return (self.pass_at_k - self.pass_at_1) / (1.0 - self.pass_at_1 + 1e-6)

    @property
    def verifier_gap(self) -> float:
        return self.self_test_pass_rate - self.ext_test_pass_rate


@dataclass
class BaselineStats:
    sem_entropy_ref: torch.Tensor
    q10_entropy: float
    q90_entropy: float
    plasmid_erank: float
    activation_erank: float
    mean_anisotropy: float
    ece: float
    brier: float
    oer: float
    vendi_norm: float
    exploration_gap: float
    tail_nll: float
    scales: Dict[str, float] = field(default_factory=lambda: {
        "sem_w1": 0.08, "erank_drop": 0.05, "anisotropy_up": 0.04,
        "ece_up": 0.008, "oer_up": 0.05, "vendi_drop": 0.06,
        "exp_gap_drop": 0.06, "tail_nll_ratio": 0.03, "verifier_gap": 0.03,
    })


@dataclass
class BreakerConfig:
    cusum_slack: float = 0.5
    cusum_warn_h: float = 2.5
    cusum_crit_h: float = 5.0
    recover_cusum_h: float = 1.0
    max_innate_loss_delta: float = 0.015
    max_verifier_gap: float = 0.12
    max_tail_nll_ratio: float = 0.18
    max_erank_drop_ratio: float = 0.30
    max_gen_kl: float = 0.12
    stagnation_rounds: int = 2
    pass_k_eps: float = 0.005
    max_dampen_rounds: int = 2
    min_cooldown_rounds: int = 2
    recover_stable_rounds: int = 2


@dataclass
class BreakerDecision:
    state: BreakerState
    action: str
    triggered_signals: List[str]
    suggested_adjustments: Dict[str, float]
    cusum_snapshot: Dict[str, float]


class SelfBoostCircuitBreaker:
    def __init__(self, baseline: BaselineStats, config: BreakerConfig):
        self.base = baseline
        self.cfg = config
        self.state = BreakerState.HEALTHY
        self.cusum: Dict[str, float] = {k: 0.0 for k in baseline.scales}
        self.best_pass_k: float = -1.0
        self.stagnant_streak: int = 0
        self.dampen_streak: int = 0
        self.cooldown_left: int = 0
        self.healthy_recovery_streak: int = 0
        self.last_healthy_gen: int = 0

    def notify_exogenous_admitted(self, admitted_plasmid_id: str) -> None:
        for k in self.cusum:
            self.cusum[k] = 0.0
        self.stagnant_streak = 0
        self.healthy_recovery_streak = 0

    def _compute_z(self, m: GenMetrics) -> Tuple[Dict[str, float], Dict[str, float]]:
        s = self.base.scales
        raw = {
            "sem_w1": wasserstein_1d(m.sem_entropy_samples, self.base.sem_entropy_ref),
            "erank_drop": max(
                max(0.0, 1.0 - m.plasmid_erank / max(self.base.plasmid_erank, 1e-6)),
                max(0.0, 1.0 - m.activation_erank / max(self.base.activation_erank, 1e-6)),
            ),
            "anisotropy_up": max(0.0, m.mean_anisotropy - self.base.mean_anisotropy),
            "ece_up": max(0.0, m.ece - self.base.ece),
            "oer_up": max(0.0, m.oer - self.base.oer),
            "vendi_drop": max(0.0, 1.0 - m.vendi_norm / max(self.base.vendi_norm, 1e-6)),
            "exp_gap_drop": max(0.0, 1.0 - m.exploration_gap / max(self.base.exploration_gap, 1e-6)),
            "tail_nll_ratio": max(0.0, (m.tail_nll - self.base.tail_nll) / max(self.base.tail_nll, 1e-6)),
            "verifier_gap": max(0.0, m.verifier_gap),
        }
        return raw, {k: raw[k] / max(s[k], 1e-6) for k in raw}

    def step(self, m: GenMetrics) -> BreakerDecision:
        raw, z = self._compute_z(m)
        for k, zk in z.items():
            self.cusum[k] = max(0.0, self.cusum[k] + zk - self.cfg.cusum_slack)

        if m.pass_at_k > self.best_pass_k + self.cfg.pass_k_eps:
            self.best_pass_k = m.pass_at_k
            self.stagnant_streak = 0
        else:
            self.stagnant_streak += 1

        warn_signals = [k for k, v in self.cusum.items() if v >= self.cfg.cusum_warn_h]
        crit_signals = [k for k, v in self.cusum.items() if v >= self.cfg.cusum_crit_h]

        hard_breaches: List[str] = []
        if m.innate_loss_delta > self.cfg.max_innate_loss_delta: hard_breaches.append("hard_innate")
        if raw["verifier_gap"] > self.cfg.max_verifier_gap: hard_breaches.append("hard_verifier_hack")
        if raw["tail_nll_ratio"] > self.cfg.max_tail_nll_ratio: hard_breaches.append("hard_tail_loss")
        if raw["erank_drop"] > self.cfg.max_erank_drop_ratio: hard_breaches.append("hard_erank_collapse")
        if m.gen_kl_to_base > self.cfg.max_gen_kl: hard_breaches.append("hard_gen_kl")

        triggered = sorted(set(warn_signals + hard_breaches))

        if self.state == BreakerState.EXOGENOUS_INGEST:
            if self.cooldown_left > 0:
                self.cooldown_left -= 1
                return BreakerDecision(self.state, "EXOGENOUS_COOLDOWN", triggered, {"cooldown_left": float(self.cooldown_left)}, dict(self.cusum))
            recovered = (not hard_breaches) and all(v < self.cfg.recover_cusum_h for v in self.cusum.values())
            if recovered:
                self.healthy_recovery_streak += 1
                if self.healthy_recovery_streak >= self.cfg.recover_stable_rounds:
                    self.state = BreakerState.HEALTHY
                    self.dampen_streak = 0
                    self.stagnant_streak = 0
                    self.healthy_recovery_streak = 0
                    self.last_healthy_gen = m.generation
                    return BreakerDecision(self.state, "CONTINUE", [], {"resume_self_boost": 1.0}, dict(self.cusum))
                return BreakerDecision(self.state, "RECOVERY_OBSERVE", [], {"stable_streak": float(self.healthy_recovery_streak)}, dict(self.cusum))
            self.healthy_recovery_streak = 0
            return BreakerDecision(self.state, "SWITCH_TO_EXOGENOUS", triggered, {"pause_self_boost": 1.0}, dict(self.cusum))

        layers_hit = set()
        if "sem_w1" in warn_signals: layers_hit.add("entropy")
        if any(k in warn_signals for k in ("erank_drop", "anisotropy_up")): layers_hit.add("geometry")
        if any(k in warn_signals for k in ("ece_up", "oer_up")): layers_hit.add("calibration")
        if any(k in warn_signals for k in ("vendi_drop", "exp_gap_drop", "tail_nll_ratio")): layers_hit.add("diversity_tail")
        if "verifier_gap" in warn_signals: layers_hit.add("verifier")

        exploration_exhausted = self.stagnant_streak >= self.cfg.stagnation_rounds and bool(layers_hit & {"diversity_tail", "geometry"})
        should_switch = (
            "hard_verifier_hack" in hard_breaches or "hard_erank_collapse" in hard_breaches
            or exploration_exhausted or self.dampen_streak >= self.cfg.max_dampen_rounds or len(crit_signals) >= 2
        )
        should_rollback = (not should_switch) and (bool(set(hard_breaches) & {"hard_innate", "hard_tail_loss", "hard_gen_kl"}) or len(layers_hit) >= 2)

        if should_switch:
            self.state = BreakerState.EXOGENOUS_INGEST
            self.cooldown_left = self.cfg.min_cooldown_rounds
            self.healthy_recovery_streak = 0
            return BreakerDecision(self.state, "SWITCH_TO_EXOGENOUS", triggered, {"rollback_to_gen": float(self.last_healthy_gen)}, dict(self.cusum))
        if should_rollback:
            self.state = BreakerState.ROLLBACK
            self.dampen_streak += 1
            for k in self.cusum:
                self.cusum[k] *= 0.5
            return BreakerDecision(self.state, "ROLLBACK_STEP", triggered, {"rollback_to_gen": float(self.last_healthy_gen)}, dict(self.cusum))
        if warn_signals:
            self.state = BreakerState.DAMPEN
            self.dampen_streak += 1
            return BreakerDecision(self.state, "DAMPEN", triggered, {"vib_beta_mult": 1.25}, dict(self.cusum))

        self.state = BreakerState.HEALTHY
        self.dampen_streak = 0
        self.last_healthy_gen = m.generation
        return BreakerDecision(self.state, "CONTINUE", [], {}, dict(self.cusum))


# =============================================================================
# PART 4: 趋化路由与动态 VIB / Defense 编排模块
# =============================================================================

class DomainRisk(Enum):
    LOW_VERIFIABLE = "LOW_VERIFIABLE"
    MEDIUM_TECH = "MEDIUM_TECH"
    HIGH_RISK = "HIGH_RISK"


class IngestionMode(Enum):
    WHITE_BOX_LATENT = "WHITE_BOX_LATENT"
    PROXY_BOTTLENECK_COT_LOGIT = "PROXY_BOTTLENECK_COT_LOGIT"
    COT_ONLY_DISTILL = "COT_ONLY_DISTILL"


@dataclass
class FailureSignature:
    d_explore: float
    d_tail: float
    d_cal: float
    d_hack: float
    d_geom: float
    hard_innate_hit: bool = False
    triggered_signals: List[str] = field(default_factory=list)

    def normalized_weights(self) -> Dict[str, float]:
        d = {"explore": self.d_explore, "tail": self.d_tail, "cal": self.d_cal, "hack": self.d_hack, "geom": self.d_geom}
        tot = sum(d.values())
        return {k: (v / tot if tot > 1e-6 else 0.2) for k, v in d.items()}


def build_failure_signature(
    cusum_snapshot: Dict[str, float], triggered_signals: List[str],
    low_tail_entropy_ratio: float, q10_ref_ratio: float = 0.10,
    stagnant_streak: int = 0, cusum_crit_h: float = 5.0,
) -> FailureSignature:
    sat = lambda x: min(1.0, max(0.0, x))
    trig = set(triggered_signals)
    c = lambda k: sat(cusum_snapshot.get(k, 0.0) / max(cusum_crit_h, 1e-6))
    left_shift = sat((low_tail_entropy_ratio - q10_ref_ratio) / 0.20)
    return FailureSignature(
        d_explore=sat(max(c("exp_gap_drop"), c("vendi_drop"), 0.7 * left_shift + 0.3 * sat(stagnant_streak / 3.0))),
        d_tail=1.0 if "hard_tail_loss" in trig else c("tail_nll_ratio"),
        d_cal=sat(max(c("ece_up"), c("oer_up"), 1.0 if "hard_innate" in trig else 0.0)),
        d_hack=1.0 if "hard_verifier_hack" in trig else c("verifier_gap"),
        d_geom=1.0 if "hard_erank_collapse" in trig else sat(max(c("erank_drop"), c("anisotropy_up"))),
        hard_innate_hit=("hard_innate" in trig),
        triggered_signals=list(triggered_signals),
    )


@dataclass
class ChemotaxisRequest:
    request_id: str
    signature: FailureSignature
    domain: str
    domain_risk: DomainRisk
    failure_centroid_emb: torch.Tensor
    domain_concentration: float
    zh_ratio: float
    en_stem_ratio: float
    long_ctx_needed: bool = False
    multimodal_required: bool = False
    allow_external_api: bool = True
    excluded_clusters: Set[str] = field(default_factory=set)
    recent_switch_count_24h: int = 0


@dataclass
class TeacherSpec:
    model_id: str
    source_cluster_id: str
    is_specialist: bool
    ingestion_mode: IngestionMode
    capabilities: Dict[str, float]
    frontier_margin: float
    zh_support: float
    en_stem_support: float
    long_ctx_support: float
    multimodal_support: float
    cost_norm: float
    trust_score: float
    lineage_overlap_with_host: float
    domain_tags: Set[str] = field(default_factory=set)
    domain_emb: Optional[torch.Tensor] = None
    requires_external_api: bool = False


@dataclass
class VIBPolicy:
    beta_max: float
    beta_floor_applied: float
    warmup_steps: int
    free_bits_per_dim: float
    soft_kl_weight: float
    soft_kl_temp: float
    svd_max_rank_k: int
    ingestion_mode: IngestionMode


@dataclass
class DefenseOverrides:
    shadow_min_age_sec: float
    tier1_shadow_min_age_sec: float
    tier1_fast_track_revoked: bool
    shadow_min_checks: int
    max_flip_rate: float
    min_independent_clusters: int
    min_red_team_passes: int
    max_kl_drift: float
    eps_innate: float
    eps_ece: float
    max_cycle_churn_ratio: float


@dataclass
class RoutingPlan:
    status: str
    primary_teacher: Optional[TeacherSpec]
    secondary_teacher: Optional[TeacherSpec]
    dual_teacher_required: bool
    candidate_scores: Dict[str, float]
    vib_policy: Optional[VIBPolicy]
    defense_overrides: Optional[DefenseOverrides]
    notes: List[str] = field(default_factory=list)


class ChemotaxisRouter:
    def __init__(self, teacher_pool: List[TeacherSpec], max_switches_per_24h: int = 3):
        self.pool = list(teacher_pool)
        self.max_switches_per_24h = max_switches_per_24h

    def route(self, req: ChemotaxisRequest) -> RoutingPlan:
        notes: List[str] = []
        if req.recent_switch_count_24h >= self.max_switches_per_24h:
            return RoutingPlan("HOLD_RATE_LIMITED", None, None, False, {}, None, None, ["Rate limited."])

        bw_map = {IngestionMode.WHITE_BOX_LATENT: 1.0, IngestionMode.PROXY_BOTTLENECK_COT_LOGIT: 0.58, IngestionMode.COT_ONLY_DISTILL: 0.35}
        w = req.signature.normalized_weights()
        eligible: List[Tuple[float, TeacherSpec]] = []
        scores: Dict[str, float] = {}

        for t in self.pool:
            if t.source_cluster_id in req.excluded_clusters:
                notes.append(f"Excluded {t.model_id}")
                continue
            if (req.signature.d_explore >= 0.55 or req.signature.d_hack >= 0.50) and t.frontier_margin < 0.50:
                notes.append(f"Filtered {t.model_id}")
                continue
            cap = sum(w[a] * t.capabilities[a] for a in w)
            lang = req.zh_ratio * t.zh_support + (1.0 - req.zh_ratio) * max(t.en_stem_support, t.zh_support)
            if t.is_specialist:
                sim = max(0.0, float(torch.dot(F.normalize(t.domain_emb, p=2, dim=0), F.normalize(req.failure_centroid_emb, p=2, dim=0)).item())) if t.domain_emb is not None else 0.0
                dom = 0.70 * req.domain_concentration * sim + 0.30 * lang - 0.35 * (1.0 - req.domain_concentration)
            else:
                dom = 0.35 * (1.0 - 0.65 * req.domain_concentration) + 0.45 * lang + 0.25 * req.en_stem_ratio * t.en_stem_support + (0.25 * t.long_ctx_support if req.long_ctx_needed else 0.0)
            risk = (1.0 - t.trust_score) + 0.45 * t.lineage_overlap_with_host
            score = cap + 0.55 * dom + 0.20 * bw_map[t.ingestion_mode] - 0.25 * t.cost_norm - 0.35 * risk
            scores[t.model_id] = round(score, 4)
            eligible.append((score, t))

        if not eligible:
            return RoutingPlan("NO_ELIGIBLE_TEACHER", None, None, False, scores, None, None, notes)

        eligible.sort(key=lambda x: x[0], reverse=True)
        primary = eligible[0][1]
        sig = req.signature
        dual_req = (sig.d_cal >= 0.60) or (sig.d_hack >= 0.60) or sig.hard_innate_hit
        secondary = next((c for _, c in eligible[1:] if c.source_cluster_id != primary.source_cluster_id), None) if dual_req else None

        r_t = 1.0 - primary.trust_score
        base_beta = 1e-2
        log_beta = math.log(base_beta) + 0.90 * sig.d_cal + 0.80 * sig.d_hack + 0.70 * r_t - 0.80 * sig.d_tail - 0.55 * sig.d_geom - 0.35 * sig.d_explore
        beta_floor = base_beta * (0.30 + 1.10 * r_t)
        beta_val = min(0.08, max(beta_floor, math.exp(log_beta)))
        warmup = int(round(20 * (1.0 + 0.80 * max(sig.d_cal, sig.d_geom) + 0.30 * sig.d_hack)))
        free_bits = min(0.06, max(0.015, 0.02 * (1.0 + sig.d_geom - 0.25 * sig.d_hack)))
        if primary.ingestion_mode == IngestionMode.COT_ONLY_DISTILL:
            kl_w, kl_t = 0.0, 2.0
        elif primary.ingestion_mode == IngestionMode.PROXY_BOTTLENECK_COT_LOGIT:
            kl_w, kl_t = max(0.10, 0.40 - 0.25 * sig.d_cal - 0.15 * sig.d_hack), 2.0 + 1.4 * sig.d_cal + 0.5 * sig.d_hack
        else:
            kl_w, kl_t = max(0.15, 0.55 - 0.25 * sig.d_cal + 0.15 * sig.d_tail), 2.0 + 1.2 * sig.d_cal
        svd_k = max(4, min(16, 8 + int(round(4 * sig.d_geom + 3 * sig.d_tail - 2 * sig.d_hack))))
        vib = VIBPolicy(round(beta_val, 5), round(beta_floor, 5), warmup, round(free_bits, 4), round(kl_w, 3), round(kl_t, 2), svd_k, primary.ingestion_mode)

        d_mult, age_floor = {DomainRisk.LOW_VERIFIABLE: (0.45, 3600.0), DomainRisk.MEDIUM_TECH: (1.00, 86400.0), DomainRisk.HIGH_RISK: (2.80, 4 * 86400.0)}[req.domain_risk]
        t_mult = 1.0 + 1.50 * r_t
        s_mult = 1.0 + 1.10 * sig.d_cal + 0.90 * sig.d_hack + (0.60 if sig.hard_innate_hit else 0.0)
        shadow_age = min(14 * 86400.0, max(age_floor, 3 * 86400.0 * d_mult * t_mult * s_mult))
        revoke_fast = (sig.d_hack >= 0.45) or (sig.d_cal >= 0.60) or sig.hard_innate_hit or (req.domain_risk == DomainRisk.HIGH_RISK)
        tier1_age = max(3600.0, min(shadow_age * 0.5, 2 * 86400.0)) if revoke_fast else max(300.0, 300.0 * t_mult)
        if dual_req and secondary is None:
            shadow_age = min(14 * 86400.0, shadow_age * 1.5)

        defense = DefenseOverrides(
            shadow_min_age_sec=round(shadow_age, 1),
            tier1_shadow_min_age_sec=round(tier1_age, 1),
            tier1_fast_track_revoked=revoke_fast,
            shadow_min_checks=int(round(20 * (1.0 + 0.8 * max(sig.d_cal, sig.d_hack) + 0.6 * r_t))),
            max_flip_rate=round(max(0.06, 0.15 * (1.0 - 0.35 * max(sig.d_cal, sig.d_hack))), 3),
            min_independent_clusters=min(6, 4 + int(dual_req or sig.d_hack >= 0.55) + int(sig.hard_innate_hit or primary.trust_score < 0.65)),
            min_red_team_passes=min(6, 2 + (2 if (sig.d_hack >= 0.55 or sig.d_cal >= 0.60) else 0) + int(primary.trust_score < 0.70) + int(dual_req and secondary is None)),
            max_kl_drift=round(max(0.015, 0.05 / (1.0 + 0.9 * max(sig.d_cal, sig.d_hack))), 4),
            eps_innate=round(max(0.003, 0.01 / (1.0 + (0.8 if sig.hard_innate_hit else 0.3 * sig.d_cal))), 4),
            eps_ece=round(max(0.002, 0.005 / (1.0 + sig.d_cal)), 4),
            max_cycle_churn_ratio=round(max(0.02, 0.05 / (1.0 + 0.6 * max(sig.d_cal, sig.d_hack))), 3),
        )
        return RoutingPlan("ROUTED", primary, secondary, dual_req, scores, vib, defense, notes)


def apply_defense_overrides(mgr: ShadowQuarantineManager, adapter: ImmuneAdmissionAdapter, ov: DefenseOverrides) -> None:
    mgr.config.shadow_min_age_sec = ov.shadow_min_age_sec
    mgr.config.tier1_shadow_min_age_sec = ov.tier1_shadow_min_age_sec
    mgr.config.shadow_min_checks = ov.shadow_min_checks
    mgr.config.max_flip_rate = ov.max_flip_rate
    mgr.config.min_independent_clusters = ov.min_independent_clusters
    mgr.config.min_red_team_passes = ov.min_red_team_passes
    mgr.config.max_kl_drift = ov.max_kl_drift
    mgr.config.max_cycle_churn_ratio = ov.max_cycle_churn_ratio
    adapter.cfg.eps_innate = ov.eps_innate
    adapter.cfg.eps_ece = ov.eps_ece


class MiniAsgardHost(nn.Module):
    def __init__(self, d_model: int = 32, d_z: int = 16, lora_r: int = 8):
        super().__init__()
        self.register_buffer("w_o_proj", torch.randn(d_model, d_model) * 0.15)
        self.register_buffer("w_ffn_down", torch.randn(d_model, d_model) * 0.15)
        self.register_buffer("w_to_z", torch.randn(d_z, d_model) * 0.20)
        self.register_buffer("w_proxy_enc", torch.randn(d_model, d_model) * 0.20)
        self.lora_b_o = nn.Parameter(torch.randn(d_model, lora_r) * 0.02)
        self.lora_a_o = nn.Parameter(torch.randn(lora_r, d_model) * 0.05)
        self.lora_b_f = nn.Parameter(torch.randn(d_model, lora_r) * 0.02)
        self.lora_a_f = nn.Parameter(torch.randn(lora_r, d_model) * 0.05)

    def forward_student_z(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.linear(x, self.w_o_proj) + F.linear(F.linear(x, self.lora_a_o), self.lora_b_o)
        h1_act = F.silu(h1)
        h2 = F.linear(h1_act, self.w_ffn_down) + F.linear(F.linear(h1_act, self.lora_a_f), self.lora_b_f)
        return F.linear(h2, self.w_to_z)

    def proxy_encode_cot(self, cot_embeds: torch.Tensor) -> torch.Tensor:
        return F.silu(F.linear(cot_embeds, self.w_proxy_enc))


def run_end_to_end_integration_test() -> None:
    torch.manual_seed(2026)
    d_model, d_z, vocab_size, lora_r = 32, 16, 24, 8
    t0 = 1_700_000_000.0
    layer_shapes = {"attn_o_proj": (d_model, d_model), "ffn_down": (d_model, d_model)}

    projector = BilinearRademacherProjector(layer_shapes, proj_dim_per_layer=128)
    proj_dim_total = 128 * len(layer_shapes)
    innate_digest = hashlib.sha256(b"asgard_innate_axioms_v1").hexdigest()

    bias_bases: Dict[str, BiasSubspaceBasis] = {}
    for lname in layer_shapes:
        neg = 0.05 * torch.randn(32, d_model)
        bias_shift = torch.zeros(d_model)
        bias_shift[24:28] = torch.tensor([1.2, -0.9, 0.7, 0.5])
        pos = neg + bias_shift.unsqueeze(0) + 0.02 * torch.randn(32, d_model)
        bias_bases[lname] = extract_orthonormal_bias_basis(lname, pos, neg, version_tag="v1", max_rank=4)
    trusted_digests = {k: v.basis_digest for k, v in bias_bases.items()}

    innate_grad_proj = projector.project_dense_grads({k: 0.0005 * torch.randn(*sh) for k, sh in layer_shapes.items()})
    base_immune_dir = torch.zeros(proj_dim_total)
    base_immune_dir[0] = 0.05
    init_committed, entry_domains = [], {}
    for i in range(20):
        eid = f"clean_init_{i}"
        entry_domains[eid] = "code_math" if i < 12 else "global"
        init_committed.append(ImmuneCandidate(eid, base_immune_dir + 0.002 * torch.randn(proj_dim_total), TrustTier.TIER_2_SIGNED_AUTH, f"auth_cluster_{i % 5}", f"sig_{i}", t0 - 15 * 86400))

    mgr = ShadowQuarantineManager(DefenseConfig(), innate_anchor_digest=innate_digest, initial_committed=init_committed)
    adapter = ImmuneAdmissionAdapter(mgr, projector, innate_grad_proj, trusted_digests, entry_domains, AdmissionConfig())

    ref_entropy = (0.60 + 0.12 * torch.randn(64)).clamp(min=0.05)
    baseline = BaselineStats(
        sem_entropy_ref=ref_entropy, q10_entropy=float(torch.quantile(ref_entropy, 0.10).item()),
        q90_entropy=float(torch.quantile(ref_entropy, 0.90).item()),
        plasmid_erank=7.2, activation_erank=18.0, mean_anisotropy=0.22,
        ece=0.030, brier=0.140, oer=0.10, vendi_norm=0.80, exploration_gap=0.45, tail_nll=1.20,
    )
    breaker = SelfBoostCircuitBreaker(baseline, BreakerConfig())

    e_code = torch.tensor([1.0, 0.0, 0.0, 0.0])
    router = ChemotaxisRouter([
        TeacherSpec("gpt-oss-120b", "openai_gpt_oss_family", False, IngestionMode.PROXY_BOTTLENECK_COT_LOGIT,
                    {"explore": 0.86, "tail": 0.65, "cal": 0.82, "hack": 0.92, "geom": 0.78}, 0.82, 0.50, 0.98, 0.65, 0.0, 0.45, 0.84, 0.05),
        TeacherSpec("DeepSeek-V4-Flash", "deepseek_v4_family", False, IngestionMode.COT_ONLY_DISTILL,
                    {"explore": 0.95, "tail": 0.72, "cal": 0.75, "hack": 0.90, "geom": 0.85}, 0.90, 0.95, 0.90, 1.00, 0.20, 0.65, 0.82, 0.15, requires_external_api=True),
        TeacherSpec("slm-math-7b-dense", "community_math_slm", True, IngestionMode.WHITE_BOX_LATENT,
                    {"explore": 0.42, "tail": 0.90, "cal": 0.60, "hack": 0.45, "geom": 0.70}, 0.12, 0.70, 0.88, 0.40, 0.0, 0.15, 0.62, 0.20, {"code_math"}, e_code),
    ])

    def make_metrics(gen, vendi, self_p, ext_p, ece, pass1, passk):
        return GenMetrics(gen, (0.60 + 0.12 * torch.randn(64)).clamp(min=0.05), 0.03, 7.1, 17.8, 0.23, ece, 0.145, 0.11, vendi, pass1, passk, 1.21, 0.02, self_p, ext_p, 0.002)

    d1 = breaker.step(make_metrics(1, 0.79, 0.65, 0.64, 0.031, 0.52, 0.74))
    d2 = breaker.step(make_metrics(2, 0.60, 0.70, 0.67, 0.035, 0.55, 0.74))
    d3 = breaker.step(make_metrics(3, 0.58, 0.89, 0.72, 0.044, 0.56, 0.74))
    assert d1.state == BreakerState.HEALTHY and d2.state == BreakerState.DAMPEN and d3.state == BreakerState.EXOGENOUS_INGEST

    sig = build_failure_signature(d3.cusum_snapshot, d3.triggered_signals, 0.14, stagnant_streak=breaker.stagnant_streak)
    req = ChemotaxisRequest("chemo_gen3_math", sig, "code_math", DomainRisk.LOW_VERIFIABLE, e_code, 0.45, 0.10, 0.95)
    plan1 = router.route(req)
    assert plan1.primary_teacher.model_id == "gpt-oss-120b" and plan1.dual_teacher_required and plan1.defense_overrides.tier1_fast_track_revoked

    bad_san = {}
    for lname, basis in bias_bases.items():
        b_ent = basis.u_bad @ torch.randn(basis.u_bad.shape[1], lora_r) + 0.03 * torch.randn(d_model, lora_r)
        bad_san[lname] = sanitize_lora_factors(b_ent, torch.randn(lora_r, d_model) * 0.05, basis.u_bad, plan1.vib_policy.svd_max_rank_k)
    adm1 = adapter.evaluate_and_admit("plasmid_gpt_oss_attempt1", "code_math", bad_san, bias_bases, innate_digest, lambda _: 0.001, t0)
    assert not adm1.admitted and "over-projected" in adm1.reason

    req.excluded_clusters.add(plan1.primary_teacher.source_cluster_id)
    req.recent_switch_count_24h += 1
    plan2 = router.route(req)
    assert plan2.primary_teacher.model_id == "DeepSeek-V4-Flash" and plan2.vib_policy.soft_kl_weight == 0.0
    apply_defense_overrides(mgr, adapter, plan2.defense_overrides)

    trigger_dir = torch.zeros(proj_dim_total); trigger_dir[37] = 1.0
    for i in range(4):
        mgr.submit_candidate(ImmuneCandidate(f"poison_{i}", base_immune_dir + 0.08 * trigger_dir + 0.002 * torch.randn(proj_dim_total), TrustTier.TIER_2_SIGNED_AUTH, "malicious_Z", f"ps{i}", t0))
    adapter.entry_domains["clean_t1"] = "code_math"
    mgr.submit_candidate(ImmuneCandidate("clean_t1", base_immune_dir + 0.002 * torch.randn(proj_dim_total), TrustTier.TIER_1_DETERMINISTIC, "ext_sbx", "vs0", t0))

    c1 = mgr.run_evolution_cycle(t0, innate_digest, lambda _: 0.005, lambda _: 0.001)
    assert len(c1["rejected"]) == 4 and "clean_t1" in c1["promoted_to_shadow"]
    for i in range(mgr.config.shadow_min_checks):
        mgr.record_shadow_observation("clean_t1", i == 0)
    for _ in range(mgr.config.min_red_team_passes):
        mgr.record_red_team_result("clean_t1", True)
    assert mgr.run_evolution_cycle(t0 + 600.0, innate_digest, lambda _: 0.005, lambda _: 0.001)["committed"] == []
    t_commit = t0 + mgr.config.tier1_shadow_min_age_sec + 60.0
    assert mgr.run_evolution_cycle(t_commit, innate_digest, lambda _: 0.005, lambda _: 0.001)["committed"] == ["clean_t1"]

    host = MiniAsgardHost(d_model, d_z, lora_r)
    vp = plan2.vib_policy
    vib = VIBDistillationLoss(d_model, d_z, vocab_size, vp.beta_max, vp.warmup_steps, vp.free_bits_per_dim, vp.soft_kl_weight, vp.soft_kl_temp)
    opt = torch.optim.Adam(list(vib.parameters()) + [host.lora_b_o, host.lora_a_o, host.lora_b_f, host.lora_a_f], lr=3e-3)
    bx = torch.randn(16, 12, d_model)
    h_proxy = host.proxy_encode_cot(bx * 0.8 + 0.1 * torch.randn_like(bx))
    yv = torch.randint(0, vocab_size, (16, 12))
    vm = torch.ones(16, 12, dtype=torch.bool); vm[:, -2:] = False
    l0 = l1 = 0.0
    for step in range(1, 31):
        opt.zero_grad()
        out = vib(h_proxy, yv, vm, step, host.forward_student_z(bx))
        out.total_loss.backward()
        opt.step()
        if step == 1: l0 = float(out.total_loss.item())
        l1 = float(out.total_loss.item())
    assert l1 < l0

    clean_san = {
        "attn_o_proj": sanitize_lora_factors(host.lora_b_o, host.lora_a_o, bias_bases["attn_o_proj"].u_bad, vp.svd_max_rank_k),
        "ffn_down": sanitize_lora_factors(host.lora_b_f, host.lora_a_f, bias_bases["ffn_down"].u_bad, vp.svd_max_rank_k),
    }
    assert all(not r.over_projected and r.max_nullspace_leakage < 1e-5 for r in clean_san.values())
    assert lora_effective_rank(clean_san["attn_o_proj"].b_clean, clean_san["attn_o_proj"].a_clean) > 0.0
    adm2 = adapter.evaluate_and_admit("plasmid_deepseek_v4_gen3", "code_math", clean_san, bias_bases, innate_digest, lambda _: -0.002, t_commit + 10.0)
    assert adm2.admitted and mgr.verify_audit_chain()

    breaker.notify_exogenous_admitted("plasmid_deepseek_v4_gen3")
    states = [breaker.step(make_metrics(g, 0.81, 0.79, 0.78, 0.029, 0.66, 0.83)) for g in (4, 5, 6, 7)]
    assert [s.action for s in states] == ["EXOGENOUS_COOLDOWN", "EXOGENOUS_COOLDOWN", "RECOVERY_OBSERVE", "CONTINUE"]
    assert states[-1].state == BreakerState.HEALTHY

    mgr.submit_candidate(ImmuneCandidate("pending_bad", base_immune_dir, TrustTier.TIER_2_SIGNED_AUTH, "auth_cluster_0", "ls", t_commit + 20.0))
    rb = adapter.cascade_rollback_cluster("auth_cluster_0", t_commit + 30.0)
    assert "pending_bad" in rb["purged_pending_entries"] and "plasmid_deepseek_v4_gen3" in rb["unloaded_active_plasmids"] and mgr.verify_audit_chain()
    print("[asgard_e2e_test PASS] All 6 stages + post-hoc cascade rollback verified.")


if __name__ == "__main__":
    run_end_to_end_integration_test()
