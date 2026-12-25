from __future__ import annotations

import hashlib
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_CORE_EXPERT = "__base_core__"


@dataclass
class BOCPDConfig:
    hazard_rate: float = 1.0 / 50.0
    max_run_length: int = 128
    prior_mu: float = 0.30
    prior_kappa: float = 0.20
    prior_alpha: float = 1.00
    prior_beta: float = 0.01
    warmup_steps: int = 3
    cp_threshold: float = 0.50
    adverse_min_delta: float = 0.08


@dataclass
class BOCPDEvent:
    step: int
    observed_loss: float
    prev_mean: float
    prev_std: float
    cp_prob: float
    raw_r0_prob: float
    adverse_strength: float
    is_adverse_shift: bool
    map_run_length: int


class BOCPDDetector:
    def __init__(self, cfg: BOCPDConfig):
        self.cfg = cfg
        self.steps = 0
        self.reset()

    def _t(self, val: float) -> torch.Tensor:
        return torch.tensor([val], dtype=torch.float64)

    def reset(self, anchor_mu: Optional[float] = None) -> None:
        mu0 = self.cfg.prior_mu if anchor_mu is None else float(anchor_mu)
        self.log_r = torch.tensor([0.0], dtype=torch.float64)
        self.mu = self._t(mu0)
        self.kappa = self._t(self.cfg.prior_kappa)
        self.alpha = self._t(self.cfg.prior_alpha)
        self.beta = self._t(self.cfg.prior_beta)
        self.steps = 0

    def anchor_post_switch(self, new_healthy_loss: float) -> None:
        self.log_r = torch.tensor([0.0], dtype=torch.float64)
        self.mu = self._t(float(new_healthy_loss))
        self.kappa = self._t(max(1.0, self.cfg.prior_kappa * 5.0))
        self.alpha = self._t(max(1.5, self.cfg.prior_alpha))
        self.beta = self._t(self.cfg.prior_beta)
        self.steps = max(self.steps, self.cfg.warmup_steps)

    def update(self, x_val: float) -> BOCPDEvent:
        x = float(x_val)
        prev_p = self.log_r.exp()
        prev_mean = float((prev_p * self.mu).sum().item())
        prev_var = float((prev_p * (self.beta * (self.kappa + 1.0) / (self.alpha * self.kappa))).sum().item())
        prev_std = math.sqrt(max(prev_var, 1e-8))

        df = 2.0 * self.alpha
        scale_sq = (self.beta * (self.kappa + 1.0) / (self.alpha * self.kappa)).clamp_min(1e-12)
        log_pred = (
            torch.lgamma(0.5 * (df + 1.0)) - torch.lgamma(0.5 * df)
            - 0.5 * (torch.log(df * math.pi) + torch.log(scale_sq))
            - 0.5 * (df + 1.0) * torch.log1p(((x - self.mu) ** 2) / (df * scale_sq))
        )
        h = min(max(self.cfg.hazard_rate, 1e-6), 1.0 - 1e-6)
        log_joint = self.log_r + log_pred
        new_log_r = torch.cat([torch.logsumexp(log_joint + math.log(h), dim=0, keepdim=True), log_joint + math.log(1.0 - h)])
        new_log_r = new_log_r - torch.logsumexp(new_log_r, dim=0)

        next_kappa = torch.cat([self._t(self.cfg.prior_kappa), self.kappa + 1.0])
        next_mu = torch.cat([self._t(self.cfg.prior_mu), (self.kappa * self.mu + x) / (self.kappa + 1.0)])
        next_alpha = torch.cat([self._t(self.cfg.prior_alpha), self.alpha + 0.5])
        next_beta = torch.cat([self._t(self.cfg.prior_beta), self.beta + 0.5 * self.kappa * ((x - self.mu) ** 2) / (self.kappa + 1.0)])

        max_bins = self.cfg.max_run_length + 1
        if new_log_r.numel() > max_bins:
            tail_lr = new_log_r[max_bins - 1 :]
            tail_mass = torch.logsumexp(tail_lr, dim=0, keepdim=True)
            tw = torch.softmax(tail_lr, dim=0)
            new_log_r = torch.cat([new_log_r[: max_bins - 1], tail_mass])
            next_mu = torch.cat([next_mu[: max_bins - 1], (tw * next_mu[max_bins - 1 :]).sum(keepdim=True)])
            next_kappa = torch.cat([next_kappa[: max_bins - 1], (tw * next_kappa[max_bins - 1 :]).sum(keepdim=True)])
            next_alpha = torch.cat([next_alpha[: max_bins - 1], (tw * next_alpha[max_bins - 1 :]).sum(keepdim=True)])
            next_beta = torch.cat([next_beta[: max_bins - 1], (tw * next_beta[max_bins - 1 :]).sum(keepdim=True)])

        self.log_r, self.mu, self.kappa, self.alpha, self.beta = new_log_r, next_mu, next_kappa, next_alpha, next_beta
        self.steps += 1
        raw_r0 = float(self.log_r[0].exp().item())
        cp_prob = float(self.log_r[: min(2, self.log_r.numel())].exp().sum().item())
        adverse = cp_prob if (self.steps >= self.cfg.warmup_steps and x > prev_mean + self.cfg.adverse_min_delta) else 0.0
        return BOCPDEvent(self.steps, x, prev_mean, prev_std, cp_prob, raw_r0, adverse, adverse >= self.cfg.cp_threshold, int(torch.argmax(self.log_r).item()))


def _is_peft_lora_layer(mod: nn.Module) -> bool:
    return all(hasattr(mod, a) for a in ("lora_A", "lora_B", "scaling", "set_adapter")) and isinstance(mod.lora_A, nn.ModuleDict) and isinstance(mod.lora_B, nn.ModuleDict)


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()).hexdigest()


class PeftEpigeneticController:
    def __init__(self, peft_model: nn.Module, managed_adapters: Optional[Sequence[str]] = None):
        self.peft_model = peft_model
        self.lora_layers: List[Tuple[str, nn.Module]] = [(n, m) for n, m in peft_model.named_modules() if _is_peft_lora_layer(m)]
        if not self.lora_layers:
            raise RuntimeError("No PEFT LoraLayer modules detected.")
        self.base_scalings: Dict[Tuple[str, str], float] = {}
        self.registered_adapters: List[str] = []
        self.weight_checksums: Dict[str, Dict[str, Tuple[str, str]]] = {}
        self.active_adapters: List[str] = []
        self.current_mask: Dict[str, float] = {}
        if managed_adapters:
            for name in managed_adapters:
                self.register_existing_adapter(name)

    def register_existing_adapter(self, adapter_name: str) -> None:
        if adapter_name in self.registered_adapters:
            return
        checksums: Dict[str, Tuple[str, str]] = {}
        for lname, mod in self.lora_layers:
            if adapter_name in mod.lora_A and adapter_name in mod.lora_B:
                self.base_scalings[(lname, adapter_name)] = float(mod.scaling[adapter_name])
                mod.lora_A[adapter_name].weight.requires_grad_(False)
                mod.lora_B[adapter_name].weight.requires_grad_(False)
                checksums[lname] = (_tensor_sha256(mod.lora_A[adapter_name].weight), _tensor_sha256(mod.lora_B[adapter_name].weight))
        if not checksums:
            raise KeyError(f"Adapter '{adapter_name}' not found.")
        self.registered_adapters.append(adapter_name)
        self.weight_checksums[adapter_name] = checksums
        self.current_mask[adapter_name] = 0.0

    def unregister_adapter(self, adapter_name: str) -> None:
        if adapter_name in self.registered_adapters:
            self.registered_adapters.remove(adapter_name)
        self.weight_checksums.pop(adapter_name, None)
        self.current_mask.pop(adapter_name, None)
        for lname, mod in self.lora_layers:
            self.base_scalings.pop((lname, adapter_name), None)
            if adapter_name in mod.scaling:
                mod.scaling[adapter_name] = 0.0
        if adapter_name in self.active_adapters:
            self.apply_mask({k: v for k, v in self.current_mask.items() if v > 0.0})

    def apply_mask(self, mask: Dict[str, float], eps: float = 1e-12) -> List[str]:
        active = [n for n in self.registered_adapters if float(mask.get(n, 0.0)) > eps]
        if not active:
            if hasattr(self.peft_model, "disable_adapter_layers"):
                self.peft_model.disable_adapter_layers()
            for _ln, mod in self.lora_layers:
                mod.set_adapter([])
                for n in self.registered_adapters:
                    if n in mod.scaling: mod.scaling[n] = 0.0
                    if n in mod.lora_A:
                        mod.lora_A[n].weight.requires_grad_(False)
                        mod.lora_B[n].weight.requires_grad_(False)
            self.active_adapters = []
            self.current_mask = {n: 0.0 for n in self.registered_adapters}
            return []

        if hasattr(self.peft_model, "enable_adapter_layers"):
            self.peft_model.enable_adapter_layers()
        for lname, mod in self.lora_layers:
            la = [n for n in active if n in mod.lora_A]
            mod.set_adapter(la)
            for n in self.registered_adapters:
                if n in mod.scaling:
                    mod.scaling[n] = (self.base_scalings[(lname, n)] * float(mask[n])) if n in la else 0.0
                if n in mod.lora_A:
                    mod.lora_A[n].weight.requires_grad_(False)
                    mod.lora_B[n].weight.requires_grad_(False)
        self.active_adapters = active
        self.current_mask = {n: (float(mask[n]) if n in active else 0.0) for n in self.registered_adapters}
        return list(active)

    @contextmanager
    def temporary_single_expert(self, expert_name: str) -> Iterator[None]:
        saved = dict(self.current_mask)
        try:
            self.apply_mask({} if expert_name == BASE_CORE_EXPERT else {expert_name: 1.0})
            yield
        finally:
            self.apply_mask(saved)

    @contextmanager
    def temporary_base_core(self) -> Iterator[None]:
        saved = dict(self.current_mask)
        try:
            self.apply_mask({})
            yield
        finally:
            self.apply_mask(saved)

    def verify_zero_weight_modification(self) -> None:
        for aname, hashes in self.weight_checksums.items():
            for lname, mod in self.lora_layers:
                if lname in hashes:
                    assert (_tensor_sha256(mod.lora_A[aname].weight), _tensor_sha256(mod.lora_B[aname].weight)) == hashes[lname]

    def restore_base_scalings(self) -> None:
        """Restore every registered adapter's original PEFT lora_alpha/r scaling after gating sessions."""
        if hasattr(self.peft_model, "enable_adapter_layers"):
            self.peft_model.enable_adapter_layers()
        for lname, mod in self.lora_layers:
            present = [n for n in self.registered_adapters if n in mod.lora_A]
            if present:
                mod.set_adapter(present)
            for n in present:
                mod.scaling[n] = self.base_scalings[(lname, n)]
        self.active_adapters = list(self.registered_adapters)
        self.current_mask = {n: 1.0 for n in self.registered_adapters}

    @torch.no_grad()
    def compute_effective_nullspace_leakage(self, bias_bases: Dict[str, torch.Tensor]) -> float:
        max_leak = 0.0
        for lname, mod in self.lora_layers:
            u_bad = next((u for k, u in bias_bases.items() if lname == k or lname.endswith("." + k)), None)
            if u_bad is None or u_bad.shape[1] == 0:
                continue
            for n in self.active_adapters:
                if n in mod.lora_B and float(mod.scaling[n]) > 0.0:
                    b = mod.lora_B[n].weight.detach().float()
                    max_leak = max(max_leak, float((u_bad.detach().to(b.device, torch.float32).T @ b).abs().max().item()) * math.sqrt(float(mod.scaling[n])))
        return max_leak


@dataclass
class EpigeneticGateConfig:
    eta: float = 7.0
    gamma_base: float = 0.96
    gamma_cp: float = 0.15
    alpha_base: float = 0.02
    alpha_cp: float = 0.25
    include_base_core: bool = True
    silence_threshold: float = 0.10
    max_active_plasmids: int = 2
    probe_interval: int = 10
    probe_loss_threshold: float = 0.25
    switch_reset_delta: float = 0.15
    novel_loss_threshold: float = 0.35
    novel_patience: int = 3
    bocpd: BOCPDConfig = field(default_factory=BOCPDConfig)


@dataclass
class EpigeneticStepResult:
    step: int
    action: str
    observed_mix_loss: float
    best_probed_loss: Optional[float]
    probed: bool
    bocpd_event: Optional[BOCPDEvent]
    gamma_used: float
    alpha_used: float
    expert_probs: Dict[str, float]
    applied_mask: Dict[str, float]
    active_adapters: List[str]
    novel_streak: int


class EpigeneticRegimeGate:
    def __init__(self, controller: PeftEpigeneticController, cfg: EpigeneticGateConfig):
        self.ctrl = controller
        self.cfg = cfg
        self.bocpd = BOCPDDetector(cfg.bocpd)
        self.experts: List[str] = ([BASE_CORE_EXPERT] if cfg.include_base_core else []) + list(controller.registered_adapters)
        self.probs = torch.full((len(self.experts),), 1.0 / len(self.experts), dtype=torch.float64)
        self.step_count = 0
        self.novel_streak = 0
        self.ctrl.apply_mask(self._build_sparse_mask())

    def register_plasmid(self, adapter_name: str, warm_weight: float = 0.55) -> Dict[str, float]:
        self.ctrl.register_existing_adapter(adapter_name)
        if adapter_name in self.experts:
            return self._build_sparse_mask()
        wn = min(max(warm_weight, 0.05), 0.90)
        self.probs = torch.cat([self.probs * (1.0 - wn), torch.tensor([wn], dtype=torch.float64)])
        self.probs = self.probs / self.probs.sum()
        self.experts.append(adapter_name)
        self.novel_streak = 0
        mask = self._build_sparse_mask()
        self.ctrl.apply_mask(mask)
        return mask

    def unregister_plasmid(self, adapter_name: str) -> Dict[str, float]:
        if adapter_name in self.experts:
            idx = self.experts.index(adapter_name)
            self.experts.pop(idx)
            self.probs = self.probs[torch.arange(self.probs.numel()) != idx]
            if self.probs.numel() > 0:
                self.probs = self.probs / self.probs.sum().clamp_min(1e-12)
        self.ctrl.unregister_adapter(adapter_name)
        mask = self._build_sparse_mask()
        self.ctrl.apply_mask(mask)
        return mask

    def _build_sparse_mask(self) -> Dict[str, float]:
        np = {self.experts[i]: float(self.probs[i].item()) for i in range(len(self.experts))}
        surv = [(n, p) for n, p in np.items() if p >= self.cfg.silence_threshold] or [max(np.items(), key=lambda kv: kv[1])]
        real = sorted([(n, p) for n, p in surv if n != BASE_CORE_EXPERT], key=lambda kv: kv[1], reverse=True)[: self.cfg.max_active_plasmids]
        denom = dict(surv).get(BASE_CORE_EXPERT, 0.0) + sum(p for _, p in real)
        mask = {n: 0.0 for n in self.ctrl.registered_adapters}
        if denom > 1e-12:
            for n, p in real: mask[n] = float(p / denom)
        return mask

    def _update_hedge(self, expert_losses: torch.Tensor, adverse_strength: float) -> Tuple[float, float]:
        s = min(max(float(adverse_strength), 0.0), 1.0)
        gamma_t = (1.0 - s) * self.cfg.gamma_base + s * self.cfg.gamma_cp
        alpha_t = (1.0 - s) * self.cfg.alpha_base + s * self.cfg.alpha_cp
        tilde_p = F.softmax(gamma_t * torch.log(self.probs.clamp_min(1e-12)) - self.cfg.eta * expert_losses.to(torch.float64), dim=0)
        self.probs = (1.0 - alpha_t) * tilde_p + (alpha_t / float(len(self.experts)))
        return gamma_t, alpha_t

    @torch.no_grad()
    def step_on_host_batch(self, eval_loss_fn: Callable[[], float]) -> EpigeneticStepResult:
        self.step_count += 1
        prev_active = list(self.ctrl.active_adapters)
        mix_l = float(eval_loss_fn())
        ev = self.bocpd.update(mix_l)
        need_probe = ev.is_adverse_shift or (mix_l > self.cfg.probe_loss_threshold) or (self.step_count % max(1, self.cfg.probe_interval) == 0)
        if not need_probe:
            mask = self._build_sparse_mask()
            act = self.ctrl.apply_mask(mask)
            return EpigeneticStepResult(self.step_count, "KEEP", mix_l, None, False, ev, self.cfg.gamma_base, self.cfg.alpha_base,
                                        {self.experts[i]: round(float(self.probs[i]), 4) for i in range(len(self.experts))},
                                        {k: round(v, 4) for k, v in mask.items()}, act, self.novel_streak)
        losses = []
        for en in self.experts:
            with self.ctrl.temporary_single_expert(en):
                losses.append(float(eval_loss_fn()))
        vec = torch.tensor(losses, dtype=torch.float64)
        gamma_t, alpha_t = self._update_hedge(vec, ev.adverse_strength)
        best_l = float(vec.min().item())
        if best_l > self.cfg.novel_loss_threshold:
            self.novel_streak += 1
        else:
            self.novel_streak = 0
            if (mix_l - best_l) >= self.cfg.switch_reset_delta:
                self.bocpd.anchor_post_switch(best_l)
        mask = self._build_sparse_mask()
        act = self.ctrl.apply_mask(mask)
        action = "REQUEST_NEW_PLASMID" if self.novel_streak >= self.cfg.novel_patience else ("WAKE_BASE_DORMANCY" if not act else ("SWITCH_MASK" if act != prev_active else "KEEP"))
        return EpigeneticStepResult(self.step_count, action, mix_l, best_l, True, ev, round(gamma_t, 4), round(alpha_t, 4),
                                    {self.experts[i]: round(float(self.probs[i]), 4) for i in range(len(self.experts))},
                                    {k: round(v, 4) for k, v in mask.items()}, act, self.novel_streak)
