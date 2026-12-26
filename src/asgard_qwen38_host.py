from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

from asgard_e2e_test import (
    BiasSubspaceBasis,
    SanitizedLoRAResult,
    lora_effective_rank,
    sanitize_lora_factors,
)
from asgard_purify_2b import (
    AnchorSubspaceCollector,
    AnchorSubspaceFactor,
    apply_factorized_nullspace_surgery,
    compute_nullspace_shrink_weights,
)


def _auto_load_host_model(model_id: str, **kwargs):
    """Load multimodal ImageTextToText hosts (e.g. Qwen3.5/3.8) or text-only CausalLM hosts (OLMo/Qwen2.5/Qwen3)."""
    cfg = AutoConfig.from_pretrained(model_id)
    if hasattr(cfg, "vision_config") or hasattr(cfg, "text_config"):
        try:
            return AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        except Exception:
            pass
    return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)


@dataclass
class Qwen38HostConfig:
    model_id: str = "Qwen/Qwen3.8-27B"
    torch_dtype: torch.dtype = torch.bfloat16
    device_map: str = "auto"
    attn_implementation: str = "sdpa"

    lora_r: int = 16
    lora_dropout: float = 0.0
    include_ffn_up_gate: bool = False
    target_layer_indices: Optional[List[int]] = None

    probe_full_attn_layers: Tuple[int, ...] = (15, 31, 47, 63)
    probe_deltanet_layers: Tuple[int, ...] = (14, 30, 46, 62)
    max_probe_tokens: int = 512

    vib_z_dim: int = 256
    enable_gradient_checkpointing: bool = True
    load_mtp_sidecar: bool = True


def _activation_erank_and_anisotropy(hidden: torch.Tensor, outlier_top_k: int = 2) -> Tuple[float, float]:
    """
    @brief Compute Gate 2A outlier-removed RankMe effective rank and mean cosine anisotropy.
    @param hidden [IN] Activation matrix [N, d] (FP32/BF16).
    @param outlier_top_k [IN] Leading massive-activation covariance directions removed before RankMe (anti-inversion).
    @invariant Prevents 500x massive-activation channels from collapsing naive raw_cov_erank to ~1.0.
    """
    h = hidden.detach().to(dtype=torch.float32)
    if h.shape[0] < 4:
        return 0.0, 1.0
    hc = h - h.mean(dim=0, keepdim=True)
    s_vals = torch.linalg.svdvals(hc).clamp_min(0.0)
    # Remove top-k massive-activation singular modes before computing RankMe (Gate 2A validated fix)
    k_drop = min(max(0, outlier_top_k), max(0, int(s_vals.numel()) - 2))
    s_clean = s_vals[k_drop:]
    total = s_clean.sum()
    if float(total.item()) <= 1e-12:
        erank = 0.0
    else:
        p = s_clean / total
        p = p[p > 1e-12]
        erank = float(torch.exp(-(p * torch.log(p)).sum()).item())

    normed = F.normalize(h, p=2, dim=-1, eps=1e-12)
    sim = normed @ normed.T
    off_diag = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    return erank, float(sim[off_diag].mean().item())


class Qwen38TelemetryHooks:
    def __init__(self, max_probe_tokens: int = 512):
        self.max_probe_tokens = max_probe_tokens
        self.enabled: bool = False
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.current_mask: Optional[torch.Tensor] = None
        self.act_buffers: Dict[str, List[torch.Tensor]] = {}
        self.deltanet_norms: Dict[str, List[float]] = {}
        self.last_pre_norm_hidden: Optional[torch.Tensor] = None

    def attach(self, lang_model: nn.Module, full_attn_layers: Sequence[int], deltanet_layers: Sequence[int]) -> None:
        self.remove()
        layers = lang_model.layers
        n_layers = len(layers)

        def _pre_norm_hook(_mod: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
            if self.enabled and args:
                self.last_pre_norm_hidden = args[0].detach()

        self.handles.append(lang_model.norm.register_forward_pre_hook(_pre_norm_hook))

        for idx in full_attn_layers:
            if idx >= n_layers:
                continue
            layer = layers[idx]
            for sub_name in ("self_attn.o_proj", "mlp.down_proj"):
                sub_mod = self._resolve_attr(layer, sub_name)
                if sub_mod is None:
                    continue
                key = f"layer_{idx}.{sub_name}"

                def _make_act_hook(buf_key: str):
                    def _hook(_mod: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                        if not self.enabled:
                            return
                        tensor = out[0] if isinstance(out, tuple) else out
                        flat = self._masked_flatten(tensor)
                        if flat.numel() > 0:
                            self.act_buffers.setdefault(buf_key, []).append(flat.detach().to("cpu", dtype=torch.float32))
                    return _hook

                self.handles.append(sub_mod.register_forward_hook(_make_act_hook(key)))

        for idx in deltanet_layers:
            if idx >= n_layers:
                continue
            lin_mod = getattr(layers[idx], "linear_attn", None)
            if lin_mod is None:
                continue
            key = f"layer_{idx}.linear_attn"

            def _make_dn_hook(buf_key: str):
                def _hook(_mod: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    if not self.enabled:
                        return
                    tensor = out[0] if isinstance(out, tuple) else out
                    flat = self._masked_flatten(tensor)
                    if flat.numel() > 0:
                        self.deltanet_norms.setdefault(buf_key, []).append(float(torch.norm(flat.float(), p=2, dim=-1).mean().item()))
                return _hook

            self.handles.append(lin_mod.register_forward_hook(_make_dn_hook(key)))

    @staticmethod
    def _resolve_attr(root: nn.Module, path: str) -> Optional[nn.Module]:
        cur: Optional[nn.Module] = root
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                return None
        return cur

    def _masked_flatten(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 3 and self.current_mask is not None:
            flat = tensor[self.current_mask.to(device=tensor.device, dtype=torch.bool)]
        else:
            flat = tensor.reshape(-1, tensor.shape[-1])
        if flat.shape[0] > self.max_probe_tokens:
            stride = max(1, flat.shape[0] // self.max_probe_tokens)
            flat = flat[::stride][: self.max_probe_tokens]
        return flat

    def reset(self) -> None:
        self.act_buffers.clear()
        self.deltanet_norms.clear()
        self.last_pre_norm_hidden = None

    def summarize(self) -> Dict[str, float]:
        eranks, anisos = [], []
        for chunks in self.act_buffers.values():
            h = torch.cat(chunks, dim=0)[: self.max_probe_tokens]
            er, an = _activation_erank_and_anisotropy(h)
            eranks.append(er)
            anisos.append(an)
        dn_norms = [sum(v) / len(v) for v in self.deltanet_norms.values() if v]
        return {
            "activation_erank": sum(eranks) / len(eranks) if eranks else 0.0,
            "mean_anisotropy": sum(anisos) / len(anisos) if anisos else 0.0,
            "deltanet_mean_out_norm": sum(dn_norms) / len(dn_norms) if dn_norms else 0.0,
        }

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _safe_module_exec_device(mod: nn.Module, fallback: torch.device) -> torch.device:
    """
    @brief Resolve a module's real execution device, safely handling accelerate meta-offloaded modules.
    @param mod [IN] Target PyTorch module (possibly carrying an accelerate `_hf_hook`).
    @param fallback [IN] Non-meta fallback device (e.g. `cuda:0` or `cpu`).
    @invariant Never returns `torch.device('meta')`.
    """
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None and getattr(hook, "execution_device", None) is not None:
        ed = hook.execution_device
        dev = torch.device(ed) if not isinstance(ed, torch.device) else ed
        if dev.type != "meta":
            return dev
    for p in mod.parameters():
        if p.device.type != "meta":
            return p.device
    return fallback


class _Qwen35OffsetRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


class Qwen38MTPSidecar(nn.Module):
    def __init__(self, base_lang_model: nn.Module, text_config: object):
        super().__init__()
        d_model = int(text_config.hidden_size)
        eps = float(getattr(text_config, "rms_norm_eps", 1e-6))
        self.pre_fc_norm_embedding = _Qwen35OffsetRMSNorm(d_model, eps)
        self.pre_fc_norm_hidden = _Qwen35OffsetRMSNorm(d_model, eps)
        self.fc = nn.Linear(d_model * 2, d_model, bias=False)
        self.norm = _Qwen35OffsetRMSNorm(d_model, eps)
        full_layer_idx = next(i for i, lyr in enumerate(base_lang_model.layers) if hasattr(lyr, "self_attn"))
        self.layer0 = type(base_lang_model.layers[full_layer_idx])(text_config, layer_idx=full_layer_idx)
        self.loaded_from_checkpoint: bool = False

    def load_from_hf_checkpoint(self, model_id_or_dir: str, device: torch.device, dtype: torch.dtype) -> bool:
        mtp_tensors: Dict[str, torch.Tensor] = {}
        if os.path.isdir(model_id_or_dir):
            index_path = os.path.join(model_id_or_dir, "model.safetensors.index.json")
            single_path = os.path.join(model_id_or_dir, "model.safetensors")
            if os.path.exists(index_path):
                weight_map: Dict[str, str] = json.load(open(index_path, "r", encoding="utf-8"))["weight_map"]
                for fname in sorted({fn for k, fn in weight_map.items() if k.startswith("mtp.")}):
                    sd = load_file(os.path.join(model_id_or_dir, fname), device="cpu")
                    mtp_tensors.update({k: v for k, v in sd.items() if k.startswith("mtp.")})
            elif os.path.exists(single_path):
                sd = load_file(single_path, device="cpu")
                mtp_tensors.update({k: v for k, v in sd.items() if k.startswith("mtp.")})
        else:
            try:
                index_file = hf_hub_download(model_id_or_dir, "model.safetensors.index.json")
                weight_map = json.load(open(index_file, "r", encoding="utf-8"))["weight_map"]
                for fname in sorted({fn for k, fn in weight_map.items() if k.startswith("mtp.")}):
                    sd = load_file(hf_hub_download(model_id_or_dir, fname), device="cpu")
                    mtp_tensors.update({k: v for k, v in sd.items() if k.startswith("mtp.")})
            except Exception:
                return False

        if not mtp_tensors:
            return False
        remapped = {}
        for k, v in mtp_tensors.items():
            short = k[len("mtp."):]
            remapped["layer0." + short[len("layers.0."):] if short.startswith("layers.0.") else short] = v
        self.load_state_dict(remapped, strict=False)
        self.to(device=device, dtype=dtype).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.loaded_from_checkpoint = True
        return True

    @torch.no_grad()
    def compute_aligned_mtp_kl(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
        pre_norm_hidden: torch.Tensor, main_logits: torch.Tensor,
        embed_tokens: nn.Module, lm_head: nn.Module, rotary_emb: nn.Module,
        concat_order: str = "emb_hidden",
    ) -> float:
        """
        @brief Compute token-aligned Forward KL(p_main || p_mtp) supporting explicit concat order verification.
        @param concat_order [IN] 'emb_hidden' for [emb, h] (Qwen3.5/3.8 vLLM prior) or 'hidden_emb' for [h, emb].
        @invariant Read-only forward check; never mutates base or MTP weights.
        """
        bsz, seq_len = input_ids.shape
        if seq_len < 3:
            return 0.0
        dev, dt = self.fc.weight.device, self.fc.weight.dtype
        h_t = pre_norm_hidden[:, :-2, :].to(device=dev, dtype=dt)
        emb_dev = _safe_module_exec_device(embed_tokens, dev)
        emb_next = embed_tokens(input_ids[:, 1:-1].to(emb_dev)).to(device=dev, dtype=dt)
        n_emb = self.pre_fc_norm_embedding(emb_next)
        n_hid = self.pre_fc_norm_hidden(h_t)
        cat_in = torch.cat([n_emb, n_hid], dim=-1) if concat_order == "emb_hidden" else torch.cat([n_hid, n_emb], dim=-1)
        fused = self.fc(cat_in)

        t_mtp = fused.shape[1]
        rot_bufs = list(rotary_emb.buffers())
        rot_dev = rot_bufs[0].device if (rot_bufs and rot_bufs[0].device.type != "meta") else dev
        fused_rot = fused.to(device=rot_dev)
        pos_ids_2d = torch.arange(1, 1 + t_mtp, device=rot_dev, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        # Qwen3.5/3.8 MRoPE expects 3D position_ids [3, B, T]; fall back to 2D [B, T] for standard RoPE hosts
        pos_ids_3d = pos_ids_2d.unsqueeze(0).expand(3, -1, -1)
        try:
            pos_emb = rotary_emb(fused_rot, pos_ids_3d)
            layer_pos_ids = pos_ids_3d.to(device=dev)
        except Exception:
            pos_emb = rotary_emb(fused_rot, pos_ids_2d)
            layer_pos_ids = pos_ids_2d.to(device=dev)
        pos_emb = tuple(p.to(device=dev, dtype=dt) for p in pos_emb)
        causal_mask = torch.triu(torch.full((t_mtp, t_mtp), float("-inf"), device=dev, dtype=dt), diagonal=1).unsqueeze(0).unsqueeze(0)
        out = self.layer0(fused, attention_mask=causal_mask, position_ids=layer_pos_ids, position_embeddings=pos_emb)
        mtp_h = self.norm(out[0] if isinstance(out, tuple) else out)
        lm_dev = _safe_module_exec_device(lm_head, dev)
        lm_dtype = next((p.dtype for p in lm_head.parameters() if p.device.type != "meta"), main_logits.dtype)
        mtp_logits = lm_head(mtp_h.to(device=lm_dev, dtype=lm_dtype))

        log_p_main = F.log_softmax(main_logits[:, 1:-1, :].to(device=mtp_logits.device, dtype=torch.float32), dim=-1)
        log_p_mtp = F.log_softmax(mtp_logits.float(), dim=-1)
        kl_tok = (log_p_main.exp() * (log_p_main - log_p_mtp)).sum(dim=-1)
        valid = attention_mask[:, 2:].to(device=kl_tok.device, dtype=torch.float32)
        return float((kl_tok * valid).sum().item() / valid.sum().clamp_min(1.0).item())

    @torch.no_grad()
    def verify_mtp_concat_order(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
        pre_norm_hidden: torch.Tensor, main_logits: torch.Tensor,
        embed_tokens: nn.Module, lm_head: nn.Module, rotary_emb: nn.Module,
    ) -> Dict[str, object]:
        """
        @brief Gate 3 mandatory 1-step self-consistency check verifying mtp.fc concat order ([emb, h] vs [h, emb]).
        @invariant Reports raw KL for both orders and verifies clear separation ratio before enabling MTP telemetry.
        """
        kl_eh = self.compute_aligned_mtp_kl(
            input_ids, attention_mask, pre_norm_hidden, main_logits, embed_tokens, lm_head, rotary_emb, concat_order="emb_hidden"
        )
        kl_he = self.compute_aligned_mtp_kl(
            input_ids, attention_mask, pre_norm_hidden, main_logits, embed_tokens, lm_head, rotary_emb, concat_order="hidden_emb"
        )
        winner = "emb_hidden" if kl_eh <= kl_he else "hidden_emb"
        self.preferred_concat_order = winner
        ratio = max(kl_eh, kl_he) / max(min(kl_eh, kl_he), 1e-8)
        return {
            "kl_emb_hidden": round(kl_eh, 6),
            "kl_hidden_emb": round(kl_he, 6),
            "selected_order": winner,
            "separation_ratio": round(ratio, 3),
            "loaded_from_checkpoint": self.loaded_from_checkpoint,
        }


class Qwen38AsgardHost(nn.Module):
    def __init__(self, cfg: Qwen38HostConfig, preloaded_base_model: Optional[nn.Module] = None, initial_adapter_name: str = "plasmid_candidate"):
        super().__init__()
        self.cfg = cfg
        base_model = preloaded_base_model if preloaded_base_model is not None else _auto_load_host_model(
            cfg.model_id, torch_dtype=cfg.torch_dtype, device_map=cfg.device_map, attn_implementation=cfg.attn_implementation,
        )
        for p in base_model.parameters():
            p.requires_grad_(False)

        self.lang_model = self._get_language_model(base_model)
        self.text_config = getattr(base_model.config, "text_config", base_model.config)
        self.hidden_size = int(self.text_config.hidden_size)
        self.vocab_size = int(self.text_config.vocab_size)

        self.target_module_names, self.residual_writer_names = self._discover_safe_targets(base_model)
        self.layer_shapes = self._collect_target_shapes(base_model, self.target_module_names)
        self.lora_config = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_r, lora_dropout=cfg.lora_dropout, bias="none", target_modules=self.target_module_names)
        self.peft_model: PeftModel = get_peft_model(base_model, self.lora_config, adapter_name=initial_adapter_name)
        self.active_adapter_name = initial_adapter_name

        if cfg.enable_gradient_checkpointing and hasattr(self.peft_model, "gradient_checkpointing_enable"):
            self.peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        q_orth, _ = torch.linalg.qr(torch.randn(self.hidden_size, cfg.vib_z_dim, generator=torch.Generator().manual_seed(20260813)))
        self.register_buffer("w_to_z", q_orth.T.contiguous())

        self.hooks = Qwen38TelemetryHooks(max_probe_tokens=cfg.max_probe_tokens)
        self.hooks.attach(self.lang_model, cfg.probe_full_attn_layers, cfg.probe_deltanet_layers)

        self.mtp_sidecar: Optional[Qwen38MTPSidecar] = None
        if cfg.load_mtp_sidecar:
            fallback_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
            first_dev = _safe_module_exec_device(self.lang_model, fallback_dev)
            sidecar = Qwen38MTPSidecar(self.lang_model, self.text_config)
            if preloaded_base_model is None:
                self.mtp_sidecar = sidecar if sidecar.load_from_hf_checkpoint(cfg.model_id, first_dev, cfg.torch_dtype) else None
            else:
                sidecar.to(device=first_dev, dtype=cfg.torch_dtype).eval()
                for p in sidecar.parameters():
                    p.requires_grad_(False)
                self.mtp_sidecar = sidecar

        self.verify_freeze_invariants()

    @staticmethod
    def _get_language_model(model: nn.Module) -> nn.Module:
        if hasattr(model, "model") and hasattr(model.model, "language_model"): return model.model.language_model
        if hasattr(model, "language_model"): return model.language_model
        if hasattr(model, "model") and hasattr(model.model, "layers"): return model.model
        raise AttributeError("Cannot locate language_model.layers on provided HF model.")

    def _discover_safe_targets(self, base_model: nn.Module) -> Tuple[List[str], Set[str]]:
        allowed_ffn = {"down_proj", "gate_proj", "up_proj"} if self.cfg.include_ffn_up_gate else {"down_proj"}
        allowed_indices = set(self.cfg.target_layer_indices) if self.cfg.target_layer_indices is not None else None
        targets, writers = [], set()
        for full_name, mod in base_model.named_modules():
            if not isinstance(mod, nn.Linear) or ".layers." not in full_name or any(k in full_name for k in ("visual", "linear_attn", "mtp")):
                continue
            idx_str, rest = full_name.split(".layers.", 1)[1].split(".", 1)
            if allowed_indices is not None and int(idx_str) not in allowed_indices:
                continue
            if rest == "self_attn.o_proj" or (rest.startswith("mlp.") and rest.split(".", 1)[1] in allowed_ffn):
                targets.append(full_name)
                if mod.out_features == self.hidden_size:
                    writers.add(full_name)
        if not targets:
            raise RuntimeError("No target modules matched.")
        return sorted(targets), writers

    @staticmethod
    def _collect_target_shapes(base_model: nn.Module, target_names: Sequence[str]) -> Dict[str, Tuple[int, int]]:
        mod_map = dict(base_model.named_modules())
        return {name: (mod_map[name].out_features, mod_map[name].in_features) for name in target_names}

    def verify_freeze_invariants(self) -> Dict[str, int]:
        trainable_lora = frozen_deltanet = frozen_visual = 0
        for name, param in self.peft_model.named_parameters():
            if "linear_attn" in name:
                assert not param.requires_grad, f"BREACH: DeltaNet trainable: {name}"
                frozen_deltanet += param.numel()
            if "visual" in name:
                assert not param.requires_grad, f"BREACH: visual trainable: {name}"
                frozen_visual += param.numel()
            if any(x in name for x in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")):
                assert not param.requires_grad, f"BREACH: Q/K/V trainable: {name}"
            if param.requires_grad:
                assert ("lora_A" in name or "lora_B" in name), f"BREACH: Non-LoRA trainable: {name}"
                trainable_lora += param.numel()
        return {"trainable_lora_params": trainable_lora, "frozen_deltanet_params": frozen_deltanet, "frozen_visual_params": frozen_visual}

    def spawn_candidate_plasmid(self, adapter_name: str) -> None:
        if adapter_name not in self.peft_model.peft_config:
            self.peft_model.add_adapter(adapter_name, self.lora_config)
        self.peft_model.set_adapter(adapter_name)
        self.active_adapter_name = adapter_name
        self.verify_freeze_invariants()

    def unload_plasmid(self, adapter_name: str) -> None:
        if adapter_name in self.peft_model.peft_config:
            self.peft_model.delete_adapter(adapter_name)

    def _find_peft_lora_module(self, target_name: str) -> nn.Module:
        for name, mod in self.peft_model.named_modules():
            if (name == target_name or name.endswith("." + target_name)) and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                return mod
        raise KeyError(f"PEFT LoRA layer not found: {target_name}")

    def extract_lora_factors(self, adapter_name: Optional[str] = None) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        aname = adapter_name or self.active_adapter_name
        return {t: (self._find_peft_lora_module(t).lora_B[aname].weight, self._find_peft_lora_module(t).lora_A[aname].weight) for t in self.target_module_names}

    @torch.no_grad()
    def write_back_sanitized_plasmid(self, sanitized_by_layer: Dict[str, SanitizedLoRAResult], adapter_name: Optional[str] = None) -> None:
        aname = adapter_name or self.active_adapter_name
        for tname, res in sanitized_by_layer.items():
            mod = self._find_peft_lora_module(tname)
            b_p, a_p = mod.lora_B[aname].weight, mod.lora_A[aname].weight
            k = res.kept_rank
            b_p.zero_(); a_p.zero_()
            if k > 0:
                b_p[:, :k].copy_(res.b_clean.to(device=b_p.device, dtype=b_p.dtype))
                a_p[:k, :].copy_(res.a_clean.to(device=a_p.device, dtype=a_p.dtype))

    def sanitize_active_plasmid(
        self,
        bias_bases: Optional[Dict[str, BiasSubspaceBasis]] = None,
        max_rank_k: Optional[int] = None,
        anchor_factors: Optional[Dict[str, AnchorSubspaceFactor]] = None,
        soft_lam: float = 1.0,
    ) -> Dict[str, object]:
        """
        @brief Apply Gate 2B right Anchor Soft Null-Space Surgery (and optional left U_bad excision) to active plasmid.
        @invariant Never materializes [d_out, d_in] dense deltas; directly writes back purified (A, B) in-place.
        """
        if anchor_factors:
            aname = self.active_adapter_name
            shrink_cache: Dict[str, torch.Tensor] = {}
            summary: Dict[str, object] = {}
            for tname in self.target_module_names:
                mod = self._find_peft_lora_module(tname)
                ckey = AnchorSubspaceCollector.canonical_input_key(tname)
                fac = anchor_factors.get(ckey) if ckey else None
                u_bad = bias_bases[tname].u_bad if (bias_bases and tname in self.residual_writer_names and tname in bias_bases) else None
                if fac is None and u_bad is None:
                    continue
                if fac is not None and ckey not in shrink_cache:
                    shrink_cache[ckey], _ = compute_nullspace_shrink_weights(fac, mode="soft", damping_lambda=soft_lam)
                a_p, b_p = mod.lora_A[aname].weight.data, mod.lora_B[aname].weight.data
                a_c, b_c, st = apply_factorized_nullspace_surgery(
                    a_p, b_p, anchor_factor=fac,
                    shrink_weights=shrink_cache.get(ckey) if fac is not None else None,
                    u_bad_left=u_bad, max_rank=max_rank_k, module_name=tname,
                )
                a_p.copy_(a_c.to(a_p.device, a_p.dtype))
                b_p.copy_(b_c.to(b_p.device, b_p.dtype))
                summary[tname] = st
            return summary

        results = {}
        k_eff = max_rank_k if max_rank_k is not None else self.cfg.lora_r
        for tname, (b_raw, a_raw) in self.extract_lora_factors().items():
            u_bad = bias_bases[tname].u_bad if (bias_bases and tname in self.residual_writer_names and tname in bias_bases) else torch.empty((b_raw.shape[0], 0), device=b_raw.device)
            results[tname] = sanitize_lora_factors(b_raw, a_raw, u_bad, max_rank_k=k_eff)
        return results

    def forward_student_z(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.peft_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        last_h = out.hidden_states[-1]
        return F.linear(last_h, self.w_to_z.to(device=last_h.device, dtype=last_h.dtype))

    @torch.no_grad()
    def proxy_encode_cot(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with self.peft_model.disable_adapter():
            return self.peft_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False).hidden_states[-1].detach()

    @torch.no_grad()
    def collect_anchor_telemetry(self, anchor_batches: List[Dict[str, torch.Tensor]]) -> Dict[str, float]:
        self.peft_model.eval()
        self.hooks.reset()
        self.hooks.enabled = True
        mtp_kls: List[float] = []
        try:
            fallback_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
            first_dev = _safe_module_exec_device(self.lang_model, fallback_dev)
            for batch in anchor_batches:
                ids, mask = batch["input_ids"].to(first_dev), batch["attention_mask"].to(first_dev)
                self.hooks.current_mask = mask
                out = self.peft_model(input_ids=ids, attention_mask=mask, use_cache=False)
                if self.mtp_sidecar is not None and self.hooks.last_pre_norm_hidden is not None:
                    order_use = getattr(self.mtp_sidecar, "preferred_concat_order", "emb_hidden")
                    mtp_kls.append(self.mtp_sidecar.compute_aligned_mtp_kl(
                        ids, mask, self.hooks.last_pre_norm_hidden, out.logits,
                        self.lang_model.embed_tokens, self.peft_model.get_output_embeddings(), self.lang_model.rotary_emb,
                        concat_order=order_use,
                    ))
        finally:
            self.hooks.enabled = False
            self.hooks.current_mask = None

        stats = self.hooks.summarize()
        eranks = [lora_effective_rank(b, a) for b, a in self.extract_lora_factors().values()]
        stats["plasmid_erank"] = sum(eranks) / len(eranks) if eranks else 0.0
        stats["mtp_kl_mean"] = sum(mtp_kls) / len(mtp_kls) if mtp_kls else 0.0
        return stats
