from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig

try:
    from accelerate import init_empty_weights
except ImportError:
    init_empty_weights = None

try:
    import bitsandbytes as bnb
    _BNB_QUANT_TYPES = (bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)
except ImportError:
    _BNB_QUANT_TYPES = ()

from asgard_qwen38_host import Qwen38AsgardHost, Qwen38HostConfig, Qwen38MTPSidecar


@dataclass
class Qwen38QLoRAConfig:
    model_id: str = "Qwen/Qwen3.8-27B"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: torch.dtype = torch.bfloat16
    bnb_4bit_quant_storage: torch.dtype = torch.uint8
    skip_kv_proj: bool = False
    skip_mtp: bool = True
    offload_visual_to_cpu: bool = False
    offload_deltanet_to_cpu: bool = False
    offload_io_to_cpu: bool = False
    keep_norms_fp32: bool = False
    device_map: Union[str, Dict[str, object]] = "auto"
    max_memory: Optional[Dict[object, str]] = None
    attn_implementation: str = "sdpa"


def _build_meta_model_from_config(cfg):
    if hasattr(cfg, "vision_config") or hasattr(cfg, "text_config"):
        try:
            return AutoModelForImageTextToText.from_config(cfg)
        except Exception:
            pass
    return AutoModelForCausalLM.from_config(cfg)


def discover_qlora_skip_modules(model_id_or_dir: str, skip_kv_proj: bool = False, skip_mtp: bool = True) -> List[str]:
    cfg = AutoConfig.from_pretrained(model_id_or_dir)
    if init_empty_weights is not None:
        with init_empty_weights():
            meta_model = _build_meta_model_from_config(cfg)
    else:
        with torch.device("meta"):
            meta_model = _build_meta_model_from_config(cfg)

    exact_names: set[str] = set()
    for full_name, mod in meta_model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if (
            "linear_attn" in full_name
            or full_name.endswith("self_attn.q_proj")
            or (skip_kv_proj and (full_name.endswith("self_attn.k_proj") or full_name.endswith("self_attn.v_proj")))
            or "visual" in full_name
            or "lm_head" in full_name
            or (skip_mtp and "mtp" in full_name)
        ):
            exact_names.add(full_name)

    base_patterns = {"linear_attn", "q_proj", "visual", "model.visual", "lm_head"}
    if skip_kv_proj: base_patterns.update({"k_proj", "v_proj"})
    if skip_mtp: base_patterns.add("mtp")
    del meta_model
    return sorted(base_patterns | exact_names)


def build_safe_bnb_config(qlora_cfg: Qwen38QLoRAConfig, skip_modules: List[str]) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=qlora_cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=qlora_cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=qlora_cfg.bnb_4bit_compute_dtype,
        bnb_4bit_quant_storage=qlora_cfg.bnb_4bit_quant_storage,
        llm_int8_skip_modules=skip_modules,
        llm_int8_enable_fp32_cpu_offload=True,
    )


def prepare_qlora_model_targeted(base_model: nn.Module, keep_norms_fp32: bool = False, enable_gradient_checkpointing: bool = True) -> None:
    for p in base_model.parameters():
        p.requires_grad_(False)
    for cfg in (base_model.config, getattr(base_model.config, "text_config", None)):
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = False
    if keep_norms_fp32:
        for name, mod in base_model.named_modules():
            if "norm" in name.lower():
                for p in mod.parameters(recurse=False):
                    if p.ndim == 1 and p.dtype != torch.float32:
                        p.data = p.data.to(torch.float32)
    if enable_gradient_checkpointing:
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
        if hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def verify_qlora_quant_invariants(model: nn.Module, skip_kv_proj: bool = False) -> Dict[str, object]:
    if not _BNB_QUANT_TYPES:
        raise RuntimeError("bitsandbytes is required.")
    nf4_params = bf16_only = fp16_only = fp32_params = quantized_targets_ok = skipped_linear_count = 0
    for full_name, mod in model.named_modules():
        is_quant = isinstance(mod, _BNB_QUANT_TYPES)
        is_plain = isinstance(mod, nn.Linear) and not is_quant
        must_skip = (
            "linear_attn" in full_name or full_name.endswith("self_attn.q_proj")
            or "visual" in full_name or "lm_head" in full_name or "mtp" in full_name
            or (skip_kv_proj and (full_name.endswith("self_attn.k_proj") or full_name.endswith("self_attn.v_proj")))
        )
        if must_skip and is_quant:
            raise AssertionError(f"QUANT BREACH: sensitive module quantized: {full_name}")
        must_quant = (
            ".layers." in full_name and "visual" not in full_name and "mtp" not in full_name
            and any(full_name.endswith(s) for s in ("self_attn.o_proj", "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj"))
        )
        if must_quant and is_plain:
            raise AssertionError(f"QUANT MISS: heavy linear stayed unquantized: {full_name}")
        if is_quant:
            nf4_params += mod.in_features * mod.out_features
            if must_quant: quantized_targets_ok += 1
        elif is_plain and must_skip:
            skipped_linear_count += 1

    for _n, p in model.named_parameters():
        if p.dtype == torch.bfloat16: bf16_only += p.numel()
        elif p.dtype == torch.float16: fp16_only += p.numel()
        elif p.dtype == torch.float32: fp32_params += p.numel()
    fp16_bf16_params = bf16_only + fp16_only
    approx_gib = (nf4_params * 0.55 + fp16_bf16_params * 2.0 + fp32_params * 4.0) / (1024 ** 3)
    return {
        "quantized_heavy_linears": quantized_targets_ok,
        "skipped_sensitive_linears": skipped_linear_count,
        "nf4_logical_params_B": round(nf4_params / 1e9, 3),
        "bf16_params_B": round(fp16_bf16_params / 1e9, 3),
        "fp16_bf16_params_B": round(fp16_bf16_params / 1e9, 3),
        "bf16_only_params_B": round(bf16_only / 1e9, 3),
        "fp16_only_params_B": round(fp16_only / 1e9, 3),
        "approx_static_weight_gib": round(approx_gib, 2),
    }


def build_deltanet_cpu_offload_device_map(cfg_meta) -> Dict[str, object]:
    """
    @brief Build surgical device_map keeping 100% heavy NF4 layers + full-attn on cuda:0 while
           placing frozen unquantized visual, embed_tokens, lm_head, and DeltaNet linear_attn on CPU.
    @invariant Enables full 27B Selective QLoRA verification on 15-24 GiB High-RAM GPUs with 0 quant breaches.
    """
    tc = getattr(cfg_meta, "text_config", cfg_meta)
    n_layers = int(getattr(tc, "num_hidden_layers", 64))
    layer_types = getattr(tc, "layer_types", None)
    dmap: Dict[str, object] = {
        "model.visual": "cpu",
        "model.language_model.embed_tokens": "cpu",
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 0,
        "lm_head": "cpu",
    }
    for i in range(n_layers):
        prefix = f"model.language_model.layers.{i}"
        dmap[f"{prefix}.input_layernorm"] = 0
        dmap[f"{prefix}.post_attention_layernorm"] = 0
        dmap[f"{prefix}.mlp"] = 0
        is_linear = (layer_types[i] == "linear_attention") if (layer_types and i < len(layer_types)) else ((i + 1) % 4 != 0)
        if is_linear:
            dmap[f"{prefix}.linear_attn"] = "cpu"
        else:
            dmap[f"{prefix}.self_attn"] = 0
    return dmap


def build_dense_io_cpu_offload_device_map(cfg_meta) -> Dict[str, object]:
    """
    @brief Build surgical device_map for dense 32B CausalLMs (e.g., Olmo-3.1-32B-Think) on 24 GiB GPUs:
           keeps 100% transformer layers + norms + rotary_emb on cuda:0 while placing unquantized
           embed_tokens and lm_head on CPU (~1.92 GiB VRAM saved, 0 quant breaches).
    @param cfg_meta [IN] Preloaded HuggingFace AutoConfig for the dense CausalLM host.
    @invariant Never offloads 4-bit NF4 layers to CPU and never relaxes verify_qlora_quant_invariants().
    """
    tc = getattr(cfg_meta, "text_config", cfg_meta)
    n_layers = int(getattr(tc, "num_hidden_layers", 64))
    dmap: Dict[str, object] = {
        "model.embed_tokens": "cpu",
        "model.rotary_emb": 0,
        "model.norm": 0,
        "lm_head": "cpu",
    }
    for i in range(n_layers):
        dmap[f"model.layers.{i}"] = 0
    return dmap


def load_safe_qlora_qwen38_host(qlora_cfg: Qwen38QLoRAConfig, host_cfg: Qwen38HostConfig) -> Tuple[Qwen38AsgardHost, Dict[str, object]]:
    skip_modules = discover_qlora_skip_modules(qlora_cfg.model_id, qlora_cfg.skip_kv_proj, qlora_cfg.skip_mtp)
    bnb_cfg = build_safe_bnb_config(qlora_cfg, skip_modules)
    cfg_meta = AutoConfig.from_pretrained(qlora_cfg.model_id)
    is_vlm = hasattr(cfg_meta, "vision_config") or hasattr(cfg_meta, "text_config")
    loader_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    if is_vlm and qlora_cfg.offload_deltanet_to_cpu and qlora_cfg.device_map == "auto":
        device_map = build_deltanet_cpu_offload_device_map(cfg_meta)
    elif is_vlm and qlora_cfg.offload_visual_to_cpu and qlora_cfg.device_map == "auto":
        device_map = {"model.language_model": 0, "lm_head": 0, "model.visual": "cpu"}
    elif (not is_vlm) and qlora_cfg.offload_io_to_cpu and qlora_cfg.device_map == "auto":
        device_map = build_dense_io_cpu_offload_device_map(cfg_meta)
    else:
        device_map = qlora_cfg.device_map
    base_model = loader_cls.from_pretrained(
        qlora_cfg.model_id, quantization_config=bnb_cfg, dtype=qlora_cfg.bnb_4bit_compute_dtype,
        device_map=device_map, max_memory=qlora_cfg.max_memory, attn_implementation=qlora_cfg.attn_implementation,
    )
    quant_report = verify_qlora_quant_invariants(base_model, skip_kv_proj=qlora_cfg.skip_kv_proj)
    prepare_qlora_model_targeted(base_model, qlora_cfg.keep_norms_fp32, host_cfg.enable_gradient_checkpointing)
    want_mtp = host_cfg.load_mtp_sidecar
    patched = Qwen38HostConfig(**{**host_cfg.__dict__, "load_mtp_sidecar": False})
    host = Qwen38AsgardHost(patched, preloaded_base_model=base_model)
    if want_mtp:
        mtp_dev = torch.device("cuda:0") if torch.cuda.is_available() else next(host.lang_model.parameters()).device
        sidecar = Qwen38MTPSidecar(host.lang_model, host.text_config)
        loaded = sidecar.load_from_hf_checkpoint(qlora_cfg.model_id, mtp_dev, qlora_cfg.bnb_4bit_compute_dtype)
        host.mtp_sidecar = sidecar if loaded else None
        quant_report["mtp_sidecar_loaded_bf16"] = loaded
    quant_report["skip_module_entry_count"] = len(skip_modules)
    return host, quant_report
