"""Asgard-LLM V3 Gate 4: Zero-PEFT Endosymbiotic Runtime, O(1) Plasmid Hot-Swap & B1-ZeroLag Router.

Promotes the verified Asgard-LLM V3 architecture (Gates 2B, 2D, 2F) into a production-ready,
zero-PEFT-dependency inference & continual consolidation runtime capable of running locally on
consumer 8 GB GPUs (e.g., RTX 4060) or server accelerators:
  1. `EpigeneticLinearProxy` + shared `EpigeneticDispatchState`: Wraps frozen `nn.Linear` layers
     (keeping `base_layer` untouched and compatible with `AnchorSubspaceCollector`) so switching
     between specialist plasmids, continuous mixtures, or `__base_core__` dormancy is an O(1)
     pointer swap (<10 us vs ~19.13 ms PEFT `set_adapter()`).
  2. `SerializableB1ZeroLagRouter`: Extends `B1ZeroLagPrototypeRouter` (Gate 2F) with frozen-base
     Token-0 mean+last hidden-state extraction under guaranteed `__base_core__` dormancy, plus
     JSON save/load with SHA-256 integrity checks.
  3. `AsgardEndosymbioticRuntime`: Loads standard PEFT `adapter_model.safetensors` directly via
     `safetensors`, verifies SHA-256 zero-mutation of all frozen base weights, supports live
     in-runtime Gate 2B Soft Null-Space Purification (`purify_plasmid`) and Gate 2D B2
     Cholesky-Clipped Heterogeneous Sleep Consolidation (`consolidate_plasmids`), and provides
     thread-safe Token-0 auto-routed generation.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from asgard_consolidate_2d import (
    ConsolidatedLayerResult,
    consolidate_adapter_bundle,
    merge_balanced_factor_maps,
)
from asgard_digest_2c import audit_gap_composite_adapters
from asgard_logic_azr import B1ZeroLagPrototypeRouter
from asgard_purify_2b import (
    AnchorSubspaceCollector,
    AnchorSubspaceFactor,
    apply_factorized_nullspace_surgery,
    compute_nullspace_shrink_weights,
)

BASE_CORE_ID = "__base_core__"
AUTO_ROUTE_ID = "asgard-auto"


def _tensor_sha256(t: torch.Tensor) -> str:
    """
    @brief Compute deterministic SHA-256 digest of a tensor's raw FP32 CPU byte layout.
    @param t [IN] Arbitrary PyTorch tensor on CPU or CUDA.
    @invariant Read-only; detaches and casts to contiguous FP32 on CPU before hashing.
    """
    arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _safe_module_device(mod: nn.Module) -> torch.device:
    """
    @brief Resolve a module's real non-meta execution device safely across single-GPU and offloaded models.
    @param mod [IN] Target PyTorch module.
    @invariant Never returns `torch.device('meta')`.
    """
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None and getattr(hook, "execution_device", None) is not None:
        ed = hook.execution_device
        dev = ed if isinstance(ed, torch.device) else torch.device(ed)
        if dev.type != "meta":
            return dev
    for p in mod.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def _normalize_peft_module_key(raw_key: str) -> Tuple[str, str]:
    """
    @brief Parse a PEFT safetensors key into `(canonical_module_path, factor_side)`.
    @param raw_key [IN] Tensor key from `adapter_model.safetensors` (e.g. `base_model.model.model.layers.0...lora_A.weight`).
    @invariant Strips repeated `base_model.model.` prefixes and identifies `'lora_A'` or `'lora_B'`.
    """
    if ".lora_A." in raw_key:
        mod_part = raw_key.split(".lora_A.", 1)[0]
        side = "lora_A"
    elif ".lora_B." in raw_key:
        mod_part = raw_key.split(".lora_B.", 1)[0]
        side = "lora_B"
    else:
        raise ValueError(f"Unrecognized LoRA key format: {raw_key}")

    while mod_part.startswith("base_model.model."):
        mod_part = mod_part[len("base_model.model.") :]
    if mod_part.startswith("base_model."):
        mod_part = mod_part[len("base_model.") :]
    return mod_part, side


@dataclass
class EpigeneticDispatchState:
    """
    @brief Shared O(1) epigenetic dispatch table referenced by every `EpigeneticLinearProxy`.
    @invariant Mutating `active_plasmid` or `active_weights` switches all layers simultaneously in O(1) time.
    """

    active_plasmid: Optional[str] = None
    active_weights: Dict[str, float] = field(default_factory=dict)


@dataclass
class PlasmidEntry:
    """
    @brief Immutable metadata & SHA-256 provenance record for a loaded endosymbiotic plasmid.
    @invariant Tracks exact rank range, scaling, parameter count, source path, and weight checksum.
    """

    name: str
    num_layers: int
    total_params: int
    min_rank: int
    max_rank: int
    scaling: float
    sha256: str
    source: str
    purified: bool = False
    consolidated_from: List[str] = field(default_factory=list)


@dataclass
class GenerationResult:
    """
    @brief Structured output and latency telemetry from `AsgardEndosymbioticRuntime.generate()`.
    @invariant Reports exact Token-0 routing decision, O(1) switch latency, and decode throughput.
    """

    text: str
    selected_plasmid: str
    requested_plasmid: str
    route_margin: float
    route_scores: Dict[str, float]
    route_ms: float
    switch_ms: float
    gen_ms: float
    prompt_tokens: int
    tokens_generated: int
    tok_per_sec: float
    ood_surprise: float = 0.0
    best_of_n: int = 1
    audit_mode: str = "frozen_core"
    audit_ms: float = 0.0
    audit_selected_index: int = 0
    audit_scores: List[float] = field(default_factory=list)


class EpigeneticLinearProxy(nn.Module):
    """
    @brief Zero-PEFT drop-in wrapper around a frozen `nn.Linear` providing O(1) plasmid hot-swapping.
    @param base_layer [IN] Frozen `nn.Linear` host layer (kept unmodified as `self.base_layer`).
    @param dispatch_state [IN] Shared `EpigeneticDispatchState` mutated by the runtime controller.
    @invariant Never mutates `base_layer.weight`; never materializes `[d_out, d_in]` LoRA deltas;
               exposes `self.base_layer` so `AnchorSubspaceCollector` hooks attach without modification.
    """

    def __init__(self, base_layer: nn.Linear, dispatch_state: EpigeneticDispatchState, module_name: str):
        super().__init__()
        self.base_layer = base_layer
        self.dispatch_state = dispatch_state
        self.module_name = module_name
        # Keep base weights strictly frozen
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        # Map plasmid_name -> (A [r, d_in], B [d_out, r], scaling) stored as detached buffers (no grad)
        self._plasmids: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}

    @property
    def in_features(self) -> int:
        return int(self.base_layer.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base_layer.out_features)

    def register_plasmid(self, name: str, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> None:
        """
        @brief Attach a LoRA plasmid `(A, B, scaling)` aligned to `base_layer` device & dtype.
        @param name [IN] Unique plasmid identifier.
        @param lora_a [IN] Factor `A` of shape `[r, d_in]`.
        @param lora_b [IN] Factor `B` of shape `[d_out, r]`.
        @param scaling [IN] Effective LoRA scale `alpha / r`.
        @invariant Validates exact dimension parity against `base_layer`; stores detached non-trainable tensors.
        """
        assert lora_a.ndim == 2 and lora_b.ndim == 2, f"LoRA factors must be 2D on {self.module_name}"
        assert lora_a.shape[1] == self.in_features, f"A shape {lora_a.shape} != in_features {self.in_features}"
        assert lora_b.shape[0] == self.out_features, f"B shape {lora_b.shape} != out_features {self.out_features}"
        assert lora_a.shape[0] == lora_b.shape[1], f"Rank mismatch A={lora_a.shape} vs B={lora_b.shape}"

        dev = self.base_layer.weight.device
        dt = self.base_layer.weight.dtype
        a_t = lora_a.detach().to(device=dev, dtype=dt).contiguous()
        b_t = lora_b.detach().to(device=dev, dtype=dt).contiguous()
        self._plasmids[name] = (a_t, b_t, float(scaling))

    def unregister_plasmid(self, name: str) -> None:
        """
        @brief Detach a plasmid from this layer and release its VRAM tensor references.
        @param name [IN] Plasmid identifier to remove.
        @invariant Safe no-op if plasmid is absent on this layer.
        """
        self._plasmids.pop(name, None)

    def get_plasmid(self, name: str) -> Optional[Tuple[torch.Tensor, torch.Tensor, float]]:
        """
        @brief Retrieve `(A, B, scaling)` for `name` if resident on this layer.
        @param name [IN] Plasmid identifier.
        @invariant Read-only accessor.
        """
        return self._plasmids.get(name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        @brief Compute `W_0 x + sum_k w_k * s_k * B_k (A_k x)` according to shared `dispatch_state`.
        @param x [IN] Input activations `[..., d_in]`.
        @invariant Zero overhead when dormant (`active_plasmid is None` and `not active_weights`).
        """
        y = self.base_layer(x)
        st = self.dispatch_state

        # Fast path 1: __base_core__ dormancy -> exact base output (0.0000 drift)
        active_name = st.active_plasmid
        if active_name is not None:
            entry = self._plasmids.get(active_name)
            if entry is not None:
                a_w, b_w, scale = entry
                x_cast = x if x.dtype == a_w.dtype else x.to(dtype=a_w.dtype)
                # Factorized low-rank forward: never materializes [d_out, d_in]
                delta = F.linear(F.linear(x_cast, a_w), b_w)
                if scale != 1.0:
                    delta = delta * scale
                return y + (delta if delta.dtype == y.dtype else delta.to(dtype=y.dtype))
            return y

        # Fast path 2: continuous epigenetic mixture (snapshot items to avoid concurrent dict mutation)
        weights = st.active_weights
        if not weights:
            return y

        acc: Optional[torch.Tensor] = None
        for pname, w in tuple(weights.items()):
            if abs(w) <= 1e-12:
                continue
            entry = self._plasmids.get(pname)
            if entry is None:
                continue
            a_w, b_w, scale = entry
            x_cast = x if x.dtype == a_w.dtype else x.to(dtype=a_w.dtype)
            term = F.linear(F.linear(x_cast, a_w), b_w) * (float(w) * scale)
            acc = term if acc is None else (acc + term)
        if acc is None:
            return y
        return y + (acc if acc.dtype == y.dtype else acc.to(dtype=y.dtype))


class _EarlyExitSignal(Exception):
    """
    @brief Internal zero-mutation control-flow signal returning intermediate hidden states at early-exit depth.
    @invariant Caught strictly inside `AsgardEndosymbioticRuntime.extract_prompt_embeddings`.
    """

    def __init__(self, hidden: torch.Tensor):
        super().__init__()
        self.hidden = hidden


def _b64_encode_array(arr: np.ndarray, dtype: Any) -> Dict[str, Any]:
    """
    @brief Serialize a NumPy array compactly as base64 + shape + dtype metadata.
    @param arr [IN] Source NumPy array.
    @invariant Deterministic little-endian byte order for reproducible SHA-256 hashing.
    """
    a = np.ascontiguousarray(arr, dtype=dtype)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def _b64_decode_array(spec: Dict[str, Any]) -> np.ndarray:
    """
    @brief Reconstruct a NumPy array from `_b64_encode_array` metadata.
    @param spec [IN] Serialized dict containing `shape`, `dtype`, and `b64`.
    @invariant Returns a writable contiguous NumPy array with exact shape and dtype.
    """
    raw = base64.b64decode(spec["b64"].encode("ascii"))
    return np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(tuple(spec["shape"])).copy()


class SerializableB1ZeroLagRouter(B1ZeroLagPrototypeRouter):
    """
    @brief Production extension of Gate 2F `B1ZeroLagPrototypeRouter` with optional Gate J0-A
           zero-parameter Outlier-Removed PCA Whitening, Early-Exit depth binding, OOD Surprise
           telemetry (`1 - max_cos`), and SHA-256 JSON persistence (`v1` & `v2` compatible).
    @invariant Preserves exact Gate 2F cosine centroid math when `whitened_proj_dim is None`;
               routes anchor or low-margin prompts strictly to `__base_core__`.
    """

    def __init__(
        self,
        margin_threshold: float = 0.015,
        anchor_domain: str = "anchor",
        whitened_proj_dim: Optional[int] = None,
        shrinkage: float = 0.05,
        outlier_rms_ratio: float = 5.0,
        early_exit_layer: Optional[int] = None,
    ):
        super().__init__(margin_threshold=margin_threshold)
        self.anchor_domain = str(anchor_domain)
        self.whitened_proj_dim = int(whitened_proj_dim) if whitened_proj_dim is not None else None
        self.shrinkage = float(shrinkage)
        self.outlier_rms_ratio = float(outlier_rms_ratio)
        self.early_exit_layer = int(early_exit_layer) if early_exit_layer is not None else None
        self.keep_mask: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.proj: Optional[np.ndarray] = None

    def _transform(self, embeddings: np.ndarray) -> np.ndarray:
        """
        @brief Apply optional Gate 2A outlier channel removal and centered shrinkage PCA whitening.
        @param embeddings [IN] Frozen-base prompt representations `[B, d]`.
        @invariant Identity map when `whitened_proj_dim is None`.
        """
        arr = np.asarray(embeddings, dtype=np.float64)
        if self.whitened_proj_dim is None or self.proj is None or self.keep_mask is None or self.mean is None:
            return arr
        xc = arr[:, self.keep_mask] - self.mean
        return xc @ self.proj

    def fit(self, domain_embeddings: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        @brief Fit domain centroids (and optional 0-param outlier-removed whitening subspace) on calibration data.
        @param domain_embeddings [IN] Dict `{domain: [N_d, D]}` extracted strictly from frozen base core.
        @invariant Returns inter-centroid cosine crowding diagnostics.
        """
        if self.whitened_proj_dim is None:
            self.keep_mask = None
            self.mean = None
            self.proj = None
            return super().fit(domain_embeddings)

        all_x = np.concatenate([np.asarray(v, dtype=np.float64) for v in domain_embeddings.values()], axis=0)
        ch_rms = np.sqrt(np.mean(all_x * all_x, axis=0) + 1e-12)
        med = float(np.median(ch_rms))
        # Gate 2A massive-activation outlier channel filter before covariance SVD
        keep = (ch_rms / max(med, 1e-6)) <= self.outlier_rms_ratio
        if int(keep.sum()) < max(self.whitened_proj_dim, 8):
            keep = np.ones(all_x.shape[1], dtype=bool)
        self.keep_mask = keep
        x_clean = all_x[:, keep]
        self.mean = x_clean.mean(axis=0, keepdims=True)
        xc = x_clean - self.mean
        _u, s, vt = np.linalg.svd(xc, full_matrices=False)
        k = min(self.whitened_proj_dim, vt.shape[0], max(xc.shape[0] - 1, 1))
        var = (s[:k] ** 2) / max(xc.shape[0] - 1, 1)
        floor = self.shrinkage * float(np.mean(var) + 1e-12)
        inv_std = 1.0 / np.sqrt(var + floor)
        self.proj = vt[:k].T * inv_std[None, :]  # [D_clean, k]

        transformed = {dom: self._transform(arr) for dom, arr in domain_embeddings.items()}
        info = super().fit(transformed)
        info["whitened_proj_dim"] = int(k)
        info["retained_channels"] = int(keep.sum())
        return info

    def route_with_scores(self, embeddings: np.ndarray) -> List[Tuple[str, float, Dict[str, float]]]:
        """
        @brief Route batch `[B, d]` returning `(decision, margin, domain_scores)` per prompt.
        @param embeddings [IN] Frozen-base prompt representations `[B, d]`.
        @invariant Falls back to `__base_core__` if `anchor_domain` wins or `margin < margin_threshold`.
        """
        assert self.centroids and self.domain_names, "Router must be calibrated via fit() or load() before routing."
        feats = self._transform(embeddings)
        normed = self._l2_normalize(feats)
        c_mat = np.stack([self.centroids[d] for d in self.domain_names], axis=0)
        sims = normed @ c_mat.T  # [B, D]
        out: List[Tuple[str, float, Dict[str, float]]] = []
        for row in sims:
            order = np.argsort(row)[::-1]
            top_dom = self.domain_names[int(order[0])]
            margin = float(row[order[0]] - row[order[1]]) if len(order) > 1 else 1.0
            scores = {self.domain_names[i]: round(float(row[i]), 6) for i in range(len(self.domain_names))}
            decision = BASE_CORE_ID if (top_dom == self.anchor_domain or margin < self.margin_threshold) else top_dom
            out.append((decision, margin, scores))
        return out

    def save(self, path: Union[str, Path]) -> str:
        """
        @brief Persist calibrated centroids, optional whitening subspace, and early-exit depth to SHA-256 JSON.
        @param path [IN] Output JSON path.
        @invariant Emits `v1` format when unwhitened & full-depth; emits `v2` when whitened or early-exit enabled.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        centroids_list = {dom: [float(v) for v in self.centroids[dom].tolist()] for dom in self.domain_names}
        is_v2 = (self.whitened_proj_dim is not None and self.proj is not None) or (self.early_exit_layer is not None)
        whitening_blob: Optional[Dict[str, Any]] = None
        if self.whitened_proj_dim is not None and self.proj is not None and self.keep_mask is not None and self.mean is not None:
            whitening_blob = {
                "whitened_proj_dim": int(self.proj.shape[1]),
                "shrinkage": self.shrinkage,
                "outlier_rms_ratio": self.outlier_rms_ratio,
                "keep_mask": _b64_encode_array(self.keep_mask, np.bool_),
                "mean": _b64_encode_array(self.mean, np.float32),
                "proj": _b64_encode_array(self.proj, np.float32),
            }

        hash_input = {"centroids": centroids_list, "whitening": whitening_blob, "early_exit_layer": self.early_exit_layer} if is_v2 else centroids_list
        canonical = json.dumps(hash_input, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        payload: Dict[str, Any] = {
            "format": "asgard_b1_zerolag_router_v2" if is_v2 else "asgard_b1_zerolag_router_v1",
            "margin_threshold": self.margin_threshold,
            "anchor_domain": self.anchor_domain,
            "domain_names": list(self.domain_names),
            "embedding_dim": int(len(next(iter(centroids_list.values())))) if centroids_list else 0,
            "centroids": centroids_list,
            "sha256": digest,
        }
        if is_v2:
            payload["early_exit_layer"] = self.early_exit_layer
            payload["whitening"] = whitening_blob
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
        return digest

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SerializableB1ZeroLagRouter":
        """
        @brief Load and verify a persisted `SerializableB1ZeroLagRouter` JSON artifact (`v1` or `v2`).
        @param path [IN] Path to router JSON file.
        @invariant Asserts SHA-256 checksum parity over centroids (and whitening arrays for `v2`) before accepting.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        fmt = str(payload.get("format", "asgard_b1_zerolag_router_v1"))
        centroids_list = payload["centroids"]
        whitening_blob = payload.get("whitening")
        early_exit_layer = payload.get("early_exit_layer")
        if fmt == "asgard_b1_zerolag_router_v2":
            hash_input: Any = {"centroids": centroids_list, "whitening": whitening_blob, "early_exit_layer": early_exit_layer}
        else:
            hash_input = centroids_list
        canonical = json.dumps(hash_input, sort_keys=True).encode("utf-8")
        actual = hashlib.sha256(canonical).hexdigest()
        if actual != payload.get("sha256"):
            raise ValueError(f"Router SHA-256 mismatch: expected {payload.get('sha256')}, got {actual}")
        router = cls(
            margin_threshold=float(payload["margin_threshold"]),
            anchor_domain=str(payload.get("anchor_domain", "anchor")),
            whitened_proj_dim=int(whitening_blob["whitened_proj_dim"]) if whitening_blob else None,
            shrinkage=float(whitening_blob.get("shrinkage", 0.05)) if whitening_blob else 0.05,
            outlier_rms_ratio=float(whitening_blob.get("outlier_rms_ratio", 5.0)) if whitening_blob else 5.0,
            early_exit_layer=int(early_exit_layer) if early_exit_layer is not None else None,
        )
        if whitening_blob:
            router.keep_mask = _b64_decode_array(whitening_blob["keep_mask"]).astype(bool)
            router.mean = _b64_decode_array(whitening_blob["mean"]).astype(np.float64)
            router.proj = _b64_decode_array(whitening_blob["proj"]).astype(np.float64)
        router.centroids = {k: np.asarray(v, dtype=np.float64) for k, v in centroids_list.items()}
        router.domain_names = sorted(router.centroids.keys())
        return router


class AsgardEndosymbioticRuntime:
    """
    @brief Thread-safe Endosymbiotic Inference, Purification, Consolidation & Token-0 Routing Runtime.
    @param model [IN] Preloaded frozen HuggingFace CausalLM (never mutated).
    @param tokenizer [IN] Matching HuggingFace tokenizer.
    @param target_suffixes [IN] Linear leaf suffixes eligible for epigenetic plasmid wrapping.
    @invariant Frozen base weights are hashed at init via SHA-256 and verified unchanged via
               `verify_base_integrity()`; switching plasmids is O(1) via shared `EpigeneticDispatchState`.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        model_id: str = "custom",
        target_suffixes: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.target_suffixes = tuple(target_suffixes)
        self.dispatch_state = EpigeneticDispatchState()
        self.proxies: Dict[str, EpigeneticLinearProxy] = {}
        self.plasmids: Dict[str, PlasmidEntry] = {}
        self.router: Optional[SerializableB1ZeroLagRouter] = None
        self.visual_monitor: Optional[Any] = None
        self._base_hashes: Dict[str, str] = {}
        self._lock = threading.RLock()

        # Freeze entire base core strictly
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self._wrap_target_linears()
        self._last_integrity: Dict[str, Any] = {
            "verified_layers": len(self._base_hashes),
            "mismatches": 0,
            "integrity_ok": True,
            "verified_at_epoch": round(time.time(), 3),
        }

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Optional[str] = None,
        attn_implementation: str = "sdpa",
    ) -> "AsgardEndosymbioticRuntime":
        """
        @brief Load a HuggingFace CausalLM onto GPU/CPU and wrap it as a frozen Asgard Base Core.
        @param model_id [IN] Local path or HuggingFace Hub model ID.
        @param torch_dtype [IN] Weight dtype (default `torch.bfloat16`).
        @param device [IN] Target device (`"cuda"`, `"cpu"`, or None for auto).
        @invariant Keeps base weights strictly frozen (`requires_grad=False`) with zero PEFT dependency.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            attn_implementation=attn_implementation,
        )
        model.to(dev_str)
        return cls(model=model, tokenizer=tok, model_id=model_id)

    def _wrap_target_linears(self) -> None:
        """
        @brief Replace target `nn.Linear` leaves with `EpigeneticLinearProxy` and record SHA-256 base hashes.
        @invariant Preserves exact module hierarchy, excludes visual/linear_attn/mtp layers, and freezes all base weights.
        """
        excluded_tokens = ("visual", "linear_attn", "mtp")
        targets: List[Tuple[nn.Module, str, str, nn.Linear]] = []
        for full_name, mod in list(self.model.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            if any(tok in full_name for tok in excluded_tokens):
                continue
            leaf = full_name.split(".")[-1]
            if leaf not in self.target_suffixes:
                continue
            parent_path = full_name.rsplit(".", 1)[0] if "." in full_name else ""
            parent = self.model.get_submodule(parent_path) if parent_path else self.model
            targets.append((parent, leaf, full_name, mod))

        if not targets:
            raise RuntimeError(f"No linear layers matched target_suffixes={self.target_suffixes}")

        for parent, attr, full_name, linear_mod in targets:
            proxy = EpigeneticLinearProxy(linear_mod, self.dispatch_state, full_name)
            setattr(parent, attr, proxy)
            self.proxies[full_name] = proxy
            self._base_hashes[full_name] = _tensor_sha256(linear_mod.weight)

    def get_cached_integrity(self) -> Dict[str, Any]:
        """
        @brief Return last cached base-weight SHA-256 integrity snapshot without re-hashing VRAM weights.
        @invariant O(1) non-blocking read for frequent `/health` probes.
        """
        with self._lock:
            return dict(self._last_integrity)

    def verify_base_integrity(self) -> Dict[str, Any]:
        """
        @brief Verify SHA-256 digest of every wrapped base linear weight against initialization baseline.
        @invariant Thread-safe via `_lock`; raises AssertionError immediately if any base weight bit changed.
        """
        with self._lock:
            mismatches: List[str] = []
            for full_name, expected in self._base_hashes.items():
                actual = _tensor_sha256(self.proxies[full_name].base_layer.weight)
                if actual != expected:
                    mismatches.append(full_name)
            if mismatches:
                raise AssertionError(f"BASE CORE INTEGRITY BREACH on {len(mismatches)} layers: {mismatches[:5]}")
            report = {
                "verified_layers": len(self._base_hashes),
                "mismatches": 0,
                "integrity_ok": True,
                "verified_at_epoch": round(time.time(), 3),
            }
            self._last_integrity = report
            return dict(report)

    def _resolve_proxy_name(self, canonical_name: str) -> Optional[str]:
        """
        @brief Match a normalized PEFT module path to its wrapped proxy key in `self.proxies`.
        @param canonical_name [IN] Normalized path (e.g. `model.layers.0.mlp.down_proj`).
        @invariant Prefers exact match, then unambiguous suffix match.
        """
        if canonical_name in self.proxies:
            return canonical_name
        suffix = "." + canonical_name
        for k in self.proxies:
            if k.endswith(suffix) or canonical_name.endswith("." + k):
                return k
        return None

    def register_plasmid_factors(
        self,
        name: str,
        factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        scaling: float = 1.0,
        per_module_scaling: Optional[Dict[str, float]] = None,
        source: str = "in_memory",
        purified: bool = False,
        consolidated_from: Optional[Sequence[str]] = None,
    ) -> PlasmidEntry:
        """
        @brief Register an in-memory dictionary `{mod_name: (B, A)}` as a hot-swappable plasmid.
        @param name [IN] Unique plasmid name (cannot be `__base_core__` or `asgard-auto`).
        @param factors [IN] Dict mapping module name -> `(B [d_out, r], A [r, d_in])`.
        @param scaling [IN] Default multiplicative LoRA scale applied during forward pass.
        @param per_module_scaling [IN] Optional per-module scaling overrides (for PEFT `rank_pattern`/`alpha_pattern`/`use_rslora`).
        @invariant Computes streaming SHA-256 over all `(A, B)` factors; refuses reserved names.
        """
        if name in (BASE_CORE_ID, AUTO_ROUTE_ID):
            raise ValueError(f"Plasmid name '{name}' is reserved.")

        with self._lock:
            hasher = hashlib.sha256()
            ranks: List[int] = []
            total_params = 0
            matched = 0
            for raw_mod in sorted(factors.keys()):
                b_t, a_t = factors[raw_mod]
                pname = self._resolve_proxy_name(raw_mod)
                if pname is None:
                    continue
                mod_scale = float(per_module_scaling[raw_mod]) if (per_module_scaling and raw_mod in per_module_scaling) else float(scaling)
                proxy = self.proxies[pname]
                proxy.register_plasmid(name, lora_a=a_t, lora_b=b_t, scaling=mod_scale)
                ranks.append(int(a_t.shape[0]))
                total_params += int(a_t.numel() + b_t.numel())
                hasher.update(pname.encode("utf-8"))
                hasher.update(_tensor_sha256(a_t).encode("utf-8"))
                hasher.update(_tensor_sha256(b_t).encode("utf-8"))
                matched += 1

            if matched == 0:
                raise KeyError(f"Zero target proxies matched for plasmid '{name}'.")

            entry = PlasmidEntry(
                name=name,
                num_layers=matched,
                total_params=total_params,
                min_rank=min(ranks),
                max_rank=max(ranks),
                scaling=float(scaling),
                sha256=hasher.hexdigest(),
                source=source,
                purified=purified,
                consolidated_from=list(consolidated_from or []),
            )
            self.plasmids[name] = entry
            return entry

    @staticmethod
    def _match_peft_pattern(mod_path: str, pattern_map: Dict[str, Any]) -> Optional[float]:
        """
        @brief Match PEFT `rank_pattern` or `alpha_pattern` regex/suffix keys against a canonical module path.
        @param mod_path [IN] Normalized module path (e.g. `model.layers.0.mlp.down_proj`).
        @param pattern_map [IN] Mapping from PEFT config pattern to numeric rank/alpha value.
        @invariant Follows PEFT's key-matching semantics (`fullmatch` / suffix match).
        """
        for pat, val in pattern_map.items():
            if mod_path == pat or mod_path.endswith("." + pat) or re.fullmatch(pat, mod_path):
                return float(val)
        return None

    def load_plasmid(self, name: str, adapter_dir: Union[str, Path]) -> PlasmidEntry:
        """
        @brief Load a standard PEFT LoRA checkpoint directory directly via safetensors (zero PEFT needed).
        @param name [IN] Plasmid alias in the vault.
        @param adapter_dir [IN] Directory containing `adapter_model.safetensors` and `adapter_config.json`.
        @invariant Supports standard LoRA, `use_rslora`, `rank_pattern`, `alpha_pattern`, and auto-trims trailing zero ranks.
        """
        adir = Path(adapter_dir)
        cfg_path = adir / "adapter_config.json"
        st_path = adir / "adapter_model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing LoRA weights: {st_path}")

        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        has_cfg = bool(cfg)
        use_rslora = bool(cfg.get("use_rslora", False))
        rank_pattern: Dict[str, Any] = cfg.get("rank_pattern") or {}
        alpha_pattern: Dict[str, Any] = cfg.get("alpha_pattern") or {}

        sd = load_file(str(st_path), device="cpu")
        grouped: Dict[str, Dict[str, torch.Tensor]] = {}
        for k, v in sd.items():
            if ".lora_A." not in k and ".lora_B." not in k:
                continue
            mod_path, side = _normalize_peft_module_key(k)
            grouped.setdefault(mod_path, {})[side] = v

        factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        per_module_scaling: Dict[str, float] = {}
        default_r = int(cfg["r"]) if ("r" in cfg) else None
        default_alpha = float(cfg["lora_alpha"]) if ("lora_alpha" in cfg) else None

        for mod_path, sides in grouped.items():
            if "lora_A" in sides and "lora_B" in sides:
                b_t, a_t = sides["lora_B"], sides["lora_A"]
                # Infer true tensor rank before trimming padded trailing zeros
                r_raw = int(a_t.shape[0])
                r_mod = self._match_peft_pattern(mod_path, rank_pattern) if rank_pattern else None
                r_eff_cfg = float(r_mod) if r_mod is not None else float(default_r if default_r is not None else r_raw)
                a_mod = self._match_peft_pattern(mod_path, alpha_pattern) if alpha_pattern else None
                alpha_eff = float(a_mod) if a_mod is not None else float(default_alpha if default_alpha is not None else r_eff_cfg)
                denom = math.sqrt(max(r_eff_cfg, 1.0)) if use_rslora else max(r_eff_cfg, 1.0)
                per_module_scaling[mod_path] = alpha_eff / denom if has_cfg else 1.0

                # Auto-strip trailing exact-zero padded ranks from heterogeneous B2 PEFT exports
                # (preserves untrained adapters since both A row AND B col must be identically zero)
                nz_mask = (a_t.abs().amax(dim=1) > 0) | (b_t.abs().amax(dim=0) > 0)
                if bool(nz_mask.any()) and not bool(nz_mask.all()):
                    r_eff = int(torch.nonzero(nz_mask, as_tuple=False)[-1].item()) + 1
                    a_t = a_t[:r_eff, :].contiguous()
                    b_t = b_t[:, :r_eff].contiguous()
                factors[mod_path] = (b_t, a_t)

        uniq_scales = sorted(set(per_module_scaling.values()))
        base_scaling = uniq_scales[0] if len(uniq_scales) == 1 else (
            float(default_alpha) / (math.sqrt(max(float(default_r), 1.0)) if use_rslora else max(float(default_r), 1.0))
            if (has_cfg and default_r is not None and default_alpha is not None)
            else 1.0
        )

        return self.register_plasmid_factors(
            name=name,
            factors=factors,
            scaling=base_scaling,
            per_module_scaling=per_module_scaling if len(uniq_scales) > 1 else None,
            source=str(adir),
            purified=False,
        )

    def save_plasmid(self, name: str, out_dir: Union[str, Path]) -> Path:
        """
        @brief Export a resident plasmid to standard PEFT-compatible `adapter_model.safetensors` + `adapter_config.json`.
        @param name [IN] Resident plasmid name.
        @param out_dir [IN] Destination directory.
        @invariant Thread-safe via `_lock`; preserves native dtype and exact uniform scaling without BF16 rounding.
        """
        with self._lock:
            if name not in self.plasmids:
                raise KeyError(f"Plasmid '{name}' not loaded.")
            entry = self.plasmids[name]
            odir = Path(out_dir)
            odir.mkdir(parents=True, exist_ok=True)

            pad_r = entry.max_rank
            tensors: Dict[str, torch.Tensor] = {}
            leaf_set: set[str] = set()
            scales_seen: set[float] = set()
            layer_items: List[Tuple[str, torch.Tensor, torch.Tensor, float]] = []
            for mod_name, proxy in self.proxies.items():
                item = proxy.get_plasmid(name)
                if item is None:
                    continue
                a_w, b_w, scale = item
                scales_seen.add(float(scale))
                layer_items.append((mod_name, a_w, b_w, float(scale)))

            uniform_scale = next(iter(scales_seen)) if len(scales_seen) == 1 else None
            for mod_name, a_w, b_w, scale in layer_items:
                # Preserve native tensor dtype (BF16/FP16/FP32) to guarantee lossless save/reload roundtrip
                native_dt = a_w.dtype
                a_cpu = a_w.detach().to(device="cpu", dtype=native_dt)
                if uniform_scale is not None or scale == 1.0:
                    b_cpu = b_w.detach().to(device="cpu", dtype=native_dt)
                else:
                    b_cpu = (b_w.detach().float() * scale).to(device="cpu", dtype=native_dt)
                r_cur = int(a_cpu.shape[0])
                if r_cur < pad_r:
                    a_pad = torch.zeros((pad_r, a_cpu.shape[1]), dtype=native_dt)
                    b_pad = torch.zeros((b_cpu.shape[0], pad_r), dtype=native_dt)
                    a_pad[:r_cur, :] = a_cpu
                    b_pad[:, :r_cur] = b_cpu
                    a_cpu, b_cpu = a_pad, b_pad
                tensors[f"base_model.model.{mod_name}.lora_A.weight"] = a_cpu.contiguous()
                tensors[f"base_model.model.{mod_name}.lora_B.weight"] = b_cpu.contiguous()
                leaf_set.add(mod_name.split(".")[-1])

            out_alpha = float(uniform_scale * pad_r) if uniform_scale is not None else float(pad_r)
            save_file(tensors, str(odir / "adapter_model.safetensors"))
            cfg = {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "base_model_name_or_path": self.model_id,
                "r": pad_r,
                "lora_alpha": out_alpha,
                "lora_dropout": 0.0,
                "bias": "none",
                "target_modules": sorted(leaf_set),
                "asgard_metadata": asdict(entry),
            }
            (odir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            return odir

    def unload_plasmid(self, name: str) -> None:
        """
        @brief Unload a plasmid from all proxy layers and switch to dormancy if it was active.
        @param name [IN] Plasmid identifier to remove.
        @invariant Leaves frozen base weights completely intact.
        """
        with self._lock:
            if self.dispatch_state.active_plasmid == name:
                self.dispatch_state.active_plasmid = None
            self.dispatch_state.active_weights.pop(name, None)
            for proxy in self.proxies.values():
                proxy.unregister_plasmid(name)
            self.plasmids.pop(name, None)

    def switch_plasmid(self, target: Optional[str]) -> float:
        """
        @brief Perform O(1) epigenetic switch to `target` plasmid (or `__base_core__` dormancy).
        @param target [IN] Plasmid name, `None`, or `"__base_core__"`.
        @invariant O(1) wall-clock switch latency; returns elapsed switch duration in milliseconds.
        """
        t0 = time.perf_counter()
        with self._lock:
            if target is None or target == BASE_CORE_ID:
                self.dispatch_state.active_plasmid = None
                self.dispatch_state.active_weights.clear()
            else:
                if target not in self.plasmids:
                    raise KeyError(f"Unknown plasmid '{target}'. Loaded: {sorted(self.plasmids.keys())}")
                self.dispatch_state.active_weights.clear()
                self.dispatch_state.active_plasmid = target
        return (time.perf_counter() - t0) * 1000.0

    def set_mixture(self, weights: Dict[str, float]) -> float:
        """
        @brief Activate a continuous epigenetic mixture `{plasmid_name: weight}` in O(1) time.
        @param weights [IN] Non-zero plasmid weights.
        @invariant Validates every referenced plasmid exists in vault.
        """
        t0 = time.perf_counter()
        with self._lock:
            clean = {k: float(v) for k, v in weights.items() if abs(float(v)) > 1e-12}
            for k in clean:
                if k not in self.plasmids:
                    raise KeyError(f"Unknown plasmid '{k}' in mixture.")
            self.dispatch_state.active_plasmid = None
            self.dispatch_state.active_weights = clean
        return (time.perf_counter() - t0) * 1000.0

    @contextlib.contextmanager
    def dormant_context(self) -> Iterator[None]:
        """
        @brief Context manager temporarily enforcing `__base_core__` dormancy and restoring prior state.
        @invariant Thread-safe via `_lock`; always restores previous plasmid or mixture in `finally:`.
        """
        with self._lock:
            prev_p = self.dispatch_state.active_plasmid
            prev_w = dict(self.dispatch_state.active_weights)
            self.dispatch_state.active_plasmid = None
            self.dispatch_state.active_weights.clear()
            try:
                yield
            finally:
                self.dispatch_state.active_plasmid = prev_p
                self.dispatch_state.active_weights = prev_w

    def _make_batches(self, texts: Sequence[str], bs: int = 4, max_len: int = 256) -> List[Dict[str, torch.Tensor]]:
        """
        @brief Right-padded tokenization helper for anchor collection, NLL audits, and embedding extraction.
        @param texts [IN] Raw text strings.
        @invariant Restores original `tokenizer.padding_side` unconditionally.
        """
        batches: List[Dict[str, torch.Tensor]] = []
        orig_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "right"
        try:
            for s in range(0, len(texts), bs):
                enc = self.tokenizer(
                    list(texts[s : s + bs]),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                )
                batches.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
        finally:
            self.tokenizer.padding_side = orig_side
        return batches

    @torch.no_grad()
    def compute_mean_nll(self, texts: Sequence[str], max_len: int = 256, bs: int = 4) -> float:
        """
        @brief Compute token-weighted mean cross-entropy NLL over `texts` under the current active state.
        @param texts [IN] Evaluation prompts/anchors.
        @invariant Thread-safe via `_lock`; read-only forward pass excluding pad tokens from loss denominator.
        """
        with self._lock:
            dev = _safe_module_device(self.model)
            batches = self._make_batches(texts, bs=bs, max_len=max_len)
            total_nll = 0.0
            total_toks = 0
            for b in batches:
                ids = b["input_ids"].to(dev)
                mask = b["attention_mask"].to(dev)
                out = self.model(input_ids=ids, attention_mask=mask, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = ids[:, 1:].to(logits.device)
                valid = mask[:, 1:].bool().to(logits.device)
                if valid.any():
                    loss_sum = F.cross_entropy(logits[valid], targets[valid], reduction="sum")
                    total_nll += float(loss_sum.item())
                    total_toks += int(valid.sum().item())
            return total_nll / max(total_toks, 1)

    @torch.no_grad()
    def collect_activation_factors(
        self,
        texts: Sequence[str],
        max_rank_k: int = 128,
        max_tokens: int = 1024,
        bs: int = 4,
        max_len: int = 256,
    ) -> Dict[str, AnchorSubspaceFactor]:
        """
        @brief Collect Gate 2B/2D compact activation eigen-factors strictly under `__base_core__` dormancy.
        @param texts [IN] Anchor or sleep-calibration texts.
        @invariant Thread-safe via `dormant_context()`; disables plasmids during collection so covariance reflects Base Core.
        """
        with self.dormant_context():
            dev = _safe_module_device(self.model)
            batches = self._make_batches(texts, bs=bs, max_len=max_len)
            col = AnchorSubspaceCollector(
                self.model,
                max_rank_k=max_rank_k,
                max_tokens=max_tokens,
                target_suffixes=self.target_suffixes,
            )
            col.attach()
            try:
                return col.collect(batches, device=dev)
            finally:
                col.remove()

    @torch.no_grad()
    def purify_plasmid(
        self,
        source_name: str,
        target_name: str,
        anchor_texts: Sequence[str],
        soft_lam: float = 1.0,
        anchor_factors: Optional[Dict[str, AnchorSubspaceFactor]] = None,
    ) -> Tuple[PlasmidEntry, Dict[str, Any]]:
        """
        @brief Run live Gate 2B Factorized Soft Null-Space Surgery on a resident plasmid and register result.
        @param source_name [IN] Loaded raw plasmid name.
        @param target_name [IN] Name to register purified plasmid under.
        @param anchor_texts [IN] Frozen anchor corpus (used if `anchor_factors` not precomputed).
        @param soft_lam [IN] AlphaEdit soft damping lambda (Gate 2B validated default: `1.0`).
        @invariant Thread-safe via `_lock`; source plasmid and frozen base weights remain unmodified.
        """
        with self._lock:
            if source_name not in self.plasmids:
                raise KeyError(f"Source plasmid '{source_name}' not loaded.")

            factors_map = anchor_factors if anchor_factors is not None else self.collect_activation_factors(anchor_texts)
            shrink_cache: Dict[str, torch.Tensor] = {}
            purified_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            frob_rets: List[float] = []
            cov_reds: List[float] = []
            src_scaling = self.plasmids[source_name].scaling

            t0 = time.perf_counter()
            for mod_name, proxy in self.proxies.items():
                item = proxy.get_plasmid(source_name)
                if item is None:
                    continue
                a_w, b_w, _sc = item
                ckey = AnchorSubspaceCollector.canonical_input_key(mod_name)
                fac = factors_map.get(ckey) if ckey else None
                if fac is None:
                    purified_factors[mod_name] = (b_w.detach().clone(), a_w.detach().clone())
                    continue
                if ckey not in shrink_cache:
                    shrink_cache[ckey], _ = compute_nullspace_shrink_weights(fac, mode="soft", damping_lambda=soft_lam)
                a_c, b_c, st = apply_factorized_nullspace_surgery(
                    a_w,
                    b_w,
                    anchor_factor=fac,
                    shrink_weights=shrink_cache[ckey],
                    module_name=mod_name,
                )
                purified_factors[mod_name] = (b_c, a_c)
                frob_rets.append(float(st.retained_energy_ratio))
                cov_reds.append(float(st.anchor_cov_reduction_factor))
            elapsed = round(time.perf_counter() - t0, 3)

            entry = self.register_plasmid_factors(
                name=target_name,
                factors=purified_factors,
                scaling=src_scaling,
                source=f"purified:{source_name}:soft_lam={soft_lam}",
                purified=True,
            )
            stats = {
                "source_plasmid": source_name,
                "target_plasmid": target_name,
                "soft_lam": soft_lam,
                "modules_purified": len(frob_rets),
                "surgery_elapsed_sec": elapsed,
                "mean_frob_retained": round(sum(frob_rets) / max(len(frob_rets), 1), 4),
                "median_anchor_cov_reduction": round(sorted(cov_reds)[len(cov_reds) // 2], 2) if cov_reds else 1.0,
            }
            return entry, stats

    @torch.no_grad()
    def audit_plasmids_gap_composite(
        self,
        member_names: Sequence[str],
        calibration_texts: Sequence[str],
        member_weights: Optional[Sequence[float]] = None,
        cross_term_ratio_threshold: float = 0.75,
        cross_term_norm_threshold: float = 0.1,
        max_tokens_per_bucket: int = 128,
    ) -> Dict[str, Any]:
        """
        @brief Screen a set of resident plasmids for Gradient Assembly Poisoning (GAP) on live frozen-core anchor inputs.
        @param member_names [IN] Sequence of >=2 resident plasmid names to audit prior to factor-wise merging.
        @param calibration_texts [IN] Anchor texts passed through the dormant base core to harvest real input X_anchor.
        @param member_weights [IN] Optional convex combination weights (default uniform 1/M).
        @invariant Thread-safe via `_lock`; base model stays strictly dormant during anchor capture.
        """
        with self._lock:
            assert len(member_names) >= 2, "Need at least 2 plasmids for GAP composite audit."
            for m in member_names:
                if m not in self.plasmids:
                    raise KeyError(f"Member plasmid '{m}' not loaded.")

            captured: Dict[str, List[torch.Tensor]] = {}
            hooks = []
            seen_buckets: set[str] = set()
            for mod_name, proxy in self.proxies.items():
                ckey = AnchorSubspaceCollector.canonical_input_key(mod_name)
                if not ckey or ckey in seen_buckets:
                    continue
                seen_buckets.add(ckey)

                def _mk(bucket_key: str):
                    def _pre(_mod: nn.Module, inp: Tuple[Any, ...]) -> None:
                        if not inp or not isinstance(inp[0], torch.Tensor):
                            return
                        x = inp[0].detach().to(device="cpu", dtype=torch.float32)
                        x2d = x.reshape(-1, x.shape[-1])
                        captured.setdefault(bucket_key, []).append(x2d)
                    return _pre

                hooks.append(proxy.register_forward_pre_hook(_mk(ckey)))

            try:
                dev = _safe_module_device(self.model)
                batches = self._make_batches(calibration_texts)
                with self.dormant_context():
                    for enc in batches:
                        self.model(
                            input_ids=enc["input_ids"].to(dev),
                            attention_mask=enc["attention_mask"].to(dev),
                            use_cache=False,
                        )
            finally:
                for h in hooks:
                    h.remove()

            anchor_by_bucket: Dict[str, torch.Tensor] = {}
            for k, chunks in captured.items():
                mat = torch.cat(chunks, dim=0)
                if mat.shape[0] > max_tokens_per_bucket:
                    mat = mat[:max_tokens_per_bucket]
                anchor_by_bucket[k] = mat.T.contiguous()  # [d_in, n_tok]

            member_bundles: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = []
            for m in member_names:
                bundle: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                for mod_name, proxy in self.proxies.items():
                    item = proxy.get_plasmid(m)
                    if item is not None:
                        a_w, b_w, sc = item
                        bundle[mod_name] = (b_w.detach().float().cpu() * sc, a_w.detach().float().cpu())
                member_bundles.append(bundle)

            return audit_gap_composite_adapters(
                member_bundles,
                anchor_by_bucket,
                AnchorSubspaceCollector.canonical_input_key,
                member_weights=member_weights,
                cross_term_ratio_threshold=cross_term_ratio_threshold,
                cross_term_norm_threshold=cross_term_norm_threshold,
            )

    @torch.no_grad()
    def consolidate_plasmids(
        self,
        member_names: Sequence[str],
        target_name: str,
        calibration_texts: Sequence[str],
        member_weights: Optional[Sequence[float]] = None,
        method: str = "cholesky_clipped_b2",
        target_avg_rank: int = 16,
        heterogeneous_rank: bool = True,
        min_rank: int = 4,
        max_rank: int = 48,
        damping_ratio: float = 5e-2,
        eig_clip_ratio: float = 25.0,
        act_factors: Optional[Dict[str, AnchorSubspaceFactor]] = None,
        domain_calibration_texts: Optional[Dict[str, Sequence[str]]] = None,
    ) -> Tuple[PlasmidEntry, Dict[str, Any]]:
        """
        @brief Run live Gate 2D B2 Cholesky-Clipped Heterogeneous Sleep Consolidation across vault plasmids.
        @param member_names [IN] Sequence of resident plasmid names to merge.
        @param target_name [IN] Name for the newly consolidated compact super-plasmid.
        @param calibration_texts [IN] Sleep calibration prompts (ignored if `act_factors` or `domain_calibration_texts` provided).
        @param domain_calibration_texts [IN] Optional dict domain->prompts for V4.2 balanced multi-regime Sigma_mix whitening.
        @invariant Thread-safe via `_lock`; preserves all source plasmids intact and registers result with `scaling=1.0`.
        """
        with self._lock:
            assert len(member_names) >= 2, "Need at least 2 plasmids for B2 consolidation."
            for m in member_names:
                if m not in self.plasmids:
                    raise KeyError(f"Member plasmid '{m}' not loaded.")

            weights = list(member_weights) if member_weights is not None else [1.0 / len(member_names)] * len(member_names)
            if act_factors is not None:
                factors_map = act_factors
            elif domain_calibration_texts is not None and len(domain_calibration_texts) >= 2:
                dom_maps = [self.collect_activation_factors(txts) for txts in domain_calibration_texts.values()]
                factors_map = merge_balanced_factor_maps(dom_maps, max_components=64, normalize_trace=True)
            else:
                factors_map = self.collect_activation_factors(calibration_texts)

            # Snapshot pre-scaled (B * scaling, A) per member
            member_bundles: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = []
            for m in member_names:
                bundle: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                for mod_name, proxy in self.proxies.items():
                    item = proxy.get_plasmid(m)
                    if item is not None:
                        a_w, b_w, sc = item
                        bundle[mod_name] = (b_w.detach().float().cpu() * sc, a_w.detach().float().cpu())
                member_bundles.append(bundle)

            t0 = time.perf_counter()
            layers: Dict[str, ConsolidatedLayerResult]
            layers, summary = consolidate_adapter_bundle(
                member_bundles,
                weights,
                factors_map,
                AnchorSubspaceCollector.canonical_input_key,
                method=method,
                target_avg_rank=target_avg_rank,
                heterogeneous_rank=heterogeneous_rank,
                min_rank=min_rank,
                max_rank=max_rank,
                damping_ratio=damping_ratio,
                eig_clip_ratio=eig_clip_ratio,
            )
            elapsed = round(time.perf_counter() - t0, 3)

            merged_factors = {mname: (res.lora_b, res.lora_a) for mname, res in layers.items()}
            entry = self.register_plasmid_factors(
                name=target_name,
                factors=merged_factors,
                scaling=1.0,
                source=f"b2:{method}:avg_r={target_avg_rank}",
                purified=True,
                consolidated_from=list(member_names),
            )
            summary["consolidation_elapsed_sec"] = elapsed
            summary["target_plasmid"] = target_name
            summary["member_names"] = list(member_names)
            return entry, summary

    @torch.no_grad()
    def extract_prompt_embeddings(
        self,
        prompts: Sequence[str],
        bs: int = 8,
        max_len: int = 256,
        early_exit_layer: Optional[int] = None,
    ) -> np.ndarray:
        """
        @brief Extract Gate 2F/J0-A frozen-base mean+last hidden representations `[N, 2*d]` with optional
               zero-mutation early-exit at 1-based layer depth `early_exit_layer` (e.g., `L/4 = 7`).
        @param prompts [IN] Plain user prompt strings (zero answer leakage).
        @param early_exit_layer [IN] Optional 1-based layer depth to halt forward pass via temporary hook.
        @invariant Always executes inside `dormant_context()` so embeddings are 100% invariant to active plasmid;
                   removes early-exit hook unconditionally in `finally:`.
        """
        backbone = self.model.model if hasattr(self.model, "model") else self.model
        if hasattr(backbone, "language_model"):
            backbone = backbone.language_model
        batches = self._make_batches(prompts, bs=bs, max_len=max_len)
        chunks: List[np.ndarray] = []

        layers_mod = getattr(backbone, "layers", None)
        use_early_exit = (
            early_exit_layer is not None
            and layers_mod is not None
            and 1 <= int(early_exit_layer) < len(layers_mod)
        )

        with self.dormant_context():
            dev = _safe_module_device(backbone)
            handle = None
            if use_early_exit:
                target_layer = layers_mod[int(early_exit_layer) - 1]

                def _exit_hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                    h_out = output[0] if isinstance(output, tuple) else output
                    raise _EarlyExitSignal(h_out)

                handle = target_layer.register_forward_hook(_exit_hook)
            try:
                for b in batches:
                    ids = b["input_ids"].to(dev)
                    mask = b["attention_mask"].to(dev)
                    if use_early_exit:
                        try:
                            out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
                            h = out.last_hidden_state.float()
                        except _EarlyExitSignal as sig:
                            h = sig.hidden.float()
                    else:
                        out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
                        h = out.last_hidden_state.float()  # [B, T, d]
                    h_dev = h.device
                    m_f = mask.to(h_dev).unsqueeze(-1).float()
                    mean_h = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
                    last_idx = mask.to(h_dev).sum(dim=1).clamp_min(1) - 1
                    last_h = h[torch.arange(h.shape[0], device=h_dev), last_idx]
                    feat = torch.cat([mean_h, last_h], dim=-1)
                    chunks.append(feat.cpu().numpy())
            finally:
                if handle is not None:
                    handle.remove()
        return np.concatenate(chunks, axis=0)

    def calibrate_router(
        self,
        domain_prompts: Dict[str, Sequence[str]],
        margin_threshold: float = 0.015,
        anchor_domain: str = "anchor",
        whitened_proj_dim: Optional[int] = None,
        early_exit_layer: Optional[int] = None,
        shrinkage: float = 0.05,
        outlier_rms_ratio: float = 5.0,
    ) -> Dict[str, float]:
        """
        @brief Fit the runtime's `SerializableB1ZeroLagRouter` on calibration prompts per domain + anchor.
        @param domain_prompts [IN] Dict `{domain_or_plasmid_name: [prompts...]}` including `anchor_domain`.
        @param margin_threshold [IN] Top-1 minus top-2 cosine margin below which routing falls back to `__base_core__`.
        @param whitened_proj_dim [IN] Optional Gate J0-A zero-param whitened subspace dimension (e.g., `32`).
        @param early_exit_layer [IN] Optional 1-based early-exit layer depth (e.g., `7` for 3.25x faster routing).
        @invariant Thread-safe via `_lock`; extracts embeddings strictly from frozen base core.
        """
        with self._lock:
            embs = {
                dom: self.extract_prompt_embeddings(plist, early_exit_layer=early_exit_layer)
                for dom, plist in domain_prompts.items()
            }
            router = SerializableB1ZeroLagRouter(
                margin_threshold=margin_threshold,
                anchor_domain=anchor_domain,
                whitened_proj_dim=whitened_proj_dim,
                shrinkage=shrinkage,
                outlier_rms_ratio=outlier_rms_ratio,
                early_exit_layer=early_exit_layer,
            )
            fit_info = router.fit(embs)
            self.router = router
            return fit_info

    def route_prompt(self, prompt: str) -> Tuple[str, float, Dict[str, float], float]:
        """
        @brief Route a single prompt at Token 0 using the calibrated `SerializableB1ZeroLagRouter`.
        @param prompt [IN] Incoming user prompt string.
        @invariant Thread-safe via `_lock`; honors `router.early_exit_layer` and falls back to `__base_core__` safely.
        """
        t0 = time.perf_counter()
        with self._lock:
            if self.router is None:
                return BASE_CORE_ID, 0.0, {}, (time.perf_counter() - t0) * 1000.0
            emb = self.extract_prompt_embeddings([prompt], bs=1, early_exit_layer=self.router.early_exit_layer)
            decision, margin, scores = self.router.route_with_scores(emb)[0]
            if decision != BASE_CORE_ID and decision not in self.plasmids:
                decision = BASE_CORE_ID
            return decision, margin, scores, (time.perf_counter() - t0) * 1000.0

    def _format_chat_prompt(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        messages: Optional[Sequence[Dict[str, str]]] = None,
    ) -> str:
        """
        @brief Format single-turn prompt or full multi-turn OpenAI `messages` via tokenizer chat template.
        @param prompt [IN] User message string (used when `messages` is None).
        @param system_prompt [IN] Optional system instruction (used when `messages` is None).
        @param messages [IN] Optional full OpenAI-style `[{"role": ..., "content": ...}, ...]` turn history.
        @invariant Preserves all `system`/`user`/`assistant` turns; never fails on tokenizers without `chat_template`.
        """
        if messages:
            msgs = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages]
        else:
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": prompt})

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return str(self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            except Exception:
                pass
        if messages:
            return "\n\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\n\nassistant:"
        return f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

    @torch.no_grad()
    def _score_candidates_current_state(
        self,
        prompt_ids: torch.Tensor,
        candidate_seqs: Sequence[torch.Tensor],
    ) -> List[float]:
        """
        @brief Score candidate sequences by exact response-token mean log-probability under current dispatch state.
        @invariant Read-only; computes `lm_head` logits strictly on response token positions.
        """
        dev = _safe_module_device(self.model)
        p_ids = prompt_ids.to(dev)
        if p_ids.dim() == 1:
            p_ids = p_ids.unsqueeze(0)
        p_len = int(p_ids.shape[1])

        backbone = getattr(self.model, "model", None)
        lm_head = getattr(self.model, "lm_head", None)
        use_split_head = (
            backbone is not None
            and lm_head is not None
            and hasattr(lm_head, "weight")
            and callable(getattr(backbone, "forward", None))
        )

        scores: List[float] = []
        for cand in candidate_seqs:
            c_1d = cand.to(dev).reshape(-1)
            r_len = int(c_1d.numel())
            if r_len == 0 or p_len == 0:
                scores.append(-1e9)
                continue
            full_ids = torch.cat([p_ids, c_1d.unsqueeze(0)], dim=1)
            logits_resp: Optional[torch.Tensor] = None
            if use_split_head:
                try:
                    out = backbone(input_ids=full_ids, use_cache=False)
                    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    h_resp = h[0, p_len - 1 : p_len + r_len - 1, :]
                    logits_resp = F.linear(h_resp, lm_head.weight, getattr(lm_head, "bias", None)).float()
                except Exception:
                    logits_resp = None
            if logits_resp is None:
                out_full = self.model(input_ids=full_ids, use_cache=False)
                logits_all = out_full.logits if hasattr(out_full, "logits") else out_full[0]
                logits_resp = logits_all[0, p_len - 1 : p_len + r_len - 1, :].float()

            nll_sum = float(F.cross_entropy(logits_resp, c_1d, reduction="sum").item())
            scores.append(round(-nll_sum / float(r_len), 6))
        return scores

    @torch.no_grad()
    def score_candidates_frozen_core(
        self,
        prompt_ids: torch.Tensor,
        candidate_seqs: Sequence[torch.Tensor],
        audit_mode: str = "frozen_core",
    ) -> Tuple[List[float], float]:
        """
        @brief Execute Gate J2/J3 Zero-Execution Self-Audit (`audit_mode in {"frozen_core", "active", "hybrid"}`).
        @param prompt_ids [IN] Tokenized prompt tensor of shape `[1, L_p]`.
        @param candidate_seqs [IN] Sequence of 1D response token tensors `[L_i]` for `k` candidates.
        @param audit_mode [IN] `"frozen_core"` (O(1) dormant base), `"active"` (active LoRA), or `"hybrid"` (0-param z-score fusion).
        @invariant Zero extra parameters, zero base-core mutation, thread-safe via `dormant_context()`.
        """
        if audit_mode not in ("frozen_core", "active", "hybrid"):
            raise ValueError(f"audit_mode must be 'frozen_core', 'active', or 'hybrid', got '{audit_mode}'")
        dev = _safe_module_device(self.model)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if audit_mode == "frozen_core":
            with self.dormant_context():
                scores = self._score_candidates_current_state(prompt_ids, candidate_seqs)
        elif audit_mode == "active":
            scores = self._score_candidates_current_state(prompt_ids, candidate_seqs)
        else:
            sc_act = self._score_candidates_current_state(prompt_ids, candidate_seqs)
            with self.dormant_context():
                sc_frz = self._score_candidates_current_state(prompt_ids, candidate_seqs)
            a_arr = np.asarray(sc_act, dtype=np.float64)
            f_arr = np.asarray(sc_frz, dtype=np.float64)
            valid = (a_arr > -1e8) & (f_arr > -1e8)
            fused = np.full_like(a_arr, -1e9)
            if np.any(valid):
                av, fv = a_arr[valid], f_arr[valid]
                za = (av - av.mean()) / max(float(av.std()), 1e-9) if av.std() > 1e-9 else np.zeros_like(av)
                zf = (fv - fv.mean()) / max(float(fv.std()), 1e-9) if fv.std() > 1e-9 else np.zeros_like(fv)
                fused[valid] = za + zf
            scores = [round(float(v), 6) for v in fused.tolist()]

        if dev.type == "cuda":
            torch.cuda.synchronize()
        audit_ms = (time.perf_counter() - t0) * 1000.0
        return scores, audit_ms

    @staticmethod
    def _trim_candidate_tokens(
        raw_new_ids: torch.Tensor,
        eos_token_id: Any,
        pad_token_id: Optional[int],
    ) -> torch.Tensor:
        """
        @brief Trim generated suffix to first EOS (inclusive for logprob) and strip trailing PAD tokens.
        @param raw_new_ids [IN] 1D generated token tensor beyond prompt length.
        @invariant Preserves exact generated prefix before padding; never mutates input tensor.
        """
        ids = raw_new_ids.reshape(-1)
        if ids.numel() == 0:
            return ids
        eos_set: set[int] = set()
        if isinstance(eos_token_id, int):
            eos_set.add(int(eos_token_id))
        elif isinstance(eos_token_id, (list, tuple)):
            eos_set.update(int(x) for x in eos_token_id if x is not None)

        end_idx = int(ids.numel())
        for idx, tok_v in enumerate(ids.tolist()):
            if int(tok_v) in eos_set:
                end_idx = idx + 1
                break
            if pad_token_id is not None and int(tok_v) == int(pad_token_id) and int(pad_token_id) not in eos_set:
                end_idx = idx
                break
        return ids[:end_idx]

    @torch.no_grad()
    def generate(
        self,
        prompt: str = "",
        plasmid: str = AUTO_ROUTE_ID,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
        messages: Optional[Sequence[Dict[str, str]]] = None,
        best_of_n: int = 1,
        top_p: float = 0.95,
        audit_mode: str = "frozen_core",
    ) -> GenerationResult:
        """
        @brief Thread-safe Token-0 routed (or explicit plasmid) generation with optional Gate J2
               `Frozen-Core Self-Audit` (`best_of_n > 1`) and full latency telemetry.
        @param prompt [IN] User prompt string (or routing query when `messages` is provided).
        @param plasmid [IN] `"asgard-auto"` for B1-ZeroLag Token-0 routing, `"__base_core__"` for dormancy, or a loaded plasmid name.
        @param max_new_tokens [IN] Maximum tokens to decode (must be >= 1).
        @param temperature [IN] Sampling temperature (`0.0` = greedy when `best_of_n == 1`; defaults to `0.6` when `best_of_n > 1`).
        @param messages [IN] Optional full multi-turn OpenAI `messages` list preserving `assistant` context.
        @param best_of_n [IN] Number of candidates (`1..16`); when `> 1`, audits candidates via frozen base `mean_logprob`.
        @param top_p [IN] Nucleus sampling mass for stochastic generation (`(0.0, 1.0]`).
        @invariant Holds `_lock` across route -> switch -> generate -> self-audit so concurrent calls cannot interfere.
        """
        if int(max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if float(temperature) < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        k_cand = int(best_of_n)
        if k_cand < 1 or k_cand > 16:
            raise ValueError(f"best_of_n must be in [1, 16], got {best_of_n}")
        if float(top_p) <= 0.0 or float(top_p) > 1.0:
            raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")
        if audit_mode not in ("frozen_core", "active", "hybrid"):
            raise ValueError(f"audit_mode must be 'frozen_core', 'active', or 'hybrid', got '{audit_mode}'")

        route_query = prompt
        if not route_query and messages:
            user_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
            route_query = user_msgs[-1] if user_msgs else str(messages[-1].get("content", ""))

        with self._lock:
            route_ms = 0.0
            route_margin = 1.0
            route_scores: Dict[str, float] = {}
            if plasmid == AUTO_ROUTE_ID:
                selected, route_margin, route_scores, route_ms = self.route_prompt(route_query)
            else:
                selected = plasmid

            switch_ms = self.switch_plasmid(selected)
            formatted = self._format_chat_prompt(prompt, system_prompt=system_prompt, messages=messages)
            dev = _safe_module_device(self.model)
            enc = self.tokenizer(formatted, return_tensors="pt")
            input_ids = enc["input_ids"].to(dev)
            attn_mask = enc["attention_mask"].to(dev)
            prompt_len = int(input_ids.shape[1])

            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_gen = time.perf_counter()
            gen_kwargs: Dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "max_new_tokens": int(max_new_tokens),
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if k_cand > 1:
                eff_temp = float(temperature) if float(temperature) > 1e-5 else 0.6
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = eff_temp
                gen_kwargs["top_p"] = float(top_p)
                gen_kwargs["num_return_sequences"] = k_cand
            elif temperature > 1e-5:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            else:
                gen_kwargs["do_sample"] = False
            out_ids = self.model.generate(**gen_kwargs)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            gen_ms = (time.perf_counter() - t_gen) * 1000.0

            audit_ms = 0.0
            audit_idx = 0
            audit_scores: List[float] = []
            if k_cand > 1 and out_ids.shape[0] > 1:
                cand_seqs = [
                    self._trim_candidate_tokens(
                        out_ids[i, prompt_len:],
                        eos_token_id=getattr(self.tokenizer, "eos_token_id", None),
                        pad_token_id=getattr(self.tokenizer, "pad_token_id", None),
                    )
                    for i in range(out_ids.shape[0])
                ]
                audit_scores, audit_ms = self.score_candidates_frozen_core(input_ids, cand_seqs, audit_mode=audit_mode)
                audit_idx = int(max(range(len(audit_scores)), key=lambda i: audit_scores[i]))
                new_ids = cand_seqs[audit_idx]
            else:
                new_ids = out_ids[0, prompt_len:]

            n_new = int(new_ids.numel())
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            tps = (n_new / max(gen_ms / 1000.0, 1e-6)) if n_new > 0 else 0.0

            ood_surprise = round(1.0 - max(route_scores.values()), 6) if route_scores else 0.0
            return GenerationResult(
                text=text,
                selected_plasmid=selected,
                requested_plasmid=plasmid,
                route_margin=round(route_margin, 6),
                route_scores=route_scores,
                route_ms=round(route_ms, 3),
                switch_ms=round(switch_ms, 5),
                gen_ms=round(gen_ms, 2),
                prompt_tokens=prompt_len,
                tokens_generated=n_new,
                tok_per_sec=round(tps, 2),
                ood_surprise=ood_surprise,
                best_of_n=k_cand,
                audit_mode=audit_mode,
                audit_ms=round(audit_ms, 3),
                audit_selected_index=audit_idx,
                audit_scores=audit_scores,
            )

    def attach_visual_monitor(self, monitor: Any) -> Dict[str, Any]:
        """
        @brief Attach a Gate J4 `SelectiveVisualMonitor` (`raw_visual_mean` or `vljepa_bridge`) to the runtime.
        @param monitor [IN] Initialized `SelectiveVisualMonitor` instance (or `None` to detach).
        @invariant Thread-safe via `_lock`; never mutates frozen LLM base weights.
        """
        with self._lock:
            self.visual_monitor = monitor
            return monitor.status_dict() if monitor is not None else {"attached": False}

    def step_visual_monitor(
        self,
        vis_feats: Any,
        query_feats: Optional[Any] = None,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """
        @brief Advance the attached `SelectiveVisualMonitor` by one streaming visual frame.
        @param vis_feats [IN] Pooled `[D]` or token-sequence `[N_v, D]` visual features.
        @param query_feats [IN] Optional query embedding `[D_q]`.
        @param reset [IN] If True, resets online anchor/EMA state before processing this frame.
        @invariant Thread-safe via `_lock`; raises `RuntimeError` if no visual monitor is attached.
        """
        with self._lock:
            if self.visual_monitor is None:
                raise RuntimeError("No SelectiveVisualMonitor attached to runtime.")
            if reset:
                self.visual_monitor.reset()
            dec = self.visual_monitor.step(vis_feats, query_feats=query_feats)
            return asdict(dec)

    def status_snapshot(self) -> Dict[str, Any]:
        """
        @brief Return JSON-serializable runtime telemetry including VRAM, active plasmid, and vault entries.
        @invariant Thread-safe read-only inspection via `_lock`.
        """
        with self._lock:
            vram_alloc = round(torch.cuda.memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
            vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
            return {
                "model_id": self.model_id,
                "wrapped_linear_layers": len(self.proxies),
                "active_plasmid": self.dispatch_state.active_plasmid or BASE_CORE_ID,
                "active_mixture": dict(self.dispatch_state.active_weights),
                "router_calibrated": self.router is not None,
                "router_domains": list(self.router.domain_names) if self.router is not None else [],
                "router_whitened_proj_dim": self.router.whitened_proj_dim if self.router is not None else None,
                "router_early_exit_layer": self.router.early_exit_layer if self.router is not None else None,
                "visual_monitor": self.visual_monitor.status_dict() if self.visual_monitor is not None else None,
                "loaded_plasmids": {k: asdict(v) for k, v in self.plasmids.items()},
                "vram_alloc_gib": vram_alloc,
                "vram_peak_gib": vram_peak,
            }


def _self_test() -> None:
    """
    @brief Deterministic CPU self-test verifying Gate 4 zero-PEFT proxy math, O(1) switching,
           SHA-256 base integrity, live Gate 2B surgery, live Gate 2D B2 consolidation, and router I/O.
    @invariant Zero external model downloads; asserts strict numerical tolerances.
    """
    import tempfile

    torch.manual_seed(2026)

    class _TinyBlock(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.self_attn.o_proj(self.self_attn.q_proj(x)) + self.mlp.down_proj(x)

    class _TinyLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 32):
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_TinyBlock(d), _TinyBlock(d)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def _backbone(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
            h = self.model.embed(input_ids)
            for lyr in self.model.layers:
                h = lyr(h)
            return type("Out", (), {"last_hidden_state": h})()

        def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
            h = self._backbone(input_ids, attention_mask, use_cache).last_hidden_state
            return type("Out", (), {"logits": self.lm_head(h), "last_hidden_state": h})()

    class _TinyTok:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "right"

        def __call__(self, texts: Union[str, List[str]], return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 32):
            if isinstance(texts, str):
                texts = [texts]
            rows = []
            for t in texts:
                ids = [((ord(ch) % 60) + 2) for ch in t[:max_length]] or [2]
                rows.append(ids)
            ml = max(len(r) for r in rows)
            padded = [r + [0] * (ml - len(r)) for r in rows]
            mask = [[1] * len(r) + [0] * (ml - len(r)) for r in rows]
            return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

    lm = _TinyLM()
    lm.model.forward = lm._backbone  # allow runtime.extract_prompt_embeddings backbone call
    tok = _TinyTok()
    rt = AsgardEndosymbioticRuntime(lm, tok, model_id="tiny-synthetic", target_suffixes=("q_proj", "o_proj", "down_proj"))
    assert len(rt.proxies) == 6

    # 1. Numerical exactness against explicit dense W + scale * B @ A
    fac_a: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    fac_b: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for pname, px in rt.proxies.items():
        fac_a[pname] = (torch.randn(px.out_features, 4) * 0.1, torch.randn(4, px.in_features) * 0.1)
        fac_b[pname] = (torch.randn(px.out_features, 4) * 0.1, torch.randn(4, px.in_features) * 0.1)
    rt.register_plasmid_factors("code", fac_a, scaling=2.0)
    rt.register_plasmid_factors("math", fac_b, scaling=1.5)

    x_test = torch.randn(2, 5, 32)
    px0 = next(iter(rt.proxies.values()))
    b0, a0 = fac_a[px0.module_name]
    rt.switch_plasmid(BASE_CORE_ID)
    y_base = px0(x_test)
    rt.switch_plasmid("code")
    y_code = px0(x_test)
    y_ref = y_base + F.linear(x_test, 2.0 * (b0 @ a0))
    max_err = float((y_code - y_ref).abs().max().item())
    assert max_err < 1e-5, f"Proxy numerical mismatch: {max_err}"

    # 2. O(1) switch benchmark & SHA-256 base zero-mutation
    t0 = time.perf_counter()
    for i in range(1000):
        rt.switch_plasmid(("code", "math", BASE_CORE_ID)[i % 3])
    mean_switch_us = ((time.perf_counter() - t0) * 1e6) / 1000.0
    integrity = rt.verify_base_integrity()
    assert integrity["integrity_ok"] and integrity["verified_layers"] == 6

    # 3. Live Gate 2B Soft Null-Space Purification + Gate 2D B2 Sleep Consolidation + Save/Reload
    anchors = ["def anchor_a(): return 1", "def anchor_b(): return 2", "The capital of France is Paris."]
    _, surg_stats = rt.purify_plasmid("code", "code_clean", anchors, soft_lam=1.0)
    assert surg_stats["modules_purified"] == 6 and surg_stats["median_anchor_cov_reduction"] > 1.5
    _, b2_stats = rt.consolidate_plasmids(["code_clean", "math"], "b2_merged", anchors, target_avg_rank=4, heterogeneous_rank=True, min_rank=2, max_rank=6)
    assert b2_stats["num_modules"] == 6

    with tempfile.TemporaryDirectory() as td:
        saved_dir = rt.save_plasmid("b2_merged", Path(td) / "b2_merged")
        reloaded = rt.load_plasmid("b2_reloaded", saved_dir)
        assert reloaded.num_layers == 6
        rt.switch_plasmid("b2_merged")
        y_m1 = px0(x_test)
        rt.switch_plasmid("b2_reloaded")
        y_m2 = px0(x_test)
        assert float((y_m1 - y_m2).abs().max().item()) < 5e-3

        # 4. SerializableB1ZeroLagRouter v1 & v2 (whitened + early-exit) roundtrip + dormancy
        rng = np.random.default_rng(7)
        rtr = SerializableB1ZeroLagRouter(margin_threshold=0.05)
        rtr.fit({
            "code": np.eye(16)[0] + 0.05 * rng.standard_normal((8, 16)),
            "math": np.eye(16)[1] + 0.05 * rng.standard_normal((8, 16)),
            "anchor": np.eye(16)[2] + 0.05 * rng.standard_normal((8, 16)),
        })
        rpath = Path(td) / "router_v1.json"
        rtr.save(rpath)
        rtr2 = SerializableB1ZeroLagRouter.load(rpath)
        decs = [d for d, _, _ in rtr2.route_with_scores(np.stack([np.eye(16)[0], np.eye(16)[1], np.eye(16)[2]]))]
        assert decs == ["code", "math", BASE_CORE_ID], f"Unexpected v1 route: {decs}"

        # 5. Gate J0-A zero-param whitened v2 router + early-exit layer=1 bit-exactness
        base_cone = rng.standard_normal(32)
        base_cone /= np.linalg.norm(base_cone)
        w_cal = {}
        for idx, dom in enumerate(("code", "math", "anchor")):
            pts = 4.0 * base_cone[None, :] + 0.6 * np.eye(32)[idx][None, :] + 0.08 * rng.standard_normal((16, 32))
            pts[:, 31] = 250.0  # synthetic 500x outlier channel
            w_cal[dom] = pts
        rtr_w = SerializableB1ZeroLagRouter(margin_threshold=0.05, whitened_proj_dim=8, early_exit_layer=1)
        w_fit = rtr_w.fit(w_cal)
        assert w_fit["max_inter_centroid_cos"] < 0.25, f"Whitened v2 failed de-crowding: {w_fit}"
        rpath_v2 = Path(td) / "router_v2.json"
        rtr_w.save(rpath_v2)
        rtr_w2 = SerializableB1ZeroLagRouter.load(rpath_v2)
        assert rtr_w2.early_exit_layer == 1 and rtr_w2.whitened_proj_dim == 8
        decs_w = [d for d, _, _ in rtr_w2.route_with_scores(np.stack([w_cal["code"][0], w_cal["math"][0], w_cal["anchor"][0]]))]
        assert decs_w == ["code", "math", BASE_CORE_ID], f"Unexpected v2 whitened route: {decs_w}"

        # Verify early-exit hook stops strictly after layer 1 and leaves zero lingering hooks
        e_l1 = rt.extract_prompt_embeddings(["hello world"], bs=1, early_exit_layer=1)
        e_full = rt.extract_prompt_embeddings(["hello world"], bs=1, early_exit_layer=None)
        assert e_l1.shape == (1, 64) and e_full.shape == (1, 64) and not np.allclose(e_l1, e_full)
        assert len(lm.model.layers[0]._forward_hooks) == 0, "Early-exit hook leaked!"

        # 6. Gate J2/J3 Self-Audit (`frozen_core`, `active`, `hybrid`) & dormant restoration check
        rt.switch_plasmid("code")
        p_ids_t = torch.tensor([[2, 3, 4]], dtype=torch.long)
        c_list_t = [torch.tensor([5, 6], dtype=torch.long), torch.tensor([], dtype=torch.long), torch.tensor([7, 8, 9], dtype=torch.long)]
        for amode in ("frozen_core", "active", "hybrid"):
            sc_audit, audit_ms_t = rt.score_candidates_frozen_core(p_ids_t, c_list_t, audit_mode=amode)
            assert len(sc_audit) == 3 and sc_audit[1] == -1e9 and sc_audit[0] > -100.0 and sc_audit[2] > -100.0
            assert audit_ms_t >= 0.0 and rt.dispatch_state.active_plasmid == "code", f"Failed plasmid restore on {amode}!"

        # 7. V4.2 Live GAP Composite Audit + Balanced Multi-Regime Sleep Consolidation
        gap_live = rt.audit_plasmids_gap_composite(["code", "math"], ["anchor sample one", "anchor sample two"])
        assert gap_live["audited_modules"] >= 1
        _bal_entry, bal_sum = rt.consolidate_plasmids(
            ["code", "math"],
            "super_bal",
            calibration_texts=[],
            domain_calibration_texts={"code": ["def f(x): return x+1"], "math": ["solve 2x+3=7"]},
            target_avg_rank=4,
            min_rank=2,
            max_rank=8,
        )
        assert bal_sum["num_modules"] >= 1

    print(
        f"[Gate 4-0 PASS] Zero-PEFT EpigeneticLinearProxy (max_err={max_err:.2e}), "
        f"O(1) switch ({mean_switch_us:.2f} us/switch), SHA-256 integrity ({integrity['verified_layers']} layers), "
        f"live Gate 2B surgery ({surg_stats['median_anchor_cov_reduction']}x), live B2 + balanced consolidation, "
        f"v1/v2 whitened early-exit router, GAP composite audit & Frozen-Core Self-Audit verified."
    )


if __name__ == "__main__":
    _self_test()
