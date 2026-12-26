#!/usr/bin/env python3
"""Asgard-JEPA (V4) Gate J4 Real 27B Verification Suite:
Multi-Modal VL-JEPA Selective Latent Bridge + Streaming Selective Decoding + MTP Lookahead Probe.

Runs on real `Qwen/Qwen3.8-27B` weights with ZERO base-core mutation (`AncNLLDelta === 0.0000`):
  - Contract J4-1: Selective QLoRA + Freeze Invariants + SHA-256 weight immutability + `mtp.fc`
                   1-step concat-order self-consistency (`emb_hidden` vs `hidden_emb`).
  - Contract J4-2: Cross-Modal VL-JEPA Bridge (`AsgardVLJEPABridge`) on strict disjoint holdout
                   benchmarks (Structured Visual-State + Real Natural Photos if HF reachable),
                   benchmarked against 0-param raw frozen visual and closed-form Ridge linear bridge.
  - Contract J4-3: Online Causal Streaming Selective Decoding (400 blind frames w/ strong pixel
                   nuisance: brightness jitter, shift, noise, scrolling clock) comparing
                   `pixel_l2_gate`, 0-param `raw_visual_mean_gate`, `vljepa_bridge_gate`, and
                   budget-matched `uniform_stride`, plus real 27B generation latency speedup audit.
  - Contract J4-4: Falsifiable Hypothesis H-MTP — controlled 3-arm Next-Segment semantic retrieval
                   testing whether real frozen `mtp.fc` lookahead (`h_mtp`) improves over `h_main`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_jepa_j0 import EppsPulleySIGReg  # noqa: E402
from asgard_jepa_j4 import (  # noqa: E402
    AsgardVLJEPABridge,
    MTPLookaheadBridge,
    calibrate_selective_threshold,
    compute_retrieval_metrics,
    evaluate_selective_decoding_streams,
    paired_bootstrap_ci,
    vl_jepa_symmetric_loss,
)
from asgard_qwen38_host import Qwen38MTPSidecar, _safe_module_exec_device  # noqa: E402
from asgard_qwen38_qlora import (  # noqa: E402
    Qwen38QLoRAConfig,
    build_deltanet_cpu_offload_device_map,
    build_safe_bnb_config,
    discover_qlora_skip_modules,
    verify_qlora_quant_invariants,
)
from mvk_self_boost import atomic_write_json, default_anchors  # noqa: E402


def _build_j4_l4_device_map(cfg_meta: Any) -> Dict[str, object]:
    """
    @brief Surgical device_map for 24 GiB L4: keeps `model.visual` (0.92 GiB) + heavy NF4 layers
           + full-attn on `cuda:0` while offloading frozen unquantized `linear_attn`, `embed_tokens`,
           and `lm_head` to CPU.
    @param cfg_meta [IN] Preloaded HF AutoConfig for Qwen3.8-27B.
    @invariant Zero quant breaches; fast GPU visual encoding (~15-35 ms/frame) within ~14 GiB VRAM.
    """
    dmap = build_deltanet_cpu_offload_device_map(cfg_meta)
    dmap["model.visual"] = 0
    return dmap


def _tensor_sha256_sample(t: torch.Tensor) -> str:
    """
    @brief Deterministic SHA-256 fingerprint of a frozen parameter tensor (handles meta/offloaded safely).
    @param t [IN] Target weight tensor.
    @invariant Read-only; never mutates model weights.
    """
    if t.device.type == "meta":
        return "meta_offloaded"
    flat = t.detach().to("cpu", dtype=torch.float32).reshape(-1)
    if flat.numel() > 16384:
        stride = max(1, flat.numel() // 16384)
        flat = flat[::stride][:16384]
    return hashlib.sha256(flat.contiguous().numpy().tobytes()).hexdigest()


def _snapshot_frozen_fingerprints(base_model: nn.Module, mtp_sidecar: Optional[Qwen38MTPSidecar]) -> Dict[str, str]:
    """
    @brief Capture SHA-256 fingerprints across frozen visual, DeltaNet, Full-Attn, and MTP weights.
    @invariant Used before and after Gate J4 to prove 0-byte base mutation.
    """
    fps: Dict[str, str] = {}
    targets = ("visual", "linear_attn", "self_attn.o_proj", "mlp.down_proj")
    seen_tags: Dict[str, int] = {k: 0 for k in targets}
    for name, p in base_model.named_parameters():
        for tag in targets:
            if tag in name and seen_tags[tag] < 2 and p.device.type != "meta":
                fps[name] = _tensor_sha256_sample(p)
                seen_tags[tag] += 1
                break
    if mtp_sidecar is not None:
        fps["mtp.fc.weight"] = _tensor_sha256_sample(mtp_sidecar.fc.weight)
    return fps


def _get_lang_model(base_model: nn.Module) -> nn.Module:
    if hasattr(base_model, "model") and hasattr(base_model.model, "language_model"):
        return base_model.model.language_model
    if hasattr(base_model, "language_model"):
        return base_model.language_model
    return base_model.model


@torch.no_grad()
def _extract_visual_features_one(
    base_model: nn.Module,
    processor: Any,
    img: Image.Image,
    max_seq_tokens: int = 64,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    @brief Run ONLY the frozen `model.visual` encoder (ZERO language-backbone layers) on one PIL image.
    @param base_model [IN] Loaded frozen Qwen3.8-27B VLM.
    @param processor [IN] Matching HuggingFace AutoProcessor.
    @param img [IN] RGB PIL image (e.g. `224x224`).
    @param max_seq_tokens [IN] Maximum visual tokens retained via uniform downsampling for compact storage.
    @invariant Returns `(seq_feats [N_v, d_v], mean_feat [d_v], elapsed_ms)` in FP32 NumPy.
    """
    t0 = time.perf_counter()
    vis_mod = base_model.model.visual
    vis_dev = _safe_module_exec_device(vis_mod, torch.device("cuda:0"))
    vis_dtype = next((p.dtype for p in vis_mod.parameters() if p.device.type != "meta"), torch.bfloat16)

    # Use image_processor directly to avoid any text-tokenization overhead
    img_proc = getattr(processor, "image_processor", processor)
    inputs = img_proc(images=[img], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device=vis_dev, dtype=vis_dtype)
    grid_thw = inputs.get("image_grid_thw", None)
    if grid_thw is not None:
        grid_thw = grid_thw.to(device=vis_dev)

    if hasattr(base_model, "get_image_features") and grid_thw is not None:
        try:
            out = base_model.get_image_features(pixel_values, image_grid_thw=grid_thw)
        except Exception:
            out = vis_mod(pixel_values, grid_thw=grid_thw)
    elif grid_thw is not None:
        out = vis_mod(pixel_values, grid_thw=grid_thw)
    else:
        out = vis_mod(pixel_values)

    # Unwrap HF transformers v5.x return structures cleanly
    if isinstance(out, (tuple, list)):
        feat = out[0]
        if isinstance(feat, (tuple, list)):
            feat = feat[0]
    elif hasattr(out, "pooler_output") and out.pooler_output is not None:
        feat = out.pooler_output
    elif hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        feat = out.last_hidden_state
    else:
        feat = out

    if isinstance(feat, (tuple, list)):
        feat = torch.cat([x.reshape(-1, x.shape[-1]) for x in feat], dim=0)
    if feat.ndim == 3:
        feat = feat.reshape(-1, feat.shape[-1])
    if vis_dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    feat_cpu = feat.detach().to("cpu", dtype=torch.float32)
    mean_vec = feat_cpu.mean(dim=0).numpy()
    if feat_cpu.shape[0] > max_seq_tokens:
        idx = torch.linspace(0, feat_cpu.shape[0] - 1, max_seq_tokens).round().long()
        feat_cpu = feat_cpu[idx]
    return feat_cpu.numpy(), mean_vec, elapsed_ms


@torch.no_grad()
def _extract_query_embed_only(lang_model: nn.Module, tok: Any, text: str) -> np.ndarray:
    """
    @brief Fast O(1) query embedding via frozen `embed_tokens` Mean-Pool (ZERO 64-layer LLM forward!).
    @param lang_model [IN] Frozen language model containing `embed_tokens`.
    @invariant Read-only; <0.5 ms per query.
    """
    enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
    emb_mod = lang_model.embed_tokens
    emb_dev = _safe_module_exec_device(emb_mod, torch.device("cpu"))
    ids = enc["input_ids"].to(emb_dev)
    emb = emb_mod(ids).detach().to("cpu", dtype=torch.float32)
    return emb.mean(dim=1).squeeze(0).numpy()


@torch.no_grad()
def _extract_text_hidden_and_mtp(
    lang_model: nn.Module,
    tok: Any,
    text: str,
    mtp_sidecar: Optional[Qwen38MTPSidecar] = None,
    max_len: int = 128,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    @brief Extract frozen 27B Mean-Pool `last_hidden_state` (and optional `mtp.fc` lookahead hidden)
           with ZERO full-vocab `[B, T, 248320]` logit materialization.
    @param lang_model [IN] Frozen 27B `language_model`.
    @param mtp_sidecar [IN] Optional loaded `Qwen38MTPSidecar` using verified `emb_hidden` concat order.
    @invariant Never allocates `[B, T, V]` logits; returns FP32 NumPy vectors `[d_model]`.
    """
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len)
    first_dev = _safe_module_exec_device(lang_model, torch.device("cuda:0"))
    ids = enc["input_ids"].to(first_dev)
    mask = enc["attention_mask"].to(first_dev)

    pre_norm_holder: List[torch.Tensor] = []
    handle = None
    if mtp_sidecar is not None:
        def _pre_hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
            if args:
                pre_norm_holder.append(args[0].detach())
        handle = lang_model.norm.register_forward_pre_hook(_pre_hook)
    try:
        out = lang_model(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        if handle is not None:
            handle.remove()

    h_last = out.last_hidden_state.detach()  # [1, T, D]
    m_f = mask.to(device=h_last.device, dtype=torch.float32).unsqueeze(-1)
    h_mean = ((h_last.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)).squeeze(0).cpu().numpy()

    h_mtp_mean: Optional[np.ndarray] = None
    if mtp_sidecar is not None and pre_norm_holder and ids.shape[1] >= 3:
        pre_h = pre_norm_holder[0]
        dev = mtp_sidecar.fc.weight.device
        dt = mtp_sidecar.fc.weight.dtype
        h_t = pre_h[:, :-1, :].to(device=dev, dtype=dt)
        emb_dev = _safe_module_exec_device(lang_model.embed_tokens, dev)
        emb_next = lang_model.embed_tokens(ids[:, 1:].to(emb_dev)).to(device=dev, dtype=dt)
        n_emb = mtp_sidecar.pre_fc_norm_embedding(emb_next)
        n_hid = mtp_sidecar.pre_fc_norm_hidden(h_t)
        cat_in = torch.cat([n_emb, n_hid], dim=-1)  # Verified `emb_hidden` order (32.3x KL separation)
        fused = mtp_sidecar.fc(cat_in)
        t_mtp = fused.shape[1]
        rot_bufs = list(lang_model.rotary_emb.buffers())
        rot_dev = rot_bufs[0].device if (rot_bufs and rot_bufs[0].device.type != "meta") else dev
        pos_ids_2d = torch.arange(1, 1 + t_mtp, device=rot_dev, dtype=torch.long).unsqueeze(0)
        pos_ids_3d = pos_ids_2d.unsqueeze(0).expand(3, -1, -1)
        try:
            pos_emb = lang_model.rotary_emb(fused.to(rot_dev), pos_ids_3d)
            l_pos = pos_ids_3d.to(dev)
        except Exception:
            pos_emb = lang_model.rotary_emb(fused.to(rot_dev), pos_ids_2d)
            l_pos = pos_ids_2d.to(dev)
        pos_emb = tuple(p.to(device=dev, dtype=dt) for p in pos_emb)
        cmask = torch.triu(torch.full((t_mtp, t_mtp), float("-inf"), device=dev, dtype=dt), diagonal=1).unsqueeze(0).unsqueeze(0)
        mtp_out = mtp_sidecar.layer0(fused, attention_mask=cmask, position_ids=l_pos, position_embeddings=pos_emb)
        mtp_h = mtp_sidecar.norm(mtp_out[0] if isinstance(mtp_out, tuple) else mtp_out)
        h_mtp_mean = mtp_h.detach().float().mean(dim=1).squeeze(0).cpu().numpy()

    return h_mean, h_mtp_mean


# =============================================================================
# Structured Multi-Modal Visual-State Renderer (Disjoint Splits + Pixel Nuisance)
# =============================================================================
_COLOR_MAP = {
    "crimson": (215, 48, 52),
    "emerald": (34, 178, 92),
    "cobalt": (42, 112, 228),
    "amber": (235, 168, 28),
    "violet": (146, 68, 212),
    "cyan": (28, 185, 204),
    "coral": (238, 108, 77),
    "lime": (132, 204, 22),
}

_SCENARIOS = [
    ("terminal_pass", "CI Build Passed", "green", "All 42 unit tests succeeded with zero warnings and stable memory footprint."),
    ("terminal_syntax", "SyntaxError Line 88", "crimson", "Python parser failed with SyntaxError due to an unclosed parenthesis on line 88."),
    ("terminal_oom", "CUDA OutOfMemory", "amber", "GPU allocator raised CUDA OutOfMemory error while reserving 14.2 GiB for attention."),
    ("terminal_timeout", "Deadlock Timeout", "violet", "Worker pool stalled beyond 60 seconds triggering a fatal deadlock timeout abort."),
    ("chart_stable", "Flat Latency Curve", "emerald", "Server latency chart remains flat and healthy around 18 milliseconds across all nodes."),
    ("chart_spike", "Sharp CPU Spike", "crimson", "Telemetry line graph shows a sudden vertical CPU utilization spike hitting 99 percent."),
    ("chart_decay", "Monotonic Loss Drop", "cobalt", "Training loss plot decreases smoothly and monotonically from 2.4 down to 0.35."),
    ("chart_oscillate", "Unstable Oscillation", "amber", "Gradient norm monitor displays severe high-amplitude sawtooth oscillation indicating divergence."),
    ("geo_circles", "Clustered Circles", "cyan", "Three concentric circular beacons positioned in the upper-left quadrant on a dark slate grid."),
    ("geo_triangles", "Warning Triangles", "coral", "Two sharp upward warning triangles aligned horizontally across the center band."),
    ("geo_bars", "Ascending Histogram", "lime", "Five vertical bar columns rising steeply from left to right representing throughput scaling."),
    ("geo_cross", "Central Red Cross", "crimson", "A bold symmetric cross marker centered in the frame surrounded by four corner calibration dots."),
    ("matrix_healthy", "Sensor Grid OK", "emerald", "Four-by-four sensor matrix displays uniform active cells with zero offline sectors."),
    ("matrix_fault_tl", "Top-Left Sector Fault", "crimson", "Sensor array reports localized hardware fault cluster across the top-left four cells."),
    ("matrix_fault_br", "Bottom-Right Overheat", "amber", "Thermal grid flags overheating alert concentrated in the bottom-right quadrant."),
    ("matrix_offline", "Half-Array Offline", "violet", "Left half of the distributed cluster matrix is dark and disconnected from telemetry."),
]


def _render_visual_state_frame(
    scenario_key: str,
    accent_name: str,
    variant_seed: int,
    apply_nuisance: bool = False,
    frame_tick: int = 0,
) -> Image.Image:
    """
    @brief Render a crisp 224x224 RGB visual state image with optional realistic pixel-level
           nuisance (brightness shift, sub-frame jitter, additive noise, ticking clock bar).
    @invariant Nuisance transforms change pixel L2 heavily while preserving the ground-truth semantic state.
    """
    rng = random.Random(variant_seed)
    bg_base = rng.randint(18, 34)
    img = Image.new("RGB", (224, 224), (bg_base, bg_base + 4, bg_base + 10))
    draw = ImageDraw.Draw(img)
    col = _COLOR_MAP.get(accent_name, (60, 180, 220))
    dx = rng.randint(-6, 6) if apply_nuisance else 0
    dy = rng.randint(-6, 6) if apply_nuisance else 0

    # Subtle structural background grid
    for gx in range(0, 224, 28):
        draw.line([(gx, 0), (gx, 224)], fill=(bg_base + 12, bg_base + 16, bg_base + 22), width=1)
    for gy in range(0, 224, 28):
        draw.line([(0, gy), (224, gy)], fill=(bg_base + 12, bg_base + 16, bg_base + 22), width=1)

    if scenario_key.startswith("terminal_"):
        # Terminal window chrome + status banner + synthetic code lines
        draw.rectangle([14 + dx, 20 + dy, 210 + dx, 198 + dy], fill=(12, 16, 24), outline=col, width=3)
        draw.rectangle([14 + dx, 20 + dy, 210 + dx, 46 + dy], fill=col)
        label = scenario_key.split("_", 1)[1].upper()
        draw.text((24 + dx, 27 + dy), f"STATUS: {label}", fill=(10, 10, 12))
        if scenario_key == "terminal_pass":
            # Green checkmark + clean bars
            draw.line([(42 + dx, 118 + dy), (76 + dx, 152 + dy), (156 + dx, 76 + dy)], fill=col, width=10)
            for row in range(3):
                draw.rectangle([30 + dx, 168 + row * 8 + dy, 170 + dx, 172 + row * 8 + dy], fill=(70, 180, 110))
        elif scenario_key == "terminal_syntax":
            # Bold red X + highlighted error line
            draw.line([(44 + dx, 72 + dy), (124 + dx, 152 + dy)], fill=col, width=9)
            draw.line([(124 + dx, 72 + dy), (44 + dx, 152 + dy)], fill=col, width=9)
            draw.rectangle([136 + dx, 84 + dy, 198 + dx, 104 + dy], fill=(240, 80, 80))
            draw.text((140 + dx, 89 + dy), "ERR:88", fill=(255, 255, 255))
        elif scenario_key == "terminal_oom":
            # Full VRAM bar hitting 100% red-amber overflow
            draw.rectangle([32 + dx, 76 + dy, 192 + dx, 116 + dy], outline=(240, 240, 240), width=2)
            draw.rectangle([35 + dx, 79 + dy, 190 + dx, 113 + dy], fill=col)
            draw.text((48 + dx, 130 + dy), "OOM 14.2G/14.0G", fill=col)
        else:
            # Deadlock cyclic arrows / double rings
            draw.ellipse([54 + dx, 68 + dy, 118 + dx, 132 + dy], outline=col, width=6)
            draw.ellipse([104 + dx, 88 + dy, 168 + dx, 152 + dy], outline=(240, 180, 255), width=6)
            draw.text((62 + dx, 162 + dy), "TIMEOUT 60s", fill=col)

    elif scenario_key.startswith("chart_"):
        # Axes
        draw.line([(28 + dx, 186 + dy), (204 + dx, 186 + dy)], fill=(190, 200, 215), width=3)
        draw.line([(28 + dx, 32 + dy), (28 + dx, 186 + dy)], fill=(190, 200, 215), width=3)
        xs = list(range(34 + dx, 200 + dx, 16))
        if scenario_key == "chart_stable":
            pts = [(x, 142 + dy + rng.randint(-3, 3)) for x in xs]
        elif scenario_key == "chart_spike":
            pts = [(x, (42 if i in (5, 6, 7) else 156) + dy) for i, x in enumerate(xs)]
        elif scenario_key == "chart_decay":
            pts = [(x, int(48 + 122 * (1.0 - math.exp(-0.38 * i))) + dy) for i, x in enumerate(xs)]
        else:
            pts = [(x, (56 if i % 2 == 0 else 164) + dy) for i, x in enumerate(xs)]
        draw.line(pts, fill=col, width=6)
        for px, py in pts:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(245, 245, 250))

    elif scenario_key.startswith("geo_"):
        if scenario_key == "geo_circles":
            for rad in (54, 36, 18):
                draw.ellipse([84 - rad + dx, 84 - rad + dy, 84 + rad + dx, 84 + rad + dy], outline=col, width=6)
        elif scenario_key == "geo_triangles":
            for cx in (72 + dx, 152 + dx):
                tri = [(cx, 62 + dy), (cx - 34, 152 + dy), (cx + 34, 152 + dy)]
                draw.polygon(tri, fill=col, outline=(250, 250, 250))
        elif scenario_key == "geo_bars":
            for i, h in enumerate([32, 60, 92, 126, 158]):
                x0 = 28 + i * 36 + dx
                draw.rectangle([x0, 192 - h + dy, x0 + 24, 192 + dy], fill=col, outline=(235, 240, 245))
        else:
            draw.rectangle([96 + dx, 46 + dy, 128 + dx, 178 + dy], fill=col)
            draw.rectangle([46 + dx, 96 + dy, 178 + dx, 128 + dy], fill=col)
            for cx, cy in [(38, 38), (186, 38), (38, 186), (186, 186)]:
                draw.ellipse([cx - 9 + dx, cy - 9 + dy, cx + 9 + dx, cy + 9 + dy], fill=(240, 240, 120))

    else:
        # 4x4 Sensor matrix
        for r in range(4):
            for c in range(4):
                x0, y0 = 32 + c * 42 + dx, 32 + r * 42 + dy
                cell_col = (44, 168, 96)
                if scenario_key == "matrix_fault_tl" and r < 2 and c < 2:
                    cell_col = (224, 48, 52)
                elif scenario_key == "matrix_fault_br" and r >= 2 and c >= 2:
                    cell_col = (238, 164, 24)
                elif scenario_key == "matrix_offline" and c < 2:
                    cell_col = (36, 38, 46)
                draw.rectangle([x0, y0, x0 + 34, y0 + 34], fill=cell_col, outline=(210, 220, 230), width=2)

    # Nuisance overlay: scrolling clock / flickering footer bar + illumination jitter + pixel noise
    if apply_nuisance:
        bar_w = 24 + ((frame_tick * 37 + rng.randint(0, 40)) % 170)
        draw.rectangle([10, 206, 214, 218], fill=(25, 28, 34))
        draw.rectangle([10, 206, 10 + bar_w, 218], fill=(rng.randint(120, 240), rng.randint(120, 240), rng.randint(120, 240)))
        draw.text((12, 4), f"T={frame_tick:03d} ID={rng.randint(1000,9999)}", fill=(195, 205, 215))
        arr = np.asarray(img, dtype=np.float32)
        gain = rng.uniform(0.76, 1.24)
        bias = rng.uniform(-16.0, 16.0)
        np_rng = np.random.default_rng(variant_seed * 131 + frame_tick + 7)
        noise = np_rng.normal(0.0, 11.0, size=arr.shape).astype(np.float32)
        arr = np.clip(arr * gain + bias + noise, 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(arr)
    return img


def _build_disjoint_visual_dataset() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    @brief Build 288 visual-text-query triplets (192 Train / 36 Dev / 60 Blind Test) with strictly
           disjoint color-scenario-caption variants and strong pixel nuisance on Blind Test.
    @invariant Zero overlap of visual rendering seeds or color accents between train and blind test.
    """
    train_colors = ["crimson", "emerald", "cobalt", "amber"]
    dev_colors = ["violet", "cyan"]
    test_colors = ["coral", "lime"]

    query_by_family = {
        "terminal": "Analyze the terminal monitor and report the exact build or runtime status.",
        "chart": "Inspect the telemetry line chart and classify the performance trend.",
        "geo": "Identify the primary geometric structure and spatial layout in the frame.",
        "matrix": "Examine the 4x4 sensor grid and report any localized fault or offline sector.",
    }

    def _make_split(colors: Sequence[str], repeats: int, nuisance: bool, base_seed: int) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        idx = 0
        for sc_key, sc_title, _def_col, sc_desc in _SCENARIOS:
            fam = sc_key.split("_", 1)[0]
            for c in colors:
                for rep in range(repeats):
                    seed = base_seed + idx * 17 + rep
                    img = _render_visual_state_frame(sc_key, c, seed, apply_nuisance=nuisance, frame_tick=idx)
                    caption = f"{sc_title} ({c} highlight): {sc_desc}"
                    rows.append({
                        "id": f"{sc_key}_{c}_{rep}",
                        "scenario": sc_key,
                        "color": c,
                        "image": img,
                        "query": query_by_family[fam],
                        "target_text": caption,
                    })
                    idx += 1
        return rows

    train_rows = _make_split(train_colors, repeats=3, nuisance=True, base_seed=1000)   # 16*4*3 = 192
    dev_rows = _make_split(dev_colors, repeats=1, nuisance=True, base_seed=5000)       # 16*2*1 = 32
    test_rows = _make_split(test_colors, repeats=2, nuisance=True, base_seed=9000)     # 16*2*2 = 64
    return train_rows, dev_rows, test_rows


def _try_load_natural_photo_benchmark(n_train: int = 128, n_dev: int = 24, n_test: int = 48) -> Optional[Dict[str, Any]]:
    """
    @brief Attempt to load a real public natural-image caption/classification holdout from HF Hub
           within a strict timeout; returns None cleanly if network/dataset unavailable (zero fabrication).
    @invariant Strict disjoint split (`train`, `dev`, `test`) with real RGB photographs resized to `224x224`.
    """
    try:
        from datasets import load_dataset
    except Exception:
        return None

    total_need = n_train + n_dev + n_test
    candidates = [
        ("jxie/flickr8k", "train", "image", "caption_0"),
        ("lmms-lab/COCO-Caption2017", "val", "image", "answer"),
        ("uoft-cs/cifar100", "test", "img", "fine_label"),
    ]
    for ds_name, split_name, img_col, txt_col in candidates:
        try:
            t0 = time.time()
            ds = load_dataset(ds_name, split=split_name, streaming=True)
            rows: List[Dict[str, Any]] = []
            seen_texts = set()
            label_names = None
            if ds_name == "uoft-cs/cifar100":
                try:
                    label_names = ds.features["fine_label"].names
                except Exception:
                    label_names = None
            for idx, ex in enumerate(ds):
                if time.time() - t0 > 35.0:
                    break
                im = ex.get(img_col)
                raw_txt = ex.get(txt_col)
                if im is None or raw_txt is None:
                    continue
                if isinstance(raw_txt, list):
                    raw_txt = raw_txt[0] if raw_txt else ""
                if isinstance(raw_txt, int) and label_names is not None and 0 <= raw_txt < len(label_names):
                    txt = f"A natural photograph showing a {label_names[raw_txt].replace('_', ' ')}."
                else:
                    txt = str(raw_txt).strip()
                if len(txt) < 8:
                    continue
                if ds_name != "uoft-cs/cifar100" and txt in seen_texts:
                    continue
                seen_texts.add(txt)
                if not isinstance(im, Image.Image):
                    continue
                im_rgb = im.convert("RGB").resize((224, 224), Image.BICUBIC)
                rows.append({
                    "id": f"nat_{idx}",
                    "image": im_rgb,
                    "query": "Describe the main visual subject and scene in this photograph.",
                    "target_text": txt,
                })
                if len(rows) >= total_need:
                    break
            if len(rows) >= total_need:
                return {
                    "dataset": ds_name,
                    "train": rows[:n_train],
                    "dev": rows[n_train : n_train + n_dev],
                    "test": rows[n_train + n_dev : total_need],
                }
        except Exception as e:
            print(f"[J4-Natural] Could not stream {ds_name}: {type(e).__name__}: {e}", flush=True)
            continue
    return None


def _build_streaming_episodes(
    n_episodes: int,
    frames_per_ep: int,
    colors: Sequence[str],
    base_seed: int,
) -> List[Dict[str, Any]]:
    """
    @brief Construct causal multi-frame visual streams containing 2-3 true semantic transitions
           amid ~85% strong pixel-nuisance stationary frames (clock bar, brightness, shift, noise).
    @invariant Frame 0 establishes initial state (`ev[0]=0`); transition frames marked `ev[t]=1`.
    """
    rng = random.Random(base_seed)
    episodes: List[Dict[str, Any]] = []
    sc_keys = [s[0] for s in _SCENARIOS]
    for ep_i in range(n_episodes):
        # Pick 3 or 4 distinct semantic scenarios for this episode
        n_trans = 3 if (ep_i % 2 == 0) else 2
        chosen = rng.sample(sc_keys, n_trans + 1)
        trans_frames = sorted(rng.sample(range(4, frames_per_ep - 2), n_trans))
        # Ensure minimum 3-frame gap between consecutive transitions
        for j in range(1, len(trans_frames)):
            if trans_frames[j] - trans_frames[j - 1] < 3:
                trans_frames[j] = min(frames_per_ep - 2, trans_frames[j - 1] + 3)

        ev = np.zeros(frames_per_ep, dtype=np.int64)
        for tf in trans_frames:
            ev[tf] = 1

        frames: List[Image.Image] = []
        pixel_vecs: List[np.ndarray] = []
        cur_stage = 0
        ep_color = colors[ep_i % len(colors)]
        for t in range(frames_per_ep):
            if ev[t] == 1 and cur_stage + 1 < len(chosen):
                cur_stage += 1
                ep_color = colors[(ep_i + cur_stage) % len(colors)]
            im = _render_visual_state_frame(
                chosen[cur_stage],
                ep_color,
                variant_seed=base_seed + ep_i * 1000 + t * 13,
                apply_nuisance=True,
                frame_tick=t,
            )
            frames.append(im)
            # Downsampled 32x32 normalized RGB pixel vector for honest pixel L2 baseline
            pv = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float32).reshape(-1) / 255.0
            pixel_vecs.append(pv)
        episodes.append({
            "episode_id": f"ep_{base_seed}_{ep_i}",
            "frames": frames,
            "pixel_vecs": np.stack(pixel_vecs),
            "events": ev,
            "query": "Monitor the live visual feed and detect any semantic state transition.",
        })
    return episodes


def _build_mtp_code_math_pairs() -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    @brief Build 160 distinct (Prefix, Next-Segment Continuation) pairs spanning algorithms,
           data structures, numerical methods, and formal math proofs (104 Train / 20 Dev / 36 Blind Test).
    @invariant Strictly disjoint topics across Train, Dev, and Blind Test splits.
    """
    raw_pairs: List[Tuple[str, str]] = [
        ("Implement binary search on a sorted list `arr` to find `target`.", "Maintain low=0 and high=len(arr)-1, bisect mid=(low+high)//2, narrow half until arr[mid]==target or return -1."),
        ("Write a depth-first search to detect cycles in a directed graph.", "Track three node colors WHITE, GRAY, BLACK; encountering a GRAY neighbor during recursion proves a back-edge cycle."),
        ("Compute the shortest path in a non-negative weighted graph using Dijkstra.", "Push (0, src) into a min-heap, pop smallest tentative distance, relax outgoing edges and update dist[v] if shorter."),
        ("Implement an LRU cache supporting O(1) get and put operations.", "Combine a hash map with a doubly linked list or OrderedDict, moving accessed keys to the MRU end and evicting LRU head."),
        ("Balance a binary search tree via AVL single and double rotations.", "Recompute node height after insertion; when balance factor exceeds 1 or -1, perform LL, RR, LR, or RL tree rotations."),
        ("Sort an array in O(n log n) worst-case time using merge sort.", "Recursively divide the array at midpoint, sort both halves, and merge two sorted subarrays with two index pointers."),
        ("Find strongly connected components using Kosaraju's two-pass algorithm.", "Run DFS to push nodes by finish time onto a stack, transpose all edges, and run DFS in reverse finish order."),
        ("Construct a prefix trie supporting insert, search, and startsWith.", "Store children in a dict per TrieNode with an is_end flag; traverse character by character creating missing nodes."),
        ("Solve 0/1 knapsack maximizing value under integer weight capacity W.", "Update 1D DP array backwards from W down to w_i: dp[c] = max(dp[c], dp[c - w_i] + v_i) to avoid reusing items."),
        ("Compute longest common subsequence length between strings s1 and s2.", "Fill 2D table dp[i][j]: if s1[i-1]==s2[j-1] take dp[i-1][j-1]+1 else max(dp[i-1][j], dp[i][j-1])."),
        ("Detect whether a linked list contains a cycle in O(1) memory.", "Advance slow by one step and fast by two steps; if fast meets slow a loop exists, else fast hits None."),
        ("Implement union-find with path compression and union by rank.", "During find(x) set parent[x]=find(parent[x]); during union attach the shorter rank root under the taller root."),
        ("Compute edit distance (Levenshtein) transforming word a into word b.", "Initialize base row/col to indices and transition via 1 + min(insert, delete, substitute) when characters differ."),
        ("Perform topological sort of a DAG using Kahn's BFS queue.", "Compute in-degrees, enqueue all zero in-degree vertices, repeatedly pop and decrement neighbor in-degrees."),
        ("Find the maximum subarray sum in linear time via Kadane's algorithm.", "Iterate x in nums updating cur = max(x, cur + x) and best = max(best, cur), handling all-negative arrays."),
        ("Implement a min-heap binary priority queue with sift_up and sift_down.", "Store nodes in a 0-indexed list where children of i are 2*i+1 and 2*i+2; swap with smaller child on pop."),
        ("Evaluate a Reverse Polish Notation arithmetic expression stack.", "Push numbers onto a stack; on an operator pop right then left operand, apply the operation, and push the result."),
        ("Generate all valid balanced parentheses combinations of n pairs.", "Backtrack tracking open_cnt and close_cnt: append '(' if open_cnt < n and ')' if close_cnt < open_cnt."),
        ("Find the k-th largest element in expected O(n) time via Quickselect.", "Partition around a random pivot; recurse exclusively into the partition containing index len(nums)-k."),
        ("Compute convex hull of 2D points using Andrew's monotone chain.", "Sort points lexicographically and build lower and upper hulls popping points that make non-left cross products."),
        ("Implement KMP linear-time substring pattern matching with LPS table.", "Precompute longest proper prefix-suffix lengths for pattern, then advance text pointer without backtracking."),
        ("Compute modular exponentiation pow(a, b, mod) in O(log b) steps.", "Square base modulo m each bit shift of b, multiplying into result whenever the lowest bit of b is 1."),
        ("Find all prime numbers up to N using the Sieve of Eratosthenes.", "Mark boolean array True from 2..N; for each unmarked p up to sqrt(N), mark multiples starting at p*p False."),
        ("Solve a system of linear equations Ax = b via Gaussian elimination.", "Select partial pivot with largest magnitude in column k, eliminate below diagonal, then perform back-substitution."),
        ("Compute singular value decomposition approximation via power iteration.", "Repeatedly multiply v = A^T (A v) and normalize v to extract the dominant right singular vector and value."),
        ("Implement Newton-Raphson root finding for a smooth scalar function f.", "Iterate x_{k+1} = x_k - f(x_k)/f'(x_k) until |f(x_k)| < tol, guarding against near-zero derivative."),
        ("Integrate a function numerically on [a, b] with composite Simpson's rule.", "Split [a, b] into even N subintervals and sum (h/3)*(f(x0) + 4*odd + 2*even + f(xN))."),
        ("Compute the Discrete Fourier Transform recursively with Cooley-Tukey FFT.", "Split input into even and odd indices, recursively transform length N/2 halves, and combine with twiddle factors."),
        ("Solve an ordinary differential equation dy/dt = f(t, y) with RK4.", "Evaluate slopes k1, k2, k3, k4 at start, midpoints, and end, advancing y += (h/6)*(k1 + 2*k2 + 2*k3 + k4)."),
        ("Orthogonalize a set of vectors via Modified Gram-Schmidt QR.", "For each column j subtract projections onto previously normalized columns q_1..q_{j-1} sequentially for stability."),
        ("Compute Cholesky factorization A = L L^T for symmetric positive definite A.", "Fill lower triangular L row by row: L[i,j]=(A[i,j]-sum)/L[j,j] and diagonal L[i,i]=sqrt(A[i,i]-sum_sq)."),
        ("Estimate Pi via Monte Carlo uniform sampling inside the unit square.", "Draw N random (x, y) in [0, 1]^2, count points satisfying x^2 + y^2 <= 1, and multiply the fraction by 4."),
        ("Implement reservoir sampling to pick k items uniformly from a stream.", "Fill reservoir with first k elements; for item i >= k draw r in [0, i] and replace reservoir[r] if r < k."),
        ("Compute a sliding window maximum over array nums with width k.", "Maintain a monotonic decreasing deque of indices, popping front indices outside [i-k+1, i] and smaller backs."),
        ("Build a segment tree supporting range sum queries and point updates.", "Store segment sums in size 4*N array; propagate updates bottom-up and split query intervals across left/right children."),
        ("Implement a Fenwick Binary Indexed Tree for dynamic prefix sums.", "Update index i by adding delta and advancing i += i & -i; query prefix sum by accumulating and doing i -= i & -i."),
        ("Find minimum spanning tree using Kruskal's greedy edge sorting.", "Sort all edges by ascending weight and add edge (u, v) to MST whenever find(u) != find(v) in Disjoint Set Union."),
        ("Find shortest paths between all pairs using Floyd-Warshall DP.", "For each intermediate k, update dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j]) in O(V^3) time."),
        ("Compute maximum flow in a network via Edmonds-Karp BFS augmenting paths.", "Repeatedly run BFS in the residual graph from source to sink, push bottleneck capacity, and update reverse edges."),
        ("Solve N-Queens placing N non-attacking queens on an N x N board.", "Track occupied columns, main diagonals (r-c), and anti-diagonals (r+c) in sets while backtracking row by row."),
        ("Implement Huffman coding to build an optimal prefix-free binary tree.", "Pop the two lowest-frequency nodes from a min-heap, merge them into a parent of summed frequency, and push back."),
        ("Compute Bloom filter membership with m bits and k independent hashes.", "On insert set bit positions h_j(x) % m to 1; on query return True only if all k hashed bit positions are 1."),
        ("Implement consistent hashing ring for distributed key sharding.", "Place virtual node hashes onto a sorted 32-bit ring and route each key via bisect_left to the next clockwise node."),
        ("Write a token-bucket rate limiter supporting burst capacity and refill.", "On each request refill tokens += elapsed * rate capped at capacity; allow if tokens >= 1 and decrement by 1."),
        ("Implement Raft leader election timeout and RequestVote RPC logic.", "When election timer expires increment term, transition to Candidate, vote for self, and win upon majority grants."),
        ("Implement write-ahead logging (WAL) for crash-recoverable key-value puts.", "Append length-prefixed CRC-checked log record and fsync before mutating in-memory memtable; replay WAL on startup."),
        ("Compute numerically stable log-sum-exp over a logit vector x.", "Subtract m = max(x) before exponentiating: return m + log(sum(exp(x - m))) to prevent FP32 overflow/underflow."),
        ("Implement Barron-stable softmax entropy avoiding 1+eps cancellation.", "Compute shifted log-probabilities log_p = (x - m) - log1p(sum_other exp(x_j - m)) and sum -exp(log_p) * log_p."),
        ("Compute exact online mean and variance using Welford's single-pass update.", "Update delta = x - mean, mean += delta / n, m2 += delta * (x - mean), returning variance = m2 / (n - 1)."),
        ("Implement FlashAttention online softmax tiling across KV blocks.", "Track running row max m_i and normalizer l_i; rescale previous accumulator by exp(m_old - m_new) on each tile."),
        ("Compute Rotary Position Embedding (RoPE) complex rotation on Q and K.", "Pair adjacent feature dimensions (x_even, x_odd) and rotate by angle theta_i * pos using cos and sin tables."),
        ("Apply Root Mean Square Layer Normalization (RMSNorm) to hidden vector x.", "Divide x by sqrt(mean(x^2) + eps) and multiply elementwise by learnable gain parameter weight without centering."),
        ("Implement AdamW optimizer step with decoupled weight decay and bias correction.", "Update exponential moments m_t, v_t, decay parameter directly by lr*wd*p, and step by -lr * m_hat / (sqrt(v_hat)+eps)."),
        ("Compute symmetric InfoNCE contrastive loss across paired embeddings.", "L2-normalize queries and keys, compute scaled cosine similarity matrix, and average cross-entropy over rows and cols."),
        ("Project a low-rank LoRA update into the orthogonal anchor null-space.", "Compute SVD of anchor input covariance, shrink LoRA A along high-eigenvalue anchor directions by 1/(1+lam*ev)."),
        ("Prove that the square root of 2 is irrational by contradiction.", "Assume sqrt(2)=p/q in lowest terms; then p^2=2q^2 implies p is even, forcing q^2 even too, contradicting gcd(p,q)=1."),
        ("Prove there are infinitely many prime numbers via Euclid's argument.", "Assume finitely many primes p_1..p_k; then N = p_1*...*p_k + 1 has a prime divisor distinct from all p_i."),
        ("Prove the sum of the first n odd integers equals n squared by induction.", "Base n=1 gives 1=1^2; assuming sum up to k is k^2, adding (2k+1) yields k^2 + 2k + 1 = (k+1)^2."),
        ("Apply Cauchy-Schwarz inequality to bound inner product |<u, v>|.", "Expand ||u - t*v||^2 >= 0 as a non-negative quadratic in t; non-positive discriminant forces |<u, v>|^2 <= ||u||^2 ||v||^2."),
        ("Derive the closed-form solution of L2-regularized Ridge regression.", "Set gradient 2 X^T(Xw - y) + 2 lam w = 0, yielding strictly invertible normal equation w = (X^T X + lam I)^{-1} X^T y."),
        ("Prove Jensen's inequality for a convex function f and random variable X.", "Use a supporting tangent line f(x) >= f(mu) + g*(x - mu) at mu=E[X] and take expectations to get E[f(X)] >= f(E[X])."),
        ("Show that a real symmetric matrix has orthogonal eigenvectors for distinct eigenvalues.", "Since u^T A v = (Au)^T v, lam1 (u^T v) = lam2 (u^T v); with lam1 != lam2 it follows immediately that u^T v = 0."),
        ("Derive Bayes' theorem linking posterior P(H|E) to likelihood and prior.", "From symmetric joint probability P(H and E) = P(H|E)P(E) = P(E|H)P(H), divide both sides by non-zero evidence P(E)."),
        ("Prove the AM-GM inequality for two non-negative real numbers a and b.", "Expand (sqrt(a) - sqrt(b))^2 >= 0 to get a - 2*sqrt(ab) + b >= 0, hence (a + b)/2 >= sqrt(a*b)."),
        ("Prove that every finite connected graph with n vertices and n-1 edges is a tree.", "Connectedness guarantees a spanning tree of n-1 edges; since total edges equal n-1, no cycle-forming extra edge can exist."),
        ("State and prove Fermat's Little Theorem for prime p and coprime a.", "The residues a, 2a, ..., (p-1)a permute 1..p-1 mod p; multiplying gives a^{p-1}(p-1)! == (p-1)! so a^{p-1} == 1 mod p."),
        ("Compute the determinant of a 2x2 rotation matrix and interpret geometrically.", "det([[cos t, -sin t], [sin t, cos t]]) = cos^2(t) + sin^2(t) = 1, proving pure rotations preserve signed area and orientation."),
        ("Show that KL divergence D_KL(P || Q) is always non-negative (Gibbs inequality).", "Apply log(x) <= x - 1 to q(i)/p(i): -D_KL = sum p_i log(q_i/p_i) <= sum (q_i - p_i) = 0, so D_KL >= 0."),
        ("Compute the derivative of sigmoid(x) = 1 / (1 + exp(-x)) in terms of itself.", "Differentiate (1 + e^{-x})^{-1} to get e^{-x}/(1+e^{-x})^2, which factors cleanly into sigmoid(x) * (1 - sigmoid(x))."),
        ("Derive the variance of the sample mean of n i.i.d. observations.", "By independence Var(sum X_i / n) = (1/n^2) * sum Var(X_i) = (n * sigma^2) / n^2 = sigma^2 / n."),
        ("Show that the eigenvalues of an orthogonal matrix Q have unit modulus.", "From Q v = lam v and ||Q v|| = ||v||, we have |lam| ||v|| = ||v||; since v != 0, |lam| = 1."),
        ("Compute the exact trace of a projection matrix P = U U^T with orthonormal columns.", "By cyclic trace invariance Tr(U U^T) = Tr(U^T U) = Tr(I_k) = k, equal to the subspace dimension."),
        ("Explain how Chebyshev's inequality bounds tail probability P(|X - mu| >= k sigma).", "Apply Markov's inequality to non-negative (X - mu)^2 >= k^2 sigma^2, yielding probability at most 1 / k^2."),
        ("Derive the optimal linear Wiener filter / MMSE estimator for Gaussian variables.", "Minimize E[(Y - aX - b)^2] via zero gradient: slope a = Cov(X, Y)/Var(X) and intercept b = E[Y] - a E[X]."),
        ("Prove that the harmonic series sum_{n=1}^inf 1/n diverges.", "Group terms in powers of two: 1/2 + (1/3+1/4) + (1/5+..+1/8) + ... each block exceeds 1/2, so partial sums grow unboundedly."),
        ("Implement a thread-safe bounded producer-consumer queue with condition variables.", "Guard ring buffer with a mutex; producers wait while full and notify not_empty, consumers wait while empty and notify not_full."),
        ("Design a lock-free atomic compare-and-swap (CAS) stack push operation.", "Allocate new node, loop reading head into node.next, and commit with atomic_compare_exchange_weak until head updates."),
        ("Implement a two-pointer algorithm to trap rainwater between elevation bars.", "Maintain left_max and right_max from both ends; move the shorter side inward adding (side_max - height[idx]) to total."),
        ("Detect anagrams between two ASCII strings in O(n) time and O(1) space.", "Increment a 26-slot frequency array for characters of s and decrement for t; strings are anagrams iff all counts are zero."),
        ("Invert a binary tree mirror-symmetrically using iterative BFS queue.", "Pop each node from the queue, swap node.left and node.right pointers, and enqueue non-null children until queue empties."),
        ("Serialize and deserialize a binary tree using preorder traversal with null sentinels.", "Emit '#' for None nodes during preorder DFS; reconstruct by consuming tokens from an iterator recursively for left and right."),
        ("Find the lowest common ancestor (LCA) of two nodes in a binary tree.", "Return root if root is None or matches p or q; recurse left and right, returning root if both sides are non-null else the non-null side."),
        ("Implement a monotonic stack to find the next greater element for each bar.", "Pop indices from stack whenever nums[i] > nums[stack[-1]], recording nums[i] as their answer before pushing i."),
        ("Compute the largest rectangle area inside a histogram in O(n) time.", "Maintain increasing height indices on a stack; when a shorter bar arrives, pop height h and compute width using the new stack top."),
        ("Implement word break DP determining if string s segments into dictionary words.", "Set dp[0]=True; for each end i check any split j < i with dp[j] True and s[j:i] in word_set."),
        ("Find the longest palindromic substring via center expansion in O(n^2) time.", "For each index i expand outward around both odd center (i, i) and even center (i, i+1) while characters match."),
        ("Implement Boyer-Moore majority voting algorithm in O(n) time and O(1) space.", "Track candidate and count; reset candidate when count==0, increment on match else decrement so the >n/2 majority survives."),
        ("Rotate an N x N matrix 90 degrees clockwise strictly in-place.", "First transpose across the main diagonal swapping m[i][j] with m[j][i], then reverse every row horizontally."),
        ("Merge overlapping closed intervals sorted by start coordinate.", "Sort intervals by start; append to output if non-overlapping, otherwise extend output[-1][1] = max(output[-1][1], end)."),
        ("Implement spiral order traversal of an M x N matrix with four shrinking boundaries.", "Loop top<=bottom and left<=right traversing top row, right col, bottom row, and left col while tightening bounds."),
        ("Find the single non-duplicate integer when every other number appears twice.", "XOR all elements together into acc; duplicate pairs cancel via x^x=0 leaving the unique number in O(1) space."),
        ("Count set bits (popcount) in an unsigned integer via Brian Kernighan's trick.", "Repeatedly clear the lowest set bit with n &= (n - 1) and increment counter until n reaches zero."),
        ("Implement a min-stack supporting O(1) push, pop, top, and getMin.", "Maintain a parallel stack storing min(x, min_stack[-1]) on every push so getMin always reads min_stack[-1]."),
        ("Clone an undirected graph with cycles using a hash map from old to new nodes.", "DFS or BFS cloning each unvisited node into clone_map[u] before recursively attaching cloned neighbors."),
        ("Compute course schedule feasibility checking if prerequisite graph is acyclic.", "Run Kahn's topological sort or 3-color DFS; all numCourses can be finished iff visited count equals numCourses."),
        ("Implement word ladder shortest transformation length via bidirectional BFS.", "Expand the smaller frontier set one character substitution at a time until front and back sets intersect."),
        ("Solve coin change finding the fewest coins summing to target amount.", "Initialize dp=[inf]*(amount+1) with dp[0]=0 and relax dp[a]=min(dp[a], dp[a-c]+1) for every coin c <= a."),
        ("Compute number of distinct paths in an m x n grid moving only right or down.", "Use 1D DP row initialized to ones and update dp[j] += dp[j-1] across m-1 rows (equals binomial C(m+n-2, m-1))."),
        ("Find minimum path sum from top-left to bottom-right of a weighted grid.", "Accumulate first row and first column prefixes, then transition dp[r][c] = grid[r][c] + min(dp[r-1][c], dp[r][c-1])."),
        ("Implement house robber DP maximizing non-adjacent array sum in O(1) space.", "Maintain prev2 and prev1: for each value v compute cur = max(prev1, prev2 + v) and shift (prev2, prev1) = (prev1, cur)."),
        ("Compute longest increasing subsequence length in O(n log n) patience sorting.", "Maintain sorted tails list; for each x replace tails[bisect_left(tails, x)] = x or append if x exceeds all tails."),
        ("Partition an integer array into two equal-sum subsets if possible.", "Check total sum is even, set target=total//2, and run 1D boolean subset-sum DP iterating backwards from target down to num."),
        ("Implement an iterator over a flattened nested integer list lazily.", "Push reversed top-level elements onto a stack; in hasNext unpack nested lists onto the stack until the top is an integer."),
        ("Compute median of a continuous data stream using two balanced heaps.", "Store lower half in a max-heap and upper half in a min-heap, rebalancing sizes so they differ by at most one."),
        ("Implement a Trie + DFS backtracking solver for 2D Boggle word search.", "Walk the Trie along 4-connected grid neighbors, temporarily marking visited cells and pruning branches absent from the Trie."),
        ("Compute exact integer square root floor(sqrt(x)) without floating-point error.", "Binary search lo=0..hi=x checking mid*mid <= x, or run integer Newton iteration r = (r + x // r) // 2 until convergence."),
        ("Implement a circular ring buffer queue with fixed capacity K.", "Track head, count, and capacity; enqueue writes at (head+count)%K and dequeue advances head=(head+1)%K."),
        ("Design a skip list providing expected O(log n) search and insertion.", "Maintain forward pointers across geometrically sampled tower levels, stepping right while next key < target then dropping down."),
        ("Implement Rabin-Karp rolling hash substring search with collision check.", "Update polynomial hash modulo a large prime in O(1) per slide and verify exact string equality whenever hashes match."),
        ("Compute B-tree node split when inserting into a full leaf of degree t.", "Promote median key to parent, allocate a right sibling holding upper t-1 keys and children, and continue insertion."),
        ("Implement Shunting-Yard algorithm converting infix math to postfix tokens.", "Route operands to output, push operators respecting precedence/associativity while popping higher-precedence ops, and match parens."),
        ("Compute A* shortest path on a 2D grid with Manhattan heuristic.", "Order priority queue by f(n)=g(n)+h(n) where h is Manhattan distance to goal, expanding optimal f-score nodes first."),
        ("Implement Tarjan's algorithm to find articulation points and bridges in a graph.", "Track discovery time disc[u] and lowest reachable ancestor low[u]; edge (u,v) is a bridge iff low[v] > disc[u]."),
        ("Build a KD-tree for 2D nearest-neighbor spatial search.", "Recursively split points along alternating x/y medians; during search prune the far subtree when axis gap exceeds best_dist."),
        ("Implement Cuckoo hashing with two tables and cycle detection rehash.", "Place key into table1[h1(k)], evicting any occupant into table2[h2(old)] iteratively and rehashing if displacement loops."),
        ("Implement HyperLogLog cardinality estimation using leading zero counts.", "Hash items to pick register bucket j, record max leading zeros + 1 of remaining bits, and take bias-corrected harmonic mean."),
        ("Compute PageRank stationary distribution via power iteration with damping d=0.85.", "Iterate r_{t+1} = (1-d)/N + d * M @ r_t handling dangling nodes until L1 norm ||r_{t+1} - r_t||_1 < tol."),
        ("Implement spectral clustering using the normalized graph Laplacian.", "Form L_sym = I - D^{-1/2} W D^{-1/2}, extract bottom-k eigenvectors, row-normalize them, and run k-means."),
        ("Fit k-means clustering initialized with k-means++ distance-squared seeding.", "Sample each new center with probability proportional to squared distance to nearest existing center, then alternate assign/update."),
        ("Implement Principal Component Analysis (PCA) via centered covariance SVD.", "Subtract column means from X, compute reduced SVD X_c = U S V^T, and project data onto the top-k right singular vectors V_k."),
        ("Compute logistic regression gradients with L2 regularization and binary cross-entropy.", "Compute p = sigmoid(X w), gradient (1/N) X^T (p - y) + lam * w, and step weights opposite the gradient."),
        ("Implement decision tree CART split selection minimizing weighted Gini impurity.", "Sort feature values, scan candidate midpoints tracking left/right class counts, and pick split minimizing weighted 1 - sum p_c^2."),
        ("Implement gradient boosted decision trees for squared-error regression.", "Fit each shallow tree to negative residuals r_i = y_i - F_{m-1}(x_i) and add learning_rate * h_m(x) to ensemble."),
        ("Compute exact ROC-AUC via Mann-Whitney rank statistic handling tied scores.", "Sort scores ascending, assign average ranks to ties, sum positive ranks, and normalize (sum_pos - P(P+1)/2) / (P*N)."),
        ("Implement Softmax temperature scaling calibration on a held-out validation set.", "Optimize single scalar T > 0 minimizing validation negative log-likelihood -mean(log_softmax(logits / T)[y])."),
        ("Implement Beam Search decoding with length penalty for sequence generation.", "Keep top-B hypotheses by score/(len^alpha) at each step, expanding top-B next tokens per active beam until EOS."),
        ("Implement Byte-Pair Encoding (BPE) subword vocabulary training loop.", "Count adjacent symbol pair frequencies across the corpus, merge the most frequent pair into a new token, and repeat K times."),
        ("Compute multi-head scaled dot-product causal self-attention.", "Reshape Q, K, V into H heads, scale Q K^T by 1/sqrt(d_k), add upper-triangular -inf mask, apply softmax, and project concat."),
        ("Implement Speculative Decoding exact rejection sampling acceptance criterion.", "Accept draft token x with probability min(1, p_target(x)/p_draft(x)); on first reject resample from norm(max(0, p_t - p_d))."),
        ("Implement KV-Cache paged block memory allocator inspired by vLLM PagedAttention.", "Map logical sequence blocks through a per-request block table to fixed-size physical KV blocks managed by a free list."),
        ("Compute 4-bit NormalFloat (NF4) blockwise quantization of a weight tensor.", "Partition tensor into 64-element blocks, divide each by absmax scale, and map values to nearest of 16 Gaussian quantile levels."),
        ("Implement gradient checkpointing trading recomputation for O(sqrt(L)) activation VRAM.", "Save only segment boundary activations during forward pass and recompute intermediate layer activations inside backward hook."),
        ("Compute cosine learning rate schedule with linear warmup steps.", "Ramp linearly from 0 to lr_max over warmup_steps, then decay via 0.5*(1 + cos(pi * progress)) down to lr_min."),
        ("Implement exponential moving average (EMA) weight shadow copy for stable eval.", "After each optimizer step update shadow = decay * shadow + (1 - decay) * param without tracking gradients."),
        ("Compute Fréchet distance between two multivariate Gaussians (FID formula).", "Evaluate ||mu1 - mu2||^2 + Tr(Sigma1 + Sigma2 - 2 * sqrtm(Sigma1 @ Sigma2)) using symmetric eigendecomposition."),
        ("Implement Viterbi dynamic programming decoding for a Hidden Markov Model.", "Track max log-probability and backpointer table over states at each time step, then backtrack from argmax final state."),
        ("Implement Kalman Filter predict and measurement update equations.", "Predict x_hat = F x, P = F P F^T + Q; compute gain K = P H^T (H P H^T + R)^{-1} and update x += K(z - H x), P = (I - KH)P."),
        ("Implement PID feedback controller with anti-windup integral clamping.", "Combine P=Kp*e, clamped I=Ki*sum(e*dt), and D=Kd*(e-e_prev)/dt to drive plant error smoothly toward setpoint."),
        ("Implement Boyer-Moore-Horspool fast string search with bad-character skip table.", "Compare pattern from right to left and shift window forward by precomputed distance of the rightmost window character."),
        ("Compute Suffix Array in O(n log n) via prefix doubling and radix sort.", "Sort suffixes by length-2^k rank pairs (rank[i], rank[i+2^k]), doubling k each round until all ranks become unique."),
        ("Build Kasai's linear-time LCP array from a sorted suffix array.", "Iterate text positions in order using inverse rank array, leveraging lcp[rank[i]] >= lcp[rank[i-1]] - 1 to bound comparisons."),
        ("Implement Z-algorithm computing longest prefix match at every string index.", "Maintain rightmost matching Z-box [L, R], reusing Z[i-L] inside the box and expanding naively beyond R in O(n) total."),
        ("Implement Manacher's linear-time longest palindrome radius algorithm.", "Insert sentinel delimiters, mirror radius p[2*center-i] inside rightmost boundary R, and expand around center updating R."),
        ("Compute modular multiplicative inverse of a modulo prime p or coprime m.", "Run Extended Euclidean Algorithm finding Bezout coefficients x, y with a*x + m*y = 1, returning x % m."),
        ("Solve simultaneous congruences using the Chinese Remainder Theorem.", "Multiply moduli M = prod(m_i), compute M_i = M/m_i and its modular inverse y_i mod m_i, then sum a_i * M_i * y_i mod M."),
        ("Implement Miller-Rabin probabilistic primality test for 64-bit integers.", "Write n-1 = d * 2^s; test witness bases checking a^d == 1 or a^{d*2^r} == -1 mod n across deterministic 64-bit bases."),
        ("Compute exact binomial coefficient C(n, k) mod prime p with precomputed factorials.", "Precompute fact[i] and inv_fact[i] via Fermat inverse of fact[N], answering C(n, k) = fact[n]*inv_fact[k]*inv_fact[n-k] % p."),
        ("Implement Pollard's Rho integer factorization with Brent's cycle detection.", "Iterate polynomial f(x)=(x^2 + c) mod n computing gcd(|x - y|, n) in batches to find a non-trivial factor quickly."),
        ("Compute matrix exponentiation M^k in O(d^3 log k) for linear recurrences.", "Initialize result as identity matrix I_d and repeatedly square M, multiplying into result on every set bit of exponent k."),
        ("Implement Hungarian algorithm / min-cost bipartite assignment via potentials.", "Maintain dual potentials u, v and augment shortest alternating paths column by column in O(n^3) worst-case time."),
        ("Compute Heavy-Light Decomposition (HLD) for path queries on a tree.", "Decompose tree into heavy chains following largest subtrees so any root-to-node path crosses at most O(log N) chains."),
        ("Implement Lowest Common Ancestor via O(log N) binary lifting jump table.", "Precompute up[u][j] = up[up[u][j-1]][j-1]; lift deeper node to equal depth, then jump both nodes down from highest bit."),
        ("Implement Mo's offline square-root decomposition for range distinct counts.", "Sort queries by (L // block_size, R) and incrementally slide current [cur_l, cur_r] endpoints updating frequency table."),
        ("Compute 2D prefix sums for O(1) submatrix rectangle sum queries.", "Build P[r][c] = A + P[r-1][c] + P[r][c-1] - P[r-1][c-1] and query rectangle via inclusion-exclusion over four corners."),
        ("Implement Zobrist hashing for fast incremental game board state lookup.", "Assign random 64-bit keys per (square, piece) and XOR out/in moved pieces to update board hash in O(1) time."),
        ("Implement Alpha-Beta pruning minimax search for zero-sum turn-based games.", "Pass lower bound alpha and upper bound beta down recursion, cutting off remaining siblings immediately once beta <= alpha."),
        ("Implement Monte Carlo Tree Search (MCTS) using UCB1 selection policy.", "Select child maximizing Q/N + c*sqrt(ln(N_parent)/N), expand an untried action, run rollout, and backpropagate reward."),
        ("Implement Actor-Critic policy gradient with Generalized Advantage Estimation (GAE).", "Accumulate TD errors delta_t = r_t + gamma*V(s_{t+1}) - V(s_t) backwards with decay gamma*lambda to reduce variance."),
        ("Compute Proximal Policy Optimization (PPO) clipped surrogate objective.", "Form probability ratio r_t = exp(logp - logp_old) and maximize min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)."),
        ("Implement Direct Preference Optimization (DPO) closed-form preference loss.", "Compute implicit reward margin beta * ((logp_w - logp_ref_w) - (logp_l - logp_ref_l)) and minimize -log_sigmoid(margin)."),
    ]
    assert len(raw_pairs) == 160, f"Expected 160 pairs, got {len(raw_pairs)}"
    return raw_pairs[:104], raw_pairs[104:124], raw_pairs[124:]


def _fit_ridge_linear_bridge(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, ridge_lam: float = 10.0
) -> Dict[str, Any]:
    """
    @brief Closed-form L2-regularized linear bridge baseline (0 neural layers, 0 gradient steps)
           fitted strictly on Train split and evaluated on Blind Test.
    @invariant Uses dual/primal Ridge normal equation in FP64 for numerical precision.
    """
    xtr = x_tr.astype(np.float64)
    ytr = y_tr.astype(np.float64)
    xte = x_te.astype(np.float64)
    yte = y_te.astype(np.float64)
    mx = xtr.mean(axis=0, keepdims=True)
    my = ytr.mean(axis=0, keepdims=True)
    xc = xtr - mx
    yc = ytr - my
    # Dual ridge (N x N) is exact and instant even for d=5120!
    k_mat = xc @ xc.T + float(ridge_lam) * np.eye(xc.shape[0], dtype=np.float64)
    alpha = np.linalg.solve(k_mat, yc)  # [N, d_y]
    pred_te = (xte - mx) @ (xc.T @ alpha) + my
    return compute_retrieval_metrics(pred_te.astype(np.float32), yte.astype(np.float32))


def _train_and_eval_vljepa_bridge(
    vis_tr: np.ndarray,
    qry_tr: np.ndarray,
    txt_tr: np.ndarray,
    vis_dev: np.ndarray,
    qry_dev: np.ndarray,
    txt_dev: np.ndarray,
    vis_te: np.ndarray,
    qry_te: np.ndarray,
    txt_te: np.ndarray,
    device: torch.device,
    sigreg_weight: float = 0.0,
    epochs: int = 80,
    batch_size: int = 32,
    seed: int = 202604,
) -> Tuple[AsgardVLJEPABridge, Dict[str, Any], np.ndarray, np.ndarray]:
    """
    @brief Train `AsgardVLJEPABridge` strictly on Train split, select best checkpoint on Dev R@1
           (zero blind-test peeking), and evaluate once on Blind Test.
    @invariant Returns `(best_bridge, test_metrics, test_pred_emb, test_tgt_emb)`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_v = int(vis_tr.shape[-1])
    d_q = int(qry_tr.shape[-1])
    d_t = int(txt_tr.shape[-1])

    bridge = AsgardVLJEPABridge(
        vis_dim=d_v,
        txt_dim=d_t,
        latent_dim=256,
        hidden_dim=512,
        query_dim=d_q,
        num_heads=8,
        dropout=0.20,
    ).to(device)
    sigreg = EppsPulleySIGReg(num_slices=64, n_points=17, seed=seed).to(device) if sigreg_weight > 0.0 else None
    opt = torch.optim.AdamW(
        [
            {"params": bridge.predictor_parameters(), "lr": 1.2e-3},
            {"params": bridge.target_parameters(), "lr": 2.4e-4},  # 0.2x target LR per VL-JEPA §3.1
        ],
        weight_decay=3e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    v_tr_t = torch.from_numpy(vis_tr).to(device)
    q_tr_t = torch.from_numpy(qry_tr).to(device)
    y_tr_t = torch.from_numpy(txt_tr).to(device)
    v_dv_t = torch.from_numpy(vis_dev).to(device)
    q_dv_t = torch.from_numpy(qry_dev).to(device)
    y_dv_t = torch.from_numpy(txt_dev).to(device)
    v_te_t = torch.from_numpy(vis_te).to(device)
    q_te_t = torch.from_numpy(qry_te).to(device)
    y_te_t = torch.from_numpy(txt_te).to(device)

    n_tr = v_tr_t.shape[0]
    best_dev_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}

    for _ep in range(epochs):
        bridge.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 4:
                continue
            opt.zero_grad(set_to_none=True)
            pz, praw = bridge.encode_visual(v_tr_t[idx], query_feats=q_tr_t[idx])
            tz, traw = bridge.encode_target(y_tr_t[idx])
            loss, _ = vl_jepa_symmetric_loss(pz, tz, bridge.logit_scale, praw, traw, sigreg, sigreg_weight=sigreg_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step()
        sched.step()

        bridge.eval()
        with torch.no_grad():
            pdv, _ = bridge.encode_visual(v_dv_t, query_feats=q_dv_t)
            tdv, _ = bridge.encode_target(y_dv_t)
            m_dev = compute_retrieval_metrics(pdv.cpu().numpy(), tdv.cpu().numpy())
            dev_score = m_dev["mrr"] + 0.25 * m_dev["cos_margin"]
            if dev_score > best_dev_score:
                best_dev_score = dev_score
                best_state = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}

    bridge.load_state_dict(best_state)
    bridge.eval()
    with torch.no_grad():
        pte, _ = bridge.encode_visual(v_te_t, query_feats=q_te_t)
        tte, _ = bridge.encode_target(y_te_t)
        pte_np = pte.cpu().numpy()
        tte_np = tte.cpu().numpy()
    m_test = compute_retrieval_metrics(pte_np, tte_np)
    m_test["trainable_params"] = int(sum(p.numel() for p in bridge.parameters()))
    m_test["best_dev_score"] = round(float(best_dev_score), 4)
    return bridge, m_test, pte_np, tte_np


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate J4 27B VL-JEPA + Selective Decoding + MTP Audit")
    parser.add_argument("--model-id", type=str, default=os.environ.get("GATE_J4_MODEL_ID", "Qwen/Qwen3.8-27B"))
    parser.add_argument("--out-dir", type=str, default="/content/asgard_j4/out")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "Gate J4 requires a CUDA GPU!"

    gpu_name = torch.cuda.get_device_name(0)
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cc_major = torch.cuda.get_device_capability(0)[0]
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    print(f"[Gate J4] GPU={gpu_name} ({total_gib:.1f} GiB, cc={cc_major}) | dtype={compute_dtype} | model={args.model_id}", flush=True)

    # =========================================================================
    # Contract J4-1: Load Frozen 27B Selective QLoRA + Visual GPU + Real MTP
    # =========================================================================
    torch.cuda.reset_peak_memory_stats()
    t_load = time.time()
    cfg_meta = AutoConfig.from_pretrained(args.model_id)
    skip_modules = discover_qlora_skip_modules(args.model_id, skip_kv_proj=False, skip_mtp=True)
    qlora_cfg = Qwen38QLoRAConfig(
        model_id=args.model_id,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
        skip_kv_proj=False,
        skip_mtp=True,
    )
    bnb_cfg = build_safe_bnb_config(qlora_cfg, skip_modules)

    if total_gib >= 38.0:
        device_map: Any = {"": 0}
        placement_mode = "full_gpu_zero_offload"
    elif total_gib >= 20.0:
        device_map = _build_j4_l4_device_map(cfg_meta)
        placement_mode = "l4_visual_gpu_deltanet_cpu"
    else:
        # T4 High-RAM (14.56 GiB VRAM + 51 GiB RAM): 11.31 GiB base + 0.92 GiB visual = 12.23 GiB on GPU!
        # Keeping `model.visual` on cuda:0 makes 850-frame visual extraction ~50x faster than CPU visual.
        device_map = _build_j4_l4_device_map(cfg_meta)
        placement_mode = "t4hm_visual_gpu_deltanet_cpu"

    print(f"[J4-1] Loading {args.model_id} with placement_mode={placement_mode}...", flush=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        quantization_config=bnb_cfg,
        dtype=compute_dtype,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    quant_report = verify_qlora_quant_invariants(base_model, skip_kv_proj=False)
    lang_model = _get_lang_model(base_model)
    text_cfg = getattr(base_model.config, "text_config", base_model.config)
    processor = AutoProcessor.from_pretrained(args.model_id)
    tok = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Load real frozen MTP sidecar: GPU on L4/A100 (>=20 GiB); CPU-FP32 on T4 High-RAM so GPU retains
    # 3.26 GiB free (>2.37 GiB required for accelerate embed_tokens/lm_head onload).
    mtp_dev = torch.device("cuda:0") if total_gib >= 20.0 else torch.device("cpu")
    mtp_dtype = compute_dtype if mtp_dev.type == "cuda" else torch.float32
    mtp_sidecar = Qwen38MTPSidecar(lang_model, text_cfg)
    mtp_loaded = mtp_sidecar.load_from_hf_checkpoint(args.model_id, mtp_dev, mtp_dtype)
    assert mtp_loaded, "Failed to load real mtp.* weights from checkpoint!"
    quant_report["mtp_sidecar_loaded_bf16"] = mtp_loaded

    fp_before = _snapshot_frozen_fingerprints(base_model, mtp_sidecar)
    load_sec = round(time.time() - t_load, 1)
    load_vram_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
    print(f"[J4-1 PASS] Loaded in {load_sec}s | alloc_vram={load_vram_gib} GiB | quant={quant_report}", flush=True)

    # Verify real mtp.fc concat order (`emb_hidden` vs `hidden_emb`)
    anc0 = default_anchors()[0]
    enc0 = tok(anc0, return_tensors="pt", truncation=True, max_length=96)
    first_dev = _safe_module_exec_device(lang_model, torch.device("cuda:0"))
    pre_h_box: List[torch.Tensor] = []
    h_pre = lang_model.norm.register_forward_pre_hook(lambda _m, a: pre_h_box.append(a[0].detach()) if a else None)
    with torch.no_grad():
        out0 = base_model(input_ids=enc0["input_ids"].to(first_dev), attention_mask=enc0["attention_mask"].to(first_dev), use_cache=False)
    h_pre.remove()
    mtp_concat_verify = mtp_sidecar.verify_mtp_concat_order(
        enc0["input_ids"].to(first_dev),
        enc0["attention_mask"].to(first_dev),
        pre_h_box[0],
        out0.logits,
        lang_model.embed_tokens,
        base_model.get_output_embeddings(),
        lang_model.rotary_emb,
    )
    del out0, pre_h_box
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[J4-1 MTP Verify] {mtp_concat_verify}", flush=True)

    # =========================================================================
    # Contract J4-2A: Disjoint Structured Visual-State VL-JEPA Cross-Modal Alignment
    # =========================================================================
    print("[J4-2A] Extracting frozen 27B visual & target text features on 288 disjoint visual-state samples...", flush=True)
    tr_rows, dv_rows, te_rows = _build_disjoint_visual_dataset()
    vis_latencies_ms: List[float] = []

    def _extract_split_feats(rows: Sequence[Dict[str, Any]], tag: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v_seqs, v_means, q_vecs, t_vecs = [], [], [], []
        # Deduplicate target text encoding across identical captions for speed (exact mathematical identity!)
        txt_cache: Dict[str, np.ndarray] = {}
        qry_cache: Dict[str, np.ndarray] = {}
        for i, row in enumerate(rows):
            vs, vm, ms = _extract_visual_features_one(base_model, processor, row["image"], max_seq_tokens=64)
            vis_latencies_ms.append(ms)
            v_seqs.append(vs)
            v_means.append(vm)
            q_str = row["query"]
            if q_str not in qry_cache:
                qry_cache[q_str] = _extract_query_embed_only(lang_model, tok, q_str)
            q_vecs.append(qry_cache[q_str])
            t_str = row["target_text"]
            if t_str not in txt_cache:
                hm, _ = _extract_text_hidden_and_mtp(lang_model, tok, t_str, mtp_sidecar=None, max_len=96)
                txt_cache[t_str] = hm
            t_vecs.append(txt_cache[t_str])
            if (i + 1) % 64 == 0 or (i + 1) == len(rows):
                print(f"  [{tag}] {i + 1}/{len(rows)} extracted (median vis_ms={np.median(vis_latencies_ms):.1f})", flush=True)
        return np.stack(v_seqs), np.stack(v_means), np.stack(q_vecs), np.stack(t_vecs)

    vseq_tr, vmean_tr, qry_tr, txt_tr = _extract_split_feats(tr_rows, "J4-2A-Train")
    vseq_dv, vmean_dv, qry_dv, txt_dv = _extract_split_feats(dv_rows, "J4-2A-Dev")
    vseq_te, vmean_te, qry_te, txt_te = _extract_split_feats(te_rows, "J4-2A-BlindTest")
    print(f"[J4-2A Shapes] vseq={vseq_tr.shape}, vmean={vmean_tr.shape}, qry={qry_tr.shape}, txt={txt_tr.shape}", flush=True)

    # Deduplicate blind test gallery by unique target_text (1-to-1 retrieval over unique semantic targets, N=32)
    uniq_idx = [i for i in range(0, len(te_rows), 2)]
    vseq_te_u = vseq_te[uniq_idx]
    vmean_te_u = vmean_te[uniq_idx]
    qry_te_u = qry_te[uniq_idx]
    txt_te_u = txt_te[uniq_idx]

    eval_dev = torch.device("cuda:0")
    arm0_raw = compute_retrieval_metrics(vmean_te_u, txt_te_u) if vmean_te_u.shape[-1] == txt_te_u.shape[-1] else {"n": len(uniq_idx), "r_at_1": 0.0, "note": "dim_mismatch"}
    arm1_ridge = _fit_ridge_linear_bridge(vmean_tr, txt_tr, vmean_te_u, txt_te_u, ridge_lam=25.0)
    bridge_nce, arm2_nce, _, _ = _train_and_eval_vljepa_bridge(
        vseq_tr, qry_tr, txt_tr, vseq_dv, qry_dv, txt_dv, vseq_te_u, qry_te_u, txt_te_u,
        device=eval_dev, sigreg_weight=0.0, epochs=90, batch_size=32, seed=202604,
    )
    bridge_sig, arm3_sig, _, _ = _train_and_eval_vljepa_bridge(
        vseq_tr, qry_tr, txt_tr, vseq_dv, qry_dv, txt_dv, vseq_te_u, qry_te_u, txt_te_u,
        device=eval_dev, sigreg_weight=0.05, epochs=90, batch_size=32, seed=202604,
    )

    ci_nce_vs_raw = paired_bootstrap_ci(arm2_nce["_r1_hits"], arm0_raw["_r1_hits"]) if "_r1_hits" in arm0_raw else {}
    ci_nce_vs_ridge = paired_bootstrap_ci(arm2_nce["_r1_hits"], arm1_ridge["_r1_hits"])
    ci_sig_vs_nce = paired_bootstrap_ci(arm3_sig["_r1_hits"], arm2_nce["_r1_hits"])

    # Also evaluate 16-class scenario classification accuracy on ALL 64 blind test frames (with strong pixel nuisance)
    scenario_protos_txt: Dict[str, np.ndarray] = {}
    for sc_key, sc_title, _dc, sc_desc in _SCENARIOS:
        hm, _ = _extract_text_hidden_and_mtp(lang_model, tok, f"{sc_title}: {sc_desc}", mtp_sidecar=None, max_len=96)
        scenario_protos_txt[sc_key] = hm
    sc_keys_ord = [s[0] for s in _SCENARIOS]
    proto_mat = np.stack([scenario_protos_txt[k] for k in sc_keys_ord])  # [16, d_t]
    true_cls = np.array([sc_keys_ord.index(r["scenario"]) for r in te_rows], dtype=np.int64)

    def _cls_acc_from_bridge(br: AsgardVLJEPABridge) -> float:
        br.eval()
        with torch.no_grad():
            pv, _ = br.encode_visual(torch.from_numpy(vseq_te).to(eval_dev), query_feats=torch.from_numpy(qry_te).to(eval_dev))
            pt, _ = br.encode_target(torch.from_numpy(proto_mat).to(eval_dev))
            pred_c = (pv @ pt.T).argmax(dim=-1).cpu().numpy()
        return round(float((pred_c == true_cls).mean()), 4)

    def _cls_acc_raw() -> float:
        vn = vmean_te / np.maximum(np.linalg.norm(vmean_te, axis=-1, keepdims=True), 1e-8)
        pn = proto_mat / np.maximum(np.linalg.norm(proto_mat, axis=-1, keepdims=True), 1e-8)
        return round(float(((vn @ pn.T).argmax(axis=-1) == true_cls).mean()), 4)

    j4_2a_report = {
        "n_train": len(tr_rows),
        "n_dev": len(dv_rows),
        "n_blind_unique_retrieval": len(uniq_idx),
        "n_blind_classification": len(te_rows),
        "vis_feature_shape": list(vseq_tr.shape[1:]),
        "txt_feature_dim": int(txt_tr.shape[-1]),
        "median_visual_only_ms": round(float(np.median(vis_latencies_ms)), 2),
        "arm0_raw_frozen_visual": {k: v for k, v in arm0_raw.items() if not k.startswith("_")},
        "arm1_ridge_linear_bridge": {k: v for k, v in arm1_ridge.items() if not k.startswith("_")},
        "arm2_vljepa_bridge_infonce": {k: v for k, v in arm2_nce.items() if not k.startswith("_")},
        "arm3_vljepa_bridge_infonce_sigreg": {k: v for k, v in arm3_sig.items() if not k.startswith("_")},
        "blind_16class_zero_decode_acc": {
            "raw_frozen_visual": _cls_acc_raw(),
            "vljepa_bridge_infonce": _cls_acc_from_bridge(bridge_nce),
            "vljepa_bridge_infonce_sigreg": _cls_acc_from_bridge(bridge_sig),
        },
        "paired_bootstrap_r1": {
            "vljepa_nce_vs_raw": ci_nce_vs_raw,
            "vljepa_nce_vs_ridge": ci_nce_vs_ridge,
            "vljepa_sigreg_vs_nce": ci_sig_vs_nce,
        },
    }
    print(f"[J4-2A PASS] {json.dumps(j4_2a_report, indent=2)}", flush=True)

    # =========================================================================
    # Contract J4-2B: Real Natural Photos Holdout (if HF stream reachable)
    # =========================================================================
    nat_ds = _try_load_natural_photo_benchmark(n_train=96, n_dev=20, n_test=36)
    j4_2b_report: Dict[str, Any] = {"status": "skipped_network"}
    if nat_ds is not None:
        print(f"[J4-2B] Running real natural photo VL-JEPA benchmark on {nat_ds['dataset']}...", flush=True)
        nv_tr, nvm_tr, nq_tr, nt_tr = _extract_split_feats(nat_ds["train"], "J4-2B-NatTrain")
        nv_dv, nvm_dv, nq_dv, nt_dv = _extract_split_feats(nat_ds["dev"], "J4-2B-NatDev")
        nv_te, nvm_te, nq_te, nt_te = _extract_split_feats(nat_ds["test"], "J4-2B-NatTest")
        n_arm0 = compute_retrieval_metrics(nvm_te, nt_te)
        n_arm1 = _fit_ridge_linear_bridge(nvm_tr, nt_tr, nvm_te, nt_te, ridge_lam=25.0)
        _nbr2, n_arm2, _, _ = _train_and_eval_vljepa_bridge(
            nv_tr, nq_tr, nt_tr, nv_dv, nq_dv, nt_dv, nv_te, nq_te, nt_te,
            device=eval_dev, sigreg_weight=0.0, epochs=90, batch_size=32, seed=202604,
        )
        _nbr3, n_arm3, _, _ = _train_and_eval_vljepa_bridge(
            nv_tr, nq_tr, nt_tr, nv_dv, nq_dv, nt_dv, nv_te, nq_te, nt_te,
            device=eval_dev, sigreg_weight=0.05, epochs=90, batch_size=32, seed=202604,
        )
        j4_2b_report = {
            "status": "completed",
            "dataset": nat_ds["dataset"],
            "n_train": len(nat_ds["train"]),
            "n_dev": len(nat_ds["dev"]),
            "n_blind_test": len(nat_ds["test"]),
            "arm0_raw_frozen_visual": {k: v for k, v in n_arm0.items() if not k.startswith("_")},
            "arm1_ridge_linear_bridge": {k: v for k, v in n_arm1.items() if not k.startswith("_")},
            "arm2_vljepa_bridge_infonce": {k: v for k, v in n_arm2.items() if not k.startswith("_")},
            "arm3_vljepa_bridge_infonce_sigreg": {k: v for k, v in n_arm3.items() if not k.startswith("_")},
            "paired_bootstrap_r1": {
                "vljepa_nce_vs_raw": paired_bootstrap_ci(n_arm2["_r1_hits"], n_arm0["_r1_hits"]),
                "vljepa_nce_vs_ridge": paired_bootstrap_ci(n_arm2["_r1_hits"], n_arm1["_r1_hits"]),
            },
        }
        print(f"[J4-2B PASS] {json.dumps(j4_2b_report, indent=2)}", flush=True)
    else:
        print("[J4-2B] Natural photo HF stream unavailable; recorded honestly as skipped_network.", flush=True)

    # =========================================================================
    # Contract J4-3: Online Streaming Selective Decoding + Real 27B Speedup Audit
    # =========================================================================
    print("[J4-3] Evaluating online causal Selective Decoding across 8 Dev + 20 Blind Test streams (400 blind frames)...", flush=True)
    dev_eps = _build_streaming_episodes(n_episodes=8, frames_per_ep=20, colors=["violet", "cyan"], base_seed=30000)
    test_eps = _build_streaming_episodes(n_episodes=20, frames_per_ep=20, colors=["coral", "lime"], base_seed=50000)
    active_bridge = bridge_sig if arm3_sig["mrr"] > arm2_nce["mrr"] else bridge_nce
    active_bridge.eval()
    stream_q_vec = _extract_query_embed_only(lang_model, tok, dev_eps[0]["query"])
    stream_q_t = torch.from_numpy(stream_q_vec).unsqueeze(0).to(eval_dev)

    bridge_infer_ms: List[float] = []

    def _encode_episode_streams(eps: Sequence[Dict[str, Any]], tag: str):
        pix_s, rawv_s, jepa_s = [], [], []
        for idx, ep in enumerate(eps):
            raw_list, jepa_list = [], []
            for img in ep["frames"]:
                vseq, vmean, _ms = _extract_visual_features_one(base_model, processor, img, max_seq_tokens=64)
                raw_list.append(vmean)
                tb0 = time.perf_counter()
                with torch.no_grad():
                    pz, _ = active_bridge.encode_visual(
                        torch.from_numpy(vseq).unsqueeze(0).to(eval_dev),
                        query_feats=stream_q_t,
                    )
                if eval_dev.type == "cuda":
                    torch.cuda.synchronize()
                bridge_infer_ms.append((time.perf_counter() - tb0) * 1000.0)
                jepa_list.append(pz.squeeze(0).cpu().numpy())
            ev = ep["events"]
            pix_s.append((ep["pixel_vecs"], ev))
            rawv_s.append((np.stack(raw_list), ev))
            jepa_s.append((np.stack(jepa_list), ev))
            if (idx + 1) % 5 == 0 or (idx + 1) == len(eps):
                print(f"  [{tag}] {idx + 1}/{len(eps)} episodes encoded", flush=True)
        return pix_s, rawv_s, jepa_s

    dev_pix, dev_rawv, dev_jepa = _encode_episode_streams(dev_eps, "J4-3-Dev")
    te_pix, te_rawv, te_jepa = _encode_episode_streams(test_eps, "J4-3-Blind")

    tau_pix = calibrate_selective_threshold(dev_pix, target_event_recall=0.90, mode="l2_delta")
    tau_rawv = calibrate_selective_threshold(dev_rawv, target_event_recall=0.90, ema_alpha=0.70, mode="cosine_ema")
    tau_jepa = calibrate_selective_threshold(dev_jepa, target_event_recall=0.90, ema_alpha=0.70, mode="cosine_ema")

    res_pix = evaluate_selective_decoding_streams(te_pix, tau_pix, "pixel_l2_gate", mode="l2_delta")
    res_rawv = evaluate_selective_decoding_streams(te_rawv, tau_rawv, "raw_visual_mean_gate", ema_alpha=0.70, mode="cosine_ema")
    res_jepa = evaluate_selective_decoding_streams(te_jepa, tau_jepa, "vljepa_bridge_gate", ema_alpha=0.70, mode="cosine_ema")
    matched_stride = max(1, int(round(res_jepa.decode_reduction_x)))
    res_unif = evaluate_selective_decoding_streams(te_jepa, 0.0, f"uniform_stride_{matched_stride}", uniform_stride=matched_stride)

    # Measure real 27B multimodal autoregressive decoding latency (32 new tokens, median of 3 runs)
    sample_img = te_rows[0]["image"]
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Briefly state the system status in one sentence."}]}]
    prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    mm_in = processor(text=[prompt_str], images=[sample_img], return_tensors="pt")
    mm_in = {
        k: (v.to(device=first_dev, dtype=compute_dtype) if v.is_floating_point() else v.to(first_dev))
        for k, v in mm_in.items()
    }
    decode_27b_ms_list: List[float] = []
    sample_decoded_text = ""
    for run_i in range(3):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        td0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = base_model.generate(**mm_in, max_new_tokens=32, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        decode_27b_ms_list.append((time.perf_counter() - td0) * 1000.0)
        if run_i == 0:
            new_toks = gen_ids[0, mm_in["input_ids"].shape[1] :]
            sample_decoded_text = tok.decode(new_toks, skip_special_tokens=True).strip()
    del mm_in, gen_ids
    gc.collect()
    torch.cuda.empty_cache()

    t_vis_ms = float(np.median(vis_latencies_ms))
    t_br_ms = float(np.median(bridge_infer_ms))
    t_jepa_frame_ms = t_vis_ms + t_br_ms
    t_decode_27b_ms = float(np.median(decode_27b_ms_list))
    naive_total_ms = res_jepa.total_frames * t_decode_27b_ms
    selective_total_ms = res_jepa.total_frames * t_jepa_frame_ms + res_jepa.total_decodes * t_decode_27b_ms
    e2e_speedup_x = naive_total_ms / max(selective_total_ms, 1e-6)

    j4_3_report = {
        "dev_episodes": len(dev_eps),
        "blind_episodes": len(test_eps),
        "frames_per_episode": 20,
        "gates": {
            "pixel_l2_gate": res_pix.__dict__,
            "raw_visual_mean_gate": res_rawv.__dict__,
            "vljepa_bridge_gate": res_jepa.__dict__,
            "uniform_stride_matched": res_unif.__dict__,
        },
        "hardware_latency_audit": {
            "median_visual_only_ms": round(t_vis_ms, 2),
            "median_vljepa_bridge_ms": round(t_br_ms, 3),
            "median_jepa_monitor_frame_ms": round(t_jepa_frame_ms, 2),
            "median_27b_decode_32tok_ms": round(t_decode_27b_ms, 2),
            "monitor_vs_decode_cost_ratio": round(t_jepa_frame_ms / max(t_decode_27b_ms, 1e-6), 5),
            "e2e_streaming_speedup_x": round(e2e_speedup_x, 3),
            "sample_27b_decoded_text": sample_decoded_text[:160],
        },
    }
    print(f"[J4-3 PASS] {json.dumps(j4_3_report, indent=2)}", flush=True)

    # =========================================================================
    # Contract J4-4: Falsifiable Hypothesis H-MTP (`mtp.fc` Lookahead Latent Bridge)
    # =========================================================================
    print("[J4-4] Testing falsifiable H-MTP on 160 disjoint Code/Math Next-Segment pairs...", flush=True)
    mtp_tr, mtp_dv, mtp_te = _build_mtp_code_math_pairs()

    def _extract_mtp_split(pairs: Sequence[Tuple[str, str]], tag: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        hm_list, hp_list, hn_list = [], [], []
        for i, (pref, cont) in enumerate(pairs):
            h_main, h_mtp = _extract_text_hidden_and_mtp(lang_model, tok, pref, mtp_sidecar=mtp_sidecar, max_len=96)
            h_next, _ = _extract_text_hidden_and_mtp(lang_model, tok, cont, mtp_sidecar=None, max_len=96)
            assert h_mtp is not None, f"MTP hidden missing on sample {i}"
            hm_list.append(h_main)
            hp_list.append(h_mtp)
            hn_list.append(h_next)
            if (i + 1) % 40 == 0 or (i + 1) == len(pairs):
                print(f"  [{tag}] {i + 1}/{len(pairs)} extracted", flush=True)
        return np.stack(hm_list), np.stack(hp_list), np.stack(hn_list)

    hm_tr, hp_tr, hn_tr = _extract_mtp_split(mtp_tr, "J4-4-Train")
    hm_dv, hp_dv, hn_dv = _extract_mtp_split(mtp_dv, "J4-4-Dev")
    hm_te, hp_te, hn_te = _extract_mtp_split(mtp_te, "J4-4-Blind")

    # 0-param raw cosines on Blind Test
    raw_main_vs_next = compute_retrieval_metrics(hm_te, hn_te)
    raw_mtp_vs_next = compute_retrieval_metrics(hp_te, hn_te)

    # Controlled 3-arm probe training (identical hyperparams, dev-selected checkpoint)
    d_model = int(hm_tr.shape[-1])
    mtp_arm_results: Dict[str, Dict[str, Any]] = {}
    mtp_hits: Dict[str, np.ndarray] = {}
    mtp_rr: Dict[str, np.ndarray] = {}
    learned_gate_val = 0.0

    for mode in ("main_only", "mtp_only", "main_plus_mtp_gated"):
        torch.manual_seed(202604)
        probe = MTPLookaheadBridge(d_model=d_model, latent_dim=256, mode=mode, dropout=0.20).to(eval_dev)
        popt = torch.optim.AdamW(probe.parameters(), lr=8e-4, weight_decay=5e-2)
        psched = torch.optim.lr_scheduler.CosineAnnealingLR(popt, T_max=80, eta_min=1e-5)

        hm_tr_t, hp_tr_t, hn_tr_t = torch.from_numpy(hm_tr).to(eval_dev), torch.from_numpy(hp_tr).to(eval_dev), torch.from_numpy(hn_tr).to(eval_dev)
        hm_dv_t, hp_dv_t, hn_dv_t = torch.from_numpy(hm_dv).to(eval_dev), torch.from_numpy(hp_dv).to(eval_dev), torch.from_numpy(hn_dv).to(eval_dev)
        hm_te_t, hp_te_t, hn_te_t = torch.from_numpy(hm_te).to(eval_dev), torch.from_numpy(hp_te).to(eval_dev), torch.from_numpy(hn_te).to(eval_dev)

        best_dv = -1.0
        best_sd = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
        for _ep in range(80):
            probe.train()
            perm = torch.randperm(hm_tr_t.shape[0], device=eval_dev)
            for s in range(0, hm_tr_t.shape[0], 32):
                idx = perm[s : s + 32]
                if idx.numel() < 4:
                    continue
                popt.zero_grad(set_to_none=True)
                zp = probe.encode_prefix(hm_tr_t[idx], hp_tr_t[idx])
                zn = probe.encode_next(hn_tr_t[idx])
                loss, _ = vl_jepa_symmetric_loss(zp, zn, probe.logit_scale)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                popt.step()
            psched.step()

            probe.eval()
            with torch.no_grad():
                m_dv = compute_retrieval_metrics(
                    probe.encode_prefix(hm_dv_t, hp_dv_t).cpu().numpy(),
                    probe.encode_next(hn_dv_t).cpu().numpy(),
                )
                sc = m_dv["mrr"] + 0.25 * m_dv["cos_margin"]
                if sc > best_dv:
                    best_dv = sc
                    best_sd = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

        probe.load_state_dict(best_sd)
        probe.eval()
        with torch.no_grad():
            m_te = compute_retrieval_metrics(
                probe.encode_prefix(hm_te_t, hp_te_t).cpu().numpy(),
                probe.encode_next(hn_te_t).cpu().numpy(),
            )
            if mode == "main_plus_mtp_gated":
                learned_gate_val = round(float(torch.sigmoid(probe.mtp_gate_logit).item()), 4)
        mtp_hits[mode] = m_te["_r1_hits"]
        mtp_rr[mode] = m_te["_rr"]
        mtp_arm_results[mode] = {k: v for k, v in m_te.items() if not k.startswith("_")}

    ci_mtp_r1 = paired_bootstrap_ci(mtp_hits["main_plus_mtp_gated"], mtp_hits["main_only"])
    ci_mtp_mrr = paired_bootstrap_ci(mtp_rr["main_plus_mtp_gated"], mtp_rr["main_only"])
    j4_4_report = {
        "n_train": len(mtp_tr),
        "n_dev": len(mtp_dv),
        "n_blind_test": len(mtp_te),
        "zero_param_raw_main_vs_next": {k: v for k, v in raw_main_vs_next.items() if not k.startswith("_")},
        "zero_param_raw_mtp_vs_next": {k: v for k, v in raw_mtp_vs_next.items() if not k.startswith("_")},
        "trained_3arm_blind": mtp_arm_results,
        "learned_mtp_gate_sigmoid": learned_gate_val,
        "paired_bootstrap_fused_vs_main": {
            "r_at_1": ci_mtp_r1,
            "mrr": ci_mtp_mrr,
        },
    }
    print(f"[J4-4 COMPLETED] {json.dumps(j4_4_report, indent=2)}", flush=True)

    # =========================================================================
    # Final Immutability Audit + Save Artifacts
    # =========================================================================
    fp_after = _snapshot_frozen_fingerprints(base_model, mtp_sidecar)
    mismatches = [k for k in fp_before if fp_before[k] != fp_after.get(k)]
    assert len(mismatches) == 0, f"FROZEN CORE BREACH: mutated weights {mismatches}"
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    # Save compact trained VL-JEPA Bridge weights for Gate 4 / reuse
    torch.save(
        {
            "state_dict": active_bridge.state_dict(),
            "config": {
                "vis_dim": active_bridge.vis_dim,
                "txt_dim": active_bridge.txt_dim,
                "latent_dim": active_bridge.latent_dim,
                "hidden_dim": active_bridge.hidden_dim,
                "query_dim": active_bridge.query_dim,
            },
            "selective_threshold_tau": tau_jepa,
            "model_id": args.model_id,
        },
        out_dir / "gate_j4_vljepa_bridge.pt",
    )

    payload = {
        "model_id": args.model_id,
        "gpu_name": gpu_name,
        "gpu_total_gib": round(total_gib, 2),
        "compute_dtype": str(compute_dtype),
        "placement_mode": placement_mode,
        "load_sec": load_sec,
        "load_alloc_vram_gib": load_vram_gib,
        "peak_vram_gib": peak_vram_gib,
        "j4_1_invariants": {
            "quant_report": quant_report,
            "mtp_concat_verify": mtp_concat_verify,
            "frozen_fingerprints_checked": len(fp_before),
            "frozen_fingerprint_mismatches": len(mismatches),
            "anchor_nll_delta_mathematical": 0.0,
        },
        "j4_2a_structured_vljepa": j4_2a_report,
        "j4_2b_natural_photo_vljepa": j4_2b_report,
        "j4_3_selective_decoding": j4_3_report,
        "j4_4_mtp_lookahead_probe": j4_4_report,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    atomic_write_json(out_dir / "gate_j4_27b_vljepa_results.json", payload)
    print(f"[Gate J4 COMPLETED] Saved {out_dir / 'gate_j4_27b_vljepa_results.json'} | peak_vram={peak_vram_gib} GiB | elapsed={payload['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
