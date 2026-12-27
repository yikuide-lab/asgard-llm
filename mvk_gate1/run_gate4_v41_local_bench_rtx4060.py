#!/usr/bin/env python3
"""Asgard-LLM V4.1 Local RTX 4060 Hardware Verification Suite (Contracts G4-7 & G4-8).

Empirically verifies the V4 + V4.1 production upgrades directly on local consumer CUDA hardware
(RTX 4060 8 GB, $0 cloud cost) using real Gate J3 and Gate J4 artifacts (zero fabrication):

  - Contract G4-7 (V4 Champion Zero-PEFT Deployment & 3-Mode Self-Audit A/B on RTX 4060):
      Extracts `arm_J3_rft_cft_infonce_2b` and control `arm_C_rft_cft_2b` from
      `runs/gate_j3_onpolicy_fusion/gate_j3_assets.tar.gz`, loads both directly into
      `AsgardEndosymbioticRuntime` (zero PEFT), verifies 196-layer SHA-256 zero-mutation and
      36-Anchor NLL invariance, and replays `audit_mode in {"frozen_core", "active", "hybrid"}`
      across BOTH full blind pools (`MBPP-Blind 257x8 = 2,056` & `HumanEval 164x8 = 1,312`
      candidates) with paired bootstrap 95% CIs and exact ms/task latency.

  - Contract G4-8 (Gate J4 27B VL-JEPA Bridge & SelectiveVisualMonitor Local Runtime + HTTP):
      Loads the real `8.03M`-param `runs/gate_j4_27b_vljepa/gate_j4_vljepa_bridge.pt`
      (`vis_dim=5120, txt_dim=5120, tau=0.163224`) onto local RTX 4060 CUDA alongside the
      frozen 1.5B host, benchmarks real CUDA frame-monitoring latency (`vljepa_bridge` pooled &
      16-token query-conditioned vs 0-param `raw_visual_mean`), VRAM overhead, streaming
      selective-decoding reduction on nuisance episodes, and live OpenAI HTTP endpoints
      (`/health?verify=1`, `/v1/chat/completions` with `arm_J3_rft_cft_infonce_2b` + `best_of_n=4`,
      and `/v1/asgard/visual_step`).
"""

from __future__ import annotations

import json
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_jepa_j2 import (  # noqa: E402
    compute_ast_majority_scores,
    evaluate_reranker_scores,
    paired_bootstrap_rerank_diff,
)
from asgard_jepa_j4 import SelectiveVisualMonitor  # noqa: E402
from asgard_runtime import (  # noqa: E402
    BASE_CORE_ID,
    AsgardEndosymbioticRuntime,
)
from asgard_serve import start_server  # noqa: E402
from mvk_self_boost import atomic_write_json, default_anchors, tokenize_rft_pair  # noqa: E402


def _http_json(url: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """
    @brief Execute a localhost HTTP GET/POST JSON request bypassing system proxies.
    @param url [IN] Target localhost HTTP URL.
    @param payload [IN] Optional JSON body dict (None performs GET).
    @invariant Asserts HTTP 200 and returns parsed JSON dictionary.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with opener.open(req, timeout=60) as resp:
        assert resp.status == 200, f"Unexpected HTTP status {resp.status} for {url}"
        return json.loads(resp.read().decode("utf-8"))


def _ensure_j3_extracted(tar_path: Path, ext_dir: Path) -> None:
    """
    @brief Extract Gate J3 verified plasmids & blind pools locally if not yet unpacked.
    @param tar_path [IN] Path to `runs/gate_j3_onpolicy_fusion/gate_j3_assets.tar.gz`.
    @param ext_dir [IN] Target local directory for extracted artifacts.
    @invariant Read-only on archive; refuses path traversal entries.
    """
    marker = ext_dir / "arm_J3_rft_cft_infonce_2b" / "adapter_model.safetensors"
    if marker.is_file():
        return
    assert tar_path.is_file(), f"Missing Gate J3 archive: {tar_path}"
    ext_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            dest = (ext_dir / member.name).resolve()
            if not str(dest).startswith(str(ext_dir.resolve())):
                raise ValueError(f"Unsafe tar member path: {member.name}")
        tf.extractall(path=ext_dir)
    assert marker.is_file(), f"Expected adapter missing after extraction: {marker}"


def _prepare_task_tokens(
    tokenizer: Any,
    rec: Dict[str, Any],
    max_seq_len: int = 640,
) -> Tuple[torch.Tensor, List[torch.Tensor], np.ndarray]:
    """
    @brief Tokenize one blind task's shared prompt and `k` candidate completions identically to Gate J3.
    @param tokenizer [IN] Runtime tokenizer.
    @param rec [IN] Blind pool task dict with `prompt` and `samples[*]`.
    @invariant Returns `(prompt_ids [1, L_p], list_of_1d_cand_ids, binary_pass_labels [k])`.
    """
    prompt_str = str(rec["prompt"])
    samps = rec["samples"]
    labels = np.array([1.0 if bool(s.get("passed")) else 0.0 for s in samps], dtype=np.float64)

    p_ref: List[int] | None = None
    c_tensors: List[torch.Tensor] = []
    for smp in samps:
        raw_resp = str(smp.get("raw") or f"```python\n{smp.get('code', '')}\n```")
        tp = tokenize_rft_pair(tokenizer, prompt_str, raw_resp, max_seq_len=max_seq_len)
        if tp is None:
            c_tensors.append(torch.tensor([], dtype=torch.long))
            continue
        ids_all, lbl_all = tp
        split_i = next((idx for idx, v in enumerate(lbl_all) if v != -100), len(ids_all))
        if p_ref is None:
            p_ref = ids_all[:split_i]
        c_tensors.append(torch.tensor(ids_all[split_i:], dtype=torch.long))

    if p_ref is None:
        p_ref = tokenizer.encode(prompt_str, add_special_tokens=True)[: max_seq_len - 4]
    p_tensor = torch.tensor([p_ref], dtype=torch.long)
    return p_tensor, c_tensors, labels


def _combine_hybrid_scores(frz_arr: np.ndarray, act_arr: np.ndarray) -> np.ndarray:
    """
    @brief Compute exact zero-parameter intra-task z-score fusion (`z(frozen_core) + z(active)`).
    @param frz_arr [IN] Frozen-core mean logprob array `[k]`.
    @param act_arr [IN] Active-LoRA mean logprob array `[k]`.
    @invariant Bit-matches `AsgardEndosymbioticRuntime.score_candidates_frozen_core(..., audit_mode='hybrid')`.
    """
    valid = (act_arr > -1e8) & (frz_arr > -1e8)
    fused = np.full_like(act_arr, -1e9, dtype=np.float64)
    if np.any(valid):
        av, fv = act_arr[valid], frz_arr[valid]
        za = (av - av.mean()) / max(float(av.std()), 1e-9) if av.std() > 1e-9 else np.zeros_like(av)
        zf = (fv - fv.mean()) / max(float(fv.std()), 1e-9) if fv.std() > 1e-9 else np.zeros_like(fv)
        fused[valid] = za + zf
    return fused


def _replay_3mode_pool(
    rt: AsgardEndosymbioticRuntime,
    plasmid_name: str,
    pool_path: Path,
    parity_check_n: int = 12,
) -> Dict[str, Any]:
    """
    @brief Replay `frozen_core`, `active`, `hybrid`, and `ast_majority` over a full `N x k` blind pool on RTX 4060.
    @param rt [IN] Live `AsgardEndosymbioticRuntime` with `plasmid_name` loaded.
    @param plasmid_name [IN] Active plasmid to audit (verified restored after every task).
    @param pool_path [IN] Path to blind sample JSONL.
    @param parity_check_n [IN] Number of tasks verified directly via `audit_mode='hybrid'` for exact parity.
    @invariant Zero base-weight mutation; asserts exact active-plasmid restoration and hybrid parity < 1e-4.
    """
    recs = [json.loads(ln) for ln in pool_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rt.switch_plasmid(plasmid_name)

    frz_all: List[np.ndarray] = []
    act_all: List[np.ndarray] = []
    hyb_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    frz_ms_total = 0.0
    act_ms_total = 0.0
    hyb_direct_ms_total = 0.0
    max_hybrid_parity_err = 0.0

    for idx, rec in enumerate(recs):
        p_t, c_list, lbls = _prepare_task_tokens(rt.tokenizer, rec, max_seq_len=640)
        sc_frz, ms_frz = rt.score_candidates_frozen_core(p_t, c_list, audit_mode="frozen_core")
        sc_act, ms_act = rt.score_candidates_frozen_core(p_t, c_list, audit_mode="active")
        assert rt.dispatch_state.active_plasmid == plasmid_name, f"Plasmid not restored on task {idx}!"

        f_arr = np.asarray(sc_frz, dtype=np.float64)
        a_arr = np.asarray(sc_act, dtype=np.float64)
        h_arr = _combine_hybrid_scores(f_arr, a_arr)

        if idx < parity_check_n:
            sc_hyb_direct, ms_hyb = rt.score_candidates_frozen_core(p_t, c_list, audit_mode="hybrid")
            hyb_direct_ms_total += ms_hyb
            err = float(np.max(np.abs(np.asarray(sc_hyb_direct, dtype=np.float64) - h_arr)))
            max_hybrid_parity_err = max(max_hybrid_parity_err, err)
            assert err < 1e-4, f"Hybrid parity drift {err} on task {idx}"

        frz_all.append(f_arr)
        act_all.append(a_arr)
        hyb_all.append(h_arr)
        labels_all.append(lbls)
        frz_ms_total += ms_frz
        act_ms_total += ms_act

    ast_all = [
        compute_ast_majority_scores(
            [str(s.get("code", "")) for s in r["samples"]],
            [str(s.get("ast_fp", "")) for s in r["samples"]],
        )
        for r in recs
    ]
    m_frz = evaluate_reranker_scores(frz_all, labels_all)
    m_act = evaluate_reranker_scores(act_all, labels_all)
    m_hyb = evaluate_reranker_scores(hyb_all, labels_all)
    m_ast = evaluate_reranker_scores(ast_all, labels_all)

    def _clean(m: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in m.items() if not k.startswith("_")}

    return {
        "pool_file": pool_path.name,
        "plasmid": plasmid_name,
        "n_tasks": m_frz["n_tasks"],
        "mean_pass_at_1": m_frz["mean_pass_at_1"],
        "oracle_pass_at_8": m_frz["oracle_pass_at_k"],
        "frozen_core": {
            **_clean(m_frz),
            "vs_mean_p1": paired_bootstrap_rerank_diff(m_frz["_per_task_top1"], m_frz["_per_task_mean"], n_boot=2000, seed=2026),
            "mean_ms_per_task_k8": round(frz_ms_total / max(len(recs), 1), 2),
            "total_sec": round(frz_ms_total / 1000.0, 2),
        },
        "active": {
            **_clean(m_act),
            "vs_mean_p1": paired_bootstrap_rerank_diff(m_act["_per_task_top1"], m_act["_per_task_mean"], n_boot=2000, seed=2026),
            "mean_ms_per_task_k8": round(act_ms_total / max(len(recs), 1), 2),
            "total_sec": round(act_ms_total / 1000.0, 2),
        },
        "hybrid": {
            **_clean(m_hyb),
            "vs_mean_p1": paired_bootstrap_rerank_diff(m_hyb["_per_task_top1"], m_hyb["_per_task_mean"], n_boot=2000, seed=2026),
            "direct_hybrid_mean_ms_per_task_k8": round(hyb_direct_ms_total / max(min(parity_check_n, len(recs)), 1), 2),
            "parity_max_abs_err": round(max_hybrid_parity_err, 8),
        },
        "ast_majority": {
            **_clean(m_ast),
            "vs_mean_p1": paired_bootstrap_rerank_diff(m_ast["_per_task_top1"], m_ast["_per_task_mean"], n_boot=2000, seed=2026),
        },
        "frozen_vs_active_ci": paired_bootstrap_rerank_diff(m_frz["_per_task_top1"], m_act["_per_task_top1"], n_boot=2000, seed=2026),
        "_frz_per_task": m_frz["_per_task_top1"],
        "_act_per_task": m_act["_per_task_top1"],
        "_hyb_per_task": m_hyb["_per_task_top1"],
    }


def main() -> None:
    """
    @brief Execute Contracts G4-7 and G4-8 on local RTX 4060 GPU and save verified JSON results.
    @invariant Strictly empirical; asserts zero base mutation, exact hybrid parity, and live HTTP 200 contracts.
    """
    t_start = time.time()
    out_dir = REPO_ROOT / "runs" / "gate4_local_runtime"
    out_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "Gate 4 V4.1 benchmark requires local CUDA GPU."
    gpu_name = torch.cuda.get_device_name(0)
    total_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    print(f"[Gate 4 V4.1] GPU={gpu_name} ({total_gib} GiB) | dtype={compute_dtype} | model={model_id}", flush=True)

    # =========================================================================
    # Contract G4-7: V4 Champion (`arm_J3_rft_cft_infonce_2b`) Zero-PEFT & 3-Mode Self-Audit
    # =========================================================================
    j3_dir = REPO_ROOT / "runs" / "gate_j3_onpolicy_fusion"
    j3_ext = j3_dir / "extracted"
    _ensure_j3_extracted(j3_dir / "gate_j3_assets.tar.gz", j3_ext)

    torch.cuda.reset_peak_memory_stats()
    rt = AsgardEndosymbioticRuntime.from_pretrained(model_id, torch_dtype=compute_dtype, device="cuda")
    vram_base_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)

    e_c = rt.load_plasmid("arm_C_rft_cft_2b", j3_ext / "arm_C_rft_cft_2b")
    e_j3 = rt.load_plasmid("arm_J3_rft_cft_infonce_2b", j3_ext / "arm_J3_rft_cft_infonce_2b")
    vram_with_j3_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)

    anchors = default_anchors()
    rt.switch_plasmid(BASE_CORE_ID)
    anc_base = rt.compute_mean_nll(anchors, max_len=256, bs=4)
    rt.switch_plasmid("arm_C_rft_cft_2b")
    anc_c = rt.compute_mean_nll(anchors, max_len=256, bs=4)
    rt.switch_plasmid("arm_J3_rft_cft_infonce_2b")
    anc_j3 = rt.compute_mean_nll(anchors, max_len=256, bs=4)
    rt.switch_plasmid(BASE_CORE_ID)
    anc_base_dormant = rt.compute_mean_nll(anchors, max_len=256, bs=4)
    assert abs(anc_base_dormant - anc_base) < 1e-6, "Base dormancy drift detected!"

    print(
        f"[G4-7 Load] Base={vram_base_gib} GiB (+2 V4 plasmids={vram_with_j3_gib} GiB) | "
        f"AncNLL: base={anc_base:.4f}, C_2b={anc_c:.4f} (d={anc_c - anc_base:+.4f}), "
        f"J3_2b={anc_j3:.4f} (d={anc_j3 - anc_base:+.4f})",
        flush=True,
    )

    j3_blind = _replay_3mode_pool(rt, "arm_J3_rft_cft_infonce_2b", j3_ext / "arm_J3_rft_cft_infonce_2b_blind_samples.jsonl")
    j3_he = _replay_3mode_pool(rt, "arm_J3_rft_cft_infonce_2b", j3_ext / "arm_J3_rft_cft_infonce_2b_humaneval_samples.jsonl")
    c_blind = _replay_3mode_pool(rt, "arm_C_rft_cft_2b", j3_ext / "arm_C_rft_cft_2b_blind_samples.jsonl")
    c_he = _replay_3mode_pool(rt, "arm_C_rft_cft_2b", j3_ext / "arm_C_rft_cft_2b_humaneval_samples.jsonl")

    cross_arm_audited_ci = {
        "mbpp_blind_257_frozen_J3_vs_C": paired_bootstrap_rerank_diff(j3_blind["_frz_per_task"], c_blind["_frz_per_task"], n_boot=2000, seed=2026),
        "mbpp_blind_257_hybrid_J3_vs_C": paired_bootstrap_rerank_diff(j3_blind["_hyb_per_task"], c_blind["_hyb_per_task"], n_boot=2000, seed=2026),
        "humaneval_164_frozen_J3_vs_C": paired_bootstrap_rerank_diff(j3_he["_frz_per_task"], c_he["_frz_per_task"], n_boot=2000, seed=2026),
        "humaneval_164_hybrid_J3_vs_C": paired_bootstrap_rerank_diff(j3_he["_hyb_per_task"], c_he["_hyb_per_task"], n_boot=2000, seed=2026),
    }

    print(
        f"[G4-7 PASS] RTX 4060 arm_J3_rft_cft_infonce_2b:\n"
        f"  MBPP-Blind (257x8): mean={j3_blind['mean_pass_at_1']:.4f} -> "
        f"frozen={j3_blind['frozen_core']['rerank_pass_at_1']:.4f} ({j3_blind['frozen_core']['mean_ms_per_task_k8']}ms/task), "
        f"active={j3_blind['active']['rerank_pass_at_1']:.4f}, hybrid={j3_blind['hybrid']['rerank_pass_at_1']:.4f} "
        f"(vs C_2b_frozen={c_blind['frozen_core']['rerank_pass_at_1']:.4f}, diff={cross_arm_audited_ci['mbpp_blind_257_frozen_J3_vs_C']['diff']:+.4f}, "
        f"p={cross_arm_audited_ci['mbpp_blind_257_frozen_J3_vs_C']['p_two_sided']:.4f})\n"
        f"  HumanEval  (164x8): mean={j3_he['mean_pass_at_1']:.4f} -> "
        f"frozen={j3_he['frozen_core']['rerank_pass_at_1']:.4f} ({j3_he['frozen_core']['mean_ms_per_task_k8']}ms/task), "
        f"active={j3_he['active']['rerank_pass_at_1']:.4f}, hybrid={j3_he['hybrid']['rerank_pass_at_1']:.4f} "
        f"(vs C_2b_frozen={c_he['frozen_core']['rerank_pass_at_1']:.4f}, diff={cross_arm_audited_ci['humaneval_164_frozen_J3_vs_C']['diff']:+.4f})",
        flush=True,
    )

    # =========================================================================
    # Contract G4-8: Real Gate J4 27B VL-JEPA Bridge & SelectiveVisualMonitor on RTX 4060
    # =========================================================================
    bridge_ckpt = REPO_ROOT / "runs" / "gate_j4_27b_vljepa" / "gate_j4_vljepa_bridge.pt"
    assert bridge_ckpt.is_file(), f"Missing Gate J4 bridge checkpoint: {bridge_ckpt}"

    vram_before_bridge_mib = torch.cuda.memory_allocated() / (1024 ** 2)
    t_br_load = time.perf_counter()
    mon_bridge = SelectiveVisualMonitor.from_bridge_checkpoint(bridge_ckpt, device="cuda", mode="vljepa_bridge")
    torch.cuda.synchronize()
    bridge_load_ms = round((time.perf_counter() - t_br_load) * 1000.0, 2)
    vram_after_bridge_mib = torch.cuda.memory_allocated() / (1024 ** 2)
    bridge_vram_delta_mib = round(vram_after_bridge_mib - vram_before_bridge_mib, 2)
    mon_raw = SelectiveVisualMonitor(mode="raw_visual_mean", threshold=0.163224, ema_alpha=0.65)

    # Benchmark real CUDA latency over 200 frames (pooled [5120] & 16-token seq [16, 5120] + query [5120])
    rng = np.random.default_rng(2026)
    pooled_frames = rng.standard_normal((200, 5120)).astype(np.float32)
    seq_frames = rng.standard_normal((200, 16, 5120)).astype(np.float32)
    query_vec = rng.standard_normal((5120,)).astype(np.float32)

    # Warmup
    for i in range(10):
        mon_bridge.step(pooled_frames[i])
        mon_bridge.step(seq_frames[i], query_feats=query_vec)
        mon_raw.step(seq_frames[i])
    torch.cuda.synchronize()

    mon_bridge.reset()
    br_pooled_ms: List[float] = []
    for i in range(200):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mon_bridge.step(pooled_frames[i])
        torch.cuda.synchronize()
        br_pooled_ms.append((time.perf_counter() - t0) * 1000.0)

    mon_bridge.reset()
    br_seq_ms: List[float] = []
    for i in range(200):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mon_bridge.step(seq_frames[i], query_feats=query_vec)
        torch.cuda.synchronize()
        br_seq_ms.append((time.perf_counter() - t0) * 1000.0)

    mon_raw.reset()
    raw_seq_ms: List[float] = []
    for i in range(200):
        t0 = time.perf_counter()
        mon_raw.step(seq_frames[i])
        raw_seq_ms.append((time.perf_counter() - t0) * 1000.0)

    # Verify streaming selective-decoding behavior over a 40-frame stream with 4 semantic shifts (at t=10,20,30,35)
    base_states = [rng.standard_normal(5120).astype(np.float32) for _ in range(5)]
    base_states = [v / max(float(np.linalg.norm(v)), 1e-8) for v in base_states]
    stream_frames = []
    state_idx = 0
    for t in range(40):
        if t in (10, 20, 30, 35):
            state_idx += 1
        stream_frames.append((base_states[state_idx] + 0.03 * rng.standard_normal(5120)).astype(np.float32))

    # Attach real Gate J4 bridge monitor to live runtime & test live OpenAI HTTP server
    rt.attach_visual_monitor(mon_bridge)
    rt.switch_plasmid("arm_J3_rft_cft_infonce_2b")
    srv = start_server(rt, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        http_bridge_triggers: List[int] = []
        http_step_ms: List[float] = []
        for idx_f, vec in enumerate(stream_frames):
            dec_resp = _http_json(
                f"{base_url}/v1/asgard/visual_step",
                {"visual_features": vec.tolist(), "reset": (idx_f == 0)},
            )
            http_step_ms.append(float(dec_resp["latency_ms"]))
            if dec_resp["should_decode"]:
                http_bridge_triggers.append(idx_f)

        # Also verify live best_of_n=4 Frozen-Core Self-Audit on arm_J3_rft_cft_infonce_2b over HTTP
        chat_j3_bon = _http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "arm_J3_rft_cft_infonce_2b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Write a Python function `sum_even(nums)` returning the sum of all even integers in `nums`.",
                    }
                ],
                "max_tokens": 96,
                "temperature": 0.6,
                "best_of_n": 4,
                "audit_mode": "frozen_core",
            },
        )
        tel_j3 = chat_j3_bon["asgard_telemetry"]
        assert tel_j3["selected_plasmid"] == "arm_J3_rft_cft_infonce_2b"
        assert tel_j3["best_of_n"] == 4 and len(tel_j3["audit_scores"]) == 4

        health_live = _http_json(f"{base_url}/health?verify=1")
        assert health_live["base_integrity"]["integrity_ok"] is True
        assert health_live["base_integrity"]["mismatches"] == 0
        assert health_live["visual_monitor"]["bridge_params"] == mon_bridge.status_dict()["bridge_params"]
        assert health_live["visual_monitor"]["bridge_params"] > 8_000_000
        assert health_live["visual_monitor"]["frames_seen"] == 40
    finally:
        srv.shutdown()
        srv.server_close()

    integrity_final = rt.verify_base_integrity()
    assert integrity_final["integrity_ok"] and integrity_final["mismatches"] == 0
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    print(
        f"[G4-8 PASS] Real 27B VL-JEPA Bridge ({mon_bridge.status_dict()['bridge_params']:,} params, "
        f"vram_delta={bridge_vram_delta_mib} MiB, load={bridge_load_ms}ms) on RTX 4060:\n"
        f"  CUDA monitor latency: bridge_pooled={np.mean(br_pooled_ms):.3f}ms (p95={np.percentile(br_pooled_ms, 95):.3f}ms) | "
        f"bridge_seq16+q={np.mean(br_seq_ms):.3f}ms (p95={np.percentile(br_seq_ms, 95):.3f}ms) | "
        f"raw_visual_mean={np.mean(raw_seq_ms):.3f}ms\n"
        f"  HTTP /v1/asgard/visual_step 40-frame stream: triggers={http_bridge_triggers} "
        f"(reduction={40.0 / max(len(http_bridge_triggers), 1):.2f}x) | "
        f"HTTP J3 best_of_4 audit={tel_j3['audit_ms']}ms | peak_vram={peak_vram_gib} GiB | sha256_mismatches=0",
        flush=True,
    )

    def _strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    payload = {
        "gate": "Gate_4_V41_RTX4060_J3_J4_Integration",
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_total_gib": total_gib,
            "compute_dtype": str(compute_dtype),
            "model_id": model_id,
            "vram_base_gib": vram_base_gib,
            "vram_with_2_v4_plasmids_gib": vram_with_j3_gib,
            "peak_vram_gib": peak_vram_gib,
        },
        "g4_7_v4_champion_j3_self_audit": {
            "plasmid_c_meta": {"layers": e_c.num_layers, "params": e_c.total_params, "sha256": e_c.sha256[:16]},
            "plasmid_j3_meta": {"layers": e_j3.num_layers, "params": e_j3.total_params, "sha256": e_j3.sha256[:16]},
            "anchor_nll_36": {
                "base": round(anc_base, 5),
                "arm_C_rft_cft_2b": round(anc_c, 5),
                "arm_C_delta": round(anc_c - anc_base, 5),
                "arm_J3_rft_cft_infonce_2b": round(anc_j3, 5),
                "arm_J3_delta": round(anc_j3 - anc_base, 5),
                "dormancy_drift": round(abs(anc_base_dormant - anc_base), 8),
            },
            "arm_J3_mbpp_blind_257x8": _strip_private(j3_blind),
            "arm_J3_humaneval_164x8": _strip_private(j3_he),
            "arm_C_mbpp_blind_257x8": _strip_private(c_blind),
            "arm_C_humaneval_164x8": _strip_private(c_he),
            "cross_arm_audited_ci": cross_arm_audited_ci,
        },
        "g4_8_j4_vljepa_selective_monitor": {
            "checkpoint_path": str(bridge_ckpt.relative_to(REPO_ROOT)),
            "checkpoint_model_id": mon_bridge.checkpoint_model_id,
            "bridge_params": mon_bridge.status_dict()["bridge_params"],
            "calibrated_tau": mon_bridge.threshold,
            "bridge_load_ms": bridge_load_ms,
            "bridge_vram_delta_mib": bridge_vram_delta_mib,
            "cuda_latency_200_frames_ms": {
                "vljepa_bridge_pooled_5120_mean": round(float(np.mean(br_pooled_ms)), 4),
                "vljepa_bridge_pooled_5120_p95": round(float(np.percentile(br_pooled_ms, 95)), 4),
                "vljepa_bridge_seq16_query_mean": round(float(np.mean(br_seq_ms)), 4),
                "vljepa_bridge_seq16_query_p95": round(float(np.percentile(br_seq_ms, 95)), 4),
                "raw_visual_mean_seq16_mean": round(float(np.mean(raw_seq_ms)), 4),
                "raw_visual_mean_seq16_p95": round(float(np.percentile(raw_seq_ms, 95)), 4),
            },
            "http_live_verification": {
                "stream_40_frames_triggers": http_bridge_triggers,
                "stream_40_frames_decode_reduction_x": round(40.0 / max(len(http_bridge_triggers), 1), 3),
                "stream_40_frames_mean_step_ms": round(float(np.mean(http_step_ms)), 4),
                "j3_best_of_4_telemetry": tel_j3,
                "health_visual_monitor": health_live["visual_monitor"],
                "health_base_integrity": health_live["base_integrity"],
            },
        },
        "base_integrity_final": integrity_final,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }
    res_path = out_dir / "gate4_v41_local_bench_results.json"
    atomic_write_json(res_path, payload)
    print(f"[Gate 4 V4.1 ALL CONTRACTS PASS] Saved {res_path} in {payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
