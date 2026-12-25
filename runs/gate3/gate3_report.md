# Asgard-LLM Gate 3 Scale Migration Audit Report (OLMo-3-7B Pilot PASS; 27B/32B Pending A100/H100 Capacity)

> **Status**:
> - **Gate 3 Pilot (`allenai/Olmo-3-7B-Think`, 7.3B real weights, Colab T4)**: **PASS** (`DONE_RC=0`, `374.4s`, Colab stopped: `No active sessions found on server.`).
> - **Gate 3 Full 27B/32B (`Qwen/Qwen3.8-27B` + `mtp.fc` concat-order check & `allenai/Olmo-3.1-32B-Think`)**: **`[NOT VERIFIED]`** (Colab `A100` & `L4` returned temporary `HTTP 503` capacity limit; code is audited, patched, and auto-selects `Qwen/Qwen3.8-27B` when GPU VRAM `>= 38 GiB`).
> **Artifacts**: [gate3_olmo3_7b_results.json](../../runs/gate3/gate3_olmo3_7b_results.json), [asgard_qwen38_host.py](../../src/asgard_qwen38_host.py), [asgard_qwen38_qlora.py](../../src/asgard_qwen38_qlora.py), [run_gate3_scale_colab.py](../../mvk_gate1/run_gate3_scale_colab.py).

---

## 1. Pre-Flight Code Audit Fixes Applied Before Hardware Execution

1. **Massive-Activation-Safe RankMe (`asgard_qwen38_host.py`)**: Replaced Gate-2A-falsified naive `raw_cov_erank` in `_activation_erank_and_anisotropy()` with `outlier_removed_rankme` (`outlier_top_k=2`).
2. **Mandatory 1-Step `mtp.fc` Concat-Order Verifier (`asgard_qwen38_host.py`)**: Added `Qwen38MTPSidecar.verify_mtp_concat_order()` comparing `KL([emb, h])` vs `KL([h, emb])` on real checkpoint `mtp.*` weights.
3. **Dual-Track Host Compatibility (`asgard_qwen38_qlora.py` & `asgard_qwen38_host.py`)**: Added `_build_meta_model_from_config()` and `_auto_load_host_model()` supporting both multimodal `AutoModelForImageTextToText` (`Qwen3.8-27B`) and text-only `AutoModelForCausalLM` (`OLMo 3 / 3.1`, `Qwen3`).
4. **Gate 2B Right Anchor Soft Null-Space Surgery (`asgard_qwen38_host.py`)**: Upgraded `sanitize_active_plasmid()` to execute factorized `apply_factorized_nullspace_surgery()` across scaled QLoRA hosts without dense `[d_out, d_in]` allocations.

---

## 2. Verified Real Hardware Results (`allenai/Olmo-3-7B-Think`, Tesla T4 14.56 GiB)

| Contract | Metric | Verified Result | Status |
| :--- | :--- | :--- | :---: |
| **G3-1 Selective QLoRA Invariants** | Heavy linears NF4 / Sensitive linears FP16 | `128` NF4 (`5.939B`) / `33` FP16 (`q_proj + lm_head`, `1.359B`); **0 breaches** | **PASS** |
| **G3-1 Freeze Invariants** | Trainable LoRA / Base leakage | `11,927,552` LoRA (`64` layers, `r=16`); **0 base/QKV trainable** | **PASS** |
| **G3-1 Static Weight VRAM** | Actual allocated vs analytical estimate | **`5.43 GiB`** allocated (analytical `5.57 GiB`, within `2.5%`) | **PASS** |
| **G3-2 `mtp.fc` Concat Order** | Real `Qwen/Qwen3.8-27B` `mtp.*` check | Not applicable on `Olmo-3-7B`; **`[NOT VERIFIED]`** pending A100/H100 | **DEFERRED (A100 503)** |
| **G3-3 Telemetry + ChunkedVIB** | `outlier_removed_rankme` / 3-step peak VRAM | `erank = 184.20 → 184.20`, `plasmid_erank = 13.29`; 3 steps `1.89s`, **peak VRAM `7.15 GiB`** (`+1.72 GiB` over static!) | **PASS** |
| **G3-4 Gate 2B Soft Surgery** | 64-layer surgery speed, retention & AnchorNLLΔ | **`0.32s`**, **`99.35%` Frob retention**, **`10,063×`** median anchor cov reduction, `AncNLLΔ: -0.0035 → -0.00002` | **PASS** |

---

## 3. Exact Unblock Command for Full 27B (`Qwen/Qwen3.8-27B`) on A100/H100

When Colab A100 (40/80 GiB) or Runpod 48/80 GiB GPU capacity is available, run `mvk_gate1/run_gate3_scale_colab.py` unmodified (auto-selects `Qwen/Qwen3.8-27B` when `total_gib >= 38.0`, or set `GATE3_MODEL_ID=allenai/Olmo-3.1-32B-Think` for the 32B safety track).
