# Asgard-LLM Gate 3 Scale Migration Audit Report (`Qwen/Qwen3.8-27B` + `OLMo-3.1-32B` + `OLMo-3-7B` ALL PASS)

> **Status**:
> - **Gate 3 Full 27B (`Qwen/Qwen3.8-27B`, 27.36B hybrid DeltaNet + Full-Attn + Vision + MTP, Colab T4 High-RAM)**: **4/4 CONTRACTS PASS** (`DONE_RC=0`, `373.3s`, `0.87` Compute Units, Colab stopped).
> - **Gate 3 Full 32B Safety Track (`allenai/Olmo-3.1-32B-Think`, 32.23B dense, 64 layers, Colab NVIDIA L4 `22.03 GiB` `torch.bfloat16`)**: **3/3 APPLICABLE CONTRACTS PASS** (`GATE3_OLMO32B_RC=0`, `386.0s`, `0.15` Compute Units, `peak_vram=18.78 GiB`, Colab stopped: `No active sessions found on server.`).
> - **Gate 3 7B Pilot (`allenai/Olmo-3-7B-Think`, 7.3B real weights, Colab T4)**: **PASS** (`DONE_RC=0`, `374.4s`).
> **Artifacts**: [gate3_qwen38_27b_results.json](../../runs/gate3/gate3_qwen38_27b_results.json), [gate3_olmo31_32b_results.json](../../runs/gate3/gate3_olmo31_32b_results.json), [colab_gate3_olmo31_32b.log](../../runs/gate3/colab_gate3_olmo31_32b.log), [colab_t4hm_gate3_qwen38_27b.log](../../runs/gate3/colab_t4hm_gate3_qwen38_27b.log), [gate3_olmo3_7b_results.json](../../runs/gate3/gate3_olmo3_7b_results.json), [asgard_qwen38_host.py](../../src/asgard_qwen38_host.py), [asgard_qwen38_qlora.py](../../src/asgard_qwen38_qlora.py), [run_gate3_scale_colab.py](../../mvk_gate1/run_gate3_scale_colab.py).

---

## 1. Key Engineering Fixes Verified During 27B Hardware Bring-Up

1. **3D MRoPE Compatibility (`asgard_qwen38_host.py`)**: `Qwen3_5TextRotaryEmbedding` requires 3D `position_ids [3, B, T]` (`mrope_section=[11, 11, 10]`); patched `Qwen38MTPSidecar.compute_aligned_mtp_kl()` with automatic 3D-MRoPE / 2D-RoPE fallback and cross-device buffer alignment.
2. **Surgical Zero-Breach 27B Memory Placement (`asgard_qwen38_qlora.py`)**: Meta-model parameter accounting of `Qwen/Qwen3.8-27B` (`27.36B`) showed all 64 layers' heavy linears (`17.784B`) take only `9.11 GiB` in 4-bit NF4 + `1.88 GiB` for 16 full-attention `q_proj` (`10.99 GiB` total on GPU). Placing ONLY already-frozen unquantized modules (`visual 0.86 GiB`, `embed_tokens 2.37 GiB`, `lm_head 2.37 GiB`, `48 × linear_attn 10.36 GiB`) in `50 GiB` High-RAM enabled **full 27B verification on a 15 GiB T4 with ZERO weakened quantization or freeze assertions**.
3. **Accelerate Meta-Offload Device Resolution & Fragmentation Guard**: Added `_safe_module_exec_device()` (preventing `.to('meta')` on offloaded hooks) and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + post-G3-2 cache release, keeping 27B training peak VRAM at **`13.10 GiB`**.

---

## 2. Verified Real Hardware Results — `Qwen/Qwen3.8-27B` (27.36B, Tesla T4 High-RAM)

| Contract | Metric | Verified Real 27B Result | Status |
| :--- | :--- | :--- | :---: |
| **G3-1 Selective QLoRA Invariants** | Heavy linears NF4 / Sensitive linears FP16 | **`208` NF4 (`17.784B`) / `367` FP16 (`9.573B`)**; **0 breaches**, `mtp_sidecar_loaded_bf16 = True` | **PASS** |
| **G3-1 Freeze Invariants** | Trainable LoRA / Frozen DeltaNet & Visual | **`25,952,256` LoRA (`80` layers, `r=16`)**; **`5,562,051,072` DeltaNet + `460,730,096` visual frozen (`0` leaks)** | **PASS** |
| **G3-1 GPU Static VRAM** | Actual allocated on T4 (`14.56 GiB`) | **`11.31 GiB`** (loaded in `193.2s` from local cache) | **PASS** |
| **G3-2 `mtp.fc` Concat Order** | Real 27B `mtp.*` weights `KL([emb, h])` vs `KL([h, emb])` | **`KL([emb, h]) = 0.414819` vs `KL([h, emb]) = 13.405352`** → **`selected_order = 'emb_hidden'` (`32.316×` separation!)** | **PASS** |
| **G3-3 Telemetry + ChunkedVIB** | `outlier_removed_rankme` / DeltaNet / MTP KL / 3-step peak VRAM | `erank: 58.1203 → 58.1204`, `deltanet_norm: 26.934 → 26.933`, `plasmid_erank: 0.0 → 13.314`, `mtp_kl: 0.6132 → 0.6129`; 3 steps (`248K` vocab ChunkedVIB) `losses=[0.5716, 0.6639, 0.8504]` in `30.95s`, **peak VRAM `13.10 GiB`** | **PASS** |
| **G3-4 Gate 2B Soft Surgery** | 80-layer surgery speed, retention & cov reduction | **`0.53s`**, **`99.71%` Frob retention**, **`34,635.95×`** median anchor cov reduction, `AncNLLΔ: -0.0016 → -0.0012` | **PASS** |

> **Scope & Environment Boundaries**:
> - **G3-4 Bring-Up vs. Multi-Epoch Forgetting**: G3-3 ran 3 micro-steps (`bs=1`) on T4 to verify real 27B forward/backward + 248K-vocab `ChunkedVIBReadoutLoss` (`13.10 GiB` peak) and 80-layer Soft Null-Space projection (`0.53s`, `99.71%` energy retained, `34,635.95×` anchor covariance compression). Because 3 micro-steps did not yet induce positive forgetting (`pre_surgery_anchor_nll_delta = -0.0016`), true multi-epoch 27B forgetting recovery and blind Pass@1 gain remain `[NOT VERIFIED]` (requires `>=A100` multi-epoch run).
> - **Reference Kernel Fallback**: On T4 without `causal_conv1d` / `flash-linear-attention`, DeltaNet ran on reference PyTorch kernels (`30.95s/3 steps` is a functional bring-up time, not an A100/H100 + FLA throughput figure).
> - **T4 Compute Dtype**: On Tesla T4 (`cc=7`), unquantized weights ran in `torch.float16` (`9.573B` non-NF4 params; `verify_qlora_quant_invariants()` now reports separate `fp16_only_params_B` and `bf16_only_params_B`).

---

## 3. Verified Real Hardware Results — `allenai/Olmo-3-7B-Think` (7.3B Pilot, Tesla T4)

| Contract | Metric | Verified 7.3B Result | Status |
| :--- | :--- | :--- | :---: |
| **G3-1 Selective QLoRA Invariants** | Heavy linears NF4 / Sensitive linears FP16 | `128` NF4 (`5.939B`) / `33` FP16 (`q_proj + lm_head`, `1.359B`); **0 breaches** | **PASS** |
| **G3-1 Freeze & Static VRAM** | Trainable LoRA / Allocated VRAM | `11,927,552` LoRA (`64` layers, `r=16`); **`5.43 GiB`** static VRAM | **PASS** |
| **G3-3 Telemetry + ChunkedVIB** | `outlier_removed_rankme` / 3-step peak VRAM | `erank = 184.20`, `plasmid_erank = 13.29`; 3 steps `1.89s`, **peak VRAM `7.15 GiB`** | **PASS** |
| **G3-4 Gate 2B Soft Surgery** | 64-layer surgery speed, retention & AnchorNLLΔ | **`0.32s`**, **`99.35%` Frob retention**, **`10,063×`** cov reduction, `AncNLLΔ: -0.0035 → -0.00002` | **PASS** |

---

## 4. Verified Real Hardware Results — `allenai/Olmo-3.1-32B-Think` (32.23B Dense Safety Track, NVIDIA L4 `22.03 GiB`)

Using `build_dense_io_cpu_offload_device_map()` (`offload_io=True` placing all 64 dense transformer layers on L4 GPU while offloading frozen `embed_tokens` + `lm_head` to CPU), `allenai/Olmo-3.1-32B-Think` passed every applicable Gate 3 contract with **0 quantization/freeze breaches** in `386.0s` (`0.15` Compute Units):

| Contract | Metric | Verified Real 32.23B Result (`NVIDIA L4`, `torch.bfloat16`) | Status |
| :--- | :--- | :--- | :---: |
| **G3-1 Selective QLoRA Invariants** | Heavy linears NF4 / Sensitive linears BF16 | **`256` NF4 (`29.528B`) / `65` BF16 (`2.706B`, `fp16_only=0.0`)**; **0 breaches** | **PASS** |
| **G3-1 Freeze & Static VRAM** | Trainable LoRA / Allocated VRAM | **`44,040,192` LoRA (`128` layers, `r=16`)**; **`17.48 GiB`** static VRAM (`load=347.5s`) | **PASS** |
| **G3-2 MTP Concat Order** | `mtp.*` sidecar applicability | `applicable = False` (pure dense Transformer without MTP head) | **N/A** |
| **G3-3 Telemetry + ChunkedVIB** | `outlier_removed_rankme` / 3-step peak VRAM | `erank: 56.9479 → 56.9418`, `anisotropy: 0.5468 → 0.5465`, `plasmid_erank: 0.0 → 13.4124`; 3 steps `losses=[1.4272, 1.4773, 1.5765]` in **`7.28s`** (`2.43s/step`), **peak VRAM `18.78 GiB`** | **PASS** |
| **G3-4 Gate 2B Soft Surgery** | 128-layer surgery speed, retention & cov reduction | **`0.78s`**, **`99.55%` Frob retention**, **`18,910.94×`** median anchor cov reduction, `AncNLLΔ: -0.0158 → -0.0042` | **PASS** |

> **Scope Boundary**: Like the 27B run, G3-3 executed 3 micro-steps (`bs=1`) verifying real 32.23B BF16 QLoRA forward/backward + `ChunkedVIBReadoutLoss` (`18.78 GiB` peak on L4) and 128-layer Gate 2B Soft Null-Space projection (`0.78s`, `99.55%` energy retained). Multi-epoch 32B forgetting recovery and blind Pass@1 uplift remain `[NOT VERIFIED]`.
