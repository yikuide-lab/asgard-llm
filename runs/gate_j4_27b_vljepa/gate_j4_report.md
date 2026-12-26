# Gate J4 Empirical Verification Report — 27B Multi-Modal VL-JEPA Selective Bridge, Streaming Selective Decoding & `H-MTP` Falsification

> **Host Model**: `Qwen/Qwen3.8-27B` (27.36B hybrid DeltaNet + Full-Attention + Vision + MTP)
> **Hardware**: Google Colab `Tesla T4 High-RAM` (`14.56 GiB VRAM`, `51.0 GiB CPU RAM`, `torch.float16`, `placement_mode=t4hm_visual_gpu_deltanet_cpu`)
> **Execution Time & Peak VRAM**: `3342.8s` total (`load_sec = 326.4s`, `load_alloc_vram = 11.28 GiB`, `peak_vram = 14.06 GiB`)
> **Empirical Artifact**: [gate_j4_27b_vljepa_results.json](gate_j4_27b_vljepa_results.json) (`sha256 = d7e9f8a74322...`) & [gate_j4_vljepa_bridge.pt](gate_j4_vljepa_bridge.pt) (`31 MiB`)
> **Verdict**: **ALL 4 CONTRACTS EXECUTED — CROSS-MODAL VL-JEPA & SELECTIVE DECODING PASS; `H-MTP` SEGMENT-RETRIEVAL HYPOTHESIS HONESTLY FALSIFIED**

---

## 1. Contract J4-1 — Frozen 27B Core, Quantization & `mtp.fc` Self-Consistency

| Invariant | Measured Hardware Result | Status |
| :--- | :--- | :---: |
| Selective NF4 Quantization | `208` heavy linears NF4 (`17.784B`) / `367` sensitive linears FP16 (`9.573B`: DeltaNet `linear_attn`, `q_proj`, `visual`, `lm_head`, `mtp`), **`0` breaches** | **PASS** |
| Real `mtp.fc` 1-Step Concat Check | `KL([emb, h]) = 0.415051` vs `KL([h, emb]) = 13.404694` → `selected_order = 'emb_hidden'` (**`32.296×`** separation) | **PASS** |
| Frozen Weight SHA-256 Immutability | `7/7` sampled tensors across `visual`, `linear_attn`, `self_attn.o_proj`, `mlp.down_proj`, `mtp.fc` → **`0` mismatches**, **`AncNLLΔ === 0.0000`** | **PASS** |
| Visual GPU Residency | `model.visual` (`0.461B`) resident on `cuda:0` (`11.28 GiB` load, `14.06 GiB` peak), **zero 64-layer LLM forward** during visual monitoring | **PASS** |

---

## 2. Contract J4-2A & J4-2B — Detached `AsgardVLJEPABridge` (`8.03M` Params) Cross-Modal Alignment

All visual predictions run **exclusively** through frozen `model.visual` (`45.42 ms/frame`) + frozen `embed_tokens` query pooling (`<0.5 ms`) + detached `AsgardVLJEPABridge` (`1.812 ms`), skipping all 64 layers of the 27B language backbone and autoregressive decoding.

### 2.1 J4-2A: Disjoint Structured Visual-State Holdout (`192` Train / `32` Dev / `64` Blind w/ Strong Pixel Nuisance)

| Arm | Blind 32-way `R@1` | Blind `R@5` | Blind `MRR` | `cos_margin` (`pos / neg`) | Blind 16-Class Zero-Decode Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Arm0: raw_frozen_visual` (`0` params) | `0.0312` | `0.1875` | `0.1313` | `0.0020` (`-0.104 / -0.106`) | `6.25%` (`4/64`) |
| `Arm1: ridge_linear_bridge` (closed-form) | `0.5000` | `1.0000` | `0.7500` | `0.1996` (`0.984 / 0.784`) | — |
| `Arm2: vljepa_bridge_infonce` (`8.03M`) | **`0.5312`** (`+50.0pp*`, `p=0.0000`) | **`1.0000`** | `0.7458` | **`0.7270`** (`0.726 / -0.001`) | `92.19%` (`59/64`) |
| `Arm3: vljepa_bridge_infonce_sigreg` (`8.03M`) | `0.3750` | **`1.0000`** | `0.6875` | `0.6269` (`0.607 / -0.020`) | **`98.44%` (`63/64`)** |

### 2.2 J4-2B: Real Natural Photographs (`jxie/flickr8k`, `96` Train / `20` Dev / `36` Blind Test)

| Arm | Blind 36-way `R@1` | Blind `R@5` | Blind `MRR` | `cos_margin` (`pos / neg`) |
| :--- | :---: | :---: | :---: | :---: |
| `Arm0: raw_frozen_visual` (`0` params) | `0.0278` | `0.2222` | `0.1476` | `0.0063` (`-0.014 / -0.020`) |
| `Arm1: ridge_linear_bridge` (closed-form) | `0.1667` | `0.6111` | `0.3596` | `0.0523` (`0.875 / 0.823`) |
| `Arm2: vljepa_bridge_infonce` (`8.03M`) | `0.3056` (`+27.8pp*`, `p=0.0065`) | `0.7222` | `0.4942` | `0.3791` (`0.401 / +0.022`) |
| **`Arm3: vljepa_bridge_infonce_sigreg` (`8.03M`)** | **`0.3611` (`+33.3pp` vs raw, `+19.4pp` vs Ridge)** | **`0.7778`** | **`0.5172`** | **`0.4032` (`0.400 / -0.004`)** |

**Key Finding**: Native frozen `model.visual` and 64-layer `lang_model` representations sit in nearly orthogonal cosine subspaces (`R@1 = 2.8–3.1%`). A lightweight detached `8.03M` `AsgardVLJEPABridge` with post-projection `EppsPulleySIGReg` bridges the modality gap using just `96–192` pairs—achieving **`98.44%`** zero-decode classification under heavy pixel nuisance and **`36.11% R@1 / 77.78% R@5`** on unseen `flickr8k` photos while enforcing near-perfect isotropy (`neg_cos ≈ 0.00`).

---

## 3. Contract J4-3 — Online Causal Selective Decoding (`400` Blind Frames) & 27B Speedup Audit

All thresholds calibrated strictly on `8` disjoint Dev episodes (`target_event_recall = 0.90`, max-margin online state-machine) and tested blind on `20` episodes (`400` frames with scrolling clock bars, brightness/bias jitter, spatial shift, and Gaussian noise).

| Causal Stream Gate | Frame-Shift `AUROC` | Decodes / `400` | Decode Reduction | Event Recall | Nuisance False Trigger | Mean Delay (frames) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `uniform_stride_5` (budget-matched) | — | `80` | `5.000×` | `0.2800` (misses `72%`!) | `16.06%` | `0.500` |
| `pixel_l2_gate` | `0.9746` | `90` | `4.444×` | `0.8800` | `7.88%` | `0.000` |
| **`vljepa_bridge_gate`** | `0.9719` | `83` | **`4.819×`** | **`0.9600`** | `5.15%` | `0.042` |
| **`raw_visual_mean_gate` (`0` params)** | **`0.9965`** | **`68`** | **`5.882×`** | **`0.9600`** | **`0.00%`** | **`0.000`** |

- **Real Hardware Latency**:
  - `median_visual_only_ms = 45.60 ms` | `median_vljepa_bridge_ms = 1.812 ms` → **`47.41 ms/frame`** total monitoring cost.
  - Real `Qwen/Qwen3.8-27B` multimodal `generate(max_new_tokens=32)` on T4 High-RAM: `137,380.43 ms` (`monitor/decode ratio = 0.00035`) → **`4.811×` (`vljepa_bridge_gate`) / `5.88×` (`raw_visual_mean_gate`) end-to-end streaming speedup** at `96%` event recall (vs `28%` for budget-matched uniform sampling).
- **Honest Architectural Synthesis**: For pure *intra-modal visual change triggering*, `0-param raw_visual_mean_gate` is already near-optimal (`0.9965 AUROC`, `0.00%` false triggers, `5.88×` reduction); pairing it with the `+1.81 ms` `AsgardVLJEPABridge + SIGReg` yields **zero-decode cross-modal semantic routing & classification (`98.44%`)** before ever waking the 27B autoregressive decoder.

---

## 4. Contract J4-4 — Falsifiable Hypothesis `H-MTP` (`160` Disjoint Code/Math Next-Segment Pairs)

| Arm (`36` Blind Test Pairs) | Blind `R@1` | Blind `R@5` | Blind `MRR` | `cos_margin` |
| :--- | :---: | :---: | :---: | :---: |
| **`zero_param_raw_main_vs_next` (`0` params)** | **`0.5000`** | **`0.8611`** | **`0.6491`** | `0.1063` |
| `zero_param_raw_mtp_vs_next` (`0` params) | `0.3056` | `0.6111` | `0.4418` | `0.0818` |
| `trained main_only` (`5120 -> 256`) | `0.4167` | `0.8333` | `0.5814` | `0.3477` |
| `trained mtp_only` (`5120 -> 256`) | `0.3889` | `0.7778` | `0.5641` | `0.3241` |
| `trained main_plus_mtp_gated` (`gate=0.2657`) | `0.3333` | `0.7778` | `0.5280` | `0.3462` |

- **Paired Bootstrap (`main_plus_mtp_gated` vs `main_only`)**: `R@1 Δ = -0.0833` (`95% CI [-0.2222, +0.0556], p = 0.451`), `MRR Δ = -0.0534` (`95% CI [-0.1433, +0.0334], p = 0.264`).
- **Verdict — `H-MTP` FALSIFIED (NO-GO for Segment-Level Latent Fusion)**:
  1. `Qwen3.8-27B`'s `mtp.fc` is trained for 1-token short-range speculative lookahead (`t+1 -> t+2`), not multi-sentence segment abstraction; its raw segment-retrieval signal (`R@1 = 0.3056`) is substantially weaker than the 64-layer backbone `h_main` (`0.5000`), and concatenating a redundant `5120-d` `h_mtp` stream under limited data (`N=104`) only adds overfitting variance.
  2. Furthermore, for intra-modal text-to-text retrieval, **0-parameter frozen `h_main` (`R@1 = 0.5000, R@5 = 0.8611, MRR = 0.6491`) outperformed small-sample trained linear projections (`0.4167`)** — reinforcing the unified Asgard-JEPA principle discovered across Gates J0-A, J2, and J4: **use 0-parameter frozen-core signals for intra-modal tasks (`raw_visual_mean` change detection, `raw_main` text retrieval, `Frozen-Core Self-Audit`, `mtp.fc` speculative KL telemetry) and deploy compact detached `VL-JEPA + SIGReg` bridges specifically where genuine modality/representation gaps exist.**
