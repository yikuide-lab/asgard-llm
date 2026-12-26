# Asgard-JEPA (V4) Gate J1 Real Blind Code Generation Falsification Report

> **Status**: **COMPLETED ON COLAB `NVIDIA L4` (`torch.bfloat16`, `GATE_J1_RC=0`, `2364.0s`, `1.66 CU`, Colab stopped: `No active sessions found on server.`)**
> **Artifacts**: [gate_j1_blind_results.json](../../runs/gate_j1_blind/gate_j1_blind_results.json), [colab_gate_j1.log](../../runs/gate_j1_blind/colab_gate_j1.log), [run_gate_j1_blind_colab.py](../../mvk_gate1/run_gate_j1_blind_colab.py).

---

## 1. 2×3 Factorial Blind Evaluation (`MBPP-Blind N=257, k=8` & `HumanEval N=164, k=8`, Same vLLM Engine)

Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`r=32`, 421 zero-overlap `MBPP-Train` gold pairs, 210 opt steps, `base_sha256_zero_mutation = True`):

| Target | Peak VRAM | `AncNLLΔ` | `Dev-43` Ret `R@1` (`margin` / `RankMe`) | `MBPP-Blind@1` (`@8`) | `HumanEval@1` (`@8`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_gen0` (Frozen Base) | — | `+0.0000` | `30.2%` (`+0.081` / `35.8`) | `0.6269` (`0.7782`) | **`0.6486`** (`0.8476`) |
| `arm_A_pure_ntp_raw` | `4.143 GiB` | `-0.0090` | `47.7%` (`+0.088` / `36.5`) | `0.6177` (`0.8093`) | `0.5716` (`0.8171`) |
| `arm_A_pure_ntp_2b` (Gate 2B) | — | `-0.0051` | `41.9%` (`+0.085` / `35.9`) | `0.6323` (`0.8093`) | `0.6067` (**`0.8659`**) |
| `arm_B4_mean_sigreg_raw` | `4.150 GiB` | `-0.0502` | `86.1%` (`+0.173` / `38.2`) | `0.6104` (`0.7860`) | `0.5541` (`0.8293`) |
| `arm_B4_mean_sigreg_2b` (Gate 2B) | — | `+0.0007` | `74.4%` (`+0.138` / `37.4`) | `0.6338` (**`0.8249`**) | `0.5968` (`0.8476`) |
| `arm_B5_mean_infonce_raw` | `4.150 GiB` | `+0.0869` | **`98.8%`** (`+0.399` / `39.1`) | `0.6143` (`0.8054`) | `0.5434` (`0.8110`) |
| **`arm_B5_mean_infonce_2b` (Gate 2B)** | — | **`+0.0003`** | **`95.4%`** (`+0.261` / `38.3`) | **`0.6469`** (`0.8171`) | **`0.6166`** (`0.8293`) |

---

## 2. Paired Task-Level Bootstrap 95% CIs & Scientific Verdict

- **`B5_infonce_2b` vs `A_2b`**: `MBPP-Blind@1 = +0.0146` (`95% CI [-0.0063, +0.0350]`), `HumanEval@1 = +0.0099` (`95% CI [-0.0183, +0.0389]`). Best overall trained arm on BOTH `Blind@1` and `HE@1`, and the ONLY trained arm whose `HE@1 vs base` 95% CI includes `0` (`[-0.0663, +0.0038]`), with `95.4%` held-out Prompt↔Code retrieval `R@1` (`259.5×` anchor covariance compression, `AncNLLΔ=+0.0003`). However, pairwise 95% CIs vs `A_2b` still span `0` (directional positive signal, not yet $p<0.05$).
- **`B4_sigreg_2b` vs `A_2b`**: `MBPP-Blind@1 = +0.0015` (`[-0.0185, +0.0204]`), `HumanEval@1 = -0.0099` (`[-0.0404, +0.0206]`). Strong `Dev-43` retrieval (`74.4%`) and highest `Blind@8` (`0.8249`, 212/257), but **NO-GO as a standalone Pass@1 training regularizer**.
- **Gate 2B Soft Null-Space Surgery Synergistic Effect**: Surgery lifted EVERY arm simultaneously (`Blind@1`: `+1.46%` to **`+3.26%`**; `HE@1`: `+3.51%` to **`+7.32%`** on `B5_infonce`), stripping off-policy forgetting (`AncNLLΔ: +0.0869 → +0.0003`) while preserving `95.4%` contrastive semantic alignment.
- **Data Paradigm Takeaway**: All off-policy Gold SFT arms (`Blind@1 <= 0.6469`) remain well below Gate 2C's **On-Policy RFT + CFT + Gate 2B (`Blind@1 = 0.6946`)**, confirming that **on-policy foraging / CFT** is the primary driver; if `Mean-Pool InfoNCE` is carried forward, it should be tested strictly on top of **On-Policy RFT/CFT** (or used as a **1-step latent reranker / verifier** leveraging its `95.4%` held-out Prompt↔Code retrieval accuracy!).
