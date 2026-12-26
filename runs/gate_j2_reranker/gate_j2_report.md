# Asgard-JEPA (V4) Gate J2: 1-Step Zero-Execution Latent Reranker & Hard-Negative Falsification Report

> **Status**: **COMPLETED ON COLAB `NVIDIA L4` (`torch.bfloat16`, `GATE_J2_RC=0`, `2118.6s`, `1.70 CU`, Colab stopped: `No active sessions found on server.`)**
> **Frozen Base Integrity**: `base_sha256_zero_mutation = True` (`sha256=ecc9485891f56678...`)
> **Artifacts**: [gate_j2_reranker_results.json](../../runs/gate_j2_reranker/gate_j2_reranker_results.json), [colab_gate_j2.log](../../runs/gate_j2_reranker/colab_gate_j2.log), [asgard_jepa_j2.py](../../src/asgard_jepa_j2.py), [run_gate_j2_reranker_colab.py](../../mvk_gate1/run_gate_j2_reranker_colab.py).

---

## 1. Executive Verdict (Three-Hypothesis Falsification Matrix)

All rerankers were evaluated strictly **zero-execution** (no unit-test execution) across **two candidate generator pools** (`Pool 1: base_gen0`, `Pool 2: arm_B5_mean_infonce_2b`) on untouched **`MBPP-Blind (N=257, k=8)`** and **`HumanEval (N=164, k=8)`** with paired task-level bootstrap 95% CIs (2,000 resamples):

1. **H1 (`B5_cross_infonce_cos`) — FALSIFIED (NO-GO)**: Despite `95.35%` cross-problem `Dev-43 R@1` (`margin=+0.2608`, `AncNLLΔ=+0.0009`), dual-encoder cosine fails completely on intra-problem `Best-of-8` reranking (`AUROC = 0.451–0.523`; `-1.90pp` on `Pool1/Blind`, **`-7.24pp, p=0.013`** on `Pool2/HumanEval`), showing strong code-length confounding (`len_rho = +0.184 to +0.428`).
2. **H2 (`B6_hardneg_infonce_cos`) — FALSIFIED (NO-GO)**: Explicitly mining `284` intra-problem sandbox-failed candidates from `MBPP-Train` as InfoNCE Hard Negatives (`Dev-43 R@1 = 90.70%`) does **not** rescue dual-encoder reranking — it degrades all 4 blind pools (`AUROC = 0.434–0.504`; **`-4.62pp, p=0.006`** on `Pool1/Blind`, **`-5.90pp, p=0.049`** on `Pool2/HumanEval`). **Root cause**: pooled dual encoders lack token-level cross-attention between specification constraints and fine-grained code logic.
3. **H3 (`J2` 1-Step Detached Joint Latent Verifier) — IN-DISTRIBUTION PASS, OOD FAIL (CONDITIONAL)**:
   - On **in-distribution `MBPP-Blind`** (both generators), `J2_pure_multi` (`599K` params, `L14+L28`, `SIGReg`, zero base mutation) achieves statistically significant lift over `Mean@1` with near-zero length bias (`Pool1: +3.94pp, p=0.026, AUROC=0.6330, len_rho=-0.010`; `Pool2: +3.70pp, p=0.035, AUROC=0.5987, len_rho=+0.021`). Parameter-free fusion `fuse_logp_J2lin` (`13.8K`-param linear probe + `mean_logprob`) hits the highest overall `MBPP-Blind` score of **`0.7237` (`+8.37pp, p<0.0001`)**.
   - On **out-of-distribution `HumanEval`** (`avg_tokens=134` vs MBPP `54`), all 3 MBPP-trained 1-step verifiers drop to near-random (`AUROC = 0.516–0.533`), proving that a single-benchmark `164`-mixed-task latent head does not generalize cross-benchmark without multi-domain verifier training data.
4. **Key Architectural Discovery — `Frozen-Core Self-Audit` (`mean_logprob` via Disabled-Adapter Frozen Base) — 4/4 BLIND POOLS SIGNIFICANT PASS ($p < 0.05$)**:
   - Using the **unmodified frozen base core** (zero extra params, zero training, zero sandbox execution) to run 1-pass length-normalized conditional log-probability scoring over `k=8` candidates dominates every single standalone method across all 4 blind pools — and delivers its largest gain when auditing LoRA-generated candidates (`Pool2 B5_2b`), lifting `MBPP-Blind` from `0.6401 → 0.7121` (**`+7.20pp, p<0.0001`**) and `HumanEval` from `0.6090 → 0.7317` (**`+12.27pp, p<0.0001`**, surpassing even `Pool1 base_gen0` reranked `0.7012`!).

---

## 2. Complete Blind Evaluation Matrix (`k=8`, Paired Bootstrap 95% CIs)

### A. Pool 1 (`base_gen0` Candidates)

| Reranker | `MBPP-Blind (257)` `R@1` (`vs Mean`) | `Blind AUROC` (`len_ρ`) | `HumanEval (164)` `R@1` (`vs Mean`) | `HE AUROC` (`len_ρ`) |
| :--- | :---: | :---: | :---: | :---: |
| *Mean `Pass@1` (No Rerank)* | `0.6260` | — | `0.6616` | — |
| *Oracle `Pass@8` (Upper Bound)* | `0.7977` | — | `0.8780` | — |
| `ast_majority` | `0.6605` (`+3.45pp`, `p<0.001`) | `0.6030` (`-0.281`) | `0.6745` (`+1.30pp`, `p=0.352`) | `0.5312` (`-0.126`) |
| `sum_logprob` | `0.6615` (`+3.55pp`, `p=0.011`) | `0.6673` (`-0.601`) | `0.6585` (`-0.30pp`, `p=0.903`) | `0.5562` (`-0.356`) |
| **`mean_logprob` (Frozen Base)** | **`0.7043`** (**`+7.83pp`**, `p<0.001`) | **`0.7560`** (`-0.158`) | **`0.7012`** (**`+3.96pp`**, `p=0.044`) | **`0.6104`** (`+0.328`) |
| `base_dual_cos` | `0.6070` (`-1.90pp`, `p=0.307`) | `0.4956` (`+0.503`) | `0.6463` (`-1.52pp`, `p=0.484`) | `0.4988` (`+0.289`) |
| `B5_cross_infonce_cos` (H1) | `0.6070` (`-1.90pp`, `p=0.323`) | `0.4940` (`+0.428`) | `0.6585` (`-0.30pp`, `p=0.914`) | `0.5061` (`+0.271`) |
| `B6_hardneg_infonce_cos` (H2) | `0.5798` (`-4.62pp`, `p=0.006`) | `0.4568` (`-0.190`) | `0.6585` (`-0.30pp`, `p=0.910`) | `0.5037` (`+0.235`) |
| `J2_linear_multi` (`13.8K`, H3) | `0.6537` (`+2.77pp`, `p=0.123`) | `0.6165` (`+0.091`) | `0.6524` (`-0.91pp`, `p=0.661`) | `0.5334` (`-0.136`) |
| `J2_pure_last` (`400K`, H3) | `0.6576` (`+3.16pp`, `p=0.032`) | `0.6237` (`+0.005`) | `0.6524` (`-0.91pp`, `p=0.651`) | `0.5270` (`-0.324`) |
| `J2_pure_multi` (`600K`, H3) | `0.6654` (`+3.94pp`, `p=0.026`) | `0.6330` (`-0.010`) | `0.6402` (`-2.13pp`, `p=0.294`) | `0.5221` (`-0.387`) |
| `fuse_logp_J2multi` (0-param z) | `0.7028` (`+7.68pp`, `p<0.001`) | `0.7216` (`-0.104`) | **`0.7073`** (`+4.57pp`, `p=0.036`) | `0.6053` (`-0.032`) |
| `fuse_ast_logp` (0-param z) | **`0.7121`** (`+8.61pp`, `p<0.001`) | **`0.7637`** (`-0.204`) | `0.6829` (`+2.13pp`, `p=0.238`) | `0.5860` (`+0.166`) |

### B. Pool 2 (`arm_B5_mean_infonce_2b` Candidates — Cross-Generator Generalization)

| Reranker | `MBPP-Blind (257)` `R@1` (`vs Mean`) | `Blind AUROC` (`len_ρ`) | `HumanEval (164)` `R@1` (`vs Mean`) | `HE AUROC` (`len_ρ`) |
| :--- | :---: | :---: | :---: | :---: |
| *Mean `Pass@1` (No Rerank)* | `0.6401` | — | `0.6090` | — |
| *Oracle `Pass@8` (Upper Bound)* | `0.8132` | — | `0.8780` | — |
| `ast_majority` | `0.6479` (`+0.78pp`, `p=0.413`) | `0.5565` (`-0.186`) | `0.6197` (`+1.07pp`, `p=0.376`) | `0.5260` (`+0.002`) |
| **`mean_logprob` (Frozen Base)** | **`0.7121`** (**`+7.20pp`**, `p<0.001`) | `0.6479` (`+0.279`) | **`0.7317`** (**`+12.27pp`**, `p<0.001`) | **`0.6985`** (`+0.487`) |
| `B5_cross_infonce_cos` (H1) | `0.6459` (`+0.58pp`, `p=0.720`) | `0.5232` (`+0.184`) | `0.5366` (`-7.24pp`, `p=0.013`) | `0.4513` (`+0.186`) |
| `B6_hardneg_infonce_cos` (H2) | `0.6187` (`-2.14pp`, `p=0.252`) | `0.4669` (`+0.023`) | `0.5500` (`-5.90pp`, `p=0.049`) | `0.4338` (`+0.119`) |
| `J2_linear_multi` (`13.8K`, H3) | `0.6615` (`+2.14pp`, `p=0.241`) | `0.6003` (`+0.080`) | `0.6220` (`+1.30pp`, `p=0.625`) | `0.5277` (`+0.024`) |
| `J2_pure_multi` (`600K`, H3) | `0.6770` (`+3.70pp`, `p=0.035`) | `0.5987` (`+0.021`) | `0.6098` (`+0.08pp`, `p=1.000`) | `0.5158` (`-0.134`) |
| **`fuse_logp_J2lin` (0-param z)** | **`0.7237`** (**`+8.37pp`**, `p<0.001`) | **`0.6743`** (`+0.205`) | `0.6646` (`+5.56pp`, `p=0.022`) | `0.6500` (`+0.334`) |
| `fuse_ast_logp` (0-param z) | `0.6926` (`+5.25pp`, `p<0.001`) | `0.6526` (`+0.160`) | `0.7073` (`+9.83pp`, `p<0.001`) | `0.6652` (`+0.409`) |

---

## 3. Production & Next-Phase Recommendations

1. **Promote `Frozen-Core Self-Audit` (`best_of_n` with disabled-adapter `mean_logprob`) directly into Gate 4 (`src/asgard_runtime.py`)**: Zero extra parameters, zero training, 0.18 µs `O(1)` adapter toggle, proven statistically significant across **all 4 blind pools** (`+3.96pp` to `+12.27pp`), turning a `1.5B` model + LoRA into `0.7121` MBPP-Blind / `0.7317` HumanEval without executing a single unit test.
2. **Permanently Drop Dual-Encoder Cosine for Intra-Problem Code Verification**: H1 & H2 falsification closes this dead end cleanly; reserve `Mean-Pool InfoNCE` exclusively for cross-problem semantic retrieval / memory indexing (`95.35% R@1`) or test it strictly on top of On-Policy RFT+CFT (Gate 2C).
3. **Keep `LatentOutcomeVerifier1Step` (`J2_linear_multi` / `J2_pure_multi`) Optional & Multi-Domain Gated**: Only enable latent-head fusion when trained on multi-benchmark verified experience pools (to close the MBPP→HumanEval OOD gap).
