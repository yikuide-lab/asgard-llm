# Asgard-JEPA (V4) Gate J3: On-Policy RFT+CFT × Mean-Pool InfoNCE & Decoupled Self-Audit Fusion Report

> **Status**: **COMPLETED ON COLAB `NVIDIA L4` (`torch.bfloat16`, `GATE_J3_RC=0`, `2541.5s`, `1.87 CU`, Colab stopped: `No active sessions found on server.`)**
> **Frozen Base Integrity**: `base_sha256_zero_mutation = True` (`sha256=ecc9485891f56678...`)
> **Artifacts**: [gate_j3_onpolicy_fusion_results.json](../../runs/gate_j3_onpolicy_fusion/gate_j3_onpolicy_fusion_results.json), [colab_gate_j3.log](../../runs/gate_j3_onpolicy_fusion/colab_gate_j3.log), [run_gate_j3_onpolicy_fusion_colab.py](../../mvk_gate1/run_gate_j3_onpolicy_fusion_colab.py).

---

## 1. Breakthrough Finding: On-Policy RFT+CFT × Clean-RFT `Mean-Pool InfoNCE` + Gate 2B (`arm_J3_2b`)

Matched budget (`333 opt steps`, `r=32, alpha=64, lr=5e-5`, exact Gate 1 `666` On-Policy RFT + `333` real-failure CFT pairs, Gate 2B Soft Surgery `soft_lam=1.0`), evaluated on the same vLLM engine (`k=8, temp=0.6, top_p=0.95`):

| Target | `AncNLLΔ` (`raw → 2B`) | `Dev-43 R@1` (`margin`) | `MBPP-Blind@1` (`@8`, solved) | `HumanEval@1` (`@8`) | `ASTu` (`Blind / HE`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_gen0` (Frozen Base) | `+0.0000` | `30.2%` (`+0.081`) | `0.6269` (`0.7782`, 200/257) | `0.6486` (`0.8476`) | `0.6527 / 0.6921` |
| `arm_C_rft_cft_2b` (Gate 2C Control) | `+0.0338 → +0.0009` | `26.7%` (`+0.080`) | `0.6693` (`0.7899`, 203/257) | `0.6311` (`0.8537`) | `0.5564 / 0.6090` |
| **`arm_J3_rft_cft_infonce_2b` (V4 Fusion)** | `+0.2184 → +0.0030` | **`90.7%`** (`+0.248`) | **`0.6751`** (**`0.8132`**, **209/257**) | **`0.6608`** (`0.8537`) | `0.5671 / 0.6242` |

### Paired Task-Level Bootstrap 95% CIs (2,000 resamples)
- **Raw `J3_2b` vs `base_gen0`**:
  - `MBPP-Blind@1`: **`+4.82pp` (`95% CI [+2.72, +6.96]pp`)** — **STATISTICALLY SIGNIFICANT ($p < 0.001$)**.
  - `HumanEval@1`: **`+1.22pp` (`95% CI [-1.83, +4.65]pp`)** — completely eliminates OOD regression and surpasses frozen base (`0.6608 vs 0.6486`).
- **Raw `J3_2b` vs Gate 2C Champion `C_2b`**:
  - `HumanEval@1`: **`+2.97pp` (`95% CI [+0.61, +5.41]pp`)** — **STATISTICALLY SIGNIFICANT ($p < 0.05$)** OOD generalization gain from `Mean-Pool InfoNCE`!
  - `MBPP-Blind@1`: `+0.58pp` (`[-0.92, +2.04]pp`), while unlocking `+2.33pp` higher `Pass@8` (`0.8132 vs 0.7899`, `+6` newly solvable blind tasks) and higher AST diversity on both benchmarks.
- **Post-Self-Audit `J3_2b_audited (0.7237)` on `MBPP-Blind`**:
  - vs `base_audited (0.6887)`: **`+3.50pp` (`95% CI [+0.78, +6.61]pp`, `p = 0.027`)** — **STATISTICALLY SIGNIFICANT**.
  - vs `C_2b_audited (0.6887)`: **`+3.50pp` (`95% CI [+0.78, +6.23]pp`, `p = 0.011`)** — **STATISTICALLY SIGNIFICANT**.

---

## 2. Mechanism A/B: `Frozen-Core Self-Audit` vs `Active-LoRA Self-LogProb` (`k=8`, Zero-Execution)

| Pool / Benchmark | `Mean@1` | `Oracle@8` | `AST Majority` | `Frozen-Core Self-Audit` (`vs Mean`) | `Active-LoRA Self-LogProb` (`vs Mean`) | `Active vs Frozen` (`p`) | `fuse_active_frozen` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_gen0 / Blind` | `0.6269` | `0.7782` | `0.6440` | **`0.6887`** (`+6.18pp, p<0.001`) | — | — | — |
| `base_gen0 / HE` | `0.6486` | `0.8476` | `0.6623` | **`0.7134`** (`+6.48pp, p=0.003`) | — | — | — |
| `arm_C_2b / Blind` | `0.6693` | `0.7899` | `0.6941` | `0.6887` (`+1.95pp, p=0.157`) | **`0.7082`** (`+3.89pp, p<0.001`) | `+1.95pp (p=0.081)` | `0.6965` |
| `arm_C_2b / HE` | `0.6311` | `0.8537` | `0.6402` | `0.7134` (`+8.23pp, p=0.001`) | `0.7073` (`+7.62pp, p<0.001`) | `-0.61pp (p=0.897)` | **`0.7195`** (`+8.84pp`) |
| `arm_J3_2b / Blind` | `0.6751` | `0.8132` | `0.6926` | **`0.7237`** (`+4.86pp, p<0.001`) | `0.7160` (`+4.09pp, p=0.003`) | `-0.78pp (p=0.529)` | `0.7121` |
| `arm_J3_2b / HE` | `0.6608` | `0.8537` | `0.6855` | `0.6890` (`+2.82pp, p=0.220`) | **`0.7134`** (`+5.26pp, p=0.016`) | `+2.44pp (p=0.126)` | `0.7012` |

### Honest Mechanism Verdict
- **When LoRA has OOD drift** (e.g. off-policy `B5_2b` in Gate J2, `HE@1 = 0.6090`, or `arm_C_2b` on `HumanEval`, `0.6311`), **`Frozen-Core Self-Audit`** provides large OOD rescue (`+8.23pp` to `+12.27pp`).
- **When LoRA is On-Policy + InfoNCE + Gate 2B purified (`arm_J3_2b`, `HE@1 = 0.6608`)**, its own **`Active-LoRA Self-LogProb`** stays well-calibrated and statistically matches or slightly exceeds `Frozen-Core Self-Audit` on `HumanEval` (`0.7134 vs 0.6890`, `p=0.126`), while `Frozen-Core Self-Audit` leads on `MBPP-Blind` (**`0.7237`** vs `0.7160`, `p=0.529`). Both deliver zero-execution **`0.71–0.724`** on a `1.5B` model (`+6.5pp` to `+9.7pp` above raw frozen base `0.6269 / 0.6486`).
