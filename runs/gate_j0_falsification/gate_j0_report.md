# Asgard-JEPA (V4) Gate J0 Local Falsification & Collapse Audit Report

> **Status**: **COMPLETED ON LOCAL RTX 4060 (`$0` Cloud Cost)**
> - **Gate J0-A (`SIGReg-B1` vs `0-Param OutlierWhitened` + Early-Exit)**: **Trainable `SIGReg-B1` FALSIFIED; `0-Param OutlierWhitened + Early-Exit L=7` BREAKTHROUGH PROMOTED TO GATE 4 RUNTIME** (`3.31×` faster routing: `15.22 ms → 4.593 ms`, `100%` acc, `max_cos = -0.2847`).
> - **Gate J0-B1 & J0-B1.5 Collapse Audit (5 Matched Arms × Gate 2B Soft Surgery)**: **Naive `LLM-JEPA (1-cos, last-token)` FALSIFIED as shortcut collapse (`pos=0.9988, neg=0.9979, margin=+0.0008`, `val_CE` doubled); `Mean-Pool JEPA + In-Batch EppsPulleySIGReg` (`Arm B4`) & `Symmetric InfoNCE` (`Arm B5`) VALIDATED (`margin=+0.7122`, `100.0%` held-out `Recall@1`, `AncNLLΔ=-0.0003` post-Gate-2B surgery, `4.308 GiB` peak VRAM).**
> **Artifacts**: [gate_j0_falsification_results.json](../../runs/gate_j0_falsification/gate_j0_falsification_results.json), [gate_j0b15_collapse_audit_results.json](../../runs/gate_j0_falsification/gate_j0b15_collapse_audit_results.json), [asgard_jepa_j0.py](../../src/asgard_jepa_j0.py), [run_gate_j0_local_rtx4060.py](../../mvk_gate1/run_gate_j0_local_rtx4060.py), [run_gate_j0b15_collapse_audit.py](../../mvk_gate1/run_gate_j0b15_collapse_audit.py).

---

## 1. Gate J0-A: Early-Exit Depth Sweep & 0-Param Whitening vs Trainable `SIGReg-B1` (`N_cal=306, N_eval=90, N_ood5=16`)

| Depth (`route_ms`) | Raw B1 (`max_cos` / `Acc` / `OOD5`) | **0-Param `OutlierWhitened-32`** (`max_cos` / `Acc` / `OOD5`) | Trainable `SIGReg-32` (`max_cos` / `Acc` / `OOD5`) |
| :--- | :---: | :---: | :---: |
| **`L=7` (`4.525 ms`, `3.25×` faster)** | `+0.9961` / `33.3%` / `0.6632` | **`-0.1472` / `100.0%` / `0.8194`** | `+0.3455` / `100.0%` / `0.7542` |
| `L=14` (`7.580 ms`) | `+0.9929` / `41.7%` / `0.6507` | **`-0.1513` / `100.0%` / `0.8549`** | `+0.2861` / `92.7%` / `0.7639` |
| `L=21` (`11.159 ms`) | `+0.9841` / `67.7%` / `0.6889` | **`-0.1561` / `100.0%` / `0.8521`** | `+0.2014` / `91.7%` / `0.7306` |
| `L=28` (`14.695 ms`) | `+0.7669` / `100.0%` / `0.9403` | **`-0.1577` / `100.0%` / `0.9375`** | `+0.3017` / `100.0%` / `0.7243` |

- **Verdict**: Zero-parameter Gate 2A outlier-removed PCA whitening dominates trainable `SIGReg-B1` MLP at **every single transformer depth** (`L=7/14/21/28`), eliminating trainable MLP overfitting and unlocking `L=7` early-exit routing (`100%` unseen accuracy, `100%` anchor dormancy, `3.25–3.31×` latency reduction). Directly promoted into `src/asgard_runtime.py` (`SerializableB1ZeroLagRouter` v2 + zero-mutation `_EarlyExitSignal` hook).

---

## 2. Gate J0-B1.5: Collapse Audit & Gate 2B Soft Null-Space Surgery Compatibility (5 Matched Arms, `r=32`, 72 Opt Steps)

All 5 arms trained on `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`bfloat16`, `ChunkedVIBReadoutLoss`, `48` train pairs / `16` strictly held-out val pairs, `196/196` frozen base SHA-256 verified):

| Arm (Post-Gate-2B Soft Surgery, `soft_lam=1.0`) | Time / VRAM | Held-Out `val_CE` (pre → post) | `AncNLLΔ` (pre → post) | `LAST` (`pos` / `neg` / `margin` / `R@1`) | **`MEAN` (`pos` / `neg` / `margin` / `R@1` / `RankMe`)** | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base (Untrained) | — | `0.29845` | `0.0000` | `0.453 / 0.437 / +0.016 / 15.6%` | `0.764 / 0.645 / +0.119 / 78.1% / 10.7` | Baseline |
| `arm_A_pure_ntp` (`lbd=0.0`) | `30.15s / 4.304 GiB` | `0.0389 → 0.0296` | `+0.0967 → +0.0006` | `0.475 / 0.464 / +0.011 / 9.4%` | `0.769 / 0.645 / +0.124 / 84.4% / 10.8` | Control |
| `arm_B1_naive_last_lbd1` (`1-cos`) | `41.82s / 4.308 GiB` | `0.0787 → 0.0552` | `+0.2652 → +0.0029` | **`0.999 / 0.998 / +0.0008 / 65.6%`** | `0.807 / 0.715 / +0.093 / 81.2% / 10.9` | **FALSIFIED (Collapse)** |
| `arm_B3_naive_last_lbd01` (`1-cos`) | `42.25s / 4.308 GiB` | `0.0440 → 0.0328` | `+0.1298 → +0.0006` | **`0.987 / 0.985 / +0.0019 / 25.0%`** | `0.787 / 0.670 / +0.117 / 87.5% / 10.8` | **FALSIFIED (Collapse)** |
| **`arm_B4_mean_sigreg` (`lbd=0.5, sig=0.15`)** | `42.83s / 4.308 GiB` | `0.0474 → 0.0326` | `+0.1771 → -0.0003` | `0.736 / 0.261 / +0.476 / 81.2%` | **`0.928 / 0.216 / +0.712 / 100.0% / 9.7`** (`93.6%` surg. ret.) | **PASS (Top Margin)** |
| **`arm_B5_mean_infonce` (`lbd=0.5, tau=0.1`)** | `42.66s / 4.308 GiB` | `0.0420 → 0.0342` | `+0.1753 → -0.0023` | `0.595 / 0.313 / +0.281 / 100.0%` | **`0.823 / 0.230 / +0.593 / 100.0% / 13.4`** (`83.7%` surg. ret.) | **PASS (Top RankMe)** |

- **Scientific Boundary**: Gate J0-B1.5 proves that `Mean-Pool JEPA + EppsPulleySIGReg` (`Arm B4`) and `Symmetric InfoNCE` (`Arm B5`) eliminate naive `LLM-JEPA` last-token collapse, achieve `100%` held-out bidirectional retrieval, add `< 5 MiB` VRAM, and retain `83.7–93.6%` of semantic margin across Gate 2B Soft Null-Space Surgery with `AncNLLΔ <= 0.000`. Real blind `MBPP-Blind` & `HumanEval` Pass@1 uplift over `Arm A` remains `[NOT VERIFIED]` until **Gate J1** on Colab.
