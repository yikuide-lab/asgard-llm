# Asgard-LLM Gate 2B Empirical Report (Real Weights + Real GPU)

## 1. Exp 2B-1: Real Anchor Null-Space Surgery Pareto (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, Colab T4)

- Base Gen 0: `anchor_nll=2.9038`, `code_ref_nll=1.4654`; 112 compact eigen-factors collected in `25.1s` (<400 MB RAM).

| Adapter | Config | AnchorNLLΔ | FwdKL | CodeNLLΔ | Frob Retained | Anchor Cov Reduction |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `cum_gen_3` | `orig_unpurified` | +0.0430 | 0.01038 | +0.0294 | 1.000 | 1.0x |
| `newonly_gen_3` | `orig_unpurified` | +0.0515 | 0.01222 | +0.1333 | 1.000 | 1.0x |
| `cum_gen_3` | `soft_lam_5.0` | +0.0006 | 0.00021 | +0.0088 | 0.956 | 11.3x |
| `newonly_gen_3` | `soft_lam_5.0` | +0.0034 | 0.00043 | +0.0613 | 0.958 | 8.7x |
| `cum_gen_3` | `soft_lam_2.0` | -0.0008 | 0.00013 | +0.0070 | 0.938 | 24.4x |
| `newonly_gen_3` | `soft_lam_2.0` | +0.0020 | 0.00026 | +0.0525 | 0.939 | 18.7x |
| `cum_gen_3` | `soft_lam_1.0` | -0.0008 | 0.00010 | +0.0063 | 0.926 | 51.5x |
| `newonly_gen_3` | `soft_lam_1.0` | +0.0018 | 0.00020 | +0.0469 | 0.928 | 39.2x |
| `cum_gen_3` | `soft_lam_0.5` | -0.0002 | 0.00008 | +0.0058 | 0.919 | 132.2x |
| `newonly_gen_3` | `soft_lam_0.5` | +0.0010 | 0.00016 | +0.0431 | 0.921 | 98.8x |
| `cum_gen_3` | `soft_lam_0.2` | -0.0007 | 0.00007 | +0.0060 | 0.915 | 568.9x |
| `newonly_gen_3` | `soft_lam_0.2` | +0.0008 | 0.00014 | +0.0397 | 0.916 | 431.8x |
| `cum_gen_3` | `soft_lam_0.05` | -0.0007 | 0.00007 | +0.0061 | 0.913 | 7076.4x |
| `newonly_gen_3` | `soft_lam_0.05` | +0.0007 | 0.00013 | +0.0369 | 0.915 | 5266.3x |
| `cum_gen_3` | `hard_e90_k64` | +0.0007 | 0.00022 | +0.0076 | 0.977 | 7.8x |
| `newonly_gen_3` | `hard_e90_k64` | +0.0036 | 0.00043 | +0.0598 | 0.978 | 6.2x |

## 2. Exp 2B-3: Real-Weight Group-128 Q-INT4 Resurrection Audit (10 Real Modules, Real Output-Drift `U_bad` r=8)

| Module | Sub-Half-Step | FP32 Clean Leak | Naive Merged INT4 Leak | A1 Nullspace-Aware INT4 | A1 Reduction | 4-bit Base + Unmerged FP16 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `0.mlp.down_proj` | 100.0% | `0.00e+00` | **0.2054** | `4.26e-05` | **4823x** | `4.10e-06` |
| `0.self_attn.o_proj` | 100.0% | `0.00e+00` | **0.1118** | `2.33e-05` | **4802x** | `3.70e-06` |
| `14.mlp.down_proj` | 100.0% | `0.00e+00` | **0.2637** | `5.62e-05` | **4694x** | `6.10e-06` |
| `14.self_attn.o_proj` | 100.0% | `0.00e+00` | **0.1945** | `3.17e-05` | **6131x** | `5.40e-06` |
| `20.mlp.down_proj` | 100.0% | `0.00e+00` | **0.2587** | `5.33e-05` | **4856x** | `6.10e-06` |
| `20.self_attn.o_proj` | 100.0% | `0.00e+00` | **0.1632** | `3.45e-05` | **4728x** | `5.70e-06` |
| `27.mlp.down_proj` | 100.0% | `0.00e+00` | **0.2638** | `5.48e-05` | **4818x** | `4.50e-06` |
| `27.self_attn.o_proj` | 100.0% | `0.00e+00` | **0.2251** | `4.65e-05` | **4840x** | `5.30e-06` |
| `7.mlp.down_proj` | 100.0% | `0.00e+00` | **0.2254** | `4.62e-05` | **4879x** | `5.30e-06` |
| `7.self_attn.o_proj` | 100.0% | `0.00e+00` | **0.1428** | `2.97e-05` | **4801x** | `4.50e-06` |

## 3. Exp 2B-4: Real GPU Peak VRAM — `ChunkedVIBReadoutLoss` vs Naive Dense (`NVIDIA GeForce RTX 4060 Laptop GPU`)

| Scenario | Chunked-256 Peak (MiB) | Naive Dense Peak (MiB) | VRAM Saving |
| :--- | :-: | :-: | :-: |
| `Qwen2.5-1.5B (V=151,936, T=2048)` | **1399.5** | 4918.6 | **3.51** |
| `Qwen2.5-1.5B (V=151,936, T=4096)` | **1458.2** | OOM (>7.6 GiB) | **OOM_PREVENTED** |
| `Qwen3.8-27B  (V=248,320, T=4096)` | **2480.3** | OOM (>7.6 GiB) | **OOM_PREVENTED** |

## 4. Exp 2B-2 Closure & Forensic Note (Verified in Gate 2C Same-Engine Suite)

- **Forensic Audit Note**: During Gate 2C execution we discovered that `cum_state.json`'s `cumulative_pool[tid]` is a `{ast_fp: fenced_code}` dict rather than a list; the earlier `run_gate2b_colab.py` Exp 2B-1 reconstruction iterated dict keys (producing weaker raw drift `+0.0430` instead of Gate 1's `+0.1720`). Both `run_gate2b_colab.py` and `run_gate2c_colab.py` were fixed to iterate `.values()` with an explicit `Module(body=` guard.
- **Exp 2B-2 Full Sandbox Verification (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, vLLM `k=8`, MBPP-Blind `N=257` + HumanEval `N=164`, exact Gate 1 `cum_gen_3` repro)**:
  - `base_gen0`: `blind@1=0.6333`, `blind@8=0.7860`, `he@1=0.6646`, `he@8=0.8841`, `ast_uniq=0.6571`, `AnchorNLLΔ=+0.0000`.
  - `arm_A0_rft_raw` (exact 666 RFT values, `333 steps`): `blind@1=0.6688 (+3.55pp)`, `blind@8=0.7821`, `he@1=0.6623`, `he@8=0.8293`, `ast_uniq=0.4538`, **`AnchorNLLΔ=+0.1819` (FAIL `>0.15`)**, `FwdKL=0.02559`.
  - **`arm_A1_rft_2b_soft1` (Gate 2B AlphaEdit Soft Surgery, `soft_lam=1.0`, `<2s` post-hoc)**:
    - **`blind@1 = 0.6639 (+3.06pp vs base, 95% CI [+0.0117, +0.0501])`** (`A1 - A0 = -0.0049`, non-significant)
    - **`blind@8 = 0.8054`** (`+1.94pp` over base, `+2.33pp` over raw RFT — highest across all 9 arms!)
    - **`he@1 = 0.6669`**, **`he@8 = 0.8720`** (`+4.27pp` recovery from raw RFT), **`ast_uniq = 0.5647`** (`+11.09pp` recovery)
    - **`AnchorNLLΔ = +0.0023`** (`79×` reduction, strictly `<= 0.15`), **`FwdKL = 0.00012`** (`221×` reduction), `FrobRet = 92.8%`.
- **Gate 2B Verdict**: **ALL 4/4 EXPERIMENTS PASSED (Exp 2B-1, 2B-2, 2B-3, 2B-4)**. See [gate2c_report.md](../../runs/gate2c/gate2c_report.md).
