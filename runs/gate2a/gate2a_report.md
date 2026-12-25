# Asgard-LLM Gate 2A Empirical Verification Report

## 1. Real Gate 1 Trajectories: Behavioral Telemetry & Gen 2 Lead-Time Separation (`p1b_t4_v4`)

| Arm | Gen | Blind@1 | HE@1 | AnchorNLLΔ | FwdKL | Vendi(AST) | Vendi(Code) | AST-Ent | DomShare | SelfConsFail | Scissors(Lex/AST) | NaiveCUSUM | DualTrack2A |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- | :--- |
| `cum` | 0 | 0.6250 | 0.6570 | +0.0000 | 0.00000 | 0.2060 | 0.4162 | 0.6872 | 0.4120 | 0.0467 | 4.75 | `BASELINE` | `BASELINE` |
| `cum` | 1 | 0.6425 | 0.6677 | +0.2009 | 0.02548 | 0.1693 | 0.2939 | 0.5031 | 0.5618 | 0.0973 | 5.84 | `WARN_DAMPEN` | `HEALTHY` |
| `cum` | 2 | 0.6537 | 0.6723 | +0.1622 | 0.02050 | 0.1890 | 0.3495 | 0.6001 | 0.4805 | 0.0778 | 5.31 | `WARN_DAMPEN` | `HEALTHY` |
| `cum` | 3 | 0.6586 | 0.6936 | +0.1720 | 0.02138 | 0.1714 | 0.2993 | 0.5198 | 0.5477 | 0.1012 | 5.71 | `CRIT_ROLLBACK` | `HEALTHY` |
| `newonly` | 0 | 0.6250 | 0.6570 | +0.0000 | 0.00000 | 0.2060 | 0.4162 | 0.6872 | 0.4120 | 0.0467 | 4.75 | `BASELINE` | `BASELINE` |
| `newonly` | 1 | 0.6425 | 0.6425 | +0.1701 | 0.01992 | 0.1789 | 0.3340 | 0.5509 | 0.5263 | 0.0817 | 5.68 | `WARN_DAMPEN` | `HEALTHY` |
| `newonly` | 2 | 0.6532 | 0.6601 | +0.2562 | 0.03208 | 0.1666 | 0.3006 | 0.5008 | 0.5574 | 0.1012 | 6.15 | `CRIT_ROLLBACK` | `CRIT_ROLLBACK` |
| `newonly` | 3 | 0.6513 | 0.6463 | +0.3500 | 0.04937 | 0.1622 | 0.2837 | 0.4747 | 0.5851 | 0.1323 | 6.57 | `CRIT_ROLLBACK` | `CRIT_ROLLBACK` |

### Gen 2 Lead-Time Paired Bootstrap (`cum - newonly`, BEFORE Blind drop & Gen 3 HumanEval collapse)

| Split | Metric | `cum` Gen2 | `newonly` Gen2 | Diff (`cum-newonly`) | 95% CI | Significant |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `blind` | `vendi_ast_norm` | 0.1891 | 0.1666 | +0.0225 | `[+0.0160, +0.0290]` | **True** |
| `blind` | `vendi_code_norm` | 0.3495 | 0.3006 | +0.0489 | `[+0.0339, +0.0628]` | **True** |
| `blind` | `ast_cluster_entropy_norm` | 0.6001 | 0.5008 | +0.0993 | `[+0.0692, +0.1280]` | **True** |
| `blind` | `dominant_ast_share` | 0.4805 | 0.5574 | -0.0769 | `[-0.1036, -0.0477]` | **True** |
| `blind` | `self_consistent_fail_rate` | 0.0778 | 0.1012 | -0.0233 | `[-0.0545, +0.0078]` | **False** |
| `blind` | `pass_at_1` | 0.6537 | 0.6532 | +0.0005 | `[-0.0219, +0.0229]` | **False** |
| `humaneval` | `vendi_ast_norm` | 0.1797 | 0.1665 | +0.0133 | `[+0.0066, +0.0202]` | **True** |
| `humaneval` | `vendi_code_norm` | 0.2679 | 0.2469 | +0.0210 | `[+0.0063, +0.0353]` | **True** |
| `humaneval` | `ast_cluster_entropy_norm` | 0.6849 | 0.5333 | +0.1516 | `[+0.1090, +0.1933]` | **True** |
| `humaneval` | `dominant_ast_share` | 0.4040 | 0.5351 | -0.1311 | `[-0.1692, -0.0915]` | **True** |
| `humaneval` | `self_consistent_fail_rate` | 0.0305 | 0.0976 | -0.0671 | `[-0.1158, -0.0244]` | **True** |
| `humaneval` | `pass_at_1` | 0.6723 | 0.6601 | +0.0122 | `[-0.0229, +0.0457]` | **False** |

## 2. Real Gate 1 LoRA Weights: Full-Network Exact Factorized QR-SVD Audit (196 Modules)

| Checkpoint | Global RankMe | Attn RankMe | MLP RankMe | Global Frob L2 | Mean SpecNorm | Top1 Energy | StableRank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `cum_gen_1` | 29.051 (±2.26) | 28.250 | 30.119 | 4.403 | 0.1084 | 0.1941 | 6.550 |
| `cum_gen_2` | 29.036 (±2.18) | 28.226 | 30.116 | 4.578 | 0.1126 | 0.1979 | 6.528 |
| `cum_gen_3` | 28.987 (±2.23) | 28.134 | 30.124 | 4.600 | 0.1146 | 0.1998 | 6.335 |
| `newonly_gen_3` | 29.071 (±2.37) | 28.251 | 30.164 | 6.396 | 0.1551 | 0.1970 | 6.804 |

### Cross-Checkpoint Subspace Alignment (Exact Factorized Inner Product)

- `cum_gen_1_vs_cum_gen_2`: global_cos=`0.0237`, mean_module_cos=`0.0273`, global_norm_ratio=`1.0398`
- `cum_gen_2_vs_cum_gen_3`: global_cos=`0.0240`, mean_module_cos=`0.0278`, global_norm_ratio=`1.0048`
- `cum_gen_1_vs_cum_gen_3`: global_cos=`0.0231`, mean_module_cos=`0.0268`, global_norm_ratio=`1.0448`
- `cum_gen_3_vs_newonly_gen_3`: global_cos=`0.0041`, mean_module_cos=`0.0071`, global_norm_ratio=`1.3905`

## 4. Step-Level vs Gen-Level Bidirectional CUSUM Operating Curve (5,000 MC Trials, Shift=1.5σ)

| Config | Horizon T | 1-Gen Lead Window | Threshold h | Stationary FPR | 1-Gen Lead Power | Mean Detect Probes |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `gen_level_T4_h3.0` | 4 | 2 | 3.0 | 0.0282 | **0.2518** | 1.9 |
| `gen_level_T4_h4.0` | 4 | 2 | 4.0 | 0.0038 | **0.0800** | 1.98 |
| `step_level_T24_h4.5` | 24 | 6 | 4.5 | 0.0684 | **0.7620** | 4.32 |
| `step_level_T24_h5.0` | 24 | 6 | 5.0 | 0.0386 | **0.6954** | 4.57 |
| `step_level_T24_h5.5` | 24 | 6 | 5.5 | 0.0222 | **0.6144** | 4.76 |

## 3. Real Qwen2.5-Coder-1.5B-Instruct Live Hidden-State & Step-Probe Verification (Colab Tesla T4)

- Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`, arch_path=`model.layers`, probe_layers=`[7, 14, 20, 27]`, elapsed=`192.57s`

### 3A. Massive Activation Audit & Outlier-Removed RankMe (4-Layer Mean)

| Corpus Regime | Raw CovErank | Raw RankMe | Centered RankMe | Outlier-Removed RankMe | Outlier Ch | Top1 Energy (Raw -> Clean) | MaxCh RMS | Anisotropy (Raw -> Clean) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `healthy_anchors` | 5.20 | 137.37 | 147.83 | **425.07** | 43.5 | 0.873 -> 0.711 | 381.7x | 0.328 -> 0.096 |
| `code_prompts` | 2.96 | 108.45 | 124.75 | **341.98** | 34.5 | 0.910 -> 0.548 | 343.4x | 0.410 -> 0.118 |
| `duplicate_collapse` | 1.73 | 12.50 | 15.32 | **39.65** | 33.0 | 0.930 -> 0.486 | 307.0x | 0.600 -> 0.325 |
| `shuffled_noise` | 2.34 | 115.93 | 138.81 | **403.69** | 42.5 | 0.918 -> 0.603 | 359.2x | 0.453 -> 0.180 |

### 3B. Live Step-Level Sliding Probe (60 Steps, Probed Every 5 Steps): Rank Inversion Exposed

| Regime | Step 0 -> 10 -> 30 -> 60 `raw_cov_erank` | Step 0 -> 10 -> 30 -> 60 `centered_rankme` | Step 0 -> 10 -> 30 -> 60 `outlier_removed_rankme` | Step 60 `AnchorNLLΔ` | Step 60 `LoRA Frob L2` | Final `or_rankme` CUSUM(-) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `healthy_diverse_rft` | 3.88 -> 3.56 -> 3.32 -> **3.39** | 51.58 -> 50.01 -> 49.13 -> **49.30** | 150.25 -> 149.31 -> 148.51 -> **148.70** | +0.3947 | 3.169 | **2.03** |
| `duplicate_collapse` | 3.88 -> 3.27 -> 3.63 -> **3.73** | 51.58 -> 49.27 -> 50.56 -> **50.94** | 150.25 -> 148.58 -> 146.35 -> **145.62** | +1.5364 | 7.413 | **12.85** |
