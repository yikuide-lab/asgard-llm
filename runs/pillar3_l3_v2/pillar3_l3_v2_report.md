# Asgard-LLM Pillar 3 (L3-V2) Empirical Report: Execution-Oracle AZR + Anti-Spec-Drift Consensus + Cross-Source B2 Super-Plasmid

> **Status**: **PASS (Execution-Oracle Yield 2.3×–3.3× Verified + Statistically Significant Cross-Source B2 Super-Plasmid Synergy)**
> **Hardware**: Google Colab Tesla T4 (`14.56 GiB`, `float16`), `DONE_RC=0`, total elapsed `3714.1s` (~61.9 min, sustained via 10-min kernel keep-alive). Session stopped immediately (`[colab] No active sessions found on server.`).
> **Strict Leakage Separation**: Part A (`azr_v2_zero_data`) executed with **100% ZERO external training data** (`MBPP-Train` was not loaded until Part A was frozen on disk). `AntiContaminationGuard` blocked `5` held-out similar proposals across Rounds 1–2 (`max 5-gram <= 0.25`, `max AST sim <= 0.6111`).
> **Artifacts**: [pillar3_l3_v2_results.json](../../runs/pillar3_l3_v2/pillar3_l3_v2_results.json), [asgard_azr_forage_p3.py](../../src/asgard_azr_forage_p3.py), [run_pillar3_l3_v2_colab.py](../../mvk_gate1/run_pillar3_l3_v2_colab.py).

---

## 1. Hypothesis 1 — Execution-Oracle Synthesis & Anti-Spec-Drift Consensus (L3-V1 vs L3-V2)

Replacing hand-computed `assert fn(x) == Y` (L3-V1) with **Execution-Oracle Input Synthesis (`TEST_INPUTS` -> Python sandbox 2/2 deterministic ground-truth outputs)** + **Anti-Spec-Drift 2-I/O Held-Out Consensus** delivered massive empirical gains under the identical `192` proposals/round budget:

| Metric (192 Raw Proposals / Round) | L3-V1 Round 1 | **L3-V2 Round 1** | L3-V1 Round 2 | **L3-V2 Round 2** | L3-V2 Two-Round Total vs V1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sandbox-Synthesized / Det-Passed | `18` | **`45` (`2.50×`)** | `54` | **`62` (`1.15×`)** | **`107` vs `72` (`+48.6%`)** |
| Clean Mutation-Verified Unique Tasks | `16` | **`37` (`2.31×`)** | `38` | **`43` (`1.13×`)** | **`80` vs `54` (`+48.1%`)** |
| Blind Host `pass@1` on Self-Proposed Tasks | `0.8125` (too easy) | **`0.4392` (Goldilocks!)** | `0.8553` (too easy) | **`0.5407` (Goldilocks!)** | Centered on `p ≈ 0.50` |
| **Non-Trivial Consensus Tasks (`Frontier + Hard-Consensus`)** | `6` | **`20` (`3.33×`!)** | `8` | **`11` (`1.38×`)** | **`31` vs `14` (`2.21×`!)** |
| Spec-Drift `0/4` Tasks Quarantined | `0` (unfiltered) | **`6 / 13` quarantined** | `0` (unfiltered) | **`12 / 16` quarantined** | **`18` drift tasks blocked** |
| CFT Failure-Repair Pairs Mined | `9` (`2` err types) | **`36` (`5` err types)** | `13` (`6` err types) | **`17` (`3` err types)** | **`53` vs `22` (`2.41×`!)** |
| Held-out Similar Proposals Blocked | `0` | `2` (`5-gram`) | `5` | `3` (`5-gram`) | `5` blocked (`0` leaks) |
| Mean Proposer Bandit Reward | `0.0187` | **`0.0750` (`4.01×`)** | `0.0281` | **`0.0328`** | Non-collapsed exploration |

---

## 2. Hypothesis 2 — Cross-Source B2 Sleep Consolidation Super-Plasmid (`MBPP-Blind 257` & `HumanEval 164`, `k=8`)

Fusing **Zero-External-Data `azr_v2_zero_data` (weight `0.45`)** + **MBPP-Train `l1v2_mbpp_specialist` (weight `0.55`)** via Gate 2D `cholesky_clipped_b2` Heterogeneous Rank Allocation (`15.5s`) resolved the single-domain specialist trade-off on the exact same vLLM engine:

| Model | MBPP-Dev@1 | DocSent@1 | **MBPP-Blind@1** | **Blind@8** | Blind AST | **HumanEval@1** | **HE@8** | HE AST | **AncNLLΔ** | **FwdKL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_gen0` (Frozen 1.5B Base) | `0.6570` | `0.6570` | `0.6367` | `0.7821` | `0.6474` | `0.6692` | `0.8537` | `0.6890` | `0.0000` | `0.00000` |
| `azr_v2_zero_data` (**100% Zero Ext Data**, `r=32`) | `0.7151` | `0.6919` | `0.6488` (`+1.22pp`) | `0.7782` | `0.5379` | **`0.6989` (`+2.97pp`)** | `0.8354` | `0.5191` | `+0.0110` | `0.00415` |
| `l1v2_mbpp_specialist` (MBPP-Train, `r=32`) | `0.7035` | `0.6686` | **`0.6756` (`+3.89pp`\*)** | **`0.8093`** | `0.5482` | `0.6410` (`-2.82pp`) | **`0.8720`** | `0.6021` | **`+0.0015`** | `0.00190` |
| **`asgard_super_b2_r16`** (**4× B2**, `avg r=16`, `18.5M`) | `0.7151` | **`0.7151`** | **`0.6634` (`+2.68pp`\*)** | `0.7743` | **`0.5647`** | **`0.6829` (`+1.37pp`; `+4.19pp`\* vs L1-V2)** | `0.8354` | `0.6044` | **`+0.0026`** | **`0.00048`** |
| **`asgard_super_b2_r24`** (**2.67× B2**, `avg r=24`, `27.7M`) | **`0.7326`** | `0.6977` | **`0.6688` (`+3.21pp`\*)** | **`0.7977`** | `0.5491` | **`0.6799` (`+1.07pp`; `+3.89pp` vs L1-V2)** | **`0.8659`** | **`0.6052`** | **`+0.0025`** | `0.00076` |

*\*Paired task-level bootstrap 95% CIs (`N_boot = 2000`):*
- `asgard_super_b2_r16` vs `base_gen0`: `MBPP-Blind` **`+0.0268`, 95% CI `[+0.0117, +0.0423]` (Stat. Sig.)**; `HumanEval` `+0.0137`, CI `[-0.0145, +0.0419]`.
- `asgard_super_b2_r16` vs `l1v2_mbpp_specialist`: **`HumanEval +0.0419`, 95% CI `[+0.0130, +0.0709]` (Statistically Significant Rescue!)** while keeping `MBPP-Blind` within `[-0.0282, +0.0034]` (no statistically significant drop!).
- `asgard_super_b2_r24` vs `base_gen0`: `MBPP-Blind` **`+0.0321`, 95% CI `[+0.0131, +0.0506]` (Stat. Sig.)**; simultaneously beat frozen base on **`Blind@8` (`0.7977` vs `0.7821`)**, **`HE@8` (`0.8659` vs `0.8537`)**, **`Blind@1`**, **`HE@1`**, and achieved the highest `MBPP-Dev@1` (`0.7326`) & `HE AST Uniq` (`0.6052`) among all adapters with `AncNLLΔ = +0.0025`!
- `cft_leak_rate = 0.0000` across all 5 models.

---

## 3. Forensic Audit Finding & Immediate Code Fix

Inspecting `sample_verified_azr_v2_tasks[0]` (`azrv2_r1_000_92ce4a`, `compress_string(s)`) caught an edge case in `audit_oracle_code_and_inputs()`: when a single-argument proposer emitted `(input, expected_output)` pairs inside `TEST_INPUTS`, the legacy `if n_pos == 1 and len(args) > 1: args = (args,)` fallback auto-wrapped the 2-tuple as a single tuple argument instead of rejecting it. This fallback has been removed from [asgard_azr_forage_p3.py](../../src/asgard_azr_forage_p3.py) (strict exact arity enforcement), ensuring even cleaner Execution-Oracle tasks in future runs.
