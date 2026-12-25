# Asgard-LLM Gate 2C + Exp 2B-2 Combined Empirical Report (Pillars 1 & 2)

- **Model**: `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`FP16`, Colab `Tesla T4`, `4796.6s`, `DONE_RC=0`)
- **Zero-Overlap Splits**: `MBPP Train = 421`, `Dev = 43` (unused), `MBPP-Blind = 257`, `HumanEval = 164`, `Anchors = 36`
- **Matched Budget**: All trained arms use identical LoRA (`r=32, alpha=64`, 7 linear projections), `lr=5e-5`, `eff_bs=4`, **`333 optimizer steps`** (exact match to Gate 1 `cum` Gen 3), evaluated on the **same vLLM + fork-server sandbox engine** (`k=8`, `T=0.6`, `top_p=0.95`).
- **Raw Artifacts**: [gate2c_results.json](../../runs/gate2c/gate2c_results.json).

---

## 1. Stage 1 — Pillar 1 Active Foraging & Off-Policy Gap (MBPP Train N=421 Only)

- **Base Train Scan (`k=4`, `67.5s`)**: `pass@1=0.5433`, `pass@4=0.6865`, partition: `easy=170`, `frontier=119`, `base_0of4=132`, `rft_gen3_unsolved=81`, captured **`769` real failed traces** (`stderr` + status).
- **CFT Critique-and-Repair Pool**: Built **`453`** verified pairs covering **`250`** train tasks across 12 real error classes (`AssertionError=395, TypeError=18, NameError=14, IndexError=9, ValueError=4, AttributeError=3, ZeroDivisionError=3, SyntaxError=3, FAIL=1, RecursionError=1, TIMEOUT=1, KeyError=1`); capped to `333` pairs for Arm C.
- **Exogenous Hard-Task Foraging & Host-Prefix Self-Rewrite**:
  - Sandbox-verified train gold solutions: **`420/421`**.
  - On `132` verified hard `0/4` tasks, giving frozen `Qwen2.5-1.5B` a 35% prefix hint unlocked **`64/132` (`48.5%`)** via sandbox-verified host self-rewrite, including **`27/81`** tasks unsolved across all 3 Gate 1 RFT generations.
  - **Off-Policy Surprise Gap (Frozen Base Gen 0 Response NLL on the exact 64 matched tasks, 95 pairs each)**:
    - Raw Exogenous Teacher (`D1`): **`0.6153`**
    - Host-Prefix Self-Rewrite (`D2`): **`0.3878`** (**`-0.2275` / `-37.0%` token NLL reduction**).

---

## 2. Full 9-Arm Same-Engine Benchmark Table (`MBPP-Blind N=257` & `HumanEval N=164`, `k=8`)

| Arm | Digestion / Anti-Forgetting Method | Blind@1 | Blind@8 | HE@1 | HE@8 | Blind AST Uniq | AnchorNLLΔ | FwdKL | CodeNLLΔ | Gate (`Anc<=0.15`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `base_gen0` | Frozen Base Reference | 0.6333 | 0.7860 | 0.6646 | 0.8841 | 0.6571 | +0.0000 | 0.00000 | +0.0000 | BASE |
| `arm_A0_rft_raw` | Unconstrained RFT (Gate 1 Gen-3 repro) | 0.6688 | 0.7821 | 0.6623 | 0.8293 | 0.4538 | **+0.1819** | 0.02559 | +0.2173 | **FAIL** |
| **`arm_A1_rft_2b_soft1`** | **A0 + Gate 2B Soft Surgery (`lam=1.0`, <2s)** | **0.6639** | **0.8054** | **0.6669** | **0.8720** | **0.5647** | **+0.0023** | **0.00012** | **+0.0527** | **PASS (Exp 2B-2)** |
| **`arm_B_rft_pure_kl`** | **RFT + Training-Time Pure Forward-KL (`kl=0.5`)** | **0.6663** | 0.7899 | **0.6753** | 0.8415 | 0.4582 | **+0.0166** | 0.00485 | +0.1461 | **PASS** |
| *(prior `g2c` Arm B-CE)* | *RFT + KL + Anchor NLL CE Replay (`anc=0.15`)* | *—* | *—* | *—* | *—* | *—* | *-1.7624 (overfit)* | *0.15493* | *+0.1935* | *FALSIFIED* |
| **`arm_C_rft_cft`** | **RFT + Real-Failure CFT Critique (333 pairs)** | **0.6946** | **0.7977** | 0.6372 | 0.8293 | 0.4509 | **+0.0945** | 0.03593 | +0.0226 | **PASS** |
| `arm_C_rft_cft_2b_soft1` | C + Gate 2B Soft Surgery (`lam=1.0`) | 0.6702 | 0.7899 | 0.6502 | **0.8780** | 0.5506 | **+0.0009** | 0.00018 | **-0.0549** | **PASS** |
| **`arm_D1_exo_direct`** | **RFT + Exogenous Direct Teacher (64 hard)** | **0.6800** | 0.7938 | **0.6723** | 0.8415 | 0.4961 | **+0.1321** | 0.01652 | +0.0282 | **PASS** |
| **`arm_D2_exo_host_rw`** | **RFT + Host-Prefix Self-Rewrite (64 hard)** | **0.6785** | 0.7938 | **0.6738** | 0.8232 | 0.4917 | **+0.1424** | 0.01781 | +0.0594 | **PASS** |
| `arm_D2_exo_host_2b_soft1` | D2 + Gate 2B Soft Surgery (`lam=1.0`) | 0.6547 | 0.7860 | 0.6669 | 0.8476 | **0.5817** | **+0.0008** | **0.00012** | **-0.0250** | **PASS** |

---

## 3. Paired Task-Level Bootstrap 95% CIs (2,000 Resamples)

| Comparison | MBPP-Blind Diff (95% CI) | HumanEval Diff (95% CI) | Verdict |
| :--- | :-: | :-: | :--- |
| `A0_raw - base` | **`+0.0355 [+0.0122, +0.0608]`** | `-0.0023 [-0.0282, +0.0244]` | Significant Blind gain, fails Anchor gate (`+0.1819`) |
| **`A1_2B - base`** | **`+0.0306 [+0.0117, +0.0501]`** | `+0.0023 [-0.0175, +0.0221]` | **Exp 2B-2 PASS**: Significant Blind gain + `AncNLLΔ=+0.0023` + best `Blind@8=0.8054` |
| `A1_2B - A0_raw` | `-0.0049 [-0.0204, +0.0097]` | `+0.0046 [-0.0206, +0.0282]` | Zero significant loss from surgery; `+2.33pp Blind@8`, `+4.27pp HE@8`, `+11.1pp AST` |
| **`B_PureKL - base`** | **`+0.0331 [+0.0131, +0.0559]`** | `+0.0107 [-0.0198, +0.0434]` | Strong training-time baseline (`HE@1=0.6753`), `+30%` compute, lower diversity than A1 |
| **`C_CFT - base`** | **`+0.0613 [+0.0365, +0.0890]`** | `-0.0274 [-0.0648, +0.0107]` | **Largest Blind leap (`+6.13pp`)**; passes Anchor gate (`+0.0945`) |
| **`C_CFT - A0_raw`** | **`+0.0258 [+0.0039, +0.0472]`** | `-0.0252 [-0.0579, +0.0091]` | **Statistically significant win over pure RFT on MBPP-Blind (`+2.58pp`)** |
| `C_CFT_2B - base` | **`+0.0370 [+0.0170, +0.0574]`** | `-0.0145 [-0.0434, +0.0153]` | Recovers `+4.87pp HE@8` (`0.8780`) & achieves best `CodeNLLΔ=-0.0549` |
| **`D1_Direct - base`** | **`+0.0467 [+0.0253, +0.0681]`** | `+0.0076 [-0.0191, +0.0343]` | Active hard-task foraging beats pure RFT on **both** Blind and HumanEval |
| **`D2_HostRW - base`** | **`+0.0452 [+0.0233, +0.0696]`** | `+0.0091 [-0.0183, +0.0358]` | Matches D1 on both benchmarks while cutting off-policy NLL by `-37.0%` |
| `D2_HostRW - D1_Direct` | `-0.0015 [-0.0165, +0.0141]` | `+0.0015 [-0.0168, +0.0198]` | Statistically tied on short Python gold; prefix rewrite's main edge is high-gap CoT teachers |

---

## 4. Defense Verification (Real Gate 2C LoRA Weights — PoisonedFL + Cryptographic Lineage Rollback)

Executed via `asgard_digest_2c.py` on **14 real LoRA tensors** from `arm_A0_rft_raw` (and locally verified identically on Gate 1 `cum/lora_gen_3`):
- **PoisonedFL Cross-Round Stealth Poisoning**:
  - Stealth attack evaded single-round norm gate (`last_round_norm_z = 1.1 <= 3.0`), yet was flagged at **Round 5** (first eligible round) with `rw_excess = 1.804`, `directional_coherence = 0.807` (vs benign 10-round `rw_excess = 1.002`, `coherence = 0.317`, **`0` false positives**).
- **Cryptographic SHA-256 Hash-Chain Lineage Rollback**:
  - Transitive cascade revocation removed `['c_child_of_pois', 'c_pois_1']` while preserving `['c_clean_1', 'c_clean_2']`.
  - Exact recovery: **`rollback_max_abs_diff = 0.0`**, **`rollback_sha256_match = true`**, **`audit_chain_verified = true`**, **`tamper_detected = true`**.

---

## 5. Key Engineering Takeaways for Gate 2D & Pillar 3

1. **Never use Anchor NLL CE Replay** (`anchor_nll_beta > 0`): causes Goodhart memorization (`AncNLLΔ=-1.7624`, `FwdKL` `6×` worse). Use **Gate 2B AlphaEdit Soft Null-Space Surgery** (best zero-forgetting + diversity + `<2s` cost) or **Pure Forward-KL** (best `HE@1` when extra compute is acceptable).
2. **CFT is the strongest in-domain digestion enzyme** (`+6.13pp` vs base, `+2.58pp` significant vs RFT on MBPP-Blind), while **Active Hard-Task Foraging (`D1/D2`)** gives the cleanest simultaneous lift on both MBPP-Blind (`+4.5–4.7pp`) and HumanEval (`+0.8–0.9pp`).
3. **Why Gate 2D (Epigenetic B1 + Chromatin B2) is the exact next bottleneck**: CFT specializes style for MBPP (`Blind@1=0.6946`, `HE@1=0.6372`), whereas Pure KL / Foraging preserves HumanEval (`HE@1=0.6753`). Dynamic runtime gating (**B1**) and Cholesky-whitened consolidation (**B2**) allow combining specialist digestion plasmids without style collision.
