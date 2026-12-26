# Asgard-JEPA (V4) First-Principles Integration Research Plan

> **Status**: Converged & Multi-Dim-Review Hardened (`2026-12-25`) | **License Hygiene**: Strictly `MIT` / `Apache-2.0` (`lejepa`, `llm-jepa`, `eb_jepa`, `le-wm`, `vjepa2`; zero `CC-BY-NC 4.0`).

## 1. Real Goal (Solution-Free)
Enable a continual-learning language model with an immutable frozen base core to extract cross-format generalizable semantic & causal structure from limited verified experience—and perform low-latency state routing, unknown-domain surprise detection, and pre-decoding candidate filtering—without representation collapse, base-core forgetting, or decoding latency regression.

## 2. Falsified Assumptions (Explicitly Dropped)
1. **No backbone SIGReg / token-level SACReg**: Pretrained LLMs have 500x massive-activation sinks (Gate 2A), `Lambda-JEPA` Table 5 proves backbone SIGReg hurts linear/kNN accuracy, and token-level SACReg destabilizes training.
2. **No multi-step (`d >= 2`) LR-JEPA search on frozen LM**: `LR-JEPA` Table 2 proves energy heads on frozen LMs collapse at `d >= 2` (`1.00 -> 0.32 -> 0.01 -> 0.00`).
3. **No 36-anchor SACReg in Gate 2A**: Rank-deficient (`36 < 512` required for `d'=128`); keep exact `outlier_removed_rankme` + 1D-sliced `EppsPulley` normality drift.
4. **No `resize_token_embeddings` `[PRED]` tokens**: Violates frozen base core SHA-256 invariant and leaves new embeddings frozen at random noise; use `k=0` or a detached 1-vector trainable Soft-`[PRED]` injected via `inputs_embeds`.
5. **No small-sample (`N=54 -> 64-d`) supervised-cluster SIGReg**: Mathematically rank-deficient and contradicts 4-class simplex; benchmark 0-param Outlier-Removed Whitening first and train `SIGReg-B1` strictly on `N_cal >= 256` with `proj_dim in {16, 32}` and same-prompt view-pair invariance.

## 3. Phased Falsification Roadmap (Gate J0 -> J4)
- **Gate J0-A (Local RTX 4060, ~2–3 min, $0)**: Benchmark Raw `B1-ZeroLag` vs 0-param Outlier-Removed Whitening vs detached `SIGReg-B1` (`proj_dim in {16, 32}`, `N_cal >= 300`, same-prompt views) + Early-Exit layer sweep (`L/4, L/2, 3L/4, L`) on disjoint unseen routing, 100% anchor dormancy, inter-centroid cosine crowding (`0.763 -> <0.35`), and unseen 5th-domain OOD Surprise AUROC.
- **Gate J0-B1 (Local RTX 4060, ~5 min, $0)**: Zero-PEFT trainable `r=32` LoRA (`ChunkedVIBReadoutLoss`, no 4D mask) comparing Arm A (Pure NTP) vs Arm B1 (`LLM-JEPA k=0`) vs Arm B2 (`LLM-JEPA Soft-[PRED] k=1`, `LD=0.75`) on Gate 2B Soft Null-Space Surgery (`soft_lam=1.0`) survival (`>=75%` alignment retention, `AncNLLDelta <= +0.015`, peak VRAM `<7.2 GiB`, 0 base mutation).
- **Gate J0-B2 / J1 (Colab T4, conditional on J0-B1 PASS)**: Full `peft + vLLM` blind `MBPP-Blind@1/8` + `HumanEval@1/8` A/B on `MBPP-Train` / `AZR-V2` (separating View-1 `Spec->Code` vs View-2 `Failure+Stderr->Repair`), exposing `(\lambda, k)` to L1-V2 ReST-EM Meta-Evolution and verifying B2 4x consolidation error reduction.
- **Gate J2 (Conditional on J0-A PASS)**: Multi-domain `8–16` router scaling + OOD Surprise trigger for Pillar 1 Active Foraging + read-only `EppsPulley` Gate 2A telemetry.
- **Gate J3 (Conditional on J1–J2 PASS)**: Compact `10–20M` **1-Step (`d=1`)** outcome predictor trained with `SIGReg` + Discriminative Latent-`IDM` (`InfoNCE` on step embeddings + stderr class) + Hindsight Ranking for `Best-of-K` early-abort in Gate 4.
- **Gate J4 (Long-Term, `>=24–40 GiB` GPU)**: Bridge `Qwen3.8-27B` `mtp.fc` (`emb_hidden`) & frozen `visual` with `VL-JEPA`-style selective latent readout.
