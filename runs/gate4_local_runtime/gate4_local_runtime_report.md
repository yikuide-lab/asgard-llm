# Asgard-LLM V3 Gate 4 Local Endosymbiotic Runtime & O(1) Serving Audit Report

> **Status**: **8/8 CONTRACTS PASS (`G4-1..G4-6` + V4.1 `G4-7 & G4-8`)** on real local GPU hardware (`NVIDIA GeForce RTX 4060 Laptop GPU`, `7.62 GiB` usable, `torch.bfloat16`, `$0` cloud cost).
> **Artifacts**: [gate4_local_runtime_results.json](runs/gate4_local_runtime/gate4_local_runtime_results.json), [gate4_v41_local_bench_results.json](runs/gate4_local_runtime/gate4_v41_local_bench_results.json), [b1_zerolag_router.json](runs/gate4_local_runtime/b1_zerolag_router.json), [b1_zerolag_whitened_l7_router.json](runs/gate4_local_runtime/b1_zerolag_whitened_l7_router.json), [asgard_runtime.py](src/asgard_runtime.py), [asgard_serve.py](scripts/asgard_serve.py), [run_gate4_local_runtime_rtx4060.py](mvk_gate1/run_gate4_local_runtime_rtx4060.py), [run_gate4_v41_local_bench_rtx4060.py](mvk_gate1/run_gate4_v41_local_bench_rtx4060.py).

---

## 1. Architectural Milestone

Gate 4 promotes Asgard-LLM V3 from research gate scripts into a **zero-PEFT, zero-FastAPI, thread-safe local Endosymbiotic Runtime & OpenAI-compatible Server**:
1. **`EpigeneticLinearProxy` + shared `EpigeneticDispatchState`**: Replaces PEFT `O(L)` `ModuleDict` switching (`19.13 ms/switch` in Gate 2D) with a single shared state pointer (`0.19 µs/switch`, **`103,316×` faster**), requiring only `torch + transformers + safetensors`.
2. **In-Runtime Continual Surgery & Sleep Consolidation**: Executes Gate 2B Soft Null-Space Surgery (`purify_plasmid`) and Gate 2D B2 Cholesky-Clipped Heterogeneous Consolidation (`consolidate_plasmids`) directly in VRAM, with **lossless native-dtype PEFT export + zero-rank auto-trimming reload (`reload_nll_diff = 0.000000`)**.
3. **Production `SerializableB1ZeroLagRouter` + OpenAI Server (`scripts/asgard_serve.py`)**: Persists SHA-256 verified Token-0 centroids and serves `/health`, `/v1/models`, `/v1/asgard/switch`, and `/v1/chat/completions` (`model="asgard-auto"`).

---

## 2. Real Hardware Verification Matrix (`Qwen/Qwen2.5-Coder-1.5B-Instruct` on RTX 4060 8 GB)

| Contract | Verification Metric | Verified Hardware Result | Status |
| :--- | :--- | :--- | :---: |
| **G4-1 Zero-PEFT Loader & Integrity** | Base VRAM / +5 Plasmids / Peak VRAM | `2.876 GiB` / `3.194 GiB` / **`3.494 GiB`** (`<46%` of 8 GB GPU) | **PASS** |
| **G4-1 Numerical & SHA-256 Audit** | 196-layer proxy exactness & zero base mutation | `max_abs_err = 0.02747` (BF16 vs FP32 ref); **196/196 SHA-256 PASS** (init & final) | **PASS** |
| **G4-2 O(1) Epigenetic Switch** | 2,000 hot switches vs Gate 2D PEFT (`19.13 ms`) | **`mean = 0.18 µs` (`p99 = 0.29 µs`)** — **`104,756×` faster** | **PASS** |
| **G4-3 Live Gate 2B Soft Surgery** | `cum_raw` & `newonly_raw` AnchorNLLΔ (`soft_lam=1.0`) | `cum`: `+0.1738 → +0.0016` (`109×` drop, `0.484s`); `newonly`: `+0.3352 → +0.0060` (`56×` drop) | **PASS** |
| **G4-3 Live Gate 2D B2 Sleep Merge** | `2×r32 → 1×avg_r16` (`4×` compression) + reload | `1.12s`, `18.46M` params, `AncNLLΔ = +0.0035`, **`reload_diff = 0.000000`**, dormancy drift **`0.0`** | **PASS** |
| **G4-4 B1-ZeroLag v1 (Full L=28)** | Disjoint unseen routing acc + latency | **`Code 8/8, Math 8/8, Logic 8/8, Anchor18 18/18` (100%)**; `max_cos = +0.7630`, `route = 15.22 ms` | **PASS** |
| **G4-4b Whitened Early-Exit v2 (L=7)** | Gate J0-A 0-param outlier-whitened `d=16` + early-exit hook | **`100%` acc (4/4 domains)**, **`max_cos = -0.2847`**, **`route = 4.593 ms` (`p95 = 4.87 ms`, `3.31×` faster)**; decode **`56.99 / 64.95 / 58.70 tok/s`** | **PASS** |
| **G4-5 OpenAI HTTP Server** | `/health`, `/v1/models`, `/v1/asgard/switch`, `/v1/chat/completions` | All HTTP `200`; `asgard-auto` routed code → `code_purified` (`56.90 tok/s`) & anchor → `__base_core__` (`64.58 tok/s`) with `ood_surprise` telemetry | **PASS** |
| **G4-6 Frozen-Core Self-Audit (B5)** | Live HTTP `best_of_n=4` + full `HumanEval 164×8` zero-PEFT replay | HTTP audit `118.6 ms`; `HumanEval`: **`0.6090 → 0.7317 (+12.27pp*, p<0.001)`** on RTX 4060 | **PASS** |
| **G4-7 V4 Champion (`arm_J3_2b`) 3-Mode Self-Audit** | Zero-PEFT RTX 4060 deployment (`3.014 GiB`, `AncNLLΔ=-0.00044`) + full `MBPP-Blind 257×8` & `HumanEval 164×8` (`frozen_core / active / hybrid`) | `MBPP-Blind`: **`0.6751 → 0.7160 (+4.09pp*, p<=0.004)`** across all 3 modes (**`+3.11pp* vs arm_C_2b_frozen, p=0.037`**, `222.61 ms/task`); `HumanEval`: `0.6608 →` `frozen 0.6890` / `hybrid 0.7073*` / **`active 0.7256 (+6.48pp*, p=0.003)`** (`hybrid` parity `4.9e-7`) | **PASS** |
| **G4-8 Gate J4 27B VL-JEPA Bridge & Visual Monitor** | Real `8.03M`-param `gate_j4_vljepa_bridge.pt` (`tau=0.163224`) + `POST /v1/asgard/visual_step` + `GET /health?verify=1` | Load `41.53 ms`, **`+30.64 MiB` VRAM** (`peak 3.461 GiB`); CUDA 200-frame latency: pooled **`0.1464 ms/frame`**, seq16+query **`0.4020 ms/frame`**, 0-param `raw_visual_mean` **`0.0357 ms/frame`**; HTTP `best_of_4` audit `118.54 ms`, `196/196` SHA-256 `mismatches=0` | **PASS** |

> **Scope & Engineering Notes**:
> - **Explicit Switch vs. Token-0 Route Latency**: `0.18 µs` (`104,756×` vs Gate 2D PEFT) measures explicit O(1) plasmid switching (`switch_plasmid`). In end-to-end `asgard-auto` serving, integrating Gate J0-A's zero-parameter `OutlierWhitened` v2 router with a zero-mutation `_EarlyExitSignal` hook at `L=7` cuts Token-0 routing overhead **`3.31×` (`15.22 ms → 4.593 ms`)** while eliminating centroid crowding (`+0.763 → -0.2847`) and maintaining `100%` disjoint routing + `100%` anchor dormancy.
> - **G4-4 Routing Smoke vs. Gate 2F Full Eval**: `math_route` and `logic_route` were calibrated as routing labels to verify local `SerializableB1ZeroLagRouter` parity (`8/8` each) without loading Math/Logic LoRA weights into the local vault (unloaded domains safely fall back to `__base_core__` during `asgard-auto` generation). Full 901-task blind quad-domain evaluation is verified in Gate 2F.
> - **Runtime Hardening**: All runtime state/surgery/consolidation/save/integrity APIs are serialized via `self._lock`; `/health` returns cached integrity by default (`?verify=1` triggers live SHA-256 re-hash); `/v1/chat/completions` preserves full multi-turn `system`/`user`/`assistant` history and returns HTTP `400` on unsupported `stream=true`. Gate 4 currently targets single-GPU Dense `AutoModelForCausalLM` hosts (with `visual`/`linear_attn`/`mtp` excluded from wrapping).
> - **Environment Note**: Local runs under `numpy>=2` with system NumPy-1.x `numexpr`/`bottleneck` emit harmless `pandas` optional-import tracebacks to stderr; use `numpy<2` or updated `numexpr`/`bottleneck` for clean logs.

---

## 3. Local Serving Quickstart (RTX 4060 / Consumer 8 GB GPU)

```bash
python3 scripts/asgard_serve.py \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --plasmid code_purified=runs/p1b_t4_v4/cum/lora_gen_3 \
  --router runs/gate4_local_runtime/b1_zerolag_whitened_l7_router.json \
  --visual-monitor-mode vljepa_bridge \
  --visual-bridge runs/gate_j4_27b_vljepa/gate_j4_vljepa_bridge.pt \
  --port 8000
```
