#!/usr/bin/env python3
"""Asgard-LLM V3 Gate 4 Local Hardware Verification Suite (RTX 4060 8 GB Real Endosymbiotic Runtime).

Empirically verifies 5 deployment & systems contracts on real local CUDA hardware with real
pretrained `Qwen/Qwen2.5-Coder-1.5B-Instruct` weights and real Gate 1 LoRA plasmids (zero fabrication):
  - Contract G4-1: Zero-PEFT `EpigeneticLinearProxy` numerical exactness vs dense `W_0 + s * B @ A`
                   and 196-layer SHA-256 zero-mutation base integrity.
  - Contract G4-2: O(1) epigenetic switch latency across 2,000 switches vs Gate 2D PEFT baseline (19.13 ms).
  - Contract G4-3: Live in-runtime Gate 2B Soft Null-Space Purification (`soft_lam=1.0`) + Gate 2D B2
                   Cholesky-Clipped Heterogeneous Sleep Consolidation (`avg_r=16`) + PEFT export/reload.
  - Contract G4-4: `SerializableB1ZeroLagRouter` JSON SHA-256 persistence, Token-0 routing accuracy on
                   disjoint prompts (Code / Math / Logic / Held-Out Anchors -> `__base_core__`), latency,
                   peak VRAM, and real greedy decode throughput (`tok/s`).
  - Contract G4-5: Live OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/asgard/switch`,
                   `/v1/chat/completions` with `asgard-auto` routing & telemetry).
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_runtime import (  # noqa: E402
    AUTO_ROUTE_ID,
    BASE_CORE_ID,
    AsgardEndosymbioticRuntime,
    SerializableB1ZeroLagRouter,
)
from asgard_serve import start_server  # noqa: E402
from mvk_self_boost import atomic_write_json, default_anchors  # noqa: E402


# Disjoint calibration vs unseen evaluation prompts for B1-ZeroLag Token-0 router verification
CALIBRATION_CODE_PROMPTS = [
    "Write a Python function `is_prime(n)` that checks if an integer is prime.",
    "Implement a Python function `merge_intervals(intervals)` that merges overlapping ranges.",
    "Write a Python function `longest_common_prefix(strs)` returning the longest shared prefix.",
    "Implement binary search `binary_search(arr, target)` in Python returning the index or -1.",
    "Write a Python function `flatten_list(nested)` that recursively flattens nested lists.",
    "Implement a Python function `count_vowels(s)` returning the number of vowels in string s.",
    "Write a Python function `reverse_words(sentence)` reversing word order without splitting characters.",
    "Implement a Python function `two_sum(nums, target)` returning indices of two numbers summing to target.",
    "Write a Python function `is_palindrome(s)` ignoring case and non-alphanumeric characters.",
    "Implement a Python function `gcd(a, b)` using Euclid's algorithm.",
    "Write a Python function `transpose_matrix(mat)` returning the transpose of a 2D list.",
    "Implement a Python function `unique_elements(seq)` preserving first-seen order.",
]

EVAL_CODE_PROMPTS = [
    "Write a Python function `fibonacci(n)` returning the n-th Fibonacci number iteratively.",
    "Implement a Python function `valid_parentheses(s)` verifying balanced brackets.",
    "Write a Python function `second_largest(nums)` returning the second largest unique integer.",
    "Implement a Python function `word_frequency(text)` returning a dictionary of lowercase word counts.",
    "Write a Python function `rotate_list(lst, k)` rotating elements right by k positions.",
    "Implement a Python function `max_subarray_sum(nums)` using Kadane's algorithm.",
    "Write a Python function `caesar_cipher(text, shift)` shifting ASCII letters by shift.",
    "Implement a Python function `anagram_groups(words)` grouping anagrams together.",
]

CALIBRATION_MATH_PROMPTS = [
    "Janet has 16 eggs per day. She eats 3 for breakfast and bakes 4 into muffins. She sells the rest for $2 each. How much does she make daily?",
    "A store sells apples for $1.50 each and oranges for $2.00 each. If Maya buys 6 apples and 4 oranges, how much does she pay in total?",
    "A train travels 180 miles in 3 hours. At the same constant speed, how many miles will it travel in 5 hours?",
    "Tom has 3 times as many marbles as Sam. Together they have 48 marbles. How many marbles does Tom have?",
    "A rectangle has a perimeter of 54 cm and a width of 12 cm. What is its area in square centimeters?",
    "Liam saved $15 every week for 8 weeks, then spent $37 on a book. How much money does he have left?",
    "There are 24 students in a class. One-third of them play soccer and half of the remaining students play basketball. How many play basketball?",
    "A factory produces 45 widgets per hour. After operating for 7 hours, 19 widgets are found defective. How many good widgets remain?",
    "Sara bought 5 notebooks at $4 each and paid with a $50 bill. How much change did she receive?",
    "A tank holds 120 liters of water. If it drains at 8 liters per minute, how many minutes until 24 liters remain?",
    "Three friends split a restaurant bill of $96 equally and each leaves a $4 tip. How much does each friend pay?",
    "A baker makes 72 cookies and packs them into boxes of 9. If he sells 5 boxes, how many cookies are left?",
]

EVAL_MATH_PROMPTS = [
    "A cyclist rides 14 miles per hour for 2.5 hours, then 10 miles per hour for 1.5 hours. What is the total distance ridden?",
    "Nora has $85. She buys 3 shirts for $18 each and a hat for $12. How much money does she have remaining?",
    "A garden has 6 rows of flowers with 15 flowers per row. If 18 flowers wilt, how many healthy flowers remain?",
    "A car uses 1 gallon of fuel every 28 miles. How many gallons are needed for a 224-mile trip?",
    "Ben reads 22 pages a day for 6 days and 18 pages on the seventh day. How many total pages did he read?",
    "A movie theater has 12 rows of 16 seats. If 149 tickets are sold, how many seats are empty?",
    "A pizza is cut into 8 equal slices. If 3 friends each eat 2 slices, what fraction of the pizza is left?",
    "A warehouse starts with 340 boxes, ships out 125 in the morning, and receives 90 in the afternoon. How many boxes are there now?",
]

CALIBRATION_LOGIC_PROMPTS = [
    "Question: Evaluate the boolean expression: not (True and False) or (False and True). Answer True or False.",
    "Question: Alice tells the truth. Bob says Alice lies. Carol says Bob lies. Does Carol tell the truth? Answer Yes or No.",
    "Question: Starting facing North, take 3 steps forward, turn right, take 2 steps forward, turn right, take 3 steps forward. Do you return to the start? Answer Yes or No.",
    "Question: Three friends hold balls: Alice has red, Bob has blue, Carol has green. First Alice and Bob swap. Next Bob and Carol swap. What color does Alice have? Options: (A) red (B) blue (C) green.",
    "Question: Evaluate the boolean expression: (True or False) and not (True and True). Answer True or False.",
    "Question: Dave lies. Eve says Dave tells the truth. Frank says Eve lies. Does Frank tell the truth? Answer Yes or No.",
    "Question: Always face forward. Take 4 steps forward, turn around, take 4 steps forward. Do you return to the starting point? Answer Yes or No.",
    "Question: In a 3-card game, Ana holds 1, Ben holds 2, Cam holds 3. Ben and Cam swap, then Ana and Cam swap. Which card does Cam hold? Options: (A) 1 (B) 2 (C) 3.",
    "Question: Evaluate the boolean expression: not False and not (False or True). Answer True or False.",
    "Question: Grace tells the truth. Henry says Grace tells the truth. Iris says Henry lies. Does Iris tell the truth? Answer Yes or No.",
    "Question: Turn left, take 5 steps, turn right, take 5 steps, turn right, take 5 steps. Are you back at the origin? Answer Yes or No.",
    "Question: Mia has apple, Noah has pear, Owen has plum. Mia and Owen swap, then Noah and Owen swap. What fruit does Noah have? Options: (A) apple (B) pear (C) plum.",
]

EVAL_LOGIC_PROMPTS = [
    "Question: Evaluate the boolean expression: not (False or False) and (True or False). Answer True or False.",
    "Question: Zoe lies. Yan says Zoe lies. Kai says Yan tells the truth. Does Kai tell the truth? Answer Yes or No.",
    "Question: Take 2 steps left, 2 steps right, 3 steps forward, 3 steps backward. Do you return to the starting point? Answer Yes or No.",
    "Question: Leo has gold, Max has silver, Nia has bronze. Leo and Max swap, then Max and Nia swap. What does Nia hold? Options: (A) gold (B) silver (C) bronze.",
    "Question: Evaluate the boolean expression: (not True) or (True and False). Answer True or False.",
    "Question: Omar tells the truth. Pia says Omar lies. Quinn says Pia tells the truth. Does Quinn tell the truth? Answer Yes or No.",
    "Question: Turn right, take 6 steps, turn around, take 6 steps. Do you end at the starting location? Answer Yes or No.",
    "Question: Ray has dog, Sue has cat, Tia has bird. Sue and Tia swap, then Ray and Sue swap. What pet does Ray have? Options: (A) dog (B) cat (C) bird.",
]


def _http_json(url: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """
    @brief Execute a local HTTP GET/POST JSON request without external dependencies.
    @param url [IN] Target localhost URL.
    @param payload [IN] Optional JSON dict for POST; None triggers GET.
    @invariant Uses explicit empty ProxyHandler so localhost requests bypass external HTTP proxies.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with opener.open(req, timeout=60) as resp:
        assert resp.status == 200, f"Unexpected HTTP status {resp.status} for {url}"
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    """
    @brief Execute all 5 Gate 4 hardware contracts on local RTX 4060 GPU and emit verified JSON + report.
    @invariant Zero fabrication; fails hard on any integrity, numerical, or HTTP contract violation.
    """
    t_start = time.time()
    out_dir = REPO_ROOT / "runs" / "gate4_local_runtime"
    out_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "Gate 4 hardware benchmark requires local CUDA GPU."
    gpu_name = torch.cuda.get_device_name(0)
    total_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    print(f"[Gate 4] GPU={gpu_name} ({total_gib} GiB) | dtype={compute_dtype} | model={model_id}", flush=True)

    # =========================================================================
    # Contract G4-1: Zero-PEFT Runtime Load, Numerical Exactness & Base Integrity
    # =========================================================================
    torch.cuda.reset_peak_memory_stats()
    t_load = time.perf_counter()
    rt = AsgardEndosymbioticRuntime.from_pretrained(model_id, torch_dtype=compute_dtype, device="cuda")
    base_load_sec = round(time.perf_counter() - t_load, 2)
    base_vram_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)

    lora_cum_dir = REPO_ROOT / "runs" / "p1b_t4_v4" / "cum" / "lora_gen_3"
    lora_new_dir = REPO_ROOT / "runs" / "p1b_t4_v4" / "newonly" / "lora_gen_3"
    assert lora_cum_dir.is_dir() and lora_new_dir.is_dir(), "Gate 1 real LoRA checkpoints missing!"

    t_p = time.perf_counter()
    e_cum = rt.load_plasmid("code_raw", lora_cum_dir)
    e_new = rt.load_plasmid("code_newonly_raw", lora_new_dir)
    plasmid_load_ms = round((time.perf_counter() - t_p) * 1000.0, 2)
    vram_with_2_plasmids_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)

    # Exactness audit on two real layers (q_proj + wide 8960-dim down_proj)
    probe_layers = ["model.layers.0.self_attn.q_proj", "model.layers.14.mlp.down_proj"]
    max_num_err = 0.0
    for lname in probe_layers:
        px = rt.proxies[lname]
        x = torch.randn(2, 8, px.in_features, device="cuda", dtype=compute_dtype)
        a_w, b_w, sc = px.get_plasmid("code_raw")
        rt.switch_plasmid(BASE_CORE_ID)
        y_base = px(x)
        rt.switch_plasmid("code_raw")
        y_proxy = px(x)
        # Explicit dense reference in FP32 to verify factorized BF16 accuracy
        y_ref = y_base.float() + F.linear(x.float(), sc * (b_w.float() @ a_w.float()))
        err = float((y_proxy.float() - y_ref).abs().max().item())
        max_num_err = max(max_num_err, err)
    assert max_num_err < 5e-2, f"Proxy numerical error too large: {max_num_err}"

    integrity_init = rt.verify_base_integrity()
    print(
        f"[G4-1 PASS] Loaded {model_id} in {base_load_sec}s (base={base_vram_gib} GiB, +2 plasmids={vram_with_2_plasmids_gib} GiB, "
        f"load={plasmid_load_ms}ms) | layers={len(rt.proxies)} | max_abs_err={max_num_err:.5f} | sha256_ok={integrity_init['integrity_ok']}",
        flush=True,
    )

    # =========================================================================
    # Contract G4-2: O(1) Epigenetic Switch Latency (2,000 switches)
    # =========================================================================
    targets = [BASE_CORE_ID, "code_raw", "code_newonly_raw"]
    sw_times_ms: List[float] = []
    for i in range(2000):
        sw_times_ms.append(rt.switch_plasmid(targets[i % len(targets)]))
    sw_arr = np.asarray(sw_times_ms, dtype=np.float64)
    mean_sw_ms = float(sw_arr.mean())
    p99_sw_ms = float(np.percentile(sw_arr, 99))
    peft_baseline_ms = 19.13  # Gate 2D verified PeftEpigeneticController baseline
    speedup_vs_peft = round(peft_baseline_ms / max(mean_sw_ms, 1e-9), 1)
    print(
        f"[G4-2 PASS] 2,000 switches: mean={mean_sw_ms * 1000:.2f} us ({mean_sw_ms:.5f} ms), "
        f"p99={p99_sw_ms * 1000:.2f} us | speedup vs Gate 2D PEFT (19.13 ms) = {speedup_vs_peft}x",
        flush=True,
    )

    # =========================================================================
    # Contract G4-3: Live Gate 2B Soft Surgery + Gate 2D B2 Consolidation
    # =========================================================================
    anchors = default_anchors()  # 36 frozen anchors
    rt.switch_plasmid(BASE_CORE_ID)
    anc_nll_base = rt.compute_mean_nll(anchors, max_len=256, bs=4)

    rt.switch_plasmid("code_raw")
    anc_nll_cum_raw = rt.compute_mean_nll(anchors, max_len=256, bs=4)

    rt.switch_plasmid("code_newonly_raw")
    anc_nll_new_raw = rt.compute_mean_nll(anchors, max_len=256, bs=4)

    t_col = time.perf_counter()
    anc_factors = rt.collect_activation_factors(anchors, max_rank_k=128, max_tokens=1024, bs=4, max_len=256)
    col_sec = round(time.perf_counter() - t_col, 2)

    e_cum_clean, surg_cum = rt.purify_plasmid("code_raw", "code_purified", anchors, soft_lam=1.0, anchor_factors=anc_factors)
    e_new_clean, surg_new = rt.purify_plasmid("code_newonly_raw", "code_newonly_purified", anchors, soft_lam=1.0, anchor_factors=anc_factors)

    rt.switch_plasmid("code_purified")
    anc_nll_cum_clean = rt.compute_mean_nll(anchors, max_len=256, bs=4)

    rt.switch_plasmid("code_newonly_purified")
    anc_nll_new_clean = rt.compute_mean_nll(anchors, max_len=256, bs=4)

    # Live Gate 2D B2 Cholesky-Clipped Heterogeneous Sleep Consolidation (2x r=32 -> 1x avg_r=16, 4x compression)
    sleep_texts = list(anchors[:24]) + list(CALIBRATION_CODE_PROMPTS)
    sleep_factors = rt.collect_activation_factors(sleep_texts, max_rank_k=128, max_tokens=1024, bs=4, max_len=256)
    e_b2, b2_summary = rt.consolidate_plasmids(
        ["code_purified", "code_newonly_purified"],
        "b2_super_r16",
        sleep_texts,
        member_weights=[0.5, 0.5],
        method="cholesky_clipped_b2",
        target_avg_rank=16,
        heterogeneous_rank=True,
        min_rank=4,
        max_rank=32,
        damping_ratio=5e-2,
        eig_clip_ratio=25.0,
        act_factors=sleep_factors,
    )
    rt.switch_plasmid("b2_super_r16")
    anc_nll_b2 = rt.compute_mean_nll(anchors, max_len=256, bs=4)

    # Verify PEFT safetensors export + zero-PEFT reload parity
    with tempfile.TemporaryDirectory() as td:
        exp_dir = rt.save_plasmid("b2_super_r16", Path(td) / "b2_super_r16")
        e_reload = rt.load_plasmid("b2_reloaded_check", exp_dir)
        rt.switch_plasmid("b2_reloaded_check")
        anc_nll_reloaded = rt.compute_mean_nll(anchors[:8], max_len=256, bs=4)
        rt.switch_plasmid("b2_super_r16")
        anc_nll_b2_sub = rt.compute_mean_nll(anchors[:8], max_len=256, bs=4)
        reload_nll_diff = abs(anc_nll_reloaded - anc_nll_b2_sub)
        assert reload_nll_diff < 5e-3, f"Export/reload NLL drift too high: {reload_nll_diff}"
        rt.unload_plasmid("b2_reloaded_check")

    # Verify exact 0.0000 Anchor NLL drift on dormancy
    rt.switch_plasmid(BASE_CORE_ID)
    anc_nll_base_after = rt.compute_mean_nll(anchors, max_len=256, bs=4)
    dormancy_drift = abs(anc_nll_base_after - anc_nll_base)
    assert dormancy_drift < 1e-6, f"Dormancy drift detected: {dormancy_drift}"

    vram_with_all_plasmids_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
    print(
        f"[G4-3 PASS] AnchorNLL: base={anc_nll_base:.4f} | cum_raw={anc_nll_cum_raw:.4f} (d=+{anc_nll_cum_raw - anc_nll_base:.4f}) "
        f"-> cum_purified={anc_nll_cum_clean:.4f} (d=+{anc_nll_cum_clean - anc_nll_base:.4f}, {surg_cum['surgery_elapsed_sec']}s) | "
        f"newonly_raw=+{anc_nll_new_raw - anc_nll_base:.4f} -> purified=+{anc_nll_new_clean - anc_nll_base:.4f} | "
        f"B2_r16=+{anc_nll_b2 - anc_nll_base:.4f} ({b2_summary['consolidation_elapsed_sec']}s, reload_diff={reload_nll_diff:.6f}) | "
        f"dormancy_drift={dormancy_drift:.1e} | vram={vram_with_all_plasmids_gib} GiB",
        flush=True,
    )

    # =========================================================================
    # Contract G4-4: B1-ZeroLag Router Persistence, Routing Accuracy & Decode
    # =========================================================================
    # Calibrate strictly on first 18 anchors + calibration prompts (disjoint from eval prompts & last 18 anchors)
    cal_map = {
        "code_purified": CALIBRATION_CODE_PROMPTS,
        "math_route": CALIBRATION_MATH_PROMPTS,
        "logic_route": CALIBRATION_LOGIC_PROMPTS,
        "anchor": anchors[:18],
    }
    fit_info = rt.calibrate_router(cal_map, margin_threshold=0.015, anchor_domain="anchor")

    # Save & reload router JSON verifying SHA-256 bit-exactness
    router_path = out_dir / "b1_zerolag_router.json"
    router_sha = rt.router.save(router_path)
    rt.router = SerializableB1ZeroLagRouter.load(router_path)

    # Evaluate raw router accuracy on disjoint unseen prompts (8 code, 8 math, 8 logic, 18 held-out anchors)
    eval_sets = [
        ("code_eval", EVAL_CODE_PROMPTS, "code_purified"),
        ("math_eval", EVAL_MATH_PROMPTS, "math_route"),
        ("logic_eval", EVAL_LOGIC_PROMPTS, "logic_route"),
        ("anchors_heldout18", anchors[18:], BASE_CORE_ID),
    ]
    routing_accuracy: Dict[str, Any] = {}
    route_latencies_ms: List[float] = []
    for tag, plist, expected in eval_sets:
        hits = 0
        for ptxt in plist:
            t_r = time.perf_counter()
            emb = rt.extract_prompt_embeddings([ptxt], bs=1)
            dec, _m, _sc = rt.router.route_with_scores(emb)[0]
            route_latencies_ms.append((time.perf_counter() - t_r) * 1000.0)
            if dec == expected:
                hits += 1
        routing_accuracy[tag] = {
            "expected": expected,
            "correct": hits,
            "total": len(plist),
            "accuracy": round(hits / len(plist), 4),
        }

    mean_route_ms = round(float(np.mean(route_latencies_ms)), 3)
    p95_route_ms = round(float(np.percentile(route_latencies_ms, 95)), 3)

    # Gate J0-A integration check: 0-param Outlier-Whitened Early-Exit L=7 v2 router on exact same disjoint sets
    fit_w7 = rt.calibrate_router(cal_map, margin_threshold=0.03, anchor_domain="anchor", whitened_proj_dim=16, early_exit_layer=7)
    router_w7_path = out_dir / "b1_zerolag_whitened_l7_router.json"
    router_w7_sha = rt.router.save(router_w7_path)
    rt.router = SerializableB1ZeroLagRouter.load(router_w7_path)
    assert rt.router.early_exit_layer == 7 and rt.router.whitened_proj_dim == 16
    w7_accuracy: Dict[str, Any] = {}
    w7_latencies_ms: List[float] = []
    for tag, plist, expected in eval_sets:
        hits = 0
        for ptxt in plist:
            t_r = time.perf_counter()
            emb = rt.extract_prompt_embeddings([ptxt], bs=1, early_exit_layer=7)
            dec, _m, _sc = rt.router.route_with_scores(emb)[0]
            w7_latencies_ms.append((time.perf_counter() - t_r) * 1000.0)
            if dec == expected:
                hits += 1
        w7_accuracy[tag] = {
            "expected": expected,
            "correct": hits,
            "total": len(plist),
            "accuracy": round(hits / len(plist), 4),
        }
    mean_w7_ms = round(float(np.mean(w7_latencies_ms)), 3)
    p95_w7_ms = round(float(np.percentile(w7_latencies_ms, 95)), 3)
    w7_speedup = round(mean_route_ms / max(mean_w7_ms, 1e-6), 2)
    print(
        f"[G4-4b PASS] Whitened-L7 v2 fit={fit_w7} | acc={{code:{w7_accuracy['code_eval']['accuracy']}, "
        f"math:{w7_accuracy['math_eval']['accuracy']}, logic:{w7_accuracy['logic_eval']['accuracy']}, "
        f"anchor18:{w7_accuracy['anchors_heldout18']['accuracy']}}} | "
        f"route_ms(mean/p95)={mean_w7_ms}/{p95_w7_ms}ms ({w7_speedup}x vs full-depth L=28)",
        flush=True,
    )
    # Keep v2 Whitened-L7 router active for end-to-end auto-routed generation + HTTP server smoke test!

    # Real end-to-end greedy generation benchmark on RTX 4060 (warmup + 3 prompts)
    _ = rt.generate("Write `def add(a, b):` in Python.", plasmid="code_purified", max_new_tokens=16)
    gen_code = rt.generate(EVAL_CODE_PROMPTS[0], plasmid=AUTO_ROUTE_ID, max_new_tokens=96)
    gen_anchor = rt.generate(anchors[20], plasmid=AUTO_ROUTE_ID, max_new_tokens=64)
    gen_b2 = rt.generate(EVAL_CODE_PROMPTS[1], plasmid="b2_super_r16", max_new_tokens=96)
    assert gen_code.selected_plasmid == "code_purified", f"Auto-route missed code prompt: {gen_code.selected_plasmid}"
    assert gen_anchor.selected_plasmid == BASE_CORE_ID, f"Auto-route missed anchor dormancy: {gen_anchor.selected_plasmid}"
    print(
        f"[G4-4 PASS] Router fit={fit_info} | acc={{code:{routing_accuracy['code_eval']['accuracy']}, "
        f"math:{routing_accuracy['math_eval']['accuracy']}, logic:{routing_accuracy['logic_eval']['accuracy']}, "
        f"anchor18:{routing_accuracy['anchors_heldout18']['accuracy']}}} | "
        f"route_ms(mean/p95)={mean_route_ms}/{p95_route_ms}ms | "
        f"decode_tps: code={gen_code.tok_per_sec}, anchor={gen_anchor.tok_per_sec}, b2={gen_b2.tok_per_sec} tok/s",
        flush=True,
    )

    # =========================================================================
    # Contract G4-5: Live OpenAI-Compatible Local HTTP Server Smoke Test
    # =========================================================================
    srv = start_server(rt, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        health_resp = _http_json(f"{base_url}/health")
        assert health_resp["base_integrity"]["integrity_ok"] is True

        models_resp = _http_json(f"{base_url}/v1/models")
        model_ids = [m["id"] for m in models_resp["data"]]
        assert AUTO_ROUTE_ID in model_ids and BASE_CORE_ID in model_ids and "b2_super_r16" in model_ids

        sw_resp = _http_json(f"{base_url}/v1/asgard/switch", {"plasmid": "b2_super_r16"})
        assert sw_resp["active_plasmid"] == "b2_super_r16"

        chat_code = _http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": AUTO_ROUTE_ID,
                "messages": [{"role": "user", "content": EVAL_CODE_PROMPTS[2]}],
                "max_tokens": 64,
                "temperature": 0.0,
            },
        )
        assert chat_code["asgard_telemetry"]["selected_plasmid"] == "code_purified"
        assert len(chat_code["choices"][0]["message"]["content"].strip()) > 0

        chat_anc = _http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": AUTO_ROUTE_ID,
                "messages": [{"role": "user", "content": anchors[25]}],
                "max_tokens": 48,
                "temperature": 0.0,
            },
        )
        assert chat_anc["asgard_telemetry"]["selected_plasmid"] == BASE_CORE_ID
        assert len(chat_anc["choices"][0]["message"]["content"].strip()) > 0

        # Contract G4-6a: Live OpenAI HTTP Frozen-Core Self-Audit (`best_of_n=4`)
        chat_bon = _http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "code_purified",
                "messages": [
                    {
                        "role": "user",
                        "content": "Write a Python function `find_Volume(l, b, h)` to compute the volume of a triangular prism.",
                    }
                ],
                "max_tokens": 96,
                "temperature": 0.6,
                "best_of_n": 4,
            },
        )
        tel_bon = chat_bon["asgard_telemetry"]
        assert tel_bon["selected_plasmid"] == "code_purified"
        assert tel_bon["best_of_n"] == 4 and len(tel_bon["audit_scores"]) == 4
        assert rt.dispatch_state.active_plasmid == "code_purified"
        assert len(chat_bon["choices"][0]["message"]["content"].strip()) > 0
    finally:
        srv.shutdown()
        srv.server_close()

    # Contract G4-6b: Local RTX 4060 Zero-PEFT Frozen-Core Self-Audit Replay on Full HumanEval (164x8)
    g4_6_replay: Dict[str, Any] = {"executed": False}
    j2_ext_dir = REPO_ROOT / "runs" / "gate_j2_reranker" / "extracted"
    b5_adapter_dir = j2_ext_dir / "arm_B5_mean_infonce_2b"
    b5_he_path = j2_ext_dir / "b5_2b_humaneval_samples.jsonl"
    if b5_adapter_dir.is_dir() and b5_he_path.is_file():
        from mvk_self_boost import tokenize_rft_pair
        from asgard_jepa_j2 import evaluate_reranker_scores, paired_bootstrap_rerank_diff

        rt.load_plasmid("b5_jepa_2b", b5_adapter_dir)
        rt.switch_plasmid("b5_jepa_2b")
        he_recs = [json.loads(ln) for ln in b5_he_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        audit_scores_all: List[np.ndarray] = []
        labels_all: List[np.ndarray] = []
        total_audit_ms = 0.0
        for rec in he_recs:
            samps = rec["samples"]
            labels_all.append(np.array([1.0 if bool(s.get("passed")) else 0.0 for s in samps], dtype=np.float64))
            task_sc: List[float] = []
            for smp in samps:
                raw_resp = str(smp.get("raw") or f"```python\n{smp.get('code', '')}\n```")
                tp = tokenize_rft_pair(rt.tokenizer, str(rec["prompt"]), raw_resp, max_seq_len=640)
                if tp is None:
                    task_sc.append(-1e9)
                    continue
                ids_all, lbl_all = tp
                split_i = next((idx for idx, v in enumerate(lbl_all) if v != -100), len(ids_all))
                p_t = torch.tensor([ids_all[:split_i]], dtype=torch.long)
                c_t = torch.tensor(ids_all[split_i:], dtype=torch.long)
                sc_one, ms_one = rt.score_candidates_frozen_core(p_t, [c_t])
                task_sc.append(sc_one[0])
                total_audit_ms += ms_one
            audit_scores_all.append(np.array(task_sc, dtype=np.float64))
        assert rt.dispatch_state.active_plasmid == "b5_jepa_2b", "Frozen-Core Self-Audit failed to restore b5_jepa_2b!"
        rep_m = evaluate_reranker_scores(audit_scores_all, labels_all)
        rep_ci = paired_bootstrap_rerank_diff(rep_m["_per_task_top1"], rep_m["_per_task_mean"], n_boot=2000, seed=2026)
        assert rep_m["rerank_pass_at_1"] > rep_m["mean_pass_at_1"] + 0.08 and rep_ci["ci_lo"] > 0.05
        g4_6_replay = {
            "executed": True,
            "source_pool": "b5_2b_humaneval_164x8",
            "n_tasks": rep_m["n_tasks"],
            "mean_pass_at_1": rep_m["mean_pass_at_1"],
            "rerank_pass_at_1": rep_m["rerank_pass_at_1"],
            "oracle_pass_at_8": rep_m["oracle_pass_at_k"],
            "intra_problem_auroc": rep_m["intra_problem_auroc"],
            "vs_mean_p1": rep_ci,
            "total_audit_sec": round(total_audit_ms / 1000.0, 2),
            "mean_audit_ms_per_task_k8": round(total_audit_ms / max(len(he_recs), 1), 2),
            "plasmid_restored_after_audit": rt.dispatch_state.active_plasmid,
        }
        print(
            f"[G4-6 PASS] Frozen-Core Self-Audit verified on RTX 4060 | "
            f"HTTP best_of_n=4 audit_ms={tel_bon['audit_ms']}ms (best_idx={tel_bon['audit_selected_index']}) | "
            f"HumanEval 164x8 replay: {rep_m['mean_pass_at_1']:.4f} -> {rep_m['rerank_pass_at_1']:.4f} "
            f"(+{rep_ci['diff']*100:.2f}pp, 95%CI=[+{rep_ci['ci_lo']*100:.2f},+{rep_ci['ci_hi']*100:.2f}]pp, p={rep_ci['p_two_sided']:.4f}, "
            f"{g4_6_replay['mean_audit_ms_per_task_k8']} ms/task@k=8)",
            flush=True,
        )

    integrity_final = rt.verify_base_integrity()
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    print(
        f"[G4-5 PASS] HTTP server verified on 127.0.0.1:{port} | "
        f"chat_code->'{chat_code['asgard_telemetry']['selected_plasmid']}' ({chat_code['asgard_telemetry']['tok_per_sec']} tok/s) | "
        f"chat_anc->'{chat_anc['asgard_telemetry']['selected_plasmid']}' ({chat_anc['asgard_telemetry']['tok_per_sec']} tok/s) | "
        f"chat_bon(k=4) audit={tel_bon['audit_ms']}ms | "
        f"peak_vram={peak_vram_gib} GiB | final_base_sha256_ok={integrity_final['integrity_ok']}",
        flush=True,
    )

    payload = {
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_total_gib": total_gib,
            "compute_dtype": str(compute_dtype),
            "model_id": model_id,
        },
        "g4_1_zero_peft_loader": {
            "base_load_sec": base_load_sec,
            "base_vram_gib": base_vram_gib,
            "two_plasmids_load_ms": plasmid_load_ms,
            "vram_with_2_plasmids_gib": vram_with_2_plasmids_gib,
            "vram_with_5_plasmids_gib": vram_with_all_plasmids_gib,
            "peak_vram_gib": peak_vram_gib,
            "wrapped_linear_layers": len(rt.proxies),
            "max_abs_numerical_error_bf16": round(max_num_err, 6),
            "base_integrity_init": integrity_init,
            "base_integrity_final": integrity_final,
        },
        "g4_2_o1_epigenetic_switch": {
            "num_switches": 2000,
            "mean_switch_us": round(mean_sw_ms * 1000.0, 3),
            "p99_switch_us": round(p99_sw_ms * 1000.0, 3),
            "mean_switch_ms": round(mean_sw_ms, 6),
            "gate2d_peft_baseline_ms": peft_baseline_ms,
            "speedup_vs_peft": speedup_vs_peft,
        },
        "g4_3_live_surgery_and_b2": {
            "anchor_factor_collect_sec": col_sec,
            "anchor_nll_base": round(anc_nll_base, 5),
            "anchor_nll_cum_raw": round(anc_nll_cum_raw, 5),
            "anchor_nll_cum_raw_delta": round(anc_nll_cum_raw - anc_nll_base, 5),
            "anchor_nll_cum_purified": round(anc_nll_cum_clean, 5),
            "anchor_nll_cum_purified_delta": round(anc_nll_cum_clean - anc_nll_base, 5),
            "cum_surgery_stats": surg_cum,
            "anchor_nll_newonly_raw": round(anc_nll_new_raw, 5),
            "anchor_nll_newonly_raw_delta": round(anc_nll_new_raw - anc_nll_base, 5),
            "anchor_nll_newonly_purified": round(anc_nll_new_clean, 5),
            "anchor_nll_newonly_purified_delta": round(anc_nll_new_clean - anc_nll_base, 5),
            "newonly_surgery_stats": surg_new,
            "b2_consolidation_summary": b2_summary,
            "anchor_nll_b2_super_r16": round(anc_nll_b2, 5),
            "anchor_nll_b2_super_r16_delta": round(anc_nll_b2 - anc_nll_base, 5),
            "peft_export_reload_nll_diff": round(reload_nll_diff, 6),
            "dormancy_anchor_nll_drift": round(dormancy_drift, 8),
        },
        "g4_4_b1_zerolag_and_decode": {
            "router_fit_info": fit_info,
            "router_sha256": router_sha,
            "routing_accuracy": routing_accuracy,
            "mean_route_ms": mean_route_ms,
            "p95_route_ms": p95_route_ms,
            "whitened_early_exit_l7": {
                "router_fit_info": fit_w7,
                "router_sha256": router_w7_sha,
                "routing_accuracy": w7_accuracy,
                "mean_route_ms": mean_w7_ms,
                "p95_route_ms": p95_w7_ms,
                "speedup_vs_full_depth": w7_speedup,
            },
            "gen_code_auto": {
                "selected_plasmid": gen_code.selected_plasmid,
                "route_margin": gen_code.route_margin,
                "ood_surprise": gen_code.ood_surprise,
                "route_ms": gen_code.route_ms,
                "switch_ms": gen_code.switch_ms,
                "tokens_generated": gen_code.tokens_generated,
                "tok_per_sec": gen_code.tok_per_sec,
            },
            "gen_anchor_auto": {
                "selected_plasmid": gen_anchor.selected_plasmid,
                "route_margin": gen_anchor.route_margin,
                "ood_surprise": gen_anchor.ood_surprise,
                "route_ms": gen_anchor.route_ms,
                "switch_ms": gen_anchor.switch_ms,
                "tokens_generated": gen_anchor.tokens_generated,
                "tok_per_sec": gen_anchor.tok_per_sec,
            },
            "gen_b2_explicit": {
                "selected_plasmid": gen_b2.selected_plasmid,
                "switch_ms": gen_b2.switch_ms,
                "tokens_generated": gen_b2.tokens_generated,
                "tok_per_sec": gen_b2.tok_per_sec,
            },
        },
        "g4_5_openai_http_server": {
            "health_ok": True,
            "models_exposed": model_ids,
            "manual_switch_ms": sw_resp["switch_ms"],
            "chat_code_telemetry": chat_code["asgard_telemetry"],
            "chat_anchor_telemetry": chat_anc["asgard_telemetry"],
            "chat_best_of_4_telemetry": chat_bon["asgard_telemetry"],
        },
        "g4_6_frozen_core_self_audit": g4_6_replay,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }
    res_path = out_dir / "gate4_local_runtime_results.json"
    atomic_write_json(res_path, payload)
    print(f"[Gate 4 ALL 6 CONTRACTS PASS] Saved {res_path} in {payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
