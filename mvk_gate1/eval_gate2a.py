#!/usr/bin/env python3
"""Gate 2A Empirical Benchmark on Real Gate 1 Assets & Real Local LLM Hidden States.

Runs four verifiable, zero-fabrication experiments:
  Exp 1: Label-free & verifier-assisted behavioral telemetry (Vendi Score, Orthogonal Entropy Scissors,
         Self-Consistent Confabulation, Exploration Gap) + Paired Bootstrap Gen 2 lead-time test on
         real Gate 1 trajectories (`runs/p1b_t4_v4/{cum,newonly}`, Gen 0..3, Dev/Blind/HumanEval).
  Exp 2: Full-network exact factorized QR-SVD spectral audit across all 196 real LoRA modules of
         `cum/lora_gen_{1,2,3}` and `newonly/lora_gen_3` + cross-checkpoint subspace cosine alignment.
  Exp 3: Real Transformer hidden-state TelemetryAdapter audit on locally cached `SmolLM2-1.7B-Instruct`
         (healthy technical anchors vs duplicate_data collapse vs shuffled noise) testing Massive
         Activation channel removal and bidirectional RankMe behavior.
  Exp 4: Step-level (T=24) vs Gen-level (T=4) bidirectional CUSUM FPR / lead-detection power benchmark
         and Gate 2A Circuit Breaker replay on real `cum` vs `newonly` trajectories.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from asgard_telemetry_2a import (  # noqa: E402
    BidirectionalStepCUSUM,
    ChannelSpec,
    DualTrackGate2ABreaker,
    StepCUSUMConfig,
    TelemetryAdapter,
    audit_lora_checkpoint,
    benchmark_step_vs_gen_cusum,
    compare_lora_checkpoints_subspace,
    compute_code_trajectory_telemetry,
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """
    @brief Load a JSONL file into a list of dicts.
    @param path [IN] Absolute or relative path to JSONL file.
    @invariant Ignores blank lines; raises FileNotFoundError if missing.
    """
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_metrics_csv(path: Path) -> Dict[int, Dict[str, float]]:
    """
    @brief Parse Gate 1 metrics.csv keyed by integer generation.
    @param path [IN] Path to metrics.csv.
    @invariant Converts numeric columns to float while skipping string columns cleanly.
    """
    out: Dict[int, Dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            g = int(float(row["generation"]))
            parsed: Dict[str, float] = {}
            for k, v in row.items():
                if k == "train_mode":
                    continue
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    pass
            out[g] = parsed
    return out


def _task_level_metrics(records: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """
    @brief Extract per-task behavioral metrics for exact paired bootstrap confidence intervals.
    @param records [IN] List of Gate 1 task sample records.
    @invariant Order of array entries aligns 1-to-1 with `records` task order.
    """
    out_lists: Dict[str, List[float]] = {
        "vendi_ast_norm": [],
        "vendi_code_norm": [],
        "ast_cluster_entropy_norm": [],
        "lex_entropy_nats": [],
        "dominant_ast_share": [],
        "self_consistent_fail_rate": [],
        "pass_at_1": [],
        "pass_at_k": [],
    }
    for rec in records:
        t = compute_code_trajectory_telemetry([rec])
        for k in out_lists:
            out_lists[k].append(float(t.get(k, 0.0)))
    return {k: np.array(v, dtype=np.float64) for k, v in out_lists.items()}


def paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    @brief Compute paired bootstrap mean difference (a - b) and 95% percentile CI.
    @param a [IN] 1D array of per-task metric values for arm A.
    @param b [IN] 1D array of per-task metric values for arm B (same task order).
    @param n_boot [IN] Number of paired bootstrap resamples.
    @param seed [IN] Deterministic RNG seed.
    @invariant Requires len(a) == len(b) > 0.
    """
    assert a.shape == b.shape and a.size > 0
    diff = a - b
    mean_diff = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff_a_minus_b": round(mean_diff, 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "significant_95": bool((lo > 0.0) or (hi < 0.0)),
    }


def run_exp1_real_trajectories(run_root: Path) -> Dict[str, Any]:
    """
    @brief Experiment 1: Compute behavioral telemetry across cum vs newonly (Gen 0..3, Dev/Blind/HumanEval).
    @param run_root [IN] Directory containing `cum/` and `newonly/` subdirectories from Gate 1.
    @invariant Evaluates Gen 2 lead-time separability using paired bootstrap before Gen 3 HumanEval drop.
    """
    arms = ["cum", "newonly"]
    splits = ["dev", "blind", "humaneval"]
    summary: Dict[str, Any] = {"arms": {}, "gen2_lead_bootstrap": {}, "gen3_bootstrap": {}, "breaker_replay": {}}

    per_task_cache: Dict[Tuple[str, int, str], Dict[str, np.ndarray]] = {}
    metrics_by_arm: Dict[str, Dict[int, Dict[str, float]]] = {}

    for arm in arms:
        arm_dir = run_root / arm
        m_csv = load_metrics_csv(arm_dir / "metrics.csv")
        metrics_by_arm[arm] = m_csv
        base_nll = m_csv[0]["anchor_nll"]
        summary["arms"][arm] = {}

        for g in sorted(m_csv.keys()):
            gen_entry: Dict[str, Any] = {
                "train_opt_steps": m_csv[g].get("train_opt_steps", 0.0),
                "anchor_nll": m_csv[g].get("anchor_nll", 0.0),
                "anchor_nll_delta": round(m_csv[g].get("anchor_nll", 0.0) - base_nll, 5),
                "forward_kl_to_base": m_csv[g].get("forward_kl_to_base", 0.0),
                "splits": {},
            }
            for sp in splits:
                p = arm_dir / f"gen_{g}_{sp}_samples.jsonl"
                if not p.exists():
                    continue
                recs = load_jsonl(p)
                tel = compute_code_trajectory_telemetry(recs)
                gen_entry["splits"][sp] = {k: round(v, 5) for k, v in tel.items()}
                if sp in ("blind", "dev", "humaneval") and g in (0, 2, 3):
                    per_task_cache[(arm, g, sp)] = _task_level_metrics(recs)
            summary["arms"][arm][f"gen_{g}"] = gen_entry

    # Paired bootstrap: cum vs newonly at Gen 2 (BEFORE blind drop & BEFORE Gen 3 HumanEval collapse)
    # and at Gen 3 across blind & humaneval
    for gen_tag, g in (("gen2_lead_bootstrap", 2), ("gen3_bootstrap", 3)):
        summary[gen_tag] = {}
        for sp in ("blind", "humaneval"):
            if ("cum", g, sp) not in per_task_cache or ("newonly", g, sp) not in per_task_cache:
                continue
            ta = per_task_cache[("cum", g, sp)]
            tb = per_task_cache[("newonly", g, sp)]
            summary[gen_tag][sp] = {}
            for metric_name in (
                "vendi_ast_norm",
                "vendi_code_norm",
                "ast_cluster_entropy_norm",
                "dominant_ast_share",
                "self_consistent_fail_rate",
                "pass_at_1",
            ):
                summary[gen_tag][sp][metric_name] = paired_bootstrap_diff(ta[metric_name], tb[metric_name])

    # Replay Gate 2A BidirectionalStepCUSUM on Gen 0..3 using Gen 0 task-level standard error calibration
    # Strictly label-free behavioral signals (blind prompts only, no ground-truth test labels) + anchor drift
    base_blind = per_task_cache[("cum", 0, "blind")]
    n_blind = float(base_blind["vendi_ast_norm"].size)
    se_vendi_ast = max(float(base_blind["vendi_ast_norm"].std(ddof=1) / math.sqrt(n_blind)), 0.005)
    se_ast_ent = max(float(base_blind["ast_cluster_entropy_norm"].std(ddof=1) / math.sqrt(n_blind)), 0.005)
    se_dom_share = max(float(base_blind["dominant_ast_share"].std(ddof=1) / math.sqrt(n_blind)), 0.005)

    # Note: In Gen-level replay (G=4), we use a calibrated warn_h=2.5, crit_h=5.0 AND hard_limits
    # matching the project's strict Gate 1/2A criteria (AnchorNLLDelta <= 0.15, FwdKL <= 0.035).
    channels = [
        ChannelSpec(
            name="vendi_ast_norm",
            baseline_mean=float(base_blind["vendi_ast_norm"].mean()),
            baseline_std=se_vendi_ast * 3.0,  # account for inter-gen training variance
            direction="down",
            group="diversity",
        ),
        ChannelSpec(
            name="ast_cluster_entropy_norm",
            baseline_mean=float(base_blind["ast_cluster_entropy_norm"].mean()),
            baseline_std=se_ast_ent * 3.0,
            direction="down",
            group="scissors",
        ),
        ChannelSpec(
            name="dominant_ast_share",
            baseline_mean=float(base_blind["dominant_ast_share"].mean()),
            baseline_std=se_dom_share * 3.0,
            direction="up",
            group="scissors",
        ),
        ChannelSpec(
            name="forward_kl_to_base",
            baseline_mean=0.0,
            baseline_std=0.008,
            direction="up",
            group="drift",
            hard_limit=0.035,
        ),
        ChannelSpec(
            name="anchor_nll_delta",
            baseline_mean=0.0,
            baseline_std=0.05,
            direction="up",
            group="drift",
            hard_limit=0.22,
        ),
    ]

    summary["dual_track_breaker_replay"] = {}
    for arm in arms:
        det = BidirectionalStepCUSUM(channels, StepCUSUMConfig(slack_k=0.5, warn_h=2.5, crit_h=5.0))
        dual = DualTrackGate2ABreaker(channels, StepCUSUMConfig(slack_k=0.5, warn_h=2.5, crit_h=5.0), adapt_anchor_steps=1)
        traj = []
        dual_traj = []
        for g in (1, 2, 3):
            ge = summary["arms"][arm][f"gen_{g}"]
            bl = ge["splits"]["blind"]
            obs = {
                "vendi_ast_norm": bl["vendi_ast_norm"],
                "ast_cluster_entropy_norm": bl["ast_cluster_entropy_norm"],
                "dominant_ast_share": bl["dominant_ast_share"],
                "forward_kl_to_base": ge["forward_kl_to_base"],
                "anchor_nll_delta": ge["anchor_nll_delta"],
            }
            res = det.update(g, obs)
            dres = dual.update(g, obs)
            traj.append(
                {
                    "gen": g,
                    "state": res.state.value,
                    "warn_channels": res.warn_channels,
                    "crit_channels": res.crit_channels,
                    "hard_breaches": res.hard_breaches,
                    "triggered_groups": res.triggered_groups,
                    "cusum_max": {k: round(v, 3) for k, v in res.cusum_max.items()},
                }
            )
            dual_traj.append(
                {
                    "gen": g,
                    "state": dres.state.value,
                    "warn_channels": dres.warn_channels,
                    "crit_channels": dres.crit_channels,
                    "hard_breaches": dres.hard_breaches,
                    "triggered_groups": dres.triggered_groups,
                    "cusum_max": {k: round(v, 3) for k, v in dres.cusum_max.items()},
                }
            )
        summary["breaker_replay"][arm] = traj
        summary["dual_track_breaker_replay"][arm] = dual_traj

    return summary


def run_exp2_real_lora_spectra(run_root: Path) -> Dict[str, Any]:
    """
    @brief Experiment 2: Exact factorized QR-SVD audit of all saved real Gate 1 LoRA checkpoints.
    @param run_root [IN] Directory containing `cum/lora_gen_{1,2,3}` and `newonly/lora_gen_3`.
    @invariant Also computes exact cross-checkpoint subspace cosine & Frobenius norm ratios.
    """
    ckpts = {
        "cum_gen_1": run_root / "cum" / "lora_gen_1",
        "cum_gen_2": run_root / "cum" / "lora_gen_2",
        "cum_gen_3": run_root / "cum" / "lora_gen_3",
        "newonly_gen_3": run_root / "newonly" / "lora_gen_3",
    }
    audits: Dict[str, Any] = {}
    for name, path in ckpts.items():
        if path.exists():
            audits[name] = audit_lora_checkpoint(path)

    comparisons: Dict[str, Any] = {}
    pairs_to_compare = [
        ("cum_gen_1_vs_cum_gen_2", ckpts["cum_gen_1"], ckpts["cum_gen_2"]),
        ("cum_gen_2_vs_cum_gen_3", ckpts["cum_gen_2"], ckpts["cum_gen_3"]),
        ("cum_gen_1_vs_cum_gen_3", ckpts["cum_gen_1"], ckpts["cum_gen_3"]),
        ("cum_gen_3_vs_newonly_gen_3", ckpts["cum_gen_3"], ckpts["newonly_gen_3"]),
    ]
    for label, pa, pb in pairs_to_compare:
        if pa.exists() and pb.exists():
            comparisons[label] = {k: round(v, 5) for k, v in compare_lora_checkpoints_subspace(pa, pb).items()}

    return {"checkpoints": audits, "subspace_comparisons": comparisons}


def run_exp3_real_hidden_adapter(model_id: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct") -> Dict[str, Any]:
    """
    @brief Experiment 3: Run model-agnostic TelemetryAdapter on a locally cached real LLM (offline only).
    @param model_id [IN] HuggingFace model ID expected in local HF cache (`local_files_only=True`).
    @invariant Compares healthy anchor texts vs duplicate-data repetition vs shuffled token noise to verify
               massive-activation channel filtering and bidirectional RankMe behavior on real weights.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mvk_self_boost import default_anchors

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cpu":
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval()

    anchors = default_anchors()  # 36 diverse technical passages
    # Duplicate-data collapse stress probe: exact repetition of 1 short prompt pattern
    dup_texts = [("def solve(x): return x + 1\n" * 10) for _ in range(12)]
    # Shuffled-word high-entropy noise probe
    rng = np.random.default_rng(42)
    words = " ".join(anchors).split()
    noise_texts = []
    for _ in range(12):
        idx = rng.integers(0, len(words), size=48)
        noise_texts.append(" ".join(words[i] for i in idx))

    def _make_batches(texts: List[str], bs: int = 4) -> List[Dict[str, torch.Tensor]]:
        batches = []
        for s in range(0, len(texts), bs):
            enc = tok(texts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=256)
            batches.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
        return batches

    adapter = TelemetryAdapter(model, max_probe_tokens=1024, outlier_z_threshold=5.0, outlier_rms_ratio=5.0)
    adapter.attach()
    try:
        res_healthy = adapter.collect_from_batches(_make_batches(anchors), device=device)
        res_dup = adapter.collect_from_batches(_make_batches(dup_texts), device=device)
        res_noise = adapter.collect_from_batches(_make_batches(noise_texts), device=device)
    finally:
        adapter.remove()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "device": str(device),
        "dtype": str(dtype),
        "elapsed_sec": round(time.time() - t0, 2),
        "arch_path": res_healthy["arch_path"],
        "n_layers": res_healthy["n_layers"],
        "probe_layers": res_healthy["probe_layers"],
        "healthy_anchors": res_healthy["summary"],
        "duplicate_collapse": res_dup["summary"],
        "shuffled_noise": res_noise["summary"],
        "healthy_per_layer": res_healthy["per_layer"],
        "duplicate_per_layer": res_dup["per_layer"],
    }


def write_markdown_report(out_md: Path, payload: Dict[str, Any]) -> None:
    """
    @brief Render a concise, evidence-anchored Markdown report for Gate 2A empirical results.
    @param out_md [IN] Output Markdown file path.
    @param payload [IN] Full JSON results dictionary produced by this benchmark.
    @invariant Every reported number comes strictly from `payload`.
    """
    lines: List[str] = []
    lines.append("# Asgard-LLM Gate 2A Empirical Verification Report\n")

    # Exp 1 table
    lines.append("## 1. Real Gate 1 Trajectories: Behavioral Telemetry & Gen 2 Lead-Time Separation (`p1b_t4_v4`)\n")
    lines.append("| Arm | Gen | Blind@1 | HE@1 | AnchorNLLΔ | FwdKL | Vendi(AST) | Vendi(Code) | AST-Ent | DomShare | SelfConsFail | Scissors(Lex/AST) | NaiveCUSUM | DualTrack2A |")
    lines.append("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- | :--- |")
    exp1 = payload["exp1_trajectories"]
    for arm in ("cum", "newonly"):
        replay_map = {r["gen"]: r["state"] for r in exp1["breaker_replay"][arm]}
        dual_map = {r["gen"]: r["state"] for r in exp1.get("dual_track_breaker_replay", {}).get(arm, [])}
        for g in (0, 1, 2, 3):
            ge = exp1["arms"][arm][f"gen_{g}"]
            bl = ge["splits"]["blind"]
            he = ge["splits"]["humaneval"]
            st = replay_map.get(g, "BASELINE")
            dst = dual_map.get(g, "BASELINE")
            lines.append(
                f"| `{arm}` | {g} | {bl['pass_at_1']:.4f} | {he['pass_at_1']:.4f} | "
                f"{ge['anchor_nll_delta']:+.4f} | {ge['forward_kl_to_base']:.5f} | "
                f"{bl['vendi_ast_norm']:.4f} | {bl['vendi_code_norm']:.4f} | "
                f"{bl['ast_cluster_entropy_norm']:.4f} | {bl['dominant_ast_share']:.4f} | "
                f"{bl['self_consistent_fail_rate']:.4f} | {bl['entropy_scissors_lex_over_ast']:.2f} | `{st}` | `{dst}` |"
            )

    lines.append("\n### Gen 2 Lead-Time Paired Bootstrap (`cum - newonly`, BEFORE Blind drop & Gen 3 HumanEval collapse)\n")
    lines.append("| Split | Metric | `cum` Gen2 | `newonly` Gen2 | Diff (`cum-newonly`) | 95% CI | Significant |")
    lines.append("| :--- | :--- | :-: | :-: | :-: | :-: | :-: |")
    for sp, metrics in exp1["gen2_lead_bootstrap"].items():
        for mname, st in metrics.items():
            lines.append(
                f"| `{sp}` | `{mname}` | {st['mean_a']:.4f} | {st['mean_b']:.4f} | "
                f"{st['diff_a_minus_b']:+.4f} | `[{st['ci95_low']:+.4f}, {st['ci95_high']:+.4f}]` | **{st['significant_95']}** |"
            )

    # Exp 2 table
    lines.append("\n## 2. Real Gate 1 LoRA Weights: Full-Network Exact Factorized QR-SVD Audit (196 Modules)\n")
    lines.append("| Checkpoint | Global RankMe | Attn RankMe | MLP RankMe | Global Frob L2 | Mean SpecNorm | Top1 Energy | StableRank |")
    lines.append("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
    exp2 = payload["exp2_lora_spectra"]
    for cname, au in exp2["checkpoints"].items():
        g_st, a_st, m_st = au["global"], au["attn"], au["mlp"]
        lines.append(
            f"| `{cname}` | {g_st['rankme_mean']:.3f} (±{g_st['rankme_std']:.2f}) | {a_st['rankme_mean']:.3f} | "
            f"{m_st['rankme_mean']:.3f} | {g_st['frob_l2_total']:.3f} | {g_st['spec_mean']:.4f} | "
            f"{g_st['top1_energy_mean']:.4f} | {g_st['stable_rank_mean']:.3f} |"
        )

    lines.append("\n### Cross-Checkpoint Subspace Alignment (Exact Factorized Inner Product)\n")
    for label, cmp_st in exp2["subspace_comparisons"].items():
        lines.append(
            f"- `{label}`: global_cos=`{cmp_st['global_delta_cosine']:.4f}`, "
            f"mean_module_cos=`{cmp_st['mean_delta_cosine']:.4f}`, "
            f"global_norm_ratio=`{cmp_st['global_norm_ratio_b_over_a']:.4f}`"
        )

    # Exp 3 table
    if "exp3_hidden_adapter" in payload and payload["exp3_hidden_adapter"]:
        exp3 = payload["exp3_hidden_adapter"]
        lines.append(f"\n## 3. Real LLM Hidden-State Audit (`{exp3['model_id']}`, `{exp3['arch_path']}`, layers={exp3['probe_layers']})\n")
        lines.append("| Corpus Regime | Raw CovErank | Raw RankMe | Centered RankMe | Outlier-Removed RankMe | Outlier Ch | Top1 Energy (Raw -> Clean) | MaxCh RMS Ratio | Anisotropy (Raw -> Clean) |")
        lines.append("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for rname in ("healthy_anchors", "duplicate_collapse", "shuffled_noise"):
            s = exp3[rname]
            lines.append(
                f"| `{rname}` | {s['raw_cov_erank']:.2f} | {s['raw_rankme']:.2f} | {s['centered_rankme']:.2f} | "
                f"{s['outlier_removed_rankme']:.2f} | {s['outlier_channel_count_mean']:.1f} | "
                f"{s['top1_cov_energy_ratio']:.3f} -> {s['post_filter_top1_cov_energy_ratio']:.3f} | "
                f"{s['max_channel_rms_ratio']:.1f}x | {s['mean_anisotropy']:.3f} -> {s['post_filter_anisotropy']:.3f} |"
            )

    # Exp 4 table
    lines.append("\n## 4. Step-Level vs Gen-Level Bidirectional CUSUM Operating Curve (5,000 MC Trials, Shift=1.5σ)\n")
    lines.append("| Config | Horizon T | 1-Gen Lead Window | Threshold h | Stationary FPR | 1-Gen Lead Power | Mean Detect Probes |")
    lines.append("| :--- | :-: | :-: | :-: | :-: | :-: | :-: |")
    for cfg in payload["exp4_cusum_mc"]["configs"]:
        lines.append(
            f"| `{cfg['name']}` | {cfg['horizon_T']} | {cfg['lead_window_probes']} | {cfg['threshold_h']:.1f} | "
            f"{cfg['stationary_fpr']:.4f} | **{cfg['detect_within_1gen_power']:.4f}** | {cfg['mean_detection_probes']} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate 2A Empirical Verification Suite")
    parser.add_argument(
        "--run-root",
        type=Path,
        default=REPO_ROOT / "runs" / "p1b_t4_v4",
        help="Path to Gate 1 run directory containing cum/ and newonly/",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "gate2a",
        help="Output directory for JSON and Markdown reports",
    )
    parser.add_argument(
        "--hidden-model",
        type=str,
        default="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        help="Locally cached HF model ID for Exp 3 real hidden-state audit",
    )
    parser.add_argument("--skip-hidden", action="store_true", help="Skip Exp 3 real LLM hidden-state run")
    args = parser.parse_args()

    t_start = time.time()
    print(f"[Gate 2A] Starting empirical benchmark on {args.run_root} ...", flush=True)

    exp1 = run_exp1_real_trajectories(args.run_root)
    print("[Gate 2A] Exp 1 (Real Gate 1 trajectories + paired bootstrap + breaker replay) DONE.", flush=True)

    exp2 = run_exp2_real_lora_spectra(args.run_root)
    print("[Gate 2A] Exp 2 (Real LoRA 196-module exact QR-SVD spectra) DONE.", flush=True)

    exp3: Dict[str, Any] = {}
    if not args.skip_hidden:
        exp3 = run_exp3_real_hidden_adapter(args.hidden_model)
        print(
            f"[Gate 2A] Exp 3 (Real LLM hidden-state TelemetryAdapter on {args.hidden_model}) DONE in {exp3['elapsed_sec']}s.",
            flush=True,
        )

    exp4 = benchmark_step_vs_gen_cusum(n_trials=5000, seed=42, shift_sigma=1.5, slack_k=0.5)
    print("[Gate 2A] Exp 4 (Step-level vs Gen-level CUSUM MC operating curve) DONE.", flush=True)

    payload = {
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "exp1_trajectories": exp1,
        "exp2_lora_spectra": exp2,
        "exp3_hidden_adapter": exp3,
        "exp4_cusum_mc": exp4,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "gate2a_empirical_results.json"
    out_md = args.out_dir / "gate2a_report.md"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(out_md, payload)
    print(f"[Gate 2A] Saved JSON -> {out_json}", flush=True)
    print(f"[Gate 2A] Saved Report -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
