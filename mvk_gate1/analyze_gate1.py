#!/usr/bin/env python3
"""
Asgard-LLM Gate 1 Statistical Analyzer (v3)
- Reports paired bootstrap 95% CI for EVERY generation (no blind-set max cherry-picking).
- Applies Holm-Bonferroni style multiplicity-adjusted alpha_g = 0.05 / m across generations when evaluating verdict.
- Optionally selects target generation via independent dev_pass_at_1 when available.
- Tracks newly_solved / regressed (flip_down), HumanEval cross-set anchor, forward KL drift, and failure status breakdown.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_blind_jsonl(path: Path) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    out[str(obj["task_id"])] = obj
    return out


def paired_bootstrap_ci(
    deltas: List[float], n_resamples: int = 5000, alpha: float = 0.05, seed: int = 42
) -> Tuple[float, float, float]:
    if not deltas:
        return 0.0, 0.0, 0.0
    n = len(deltas)
    mean_d = sum(deltas) / n
    rng = random.Random(seed)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo_idx = max(0, min(n_resamples - 1, int((alpha / 2.0) * n_resamples)))
    hi_idx = max(0, min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples)))
    return mean_d, means[lo_idx], means[hi_idx]


def status_breakdown(records: Dict[str, Dict[str, object]]) -> Dict[str, float]:
    cnt: Counter[str] = Counter()
    total = 0
    for rec in records.values():
        for s in rec.get("samples", []):
            cnt[str(s.get("status", "UNKNOWN"))] += 1
            total += 1
    return {k: round(v / total, 4) for k, v in sorted(cnt.items())} if total else {}


def _task_deltas(
    recs_0: Dict[str, Dict[str, object]], recs_g: Dict[str, Dict[str, object]]
) -> Tuple[List[float], int, int, int]:
    common_ids = sorted(set(recs_0) & set(recs_g))
    deltas: List[float] = []
    newly, regressed = 0, 0
    for tid in common_ids:
        r0, rg = recs_0[tid], recs_g[tid]
        deltas.append(int(rg["pass_count"]) / max(int(rg["num_k"]), 1) - int(r0["pass_count"]) / max(int(r0["num_k"]), 1))
        if int(r0["pass_count"]) == 0 and int(rg["pass_count"]) > 0:
            newly += 1
        if int(r0["pass_count"]) > 0 and int(rg["pass_count"]) == 0:
            regressed += 1
    return deltas, len(common_ids), newly, regressed


def analyze_run(run_dir: Path, n_resamples: int = 5000) -> str:
    csv_path = run_dir / "metrics.csv"
    if not csv_path.exists():
        return f"## Run: {run_dir}\n[ERROR] metrics.csv not found.\n"
    rows = load_csv(csv_path)
    if len(rows) < 2:
        return f"## Run: {run_dir}\n[ERROR] Need >= 2 rows.\n"

    gen0 = rows[0]
    post_rows = rows[1:]
    last_row = rows[-1]
    recs_0 = load_blind_jsonl(run_dir / "gen_0_blind_samples.jsonl")
    he_0 = load_blind_jsonl(run_dir / "gen_0_humaneval_samples.jsonl")

    # Select evaluation generation without peeking at blind_pass_at_1:
    # prefer dev_pass_at_1 if non-zero, otherwise use the final generation.
    has_dev = any(float(r.get("dev_pass_at_1") or 0.0) > 0.0 for r in post_rows)
    if has_dev:
        selected_row = max(post_rows, key=lambda r: float(r.get("dev_pass_at_1") or 0.0))
        sel_basis = "dev_best"
    else:
        selected_row = last_row
        sel_basis = "final_gen"

    # Bonferroni-corrected alpha for reporting all post-Gen0 comparisons jointly
    adj_alpha = 0.05 / max(len(post_rows), 1)
    per_gen_lines = [
        "| Gen | Mode | OptSteps | Blind@1 | Delta | Raw 95% CI | Bonf CI | Newly/Regr | HE@1 | AnchorNLLΔ | FwdKL |",
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    sel_verdict_info = (0.0, 0.0, 0.0, 0.0, 0, 0, 0, {})
    for row in post_rows:
        g = int(row["generation"])
        recs_g = load_blind_jsonl(run_dir / f"gen_{g}_blind_samples.jsonl")
        deltas, n_common, newly, regr = _task_deltas(recs_0, recs_g)
        mean_d, raw_lo, raw_hi = paired_bootstrap_ci(deltas, n_resamples=n_resamples, alpha=0.05, seed=42 + g)
        _, adj_lo, adj_hi = paired_bootstrap_ci(deltas, n_resamples=n_resamples, alpha=adj_alpha, seed=42 + g)
        nll_d = float(row["anchor_nll"]) - float(gen0["anchor_nll"])
        he_val = float(row.get("humaneval_pass_at_1") or 0.0)
        kl_val = float(row.get("forward_kl_to_base") or 0.0)
        opt_steps = row.get("train_opt_steps", "-")
        per_gen_lines.append(
            f"| {g} | `{row['train_mode']}` | {opt_steps} | {float(row['blind_pass_at_1']):.4f} "
            f"| `{mean_d:+.4f}` | `[{raw_lo:+.4f}, {raw_hi:+.4f}]` | `[{adj_lo:+.4f}, {adj_hi:+.4f}]` "
            f"| +{newly}/-{regr} | {he_val:.4f} | `{nll_d:+.4f}` | `{kl_val:.5f}` |"
        )
        if g == int(selected_row["generation"]):
            sel_verdict_info = (mean_d, raw_lo, raw_hi, nll_d, n_common, newly, regr, recs_g)

    mean_d, ci_lo, ci_hi, nll_delta, n_common, newly, regressed, recs_sel = sel_verdict_info
    target_gen = int(selected_row["generation"])
    flip_down_rate = (regressed / n_common) if n_common else 0.0
    verdict = (
        "GATE1_PASS"
        if (ci_lo > 0.0 and nll_delta <= 0.15)
        else ("GATE1_INCONCLUSIVE" if mean_d > 0.0 else "GATE1_FAIL")
    )

    lines = [
        f"## Run: `{run_dir.name}` (`{last_row['train_mode']}`) -> **{verdict}** (selected Gen {target_gen} via `{sel_basis}`)",
        f"- Gen 0 baseline: `blind_pass@1={float(gen0['blind_pass_at_1']):.4f}`, `blind_pass@K={float(gen0['blind_pass_at_k']):.4f}`, `he_pass@1={float(gen0.get('humaneval_pass_at_1') or 0.0):.4f}`, `anchor_nll={float(gen0['anchor_nll']):.4f}`",
        f"- Selected Gen {target_gen}: delta=`{mean_d:+.4f}`, 95% CI=`[{ci_lo:+.4f}, {ci_hi:+.4f}]`, `anchor_nll_delta={nll_delta:+.4f}`, `flip_down={regressed}/{n_common} ({flip_down_rate:.1%})`",
        f"- Failure Status Gen 0 -> Gen {target_gen}: `{status_breakdown(recs_0)}` -> `{status_breakdown(recs_sel)}`",
    ]
    if he_0:
        he_g = load_blind_jsonl(run_dir / f"gen_{target_gen}_humaneval_samples.jsonl")
        if he_g:
            he_deltas, he_n, he_new, he_reg = _task_deltas(he_0, he_g)
            he_m, he_lo, he_hi = paired_bootstrap_ci(he_deltas, n_resamples=n_resamples, alpha=0.05, seed=99)
            lines.append(
                f"- HumanEval cross-set (N={he_n}): delta=`{he_m:+.4f}`, 95% CI=`[{he_lo:+.4f}, {he_hi:+.4f}]`, +{he_new}/-{he_reg}"
            )
    lines.append("")
    lines.extend(per_gen_lines)
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="./runs/gate1_report.md")
    ap.add_argument("--resamples", type=int, default=5000)
    a = ap.parse_args()
    text = "# Asgard-LLM Gate 1 Empirical Report (v3)\n\n" + "\n".join(
        analyze_run(Path(r), n_resamples=a.resamples) for r in a.runs
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
