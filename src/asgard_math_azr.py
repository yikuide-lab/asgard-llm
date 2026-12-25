"""Asgard-LLM Cross-Domain Module: Verifiable Math-AZR Symbolic Oracle, Exact GSM8K Grader & Math CFT.

Extends Asgard-LLM Pillars 1-3 beyond Python coding into verifiable mathematical reasoning:
  1. Exact Deterministic Numerical Extractor & Grader (`extract_math_answer`, `math_answers_equal`):
     Extracts final answers from `#### <num>`, `\\boxed{<num>}`, or final numeric token with exact
     rational/floating-point normalization (ZERO LLM-as-a-judge).
  2. Symbolic Program-Aided Math-AZR Proposer (`MATH_AZR_TAXONOMY`, `build_math_azr_proposer_prompt`,
     `parse_math_azr_proposal`, `verify_math_azr_oracle_batch`):
     Host proposes a novel multi-step word/combinatorics/number-theory problem PLUS a deterministic
     Python `solve()` script. The isolated sandbox executes `solve()` 2/2 times to produce an exact
     ground-truth numerical answer (eliminating 1.5B mental-arithmetic errors), guarded against
     GSM8K-Test leakage via 5-gram containment.
  3. Math CFT & Host-Prefix Self-Rewrite (`build_math_cft_pairs`, `extract_math_prefix_hint`):
     Converts real wrong-answer math rollouts into structured error-diagnosis + verified-solution pairs.
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


MATH_AZR_TAXONOMY: Tuple[Dict[str, str], ...] = (
    {"cid": "math_rate", "topic": "multi-stage work rates, speed-distance-time, or pipe filling"},
    {"cid": "math_ratio", "topic": "chained ratios, proportional mixtures, and percentage markups/discounts"},
    {"cid": "math_budget", "topic": "multi-item shopping budgets, tiered pricing, taxes, and remainders"},
    {"cid": "math_seq", "topic": "arithmetic/geometric progressions, periodic cycles, and calendar counting"},
    {"cid": "math_comb", "topic": "finite combinatorics, handshakes, seating arrangements, and inclusion-exclusion"},
    {"cid": "math_numth", "topic": "divisibility, GCD/LCM scheduling, remainders, and digit-sum puzzles"},
    {"cid": "math_alg", "topic": "systems of 2-3 linear equations disguised as age or inventory word problems"},
    {"cid": "math_geom", "topic": "discrete area, perimeter, tiling, and 3D rectangular volume word problems"},
)

_FORBIDDEN_IMPORTS: Set[str] = {
    "os", "sys", "subprocess", "socket", "urllib", "random", "time", "pathlib", "io", "shutil", "ctypes",
}
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class MathTask:
    """Deterministic verifiable math reasoning task."""

    task_id: str
    prompt: str
    gold_answer: str
    gold_solution: str = ""
    source: str = "gsm8k"


@dataclass
class MathAZRProposal:
    """Self-proposed math problem verified via deterministic Python `solve()` execution."""

    proposal_id: str
    category_id: str
    problem: str
    solve_code: str
    oracle_answer: str
    prompt: str
    max_heldout_5gram: float = 0.0
    base_pass_rate: Optional[float] = None
    bucket: str = "UNSCORED"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_numeric_value(raw: str) -> Optional[float]:
    """Parse an integer, decimal, comma-formatted number, or simple fraction into a finite float."""
    s = raw.strip().replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    if not s:
        return None
    try:
        if "/" in s and s.count("/") == 1:
            val = float(Fraction(s))
        else:
            val = float(s)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def extract_math_answer(text: str) -> Optional[str]:
    """
    @brief Extract the canonical final numerical answer from a model math response.
    @param text [IN] Raw model completion (or GSM8K reference solution).
    @invariant Priority order: `#### <num>` -> last `\\boxed{<num>}` -> `Final Answer:` -> last number in text.
    """
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # 1. Explicit GSM8K `#### <answer>` delimiter
    m_hash = re.findall(r"####\s*([^\n]+)", cleaned)
    if m_hash:
        nums = _NUM_RE.findall(m_hash[-1])
        if nums:
            return nums[-1].replace(",", "")

    # 2. LaTeX `\boxed{...}`
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", cleaned)
    if m_box:
        nums = _NUM_RE.findall(m_box[-1])
        if nums:
            return nums[-1].replace(",", "")

    # 3. `Final Answer: ...` or `Answer: ...`
    m_ans = re.findall(r"(?i)(?:final\s+answer|the\s+answer\s+is)\s*[:=]?\s*([^\n]+)", cleaned)
    if m_ans:
        nums = _NUM_RE.findall(m_ans[-1])
        if nums:
            return nums[-1].replace(",", "")

    # 4. Fallback: last numeric literal in response
    all_nums = _NUM_RE.findall(cleaned)
    if all_nums:
        return all_nums[-1].replace(",", "")
    return None


def math_answers_equal(pred: Optional[str], gold: Optional[str], tol: float = 1e-4) -> bool:
    """
    @brief Compare extracted numerical answer against ground truth with exact integer / tolerance float match.
    @invariant Pure deterministic numerical equivalence; rejects NaN/Inf/None.
    """
    if pred is None or gold is None:
        return False
    vp = _parse_numeric_value(pred)
    vg = _parse_numeric_value(gold)
    if vp is None or vg is None:
        return False
    return abs(vp - vg) <= max(tol, 1e-6 * max(abs(vg), 1.0))


def format_math_prompt(question: str) -> str:
    """Uniform zero-shot math prompt matching GSM8K evaluation format."""
    return (
        "Solve the following math problem step by step. "
        "Show clear intermediate calculations and end your final line strictly with `#### <number>`.\n\n"
        f"Problem: {question.strip()}"
    )


def build_math_azr_proposer_prompt(category: Dict[str, str], rng: random.Random) -> str:
    """
    @brief Build a zero-external-data Math-AZR proposer prompt outputting (PROBLEM, PYTHON_SOLVE).
    @invariant Ground-truth numerical answer is computed strictly by sandbox execution of `solve()`, never mental math.
    """
    steps = rng.choice(["3 to 5 arithmetic/algebraic steps", "4 to 6 multi-stage reasoning steps"])
    return (
        "Invent ONE brand-new, self-contained, unambiguous math word problem.\n"
        f"- Topic: {category['topic']}\n"
        f"- Complexity: requires {steps}, with a single exact integer (or clean finite decimal) final answer.\n"
        "Strict rules:\n"
        "1. In PROBLEM:, write the self-contained word problem (do NOT include the answer in PROBLEM).\n"
        "2. In CODE:, write a pure deterministic Python function `def solve():` using only basic math/fractions "
        "that computes and returns the exact final numerical answer (int or float). Never use random/os/sys/I/O.\n\n"
        "Reply strictly using these headers:\n"
        "PROBLEM:\n<clear word problem>\n\n"
        "CODE:\n```python\ndef solve():\n    ...\n    return answer\n```\n"
    )


def parse_math_azr_proposal(raw_text: str) -> Optional[Tuple[str, str]]:
    """Parse (problem, solve_code) from a raw Math-AZR proposer response."""
    if not raw_text or len(raw_text.strip()) < 40:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    m_code = re.search(r"(?i)(?:^|\n)\s*CODE\s*:", cleaned)
    if m_code is None:
        blocks = _CODE_BLOCK_RE.findall(cleaned)
        if not blocks:
            return None
        first_fence = cleaned.find("```")
        prob = re.sub(r"(?i)^\s*PROBLEM\s*:\s*", "", cleaned[:first_fence]).strip()
        code = blocks[-1].strip()
    else:
        prob = re.sub(r"(?i)^.*?PROBLEM\s*:\s*", "", cleaned[: m_code.start()], count=1, flags=re.DOTALL).strip()
        c_sec = cleaned[m_code.end() :].strip()
        blocks = _CODE_BLOCK_RE.findall(c_sec)
        code = blocks[0].strip() if blocks else c_sec.strip("` \n")
    if len(prob) < 35 or len(prob) > 1200 or "def solve(" not in code:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] in _FORBIDDEN_IMPORTS for a in node.names):
                return None
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _FORBIDDEN_IMPORTS:
                return None
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"open", "eval", "exec", "input", "__import__"}:
                return None
    return prob, code


_MATH_ORACLE_RUNNER = r"""
import json, math, sys
payload = json.load(open(sys.argv[1], "r", encoding="utf-8"))
ns = {}
exec(payload["code"], ns)
fn = ns["solve"]
v1 = fn()
v2 = fn()
if isinstance(v1, bool) or not isinstance(v1, (int, float)) or not math.isfinite(float(v1)):
    sys.exit(2)
if v1 != v2:
    sys.exit(3)
if abs(float(v1)) > 1e9:
    sys.exit(4)
val_f = float(v1)
ans = str(int(round(val_f))) if abs(val_f - round(val_f)) < 1e-9 else f"{val_f:.4f}".rstrip("0").rstrip(".")
print(json.dumps({"ok": True, "answer": ans}))
"""


def _run_math_oracle_one(code: str, timeout_sec: float = 2.0) -> Optional[str]:
    """Execute `solve()` twice inside an isolated subprocess and return exact canonical answer string."""
    with tempfile.TemporaryDirectory(prefix="math_azr_") as tmpdir:
        in_p = os.path.join(tmpdir, "req.json")
        sc_p = os.path.join(tmpdir, "run.py")
        with open(in_p, "w", encoding="utf-8") as f:
            json.dump({"code": code}, f)
        with open(sc_p, "w", encoding="utf-8") as f:
            f.write(_MATH_ORACLE_RUNNER)
        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", sc_p, in_p],
                cwd=tmpdir, env=clean_env, capture_output=True, text=True, timeout=timeout_sec,
            )
            if proc.returncode != 0:
                return None
            return str(json.loads(proc.stdout.strip().splitlines()[-1])["answer"])
        except Exception:
            return None


def verify_math_azr_oracle_batch(
    codes: Sequence[str],
    timeout_sec: float = 2.0,
    workers: int = 4,
) -> List[Optional[str]]:
    """Parallel sandbox verification for Math-AZR `solve()` scripts."""
    if workers <= 1 or len(codes) <= 1:
        return [_run_math_oracle_one(c, timeout_sec) for c in codes]
    with ThreadPoolExecutor(max_workers=min(workers, len(codes))) as ex:
        return list(ex.map(lambda c: _run_math_oracle_one(c, timeout_sec), codes))


class MathAntiContaminationGuard:
    """5-gram prompt contamination guard indexed strictly on held-out GSM8K-Test (REJECTION-ONLY)."""

    def __init__(self, heldout_questions: Sequence[str], max_5gram: float = 0.25, max_intra_4gram: float = 0.55):
        self.max_5gram = max_5gram
        self.max_intra_4gram = max_intra_4gram
        self._heldout_5: List[Set[Tuple[str, ...]]] = [self._ngrams(q, 5) for q in heldout_questions]
        self._seen_4: List[Set[Tuple[str, ...]]] = []

    @staticmethod
    def _ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
        toks = _WORD_RE.findall(text.lower())
        if len(toks) < n:
            return {tuple(toks)} if toks else set()
        return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}

    def check_and_register(self, problem: str) -> Tuple[bool, str, float]:
        p5 = self._ngrams(problem, 5)
        max_ov = 0.0
        for h5 in self._heldout_5:
            if not p5 or not h5:
                continue
            ov = max(len(p5 & h5) / len(p5), len(p5 & h5) / len(h5))
            if ov > max_ov:
                max_ov = ov
            if ov > self.max_5gram:
                return False, f"HELDOUT_MATH_5GRAM:{ov:.3f}", ov
        p4 = self._ngrams(problem, 4)
        for prev4 in self._seen_4:
            if p4 and prev4:
                j = len(p4 & prev4) / float(len(p4 | prev4))
                if j >= self.max_intra_4gram:
                    return False, f"INTRA_MATH_DUP:{j:.3f}", max_ov
        self._seen_4.append(p4)
        return True, "CLEAN", round(max_ov, 4)


def build_math_cft_pairs(
    eval_records: Sequence[Dict[str, Any]],
    prompt_by_tid: Dict[str, str],
    verified_solution_by_tid: Dict[str, str],
    gold_ans_by_tid: Dict[str, str],
    max_per_task: int = 1,
) -> List[Tuple[str, str]]:
    """Convert real wrong-answer math rollouts into structured error-diagnosis + verified-solution CFT pairs."""
    pairs: List[Tuple[str, str]] = []
    for rec in eval_records:
        tid = str(rec["task_id"])
        if tid not in prompt_by_tid or tid not in verified_solution_by_tid:
            continue
        cnt = 0
        for s in rec["samples"]:
            if s["passed"] or cnt >= max_per_task:
                continue
            wrong_pred = s.get("pred") or "unparseable"
            wrong_snip = str(s.get("raw", "")).strip()[:450]
            cft_prompt = (
                f"{prompt_by_tid[tid]}\n\n"
                f"A previous attempt arrived at `{wrong_pred}`, which is incorrect:\n"
                f"{wrong_snip}\n\n"
                "Identify the calculation or reasoning mistake concisely, then provide the corrected step-by-step "
                "solution ending with `#### <number>`."
            )
            cft_resp = (
                f"Error Diagnosis: The previous derivation produced `{wrong_pred}` instead of `{gold_ans_by_tid[tid]}` "
                "due to an arithmetic or problem-setup mistake.\n\n"
                f"Corrected Solution:\n{verified_solution_by_tid[tid].strip()}"
            )
            pairs.append((cft_prompt, cft_resp))
            cnt += 1
    return pairs


def _self_test() -> None:
    assert extract_math_answer("Step 1: 3*4=12.\n#### 12") == "12"
    assert extract_math_answer("Therefore the answer is \\boxed{42.5}.") == "42.5"
    assert math_answers_equal("1,200", "1200.0")
    assert not math_answers_equal("12", "13")

    raw = (
        "PROBLEM:\nA tank fills at 6 liters/min and leaks at 2 liters/min. "
        "How many minutes does it take to fill a 100-liter tank?\n\n"
        "CODE:\n```python\ndef solve():\n    net = 6 - 2\n    return 100 // net\n```\n"
    )
    parsed = parse_math_azr_proposal(raw)
    assert parsed is not None
    ans_list = verify_math_azr_oracle_batch([parsed[1]])
    assert ans_list == ["25"], f"Expected ['25'], got {ans_list}"

    guard = MathAntiContaminationGuard(["Janet's ducks lay 16 eggs per day. She eats three for breakfast."])
    ok1, _, ov1 = guard.check_and_register(parsed[0])
    assert ok1 and ov1 == 0.0
    ok2, r2, _ = guard.check_and_register("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning.")
    assert not ok2 and "HELDOUT_MATH_5GRAM" in r2
    print(f"[Gate CD-0 PASS] Math-AZR symbolic oracle & grader self-check passed (oracle_ans={ans_list[0]})")


if __name__ == "__main__":
    _self_test()
