"""Asgard-LLM Gate 2F Module: Zero-Data Symbolic Logic-AZR, Exact BBH Grader & B1-ZeroLag Prototype Router.

Extends Asgard-LLM to a THIRD orthogonal verifiable cognitive domain (Formal Logic & State-Tracking)
with 100% zero external logic training data, plus resolves Gate 2D's B1 outcome-lag boundary via
token-0 hidden-state prototype epigenetic routing:
  1. Exact Deterministic BBH Formal-Logic Extractor & Grader (`extract_logic_answer`, `logic_answers_equal`):
     Supports `boolean` (`True`/`False`), `yesno` (`Yes`/`No`), and `mcq5` (`(A)`..`(E)`) schemas
     strictly with deterministic regex/canonical normalization (ZERO LLM-as-a-judge).
  2. Zero-External-Data Symbolic Logic-AZR (`LOGIC_AZR_TAXONOMY`, `build_logic_azr_proposer_prompt`,
     `parse_logic_azr_proposal`, `verify_logic_azr_oracle_batch`, `LogicAntiContaminationGuard`):
     Host synthesizes novel formal-logic / state-tracking puzzles + Python `def solve()` scripts.
     An isolated subprocess executes `solve()` twice (`2/2` determinism) to compute exact ground truth.
  3. Logic-CFT Builder (`build_logic_cft_pairs`):
     Converts real wrong-answer Logic-AZR rollouts into critique-and-repair training pairs.
  4. Zero-Lag Epigenetic Prototype Router (`B1ZeroLagPrototypeRouter`):
     Uses frozen-base prompt representations calibrated strictly on training/anchor pools to classify
     incoming prompts at token 0 (0-step lag!) and activate the matching specialist or `__base_core__`.
"""

from __future__ import annotations

import ast
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


LOGIC_AZR_TAXONOMY: Tuple[Dict[str, str], ...] = (
    {
        "cid": "logic_bool",
        "schema": "boolean",
        "allowed": "True or False",
        "topic": "nested boolean logic expression using True, False, not, and, or with parentheses (4-7 operators)",
        "example_problem": "Evaluate the boolean expression: not ( True and ( False or not False ) ) or False",
        "example_solve": (
            "def solve():\n"
            "    val = (not (True and (False or (not False)))) or False\n"
            "    return 'True' if val else 'False'"
        ),
    },
    {
        "cid": "logic_truth_liar",
        "schema": "yesno",
        "allowed": "Yes or No",
        "topic": "5-person chain of truth-tellers and liars asking whether the final person tells the truth",
        "example_problem": (
            "Question: Mia lies. Noah says Mia tells the truth. Owen says Noah lies. "
            "Priya says Owen tells the truth. Quinn says Priya lies. Does Quinn tell the truth?"
        ),
        "example_solve": (
            "def solve():\n"
            "    mia = False\n"
            "    noah = mia\n"
            "    owen = not noah\n"
            "    priya = owen\n"
            "    quinn = not priya\n"
            "    return 'Yes' if quinn else 'No'"
        ),
    },
    {
        "cid": "logic_navigate",
        "schema": "yesno",
        "allowed": "Yes or No",
        "topic": (
            "2D step-and-turn navigation sequence (always facing forward OR turning left/right/around) "
            "asking whether the walker returns to the exact starting point (0, 0)"
        ),
        "example_problem": (
            "If you follow these instructions, do you return to the starting point? "
            "Take 3 steps forward. Turn right. Take 2 steps forward. Turn right. "
            "Take 3 steps forward. Turn right. Take 2 steps forward.\nOptions:\n- Yes\n- No"
        ),
        "example_solve": (
            "def solve():\n"
            "    x, y, dx, dy = 0, 0, 0, 1\n"
            "    for cmd in [('F',3),('R',0),('F',2),('R',0),('F',3),('R',0),('F',2)]:\n"
            "        if cmd[0]=='F': x += dx*cmd[1]; y += dy*cmd[1]\n"
            "        elif cmd[0]=='R': dx, dy = dy, -dx\n"
            "    return 'Yes' if (x == 0 and y == 0) else 'No'"
        ),
    },
    {
        "cid": "logic_swap_track",
        "schema": "mcq5",
        "allowed": "(A), (B), (C), (D), or (E)",
        "topic": (
            "5 people holding 5 distinct items/partners who perform 4-6 pairwise swaps in order, "
            "asking what one specific person ends up with among Options (A)-(E)"
        ),
        "example_problem": (
            "Five friends (Ana, Ben, Cleo, Dan, Eva) each start with a colored card: "
            "Ana has Red, Ben has Blue, Cleo has Green, Dan has Gold, Eva has Pink. "
            "First, Ana and Cleo swap cards. Next, Cleo and Eva swap cards. "
            "Then, Ben and Dan swap cards. Finally, Ana and Dan swap cards. "
            "At the end, Ana has:\nOptions:\n(A) Red\n(B) Blue\n(C) Green\n(D) Gold\n(E) Pink"
        ),
        "example_solve": (
            "def solve():\n"
            "    cards = {'Ana':'Red','Ben':'Blue','Cleo':'Green','Dan':'Gold','Eva':'Pink'}\n"
            "    for a, b in [('Ana','Cleo'),('Cleo','Eva'),('Ben','Dan'),('Ana','Dan')]:\n"
            "        cards[a], cards[b] = cards[b], cards[a]\n"
            "    opts = {'Red':'(A)','Blue':'(B)','Green':'(C)','Gold':'(D)','Pink':'(E)'}\n"
            "    return opts[cards['Ana']]"
        ),
    },
)

_FORBIDDEN_IMPORTS: Set[str] = {
    "os", "sys", "subprocess", "socket", "urllib", "random", "time", "pathlib", "io", "shutil", "ctypes",
}
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+")

SCHEMA_ALLOWED: Dict[str, Set[str]] = {
    "boolean": {"True", "False"},
    "yesno": {"Yes", "No"},
    "mcq5": {"(A)", "(B)", "(C)", "(D)", "(E)"},
}


@dataclass
class LogicTask:
    """Deterministic verifiable formal-logic / state-tracking task."""

    task_id: str
    subtask: str
    schema: str
    prompt: str
    gold_answer: str
    source: str = "bbh"


@dataclass
class LogicAZRProposal:
    """Zero-external-data self-proposed logic task verified via 2/2 Python `solve()` execution."""

    proposal_id: str
    category_id: str
    schema: str
    problem: str
    solve_code: str
    oracle_answer: str
    prompt: str
    max_heldout_5gram: float = 0.0
    base_pass_rate: Optional[float] = None
    bucket: str = "UNSCORED"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_logic_token(raw: str, schema: str) -> Optional[str]:
    """
    @brief Canonicalize a raw answer token strictly into the target BBH schema.
    @param raw [IN] Candidate answer substring.
    @param schema [IN] One of 'boolean', 'yesno', or 'mcq5'.
    @invariant Returns exact canonical string in SCHEMA_ALLOWED[schema] or None.
    """
    if not raw:
        return None
    s = raw.strip().strip("*`\"'.,;:! ")
    low = s.lower()
    if schema == "boolean":
        m = re.findall(r"\b(true|false)\b", low)
        if m:
            return "True" if m[-1] == "true" else "False"
        return None
    if schema == "yesno":
        m = re.findall(r"\b(yes|no)\b", low)
        if m:
            return "Yes" if m[-1] == "yes" else "No"
        return None
    if schema == "mcq5":
        m_paren = re.findall(r"\(([A-Ea-e])\)", s)
        if m_paren:
            return f"({m_paren[-1].upper()})"
        m_opt = re.findall(r"(?i)(?:option|choice|answer)?\s*\b([A-E])\b", s)
        if m_opt:
            return f"({m_opt[-1].upper()})"
        return None
    return None


def extract_logic_answer(text: str, schema: str) -> Optional[str]:
    """
    @brief Extract canonical formal-logic answer from a model completion without LLM-as-a-judge.
    @param text [IN] Raw model output text.
    @param schema [IN] Target schema ('boolean', 'yesno', 'mcq5').
    @invariant Priority: `#### <ans>` -> `\\boxed{<ans>}` -> `Final Answer:` -> last valid schema token.
    """
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    for pat in (
        r"####\s*([^\n]+)",
        r"\\boxed\{([^{}]+)\}",
        r"(?i)(?:final\s+answer|the\s+answer\s+is|answer)\s*[:=]?\s*([^\n]+)",
    ):
        matches = re.findall(pat, cleaned)
        for cand in reversed(matches):
            norm = normalize_logic_token(cand, schema)
            if norm is not None:
                return norm

    # Fallback: scan last 4 non-empty lines for an explicit canonical token
    tail = "\n".join([ln for ln in cleaned.splitlines() if ln.strip()][-4:])
    return normalize_logic_token(tail, schema)


def logic_answers_equal(pred: Optional[str], gold: Optional[str], schema: str) -> bool:
    """
    @brief Exact deterministic comparison of predicted vs gold formal-logic answers.
    @invariant Normalizes both arguments under `schema`; rejects None/invalid values.
    """
    np_ = normalize_logic_token(pred or "", schema)
    ng_ = normalize_logic_token(gold or "", schema)
    return (np_ is not None) and (ng_ is not None) and (np_ == ng_)


def format_logic_prompt(question: str, schema: str) -> str:
    """
    @brief Uniform zero-shot prompt for formal-logic / state-tracking tasks.
    @param question [IN] Problem statement text.
    @param schema [IN] Canonical answer format ('boolean', 'yesno', 'mcq5').
    @invariant Explicitly states the exact canonical `#### <answer>` delimiter required.
    """
    fmt_hint = {
        "boolean": "`#### True` or `#### False`",
        "yesno": "`#### Yes` or `#### No`",
        "mcq5": "`#### (A)`, `#### (B)`, `#### (C)`, `#### (D)`, or `#### (E)`",
    }[schema]
    return (
        "Solve the following formal logic / state-tracking problem carefully step by step. "
        f"Track every intermediate state explicitly and end your final line strictly with {fmt_hint}.\n\n"
        f"{question.strip()}"
    )


def build_logic_azr_proposer_prompt(category: Dict[str, str], rng: random.Random) -> str:
    """
    @brief Build a zero-external-data Logic-AZR proposer prompt outputting (PROBLEM, PYTHON_SOLVE).
    @param category [IN] Entry from LOGIC_AZR_TAXONOMY.
    @param rng [IN] Seeded RNG for controlled difficulty/novelty variety.
    @invariant Uses only abstract structural template; zero BBH data is ever exposed.
    """
    diff = rng.choice(["medium (4-5 steps)", "challenging (5-6 steps)", "tricky edge-case (5-7 steps)"])
    seed_tag = rng.randint(1000, 9999)
    return (
        "You are an expert formal-logic puzzle designer creating a self-contained, 100% deterministic puzzle "
        "with an exact Python `solve()` verifier.\n"
        f"Category: {category['topic']}\n"
        f"Difficulty: {diff} | Novelty Seed: {seed_tag}\n"
        f"Required canonical answer returned by `solve()`: exactly one of {category['allowed']}.\n\n"
        "Requirements:\n"
        "1. Write ONE completely novel, unambiguous logic/state-tracking problem with fresh names/values/steps.\n"
        "2. Write a clean Python function `def solve():` using only pure Python (no imports, no randomness) "
        f"that simulates the exact problem and returns a string strictly in {{{category['allowed']}}}.\n"
        "3. Every step in `solve()` MUST match the wording in PROBLEM 100% faithfully.\n\n"
        "Format reference:\n"
        f"PROBLEM:\n{category['example_problem']}\n\n"
        f"PYTHON_SOLVE:\n```python\n{category['example_solve']}\n```\n\n"
        "Now output your NEW, ORIGINAL puzzle strictly in the format:\n"
        "PROBLEM:\n<new problem>\n\n"
        "PYTHON_SOLVE:\n```python\ndef solve():\n    ...\n    return ...\n```"
    )


def parse_logic_azr_proposal(
    raw_text: str,
    category_id: str,
    schema: str,
    proposal_id: str,
) -> Tuple[Optional[LogicAZRProposal], str]:
    """
    @brief Parse and statically audit a raw Logic-AZR proposal for AST safety and structure.
    @param raw_text [IN] Raw proposer generation.
    @param category_id [IN] Category identifier from LOGIC_AZR_TAXONOMY.
    @param schema [IN] Target canonical answer schema.
    @param proposal_id [IN] Unique proposal ID.
    @invariant Rejects unsafe imports, missing `def solve()`, or degenerate short prompts before execution.
    """
    if not raw_text:
        return None, "EMPTY"
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    m_prob = re.search(r"PROBLEM\s*:\s*(.*?)(?:PYTHON_SOLVE\s*:|```python|```py|```)", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if not m_prob:
        return None, "NO_PROBLEM_SECTION"
    problem = m_prob.group(1).strip()
    if len(problem) < 35 or len(problem) > 1500:
        return None, "BAD_PROBLEM_LEN"
    if schema == "mcq5" and ("(A)" not in problem or "(E)" not in problem):
        return None, "MISSING_MCQ5_OPTIONS"

    code_blocks = _CODE_BLOCK_RE.findall(cleaned)
    if not code_blocks:
        return None, "NO_CODE_BLOCK"
    solve_code = code_blocks[-1].strip()
    if len(solve_code) < 25 or len(solve_code) > 2500:
        return None, "BAD_CODE_LEN"

    try:
        tree = ast.parse(solve_code)
    except SyntaxError:
        return None, "CODE_SYNTAX_ERROR"

    has_solve = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "solve":
            has_solve = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                    return None, "FORBIDDEN_IMPORT"
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in _FORBIDDEN_IMPORTS:
                return None, "FORBIDDEN_IMPORT"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"open", "eval", "exec", "__import__", "input"}:
                return None, "FORBIDDEN_CALL"
    if not has_solve:
        return None, "NO_SOLVE_FN"

    prop = LogicAZRProposal(
        proposal_id=proposal_id,
        category_id=category_id,
        schema=schema,
        problem=problem,
        solve_code=solve_code,
        oracle_answer="",
        prompt=format_logic_prompt(problem, schema),
    )
    return prop, "PARSED"


def _exec_logic_solve_once(solve_code: str, schema: str, timeout_sec: float = 2.0) -> Tuple[bool, str]:
    """Run `solve()` twice inside an isolated subprocess and verify deterministic canonical output."""
    harness = (
        f"{solve_code}\n\n"
        "import json\n"
        "a1 = str(solve()).strip()\n"
        "a2 = str(solve()).strip()\n"
        "assert a1 == a2, 'NON_DETERMINISTIC'\n"
        "print(json.dumps({'ans': a1}))\n"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(harness)
            tmp_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            return False, "EXEC_ERR"
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return False, "NO_OUT"
        raw_ans = str(json.loads(lines[-1])["ans"])
        norm = normalize_logic_token(raw_ans, schema)
        if norm is None or norm not in SCHEMA_ALLOWED[schema]:
            return False, f"INVALID_SCHEMA_ANS:{raw_ans}"
        return True, norm
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception:
        return False, "HARNESS_ERR"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class LogicAntiContaminationGuard:
    """5-gram token containment guard ensuring zero overlap with untouched BBH-Logic-Blind tasks."""

    def __init__(self, heldout_texts: Sequence[str], max_5gram: float = 0.30):
        self.max_5gram = float(max_5gram)
        self.heldout_sets: List[Set[Tuple[str, ...]]] = [self._ngrams(t, 5) for t in heldout_texts]
        self.heldout_sets = [s for s in self.heldout_sets if s]

    @staticmethod
    def _ngrams(text: str, n: int = 5) -> Set[Tuple[str, ...]]:
        toks = _WORD_RE.findall((text or "").lower())
        if len(toks) < n:
            return set()
        return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}

    def check(self, candidate_problem: str) -> Tuple[bool, float]:
        """
        @brief Verify candidate problem has < `max_5gram` overlap with every held-out blind task.
        @param candidate_problem [IN] Proposed problem statement text.
        @invariant Returns (is_clean, max_containment_ratio).
        """
        cand = self._ngrams(candidate_problem, 5)
        if not cand or not self.heldout_sets:
            return True, 0.0
        best = 0.0
        inv_len = 1.0 / float(len(cand))
        for hs in self.heldout_sets:
            ov = len(cand & hs) * inv_len
            if ov > best:
                best = ov
                if best >= self.max_5gram:
                    return False, round(best, 4)
        return True, round(best, 4)


def verify_logic_azr_oracle_batch(
    proposals: Sequence[LogicAZRProposal],
    guard: Optional[LogicAntiContaminationGuard] = None,
    max_workers: int = 4,
    timeout_sec: float = 2.0,
) -> Tuple[List[LogicAZRProposal], Dict[str, int]]:
    """
    @brief Execute 2/2 sandbox oracle verification, anti-contamination, and deduplication on Logic-AZR proposals.
    @param proposals [IN] Statically parsed LogicAZRProposal list.
    @param guard [IN] Optional LogicAntiContaminationGuard built from untouched BBH-Logic-Blind.
    @invariant Zero unverified, duplicate, or held-out-overlapping tasks survive.
    """
    stats = {"input": len(proposals), "oracle_pass": 0, "oracle_fail": 0, "contam_blocked": 0, "dup_blocked": 0}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_exec_logic_solve_once, p.solve_code, p.schema, timeout_sec) for p in proposals]
        exec_res = [f.result() for f in futs]

    verified: List[LogicAZRProposal] = []
    seen_fp: Set[str] = set()
    for prop, (ok, ans) in zip(proposals, exec_res):
        if not ok:
            stats["oracle_fail"] += 1
            continue
        stats["oracle_pass"] += 1
        fp = " ".join(_WORD_RE.findall(prop.problem.lower())[:28])
        if fp in seen_fp:
            stats["dup_blocked"] += 1
            continue
        if guard is not None:
            clean, max_ov = guard.check(prop.problem)
            prop.max_heldout_5gram = max_ov
            if not clean:
                stats["contam_blocked"] += 1
                continue
        seen_fp.add(fp)
        prop.oracle_answer = ans
        verified.append(prop)
    return verified, stats


def build_logic_cft_pairs(
    tasks: Sequence[LogicTask],
    rollout_records: Sequence[Dict[str, Any]],
    max_pairs: int = 180,
    seed: int = 2026,
) -> List[Dict[str, str]]:
    """
    @brief Build Logic Critique-and-Repair (Logic-CFT) pairs from real wrong-answer rollouts.
    @param tasks [IN] Verified LogicTask list (AZR-generated only; zero blind tasks).
    @param rollout_records [IN] Evaluation records containing `samples` (`raw`, `pred`, `passed`).
    @invariant Strictly pairs a genuine wrong attempt with a verified correct solution on the same task.
    """
    tmap = {t.task_id: t for t in tasks}
    pairs: List[Dict[str, str]] = []
    for rec in rollout_records:
        t = tmap.get(rec["task_id"])
        if t is None:
            continue
        passed = [s["raw"] for s in rec.get("samples", []) if s.get("passed")]
        failed = [s for s in rec.get("samples", []) if not s.get("passed")]
        if not passed or not failed:
            continue
        wrong = failed[0]
        good = min(passed, key=len)
        w_pred = wrong.get("pred") or "unparsed"
        crit_prompt = (
            "Review the following formal-logic problem and flawed student attempt. "
            "Pinpoint the state-tracking or boolean evaluation error and provide the corrected step-by-step "
            "reasoning ending with `#### <answer>`.\n\n"
            f"Problem:\n{t.prompt}\n\n"
            f"Flawed Attempt (produced `{w_pred}` instead of correct state):\n{wrong['raw'][:550]}"
        )
        crit_resp = (
            f"Error Diagnosis: The attempt reached `{w_pred}` due to a logic/state-tracking error. "
            f"Re-evaluating every step cleanly:\n\n{good}"
        )
        pairs.append({"task_id": t.task_id, "prompt": crit_prompt, "response": crit_resp, "source": "logic_cft"})

    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:max_pairs]


class B1ZeroLagPrototypeRouter:
    """
    @brief Zero-lag token-0 epigenetic prototype router over frozen-base prompt embeddings.
    @invariant Calibrated strictly on training/anchor prompts (zero blind data); routes uncertain or
               anchor-like queries immediately to `__base_core__` dormancy (0-step switching lag).
    """

    def __init__(self, margin_threshold: float = 0.02):
        self.margin_threshold = float(margin_threshold)
        self.centroids: Dict[str, np.ndarray] = {}
        self.domain_names: List[str] = []

    @staticmethod
    def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)

    def fit(self, domain_embeddings: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        @brief Fit L2-normalized domain centroids (requires 'anchor' plus specialist domains).
        @param domain_embeddings [IN] Mapping `{domain_name: array[N, d]}` from frozen base hidden states.
        @invariant Computes pairwise off-diagonal centroid cosines to verify geometric separability.
        """
        self.centroids = {}
        for dom, mat in domain_embeddings.items():
            arr = np.asarray(mat, dtype=np.float64)
            assert arr.ndim == 2 and arr.shape[0] >= 1, f"Empty embedding matrix for {dom}"
            normed = self._l2_normalize(arr)
            c = normed.mean(axis=0)
            self.centroids[dom] = c / max(float(np.linalg.norm(c)), 1e-12)
        self.domain_names = sorted(self.centroids.keys())

        c_mat = np.stack([self.centroids[d] for d in self.domain_names], axis=0)
        gram = c_mat @ c_mat.T
        off = [float(gram[i, j]) for i in range(len(self.domain_names)) for j in range(len(self.domain_names)) if i != j]
        return {
            "num_domains": len(self.domain_names),
            "max_inter_centroid_cos": round(max(off), 4) if off else 0.0,
            "mean_inter_centroid_cos": round(float(np.mean(off)), 4) if off else 0.0,
        }

    def route_batch(
        self,
        embeddings: np.ndarray,
        anchor_domain: str = "anchor",
    ) -> Tuple[List[str], List[float]]:
        """
        @brief Route a batch of prompt embeddings at token 0 with 0-step lag.
        @param embeddings [IN] Array `[B, d]` of frozen-base prompt hidden representations.
        @param anchor_domain [IN] Domain key mapped to `__base_core__` safe dormancy.
        @invariant Falls back to `__base_core__` whenever `anchor_domain` wins or top-1/top-2 margin < threshold.
        """
        normed = self._l2_normalize(np.asarray(embeddings, dtype=np.float64))
        c_mat = np.stack([self.centroids[d] for d in self.domain_names], axis=0)
        sims = normed @ c_mat.T  # [B, D]
        decisions: List[str] = []
        margins: List[float] = []
        for row in sims:
            order = np.argsort(row)[::-1]
            top_dom = self.domain_names[int(order[0])]
            margin = float(row[order[0]] - row[order[1]]) if len(order) > 1 else 1.0
            margins.append(margin)
            if top_dom == anchor_domain or margin < self.margin_threshold:
                decisions.append("__base_core__")
            else:
                decisions.append(top_dom)
        return decisions, margins


def _self_test() -> None:
    """Run Gate 2F-0 deterministic local audit (Logic-AZR oracle, BBH grader, anti-contam, B1-ZeroLag)."""
    # 1. Exact BBH answer extractor across all 3 schemas
    assert extract_logic_answer("Step 1...\n#### False", "boolean") == "False"
    assert extract_logic_answer("Thus \\boxed{True}", "boolean") == "True"
    assert extract_logic_answer("Final Answer: No.", "yesno") == "No"
    assert extract_logic_answer("At the end Alice has (C)\n#### C", "mcq5") == "(C)"
    assert logic_answers_equal("c", "(C)", "mcq5")
    assert not logic_answers_equal("True", "False", "boolean")

    # 2. Verify all 4 Logic-AZR taxonomy templates execute 2/2 deterministically in sandbox
    guard = LogicAntiContaminationGuard(
        ["Question: Sherrie tells the truth. Vernell says Sherrie tells the truth. Alexis says Vernell lies."],
        max_5gram=0.30,
    )
    props: List[LogicAZRProposal] = []
    for idx, cat in enumerate(LOGIC_AZR_TAXONOMY):
        raw = f"PROBLEM:\n{cat['example_problem']}\n\nPYTHON_SOLVE:\n```python\n{cat['example_solve']}\n```"
        p, st = parse_logic_azr_proposal(raw, cat["cid"], cat["schema"], f"ltest_{idx}")
        assert p is not None and st == "PARSED", f"Failed parse on {cat['cid']}: {st}"
        props.append(p)
    verified, vstats = verify_logic_azr_oracle_batch(props, guard=guard, max_workers=2)
    assert len(verified) == 4 and vstats["oracle_pass"] == 4, f"Expected 4/4 verified: {vstats}"
    ans_map = {p.category_id: p.oracle_answer for p in verified}
    assert ans_map == {
        "logic_bool": "False",
        "logic_truth_liar": "No",
        "logic_navigate": "Yes",
        "logic_swap_track": "(B)",
    }, f"Unexpected oracle answers: {ans_map}"

    # 3. Anti-contamination guard blocks copied held-out text
    clean_bad, ov_bad = guard.check(
        "Question: Sherrie tells the truth. Vernell says Sherrie tells the truth. Alexis says Vernell lies."
    )
    assert not clean_bad and ov_bad >= 0.9, f"Contam guard missed duplicate: {ov_bad}"

    # 4. Logic-CFT builder
    ltasks = [LogicTask("t0", "bool", "boolean", verified[0].prompt, "False", "logic_azr")]
    lrecs = [{
        "task_id": "t0",
        "samples": [
            {"raw": "I think it is True.\n#### True", "pred": "True", "passed": False},
            {"raw": "not(True and True) is False.\n#### False", "pred": "False", "passed": True},
        ],
    }]
    cft = build_logic_cft_pairs(ltasks, lrecs)
    assert len(cft) == 1 and "#### False" in cft[0]["response"]

    # 5. B1ZeroLagPrototypeRouter 0-step routing & anchor dormancy
    rng = np.random.default_rng(42)
    d = 32
    centers = {
        "code": np.eye(d)[0],
        "math": np.eye(d)[1],
        "logic": np.eye(d)[2],
        "anchor": np.eye(d)[3],
    }
    train_embs = {k: c + 0.08 * rng.standard_normal((16, d)) for k, c in centers.items()}
    router = B1ZeroLagPrototypeRouter(margin_threshold=0.05)
    fit_info = router.fit(train_embs)
    test_embs = np.stack([centers["code"], centers["math"], centers["logic"], centers["anchor"]], axis=0)
    decs, _m = router.route_batch(test_embs, anchor_domain="anchor")
    assert decs == ["code", "math", "logic", "__base_core__"], f"Unexpected routing: {decs}"

    print(
        f"[Gate 2F-0 PASS] Logic-AZR 4/4 symbolic oracle ({ans_map}), BBH grader, "
        f"anti-contam (blocked={ov_bad}), Logic-CFT & B1-ZeroLag router ({fit_info}) verified."
    )


if __name__ == "__main__":
    _self_test()
