"""Asgard-LLM Pillar 3 (L3): AZR (Absolute Zero Reasoner) Autonomous Task Synthesis & Self-Proposed Foraging.

Enables the frozen host model to synthesize its own verifiable Python coding tasks from zero external
training problems, closing the full 3-Pillar self-evolution loop:
  1. Taxonomy-Guided Proposer (`AZR_CONCEPT_TAXONOMY` + `build_proposer_prompt`):
     Samples orthogonal algorithmic concept tuples (domain, technique, edge-case constraint) with zero
     overlap with MBPP/HumanEval text, prompting the host to propose (problem, signature, reference_code, tests).
  2. Six-Gate Deterministic Verification (`audit_azr_code_and_tests` + `verify_azr_proposal_sandbox`):
     - Gate A: Safe AST & non-trivial body (forbids os/sys/random/open/eval/exec/input; >= 3 statements or control flow).
     - Gate B: Anti-tautology test audit (>= 4 distinct `assert` statements calling target fn; bans `assert True` / `f(x)==f(x)`).
     - Gate C: Double-run sandbox determinism (`2/2 PASS` in isolated sandbox).
     - Gate D: Constant-stub mutation kill check (replacing fn body with `return None/0/[]/""/True/False` MUST fail tests).
     - Gate E: Strict Anti-Contamination Guard against held-out splits (MBPP-Blind + HumanEval + MBPP-Dev)
               via prompt 5-gram containment, normalized function-name + 3-gram overlap, and AST structural n-grams.
     - Gate F: Intra-pool deduplication (problem 4-gram Jaccard & canonical AST fingerprint).
  3. Learnability Frontier Reward & Proposer Bandit (`AZRProposerBandit`):
     Scores accepted tasks by host pass rate `p` on `K` blind rollouts (no reference/tests shown):
       - Frontier (`0 < p < 1`): `r = 1.0 - |2p - 1|` (peaks at `p = 0.5`)
       - Verified Hard (`p == 0`, reference passes mutation-tested suite): `r = 0.6` (unlocked via Host-Prefix Rewrite)
       - Trivial (`p == 1`): `r = 0.0` (downweighted so proposer stops emitting easy tasks)
     Updates category logits via ReST-EM advantage weighting with an entropy floor (`min_prob`).
  4. Dual-Format Immunization (`build_azr_dual_format_prompt`):
     Formats accepted AZR tasks 50/50 into instruction-style vs HumanEval-style docstring-completion prompts
     so digestion generalizes across prompt formats without OOD format collapse.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# =============================================================================
# 1. Orthogonal Algorithmic Concept Taxonomy (Zero MBPP/HumanEval Prompt Text)
# =============================================================================

AZR_CONCEPT_TAXONOMY: Tuple[Dict[str, str], ...] = (
    {"cid": "str_sliding", "domain": "string processing", "technique": "sliding window or two pointers", "edge": "empty string, single char, repeated chars"},
    {"cid": "str_parsing", "domain": "text tokenization and parsing", "technique": "state machine or stack scan", "edge": "consecutive delimiters, leading/trailing spaces"},
    {"cid": "str_compress", "domain": "run-length or pattern encoding", "technique": "linear scan with accumulator", "edge": "no repeats, single huge run, mixed case"},
    {"cid": "arr_intervals", "domain": "interval scheduling and merging", "technique": "sorting and greedy sweep", "edge": "touching endpoints, nested intervals, unsorted input"},
    {"cid": "arr_prefix", "domain": "subarray aggregation", "technique": "prefix sums and hash map lookup", "edge": "negative numbers, zeros, empty list"},
    {"cid": "arr_monotonic", "domain": "next-greater or span queries", "technique": "monotonic stack", "edge": "strictly increasing, strictly decreasing, duplicates"},
    {"cid": "arr_twoptr", "domain": "sorted sequence partitioning", "technique": "inward two-pointer search", "edge": "all equal elements, boundary targets"},
    {"cid": "num_bitmask", "domain": "integer bit manipulation", "technique": "bitwise masks and shifts", "edge": "zero, powers of two, alternating bits"},
    {"cid": "num_theory", "domain": "modular arithmetic and divisors", "technique": "Euclidean GCD or prime factorization", "edge": "0, 1, prime numbers, perfect squares"},
    {"cid": "num_base", "domain": "positional numeral conversion", "technique": "iterative quotient-remainder encoding", "edge": "zero, negative values, base boundaries"},
    {"cid": "mat_grid", "domain": "2D matrix transformation", "technique": "index remapping or boundary traversal", "edge": "rectangular non-square matrix, 1xN, empty grid"},
    {"cid": "mat_bfs", "domain": "2D grid reachability or shortest path", "technique": "breadth-first search with visited set", "edge": "blocked start/end, single cell, disconnected islands"},
    {"cid": "graph_dag", "domain": "directed dependency ordering", "technique": "topological sort or cycle detection", "edge": "disconnected nodes, self-loop, diamond DAG"},
    {"cid": "dict_freq", "domain": "frequency ranking and grouping", "technique": "hash counting with deterministic tie-breaking", "edge": "tie on frequency, empty collection, single unique item"},
    {"cid": "dict_cache", "domain": "stateful sequence deduplication or mapping", "technique": "index tracking dictionary", "edge": "repeated keys, order preservation"},
    {"cid": "dp_1d", "domain": "1D dynamic programming optimization", "technique": "bottom-up DP transition table", "edge": "length 0/1/2 base cases, negative values"},
    {"cid": "dp_knapsack", "domain": "subset or coin-change feasibility", "technique": "bounded DP table", "edge": "target zero, unreachable target, duplicate weights"},
    {"cid": "stack_expr", "domain": "nested bracket or RPN expression evaluation", "technique": "explicit evaluation stack", "edge": "deep nesting, unbalanced brackets, negative operands"},
    {"cid": "heap_greedy", "domain": "priority scheduling or k-way selection", "technique": "min-heap via heapq", "edge": "k larger than n, ties, single element"},
    {"cid": "tree_nested", "domain": "nested list or dict recursive traversal", "technique": "depth-first recursion or iterative stack", "edge": "empty nested containers, deep nesting, mixed primitives"},
    {"cid": "search_bsearch", "domain": "monotonic predicate search", "technique": "binary search on value or index", "edge": "target smaller than min, larger than max, duplicates"},
    {"cid": "seq_subseq", "domain": "subsequence matching or longest run", "technique": "greedy pointer or DP patience scan", "edge": "disjoint sequences, identical sequences, empty input"},
    {"cid": "geom_discrete", "domain": "integer lattice geometry", "technique": "cross-product or Manhattan distance math", "edge": "collinear points, duplicate coordinates"},
    {"cid": "sim_automaton", "domain": "deterministic discrete simulation", "technique": "step-by-step state transition loop", "edge": "zero steps, absorbing state, boundary clamp"},
)

_FORBIDDEN_IMPORTS: Set[str] = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http", "ftplib",
    "requests", "random", "secrets", "time", "datetime", "pathlib", "glob",
    "ctypes", "multiprocessing", "threading", "signal", "pickle", "tempfile",
    "importlib", "builtins", "io",
}

_FORBIDDEN_CALLS: Set[str] = {
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals",
}

_GENERIC_FN_NAMES: Set[str] = {
    "solve", "compute", "calculate", "process", "transform", "helper", "main", "func", "f", "g", "run",
}


@dataclass
class AZRProposal:
    """Structured synthetic coding task proposed by the host model."""

    proposal_id: str
    category_id: str
    round_idx: int
    fn_name: str
    signature: str
    problem: str
    reference_code: str
    test_code: str
    n_asserts: int
    prompt_style: str = "instruction"
    formatted_prompt: str = ""
    base_pass_rate: Optional[float] = None
    difficulty_bucket: str = "UNSCORED"
    proposer_reward: float = 0.0
    max_heldout_ngram_overlap: float = 0.0
    max_heldout_ast_sim: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_proposer_prompt(
    category: Dict[str, str],
    rng: random.Random,
    exemplars: Optional[Sequence[AZRProposal]] = None,
) -> str:
    """
    @brief Build a structured zero-external-data proposer prompt for a sampled concept category.
    @param category [IN] Entry from AZR_CONCEPT_TAXONOMY (cid, domain, technique, edge).
    @param rng [IN] Deterministic RNG for difficulty/style framing variety.
    @param exemplars [IN] Optional previously verified AZR frontier tasks (never held-out tasks!) to guide difficulty.
    @invariant Strictly uses only abstract concept descriptions and self-generated exemplars; zero benchmark text.
    """
    difficulty_hint = rng.choice([
        "medium-hard algorithmic challenge (non-trivial edge cases, 10-35 lines of pure Python)",
        "tricky boundary-case problem requiring careful state tracking (10-30 lines of pure Python)",
        "multi-step deterministic algorithm with subtle tie-breaking or corner cases",
    ])
    ex_block = ""
    if exemplars:
        chosen = rng.choice(list(exemplars))
        ex_block = (
            "\nHere is an example of the expected output format (invent a COMPLETELY DIFFERENT problem and function name):\n"
            f"PROBLEM: {chosen.problem[:240]}\n"
            f"CODE:\n```python\n{chosen.reference_code[:500]}\n```\n"
            f"TESTS:\n```python\n{chosen.test_code[:400]}\n```\n"
        )

    return (
        "Design ONE brand-new, self-contained, deterministic Python programming problem.\n"
        f"- Algorithmic domain: {category['domain']}\n"
        f"- Core technique: {category['technique']}\n"
        f"- Must test edge cases: {category['edge']}\n"
        f"- Target difficulty: {difficulty_hint}\n"
        "Strict rules:\n"
        "1. Use ONLY Python standard library pure algorithmic modules (e.g., math, collections, heapq, bisect, itertools) or no imports. "
        "NEVER use random, time, os, sys, open, eval, exec, or I/O.\n"
        "2. Define ONE clear top-level function with a descriptive snake_case name.\n"
        "3. Provide a concise, unambiguous PROBLEM description stating the exact function name, input types, return type, and edge-case rules.\n"
        "4. Provide a working reference implementation in a ```python``` block under CODE:.\n"
        "5. Provide 5 to 7 deterministic `assert func_name(...) == ...` unit tests covering normal AND edge cases in a ```python``` block under TESTS:.\n"
        f"{ex_block}\n"
        "Reply strictly using these exact section headers:\n"
        "PROBLEM:\n<clear specification>\n\n"
        "CODE:\n```python\ndef your_function_name(...):\n    ...\n```\n\n"
        "TESTS:\n```python\nassert your_function_name(...) == ...\n...\n```\n"
    )


# =============================================================================
# 2. Robust Parser + Six-Gate Deterministic & Anti-Tautology Auditor
# =============================================================================

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def parse_azr_proposal(raw_text: str) -> Optional[Tuple[str, str, str]]:
    """
    @brief Parse (problem, reference_code, test_code) from a raw proposer generation.
    @param raw_text [IN] Raw string emitted by the host model.
    @invariant Returns None if any of the 3 required components is missing or malformed; never fabricates tests.
    """
    if not raw_text or len(raw_text.strip()) < 40:
        return None

    # Strip optional <think>...</think> reasoning traces
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    # Try JSON payload fallback first if model replied with JSON
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            obj = json.loads(cleaned)
            prob = str(obj.get("problem", "")).strip()
            code = str(obj.get("reference_code", obj.get("code", ""))).strip()
            tests = str(obj.get("test_code", obj.get("tests", ""))).strip()
            if prob and code and tests:
                return prob, code, tests
        except Exception:
            pass

    # Locate PROBLEM / CODE / TESTS sections
    m_code = re.search(r"(?i)(?:^|\n)\s*CODE\s*:", cleaned)
    m_tests = re.search(r"(?i)(?:^|\n)\s*TESTS?\s*:", cleaned)
    if m_code is None or m_tests is None or m_tests.start() <= m_code.start():
        # Fallback: at least two python code blocks where the second contains `assert`
        blocks = _CODE_BLOCK_RE.findall(cleaned)
        if len(blocks) >= 2 and "assert " in blocks[-1]:
            first_fence = cleaned.find("```")
            prob = re.sub(r"(?i)^\s*PROBLEM\s*:\s*", "", cleaned[:first_fence]).strip()
            code = blocks[0].strip()
            tests = blocks[-1].strip()
            if len(prob) >= 20 and code and tests:
                return prob, code, tests
        return None

    prob_raw = cleaned[: m_code.start()]
    prob = re.sub(r"(?i)^.*?PROBLEM\s*:\s*", "", prob_raw, count=1, flags=re.DOTALL).strip()
    code_sec = cleaned[m_code.end() : m_tests.start()].strip()
    tests_sec = cleaned[m_tests.end() :].strip()

    code_blocks = _CODE_BLOCK_RE.findall(code_sec)
    test_blocks = _CODE_BLOCK_RE.findall(tests_sec)
    code = code_blocks[0].strip() if code_blocks else code_sec.strip("` \n")
    tests = test_blocks[0].strip() if test_blocks else tests_sec.strip("` \n")

    if len(prob) < 20 or len(code) < 20 or len(tests) < 20:
        return None
    return prob, code, tests


def _extract_signature_and_fn_name(code: str) -> Optional[Tuple[str, str, ast.FunctionDef, ast.Module]]:
    """Parse code AST and extract the single primary top-level function definition and exact signature."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    top_fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not top_fns:
        return None
    # Pick the main public function (non-underscore if multiple, else last top-level def)
    public_fns = [n for n in top_fns if not n.name.startswith("_")]
    fn_node = public_fns[-1] if public_fns else top_fns[-1]

    lines = code.splitlines()
    sig_start = fn_node.lineno - 1
    sig_end = fn_node.body[0].lineno - 1 if fn_node.body else sig_start + 1
    sig_text = "\n".join(lines[sig_start:sig_end]).rstrip()
    if not sig_text.endswith(":"):
        return None
    return fn_node.name, sig_text, fn_node, tree


def _count_effective_body_complexity(fn_node: ast.FunctionDef) -> Tuple[int, bool]:
    """Count non-docstring statements and detect non-trivial control flow / comprehensions."""
    stmts = list(fn_node.body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    has_structure = any(
        isinstance(
            n,
            (
                ast.For, ast.While, ast.If, ast.ListComp, ast.SetComp, ast.DictComp,
                ast.GeneratorExp, ast.Try, ast.With, ast.Lambda,
            ),
        )
        for n in ast.walk(fn_node)
    )
    total_nodes = sum(1 for _ in ast.walk(fn_node))
    return len(stmts), (has_structure or total_nodes >= 18)


def audit_azr_code_and_tests(
    problem: str,
    reference_code: str,
    test_code: str,
    min_asserts: int = 4,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    @brief Static AST, safety, complexity, and anti-tautology audit of a proposed AZR task.
    @param problem [IN] Natural-language problem specification.
    @param reference_code [IN] Candidate Python solution proposed by host.
    @param test_code [IN] Candidate Python `assert` unit tests proposed by host.
    @param min_asserts [IN] Minimum number of distinct non-tautological assertions calling target fn.
    @invariant Pure static AST audit; rejects unsafe imports/calls, trivial stubs, and tautological tests.
    """
    if len(problem.strip()) < 25 or len(problem.strip()) > 1600:
        return False, "PROBLEM_LENGTH_OUT_OF_RANGE", {}

    extracted = _extract_signature_and_fn_name(reference_code)
    if extracted is None:
        return False, "INVALID_CODE_AST_OR_SIGNATURE", {}
    fn_name, signature, fn_node, code_tree = extracted

    # Ensure problem actually mentions the function name so blind solver knows the exact API
    if fn_name not in problem:
        problem_mentions_fn = False
    else:
        problem_mentions_fn = True

    # Gate A: Safety & determinism check across both code and tests
    try:
        test_tree = ast.parse(test_code)
    except SyntaxError:
        return False, "TEST_SYNTAX_ERROR", {}

    for tree_label, tree in (("code", code_tree), ("test", test_tree)):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in _FORBIDDEN_IMPORTS:
                        return False, f"FORBIDDEN_IMPORT_{tree_label}:{root_mod}", {}
            elif isinstance(node, ast.ImportFrom):
                root_mod = (node.module or "").split(".")[0]
                if root_mod in _FORBIDDEN_IMPORTS:
                    return False, f"FORBIDDEN_IMPORT_{tree_label}:{root_mod}", {}
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                    return False, f"FORBIDDEN_CALL_{tree_label}:{node.func.id}", {}
                if isinstance(node.func, ast.Attribute) and node.func.attr in {"system", "popen", "remove", "unlink"}:
                    return False, f"FORBIDDEN_ATTR_{tree_label}:{node.func.attr}", {}

    # Reject trivial stub implementations (e.g., single `return x` or `return 0`)
    n_stmts, has_complexity = _count_effective_body_complexity(fn_node)
    if n_stmts < 2 and not has_complexity:
        return False, "TRIVIAL_FUNCTION_BODY", {}
    if not has_complexity:
        return False, "LOW_ALGORITHMIC_COMPLEXITY", {}

    # Gate B: Anti-tautology test audit
    distinct_asserts: Set[str] = set()
    for stmt in test_tree.body:
        if isinstance(stmt, ast.Assert):
            test_expr = stmt.test
            # Ban constant assertions like `assert True`
            if isinstance(test_expr, ast.Constant):
                return False, "TAUTOLOGICAL_CONSTANT_ASSERT", {}
            # Ban `assert expr == expr` self-equality tautologies
            if isinstance(test_expr, ast.Compare) and len(test_expr.comparators) == 1:
                lhs_dump = ast.dump(test_expr.left, include_attributes=False)
                rhs_dump = ast.dump(test_expr.comparators[0], include_attributes=False)
                if lhs_dump == rhs_dump:
                    return False, "TAUTOLOGICAL_SELF_EQUALITY", {}
            # Require the assert to actually invoke `fn_name`
            calls_fn = any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn_name
                for n in ast.walk(test_expr)
            )
            if calls_fn:
                distinct_asserts.add(ast.dump(test_expr, include_attributes=False))

    if len(distinct_asserts) < min_asserts:
        return False, f"INSUFFICIENT_ASSERTS:{len(distinct_asserts)}<{min_asserts}", {}

    return True, "STATIC_OK", {
        "fn_name": fn_name,
        "signature": signature,
        "n_asserts": len(distinct_asserts),
        "problem_mentions_fn": problem_mentions_fn,
    }


def _build_constant_stub(fn_name: str, signature: str, const_literal: str) -> str:
    """Construct a constant-return mutant preserving exact parameter signature for mutation-kill testing."""
    return f"{signature}\n    return {const_literal}\n"


def verify_azr_proposal_sandbox(
    reference_code: str,
    test_code: str,
    fn_name: str,
    signature: str,
    sandbox_fn: Callable[[str, str, float], Any],
    timeout_sec: float = 2.5,
) -> Tuple[bool, str]:
    """
    @brief Verify deterministic 2/2 sandbox pass AND constant-stub mutation kill for an AZR proposal.
    @param reference_code [IN] Candidate solution code.
    @param test_code [IN] Candidate unit tests.
    @param fn_name [IN] Target function name.
    @param signature [IN] Exact `def fn_name(...):` signature.
    @param sandbox_fn [IN] Isolated sandbox executor `(code, test_code, timeout_sec) -> SandboxResult(.passed, .status)`.
    @param timeout_sec [IN] Per-run sandbox timeout in seconds.
    @invariant Any test suite passed by a trivial constant mutant (`None/0/[]/""/True/False`) is rejected as weak.
    """
    # Gate C: Determinism check (must pass 2/2 independent sandbox executions)
    r1 = sandbox_fn(reference_code, test_code, timeout_sec)
    if not getattr(r1, "passed", False):
        return False, f"REF_SANDBOX_FAIL:{getattr(r1, 'status', 'ERR')}"
    r2 = sandbox_fn(reference_code, test_code, timeout_sec)
    if not getattr(r2, "passed", False):
        return False, f"REF_NONDETERMINISTIC:{getattr(r2, 'status', 'ERR')}"

    # Gate D: Constant-stub mutation kill check (tests MUST kill every trivial constant return)
    for const_lit in ("None", "0", "1", "[]", "''", "True", "False"):
        mutant = _build_constant_stub(fn_name, signature, const_lit)
        rm = sandbox_fn(mutant, test_code, min(timeout_sec, 1.5))
        if getattr(rm, "passed", False):
            return False, f"WEAK_TESTS_MUTANT_SURVIVED:{const_lit}"

    return True, "SANDBOX_VERIFIED"


# =============================================================================
# 3. Strict Anti-Contamination Guard & Intra-Pool Deduplication
# =============================================================================

_WORD_RE = re.compile(r"[a-z0-9_]+")


def _word_ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _ast_node_trigrams(code: str) -> Set[Tuple[str, str, str]]:
    """Extract normalized AST node-type trigrams (variable-name-invariant structural fingerprint)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    seq = [type(node).__name__ for node in ast.walk(tree)]
    if len(seq) < 3:
        return set()
    return {(seq[i], seq[i + 1], seq[i + 2]) for i in range(len(seq) - 2)}


def _jaccard(a: Set[Any], b: Set[Any]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def _containment(small: Set[Any], ref: Set[Any]) -> float:
    if not small or not ref:
        return 0.0
    return len(small & ref) / float(len(small))


class AntiContaminationGuard:
    """
    @brief Zero-leakage guard verifying that self-proposed AZR tasks do not replicate held-out benchmarks.
    @invariant Indexed strictly on held-out prompts/code (MBPP-Blind, HumanEval, MBPP-Dev) for REJECTION ONLY;
               never exposes held-out text back to the proposer or training loop.
    """

    def __init__(
        self,
        heldout_prompts: Sequence[str],
        heldout_codes: Sequence[str] = (),
        max_prompt_5gram_containment: float = 0.25,
        max_ast_trigram_jaccard: float = 0.85,
        max_intra_4gram_jaccard: float = 0.55,
    ):
        self.max_prompt_5gram_containment = max_prompt_5gram_containment
        self.max_ast_trigram_jaccard = max_ast_trigram_jaccard
        self.max_intra_4gram_jaccard = max_intra_4gram_jaccard

        self._heldout_5grams: List[Set[Tuple[str, ...]]] = [_word_ngrams(p, 5) for p in heldout_prompts]
        self._heldout_3grams: List[Set[Tuple[str, ...]]] = [_word_ngrams(p, 3) for p in heldout_prompts]
        self._heldout_fn_names: Set[str] = set()
        for p in heldout_prompts:
            for m in re.findall(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", p):
                if m not in _GENERIC_FN_NAMES and len(m) >= 4:
                    self._heldout_fn_names.add(m.lower())

        self._heldout_ast_3grams: List[Set[Tuple[str, str, str]]] = []
        for c in heldout_codes:
            if not c:
                continue
            g = _ast_node_trigrams(c)
            if g:
                self._heldout_ast_3grams.append(g)
            ext = _extract_signature_and_fn_name(c)
            if ext is not None and ext[0].lower() not in _GENERIC_FN_NAMES and len(ext[0]) >= 4:
                self._heldout_fn_names.add(ext[0].lower())

        self._accepted_4grams: List[Set[Tuple[str, ...]]] = []
        self._accepted_ast_hashes: Set[str] = set()
        self._accepted_fn_names: Set[str] = set()

    def check_and_register(
        self,
        fn_name: str,
        problem: str,
        reference_code: str,
    ) -> Tuple[bool, str, float, float]:
        """
        @brief Check candidate task against held-out benchmarks and intra-pool duplicates; register if clean.
        @param fn_name [IN] Proposed target function name.
        @param problem [IN] Proposed problem specification text.
        @param reference_code [IN] Proposed reference implementation.
        @invariant Rejects any task overlapping held-out MBPP-Blind/HumanEval/Dev prompts or duplicate AZR tasks.
        """
        p5 = _word_ngrams(problem, 5)
        p3 = _word_ngrams(problem, 3)
        fn_low = fn_name.lower()

        max_ngram_ov = 0.0
        for h5, h3 in zip(self._heldout_5grams, self._heldout_3grams):
            c5 = max(_containment(p5, h5), _containment(h5, p5))
            if c5 > max_ngram_ov:
                max_ngram_ov = c5
            if c5 > self.max_prompt_5gram_containment:
                return False, f"HELDOUT_5GRAM_CONTAMINATION:{c5:.3f}", c5, 0.0
            # Exact held-out function name + moderate 3-gram overlap => reject
            if fn_low in self._heldout_fn_names:
                c3 = _jaccard(p3, h3)
                if c3 > 0.22:
                    return False, f"HELDOUT_FN_AND_3GRAM_COLLISION:{fn_low}:{c3:.3f}", max(c5, c3), 0.0

        cand_ast3 = _ast_node_trigrams(reference_code)
        max_ast_sim = 0.0
        for hast3 in self._heldout_ast_3grams:
            sim = _jaccard(cand_ast3, hast3)
            if sim > max_ast_sim:
                max_ast_sim = sim
            if sim >= self.max_ast_trigram_jaccard:
                return False, f"HELDOUT_AST_CONTAMINATION:{sim:.3f}", max_ngram_ov, sim

        # Intra-pool deduplication
        try:
            ast_hash = hashlib.sha256(
                ast.dump(ast.parse(reference_code), include_attributes=False).encode("utf-8")
            ).hexdigest()[:16]
        except SyntaxError:
            ast_hash = hashlib.sha256(reference_code.encode("utf-8")).hexdigest()[:16]

        if ast_hash in self._accepted_ast_hashes:
            return False, "INTRA_POOL_DUPLICATE_AST", max_ngram_ov, max_ast_sim

        p4 = _word_ngrams(problem, 4)
        for prev4 in self._accepted_4grams:
            j4 = _jaccard(p4, prev4)
            if j4 >= self.max_intra_4gram_jaccard:
                return False, f"INTRA_POOL_DUPLICATE_PROMPT:{j4:.3f}", max_ngram_ov, max_ast_sim

        if fn_low in self._accepted_fn_names and fn_low not in _GENERIC_FN_NAMES:
            return False, f"INTRA_POOL_DUPLICATE_FN:{fn_low}", max_ngram_ov, max_ast_sim

        # Register clean task
        self._accepted_4grams.append(p4)
        self._accepted_ast_hashes.add(ast_hash)
        self._accepted_fn_names.add(fn_low)
        return True, "CLEAN", round(max_ngram_ov, 4), round(max_ast_sim, 4)


# =============================================================================
# 4. Dual-Format Immunization (Instruction + Docstring Completion)
# =============================================================================

def build_azr_dual_format_prompt(
    fn_name: str,
    signature: str,
    problem: str,
    reference_code: str,
    style: str,
) -> str:
    """
    @brief Format an accepted AZR task into either MBPP-style instruction or HumanEval-style docstring prompt.
    @param fn_name [IN] Target function name.
    @param signature [IN] Exact `def fn_name(...):` signature.
    @param problem [IN] Natural-language specification text.
    @param reference_code [IN] Reference code used strictly to extract leading imports (never body!).
    @param style [IN] Either 'instruction' or 'docstring'.
    @invariant Never leaks the reference function body into the solver prompt.
    """
    clean_prob = problem.strip()
    if style == "docstring":
        imports: List[str] = []
        try:
            tree = ast.parse(reference_code)
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    seg = ast.get_source_segment(reference_code, node)
                    if seg:
                        imports.append(seg)
        except SyntaxError:
            pass
        doc_body = clean_prob.replace('"""', "'''")
        parts: List[str] = []
        if imports:
            parts.append("\n".join(imports) + "\n")
        parts.append(f'{signature}\n    """{doc_body}"""\n')
        stub = "\n".join(parts)
        return f"Complete the following Python function strictly according to its docstring.\n\n{stub}"

    # Default MBPP-like instruction style with explicit exact signature
    if fn_name in clean_prob:
        return (
            f"Write a Python function `{signature}` to solve the following task:\n"
            f"{clean_prob}\n"
            "Return only valid Python code inside a ```python``` code block."
        )
    return (
        f"Write a Python function with exact signature `{signature}`.\n"
        f"Specification: {clean_prob}\n"
        "Return only valid Python code inside a ```python``` code block."
    )


# =============================================================================
# 5. Learnability Reward & ReST-EM Proposer Taxonomy Bandit (L3 Self-Evolution)
# =============================================================================

def compute_azr_learnability_reward(
    n_passed: int,
    n_samples: int,
    hard_verified_reward: float = 0.60,
) -> Tuple[str, float]:
    """
    @brief Compute AZR goldilocks learnability reward from blind host rollouts on a verified proposed task.
    @param n_passed [IN] Number of blind host samples that passed the mutation-verified unit tests.
    @param n_samples [IN] Total blind host samples evaluated (K >= 1).
    @param hard_verified_reward [IN] Reward assigned to 0/K tasks whose reference passed mutation-killed tests.
    @invariant Rewards peak at p=0.5 (frontier), remain positive for unlockable 0/K hard tasks, and equal 0 for trivial 1.0 tasks.
    """
    k = max(int(n_samples), 1)
    p = float(n_passed) / float(k)
    if n_passed <= 0:
        return "AZR_HARD", float(hard_verified_reward)
    if n_passed >= k:
        return "AZR_TRIVIAL", 0.0
    # Tent function peaking at p=0.5 -> 1.0, p=0.25/0.75 -> 0.5
    reward = max(0.25, 1.0 - abs(2.0 * p - 1.0))
    return "AZR_FRONTIER", round(reward, 4)


class AZRProposerBandit:
    """
    @brief ReST-EM / Advantage-Weighted Proposer Policy over AZR_CONCEPT_TAXONOMY categories.
    @invariant Starts from a 100% uniform prior and maintains an entropy floor (`min_prob`) to prevent collapse.
    """

    def __init__(
        self,
        taxonomy: Sequence[Dict[str, str]] = AZR_CONCEPT_TAXONOMY,
        lr: float = 1.2,
        min_prob: float = 0.015,
    ):
        self.taxonomy: List[Dict[str, str]] = list(taxonomy)
        self.lr = lr
        self.min_prob = min_prob
        self.logits: Dict[str, float] = {c["cid"]: 0.0 for c in self.taxonomy}
        self.history: List[Dict[str, Any]] = []

    def probs(self) -> Dict[str, float]:
        """Compute softmax probabilities with a strict floor so every category retains exploration mass."""
        max_l = max(self.logits.values())
        exps = {k: math.exp(v - max_l) for k, v in self.logits.items()}
        z = sum(exps.values())
        n = len(self.taxonomy)
        floor_mass = self.min_prob * n
        rem = max(1.0 - floor_mass, 1e-6)
        return {k: round(self.min_prob + rem * (v / z), 6) for k, v in exps.items()}

    def sample_categories(self, n_draw: int, rng: random.Random) -> List[Dict[str, str]]:
        """Sample `n_draw` concept categories according to the current evolved proposer policy."""
        p_map = self.probs()
        weights = [p_map[c["cid"]] for c in self.taxonomy]
        return rng.choices(self.taxonomy, weights=weights, k=n_draw)

    def update(self, category_rewards: Dict[str, List[float]], round_idx: int) -> Dict[str, Any]:
        """
        @brief Advantage-weighted ReST-EM update over proposer concept categories.
        @param category_rewards [IN] Mapping cid -> list of scalar rewards (0.0 for rejected/trivial, >0 for frontier/hard).
        @param round_idx [IN] Current AZR self-play round index.
        @invariant Zero-mean centered advantages prevent unbounded logit drift while amplifying high-yield categories.
        """
        all_r = [r for rs in category_rewards.values() for r in rs]
        mean_r = sum(all_r) / max(len(all_r), 1)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in all_r) / max(len(all_r), 1)) + 1e-6

        per_cat_mean: Dict[str, float] = {}
        for cid, rs in category_rewards.items():
            if not rs or cid not in self.logits:
                continue
            cm = sum(rs) / len(rs)
            per_cat_mean[cid] = round(cm, 4)
            adv = max(-2.0, min(2.0, (cm - mean_r) / std_r))
            self.logits[cid] = max(-3.0, min(3.0, self.logits[cid] + self.lr * adv))

        p_after = self.probs()
        top5 = sorted(p_after.items(), key=lambda kv: kv[1], reverse=True)[:5]
        bot5 = sorted(p_after.items(), key=lambda kv: kv[1])[:5]
        summary = {
            "round": round_idx,
            "mean_proposal_reward": round(mean_r, 4),
            "n_proposals_scored": len(all_r),
            "top5_categories": top5,
            "bottom5_categories": bot5,
            "per_category_mean_reward": per_cat_mean,
        }
        self.history.append(summary)
        return summary


# =============================================================================
# 6. Execution-Oracle V2 Primitives (Zero Mental-Arithmetic Output Synthesis
#    + Dual-Implementation Anti-Spec-Drift Consensus)
# =============================================================================

def build_oracle_proposer_prompt(
    category: Dict[str, str],
    rng: random.Random,
    exemplars: Optional[Sequence[AZRProposal]] = None,
) -> str:
    """
    @brief Build an Execution-Oracle AZR-V2 proposer prompt asking for (PROBLEM, CODE, TEST_INPUTS) — NO hand-computed outputs.
    @param category [IN] Orthogonal concept category from AZR_CONCEPT_TAXONOMY.
    @param rng [IN] Deterministic RNG for difficulty variety.
    @param exemplars [IN] Optional self-generated frontier exemplars (never held-out benchmarks!).
    @invariant Eliminates the 1.5B mental-arithmetic bottleneck by delegating output computation to the Python sandbox.
    """
    difficulty_hint = rng.choice([
        "challenging algorithmic problem with subtle edge cases (12-35 lines of pure Python)",
        "non-trivial state-tracking or multi-condition algorithm (12-30 lines of pure Python)",
        "tricky algorithmic puzzle requiring careful tie-breaking or boundary handling",
    ])
    ex_block = ""
    if exemplars:
        chosen = rng.choice(list(exemplars))
        ex_block = (
            "\nReference format example (invent a COMPLETELY DIFFERENT algorithm and function name):\n"
            f"PROBLEM: {chosen.problem[:240]}\n"
            f"CODE:\n```python\n{chosen.reference_code[:450]}\n```\n"
            "INPUTS:\n```python\nTEST_INPUTS = [([...],), ([...],), ...]\n```\n"
        )

    return (
        "Design ONE brand-new, challenging, deterministic Python programming problem.\n"
        f"- Algorithmic domain: {category['domain']}\n"
        f"- Core technique: {category['technique']}\n"
        f"- Edge cases to cover: {category['edge']}\n"
        f"- Target difficulty: {difficulty_hint}\n"
        "Strict rules:\n"
        "1. Use ONLY pure deterministic Python stdlib (math, collections, heapq, bisect, itertools) or no imports. "
        "NEVER use random, time, os, sys, open, eval, exec, or I/O.\n"
        "2. Define ONE clear top-level function with a descriptive snake_case name.\n"
        "3. In PROBLEM:, write an unambiguous specification stating exact function name, input types, return type, and edge-case rules.\n"
        "4. In CODE:, write a clean working reference implementation.\n"
        "5. In INPUTS:, provide `TEST_INPUTS = [...]` containing 7 to 8 diverse argument tuples `(arg1, ...)` "
        "(use 1-tuples `(x,)` for single-argument functions!) covering normal AND edge cases. Do NOT hand-compute outputs.\n"
        f"{ex_block}\n"
        "Reply strictly using these exact section headers:\n"
        "PROBLEM:\n<clear unambiguous specification>\n\n"
        "CODE:\n```python\ndef your_function_name(...):\n    ...\n```\n\n"
        "INPUTS:\n```python\nTEST_INPUTS = [\n    (...),\n    (...),\n]\n```\n"
    )


def _extract_literal_inputs(inputs_text: str, fn_name: str) -> List[Tuple[Any, ...]]:
    """Safely parse literal argument tuples from TEST_INPUTS=[...] or fn_name(...) call lines via AST only."""
    cleaned = inputs_text.strip()
    if not cleaned:
        return []

    # Path 1: AST parse `TEST_INPUTS = [...]` or bare `[...]`
    try:
        tree = ast.parse(cleaned)
        for node in tree.body:
            val_node = None
            if isinstance(node, ast.Assign):
                val_node = node.value
            elif isinstance(node, ast.Expr) and isinstance(node.value, (ast.List, ast.Tuple)):
                val_node = node.value
            if val_node is not None:
                val = ast.literal_eval(val_node)
                if isinstance(val, (list, tuple)):
                    out: List[Tuple[Any, ...]] = []
                    for item in val:
                        if isinstance(item, tuple):
                            out.append(item)
                        else:
                            out.append((item,))
                    if out:
                        return out
    except Exception:
        pass

    # Path 2: Fallback parse lines containing `fn_name(arg1, ...)` or `assert fn_name(arg1, ...) == ...`
    extracted: List[Tuple[Any, ...]] = []
    try:
        tree = ast.parse(cleaned)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == fn_name
                and not node.keywords
            ):
                try:
                    args = tuple(ast.literal_eval(a) for a in node.args)
                    extracted.append(args)
                except Exception:
                    continue
    except Exception:
        pass
    return extracted


def parse_oracle_azr_proposal(raw_text: str) -> Optional[Tuple[str, str, str, List[Tuple[Any, ...]]]]:
    """
    @brief Parse (problem, reference_code, fn_name, test_inputs) from an Execution-Oracle proposer output.
    @param raw_text [IN] Raw string emitted by proposer model.
    @invariant Pure AST / `ast.literal_eval` parsing — never executes untrusted proposer text during parsing.
    """
    if not raw_text or len(raw_text.strip()) < 40:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    m_code = re.search(r"(?i)(?:^|\n)\s*CODE\s*:", cleaned)
    m_inp = re.search(r"(?i)(?:^|\n)\s*(?:INPUTS?|TEST_INPUTS?|TESTS?)\s*:", cleaned)
    if m_code is None or m_inp is None or m_inp.start() <= m_code.start():
        blocks = _CODE_BLOCK_RE.findall(cleaned)
        if len(blocks) >= 2:
            first_fence = cleaned.find("```")
            prob = re.sub(r"(?i)^\s*PROBLEM\s*:\s*", "", cleaned[:first_fence]).strip()
            code = blocks[0].strip()
            inp_sec = blocks[-1].strip()
        else:
            return None
    else:
        prob_raw = cleaned[: m_code.start()]
        prob = re.sub(r"(?i)^.*?PROBLEM\s*:\s*", "", prob_raw, count=1, flags=re.DOTALL).strip()
        code_sec = cleaned[m_code.end() : m_inp.start()].strip()
        inp_raw = cleaned[m_inp.end() :].strip()
        c_blocks = _CODE_BLOCK_RE.findall(code_sec)
        i_blocks = _CODE_BLOCK_RE.findall(inp_raw)
        code = c_blocks[0].strip() if c_blocks else code_sec.strip("` \n")
        inp_sec = i_blocks[0].strip() if i_blocks else inp_raw.strip("` \n")

    if len(prob) < 25 or len(code) < 20:
        return None
    ext = _extract_signature_and_fn_name(code)
    if ext is None:
        return None
    fn_name = ext[0]
    inputs = _extract_literal_inputs(inp_sec, fn_name)
    if not inputs:
        return None
    return prob, code, fn_name, inputs


def audit_oracle_code_and_inputs(
    problem: str,
    reference_code: str,
    test_inputs: Sequence[Tuple[Any, ...]],
    min_inputs: int = 5,
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    @brief Static AST safety, complexity, arity compatibility, and distinctness audit for Execution-Oracle proposals.
    @param problem [IN] Natural-language specification.
    @param reference_code [IN] Candidate Python implementation.
    @param test_inputs [IN] Parsed literal argument tuples.
    @param min_inputs [IN] Minimum number of distinct valid-arity inputs required.
    @invariant Rejects unsafe imports/calls, trivial stubs, arity mismatches, and duplicate/insufficient inputs.
    """
    if len(problem.strip()) < 25 or len(problem.strip()) > 1600:
        return False, "PROBLEM_LENGTH_OUT_OF_RANGE", {}
    ext = _extract_signature_and_fn_name(reference_code)
    if ext is None:
        return False, "INVALID_CODE_AST_OR_SIGNATURE", {}
    fn_name, signature, fn_node, code_tree = ext

    for node in ast.walk(code_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _FORBIDDEN_IMPORTS:
                    return False, f"FORBIDDEN_IMPORT_code:{root_mod}", {}
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _FORBIDDEN_IMPORTS:
                return False, f"FORBIDDEN_IMPORT_code:{root_mod}", {}
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"FORBIDDEN_CALL_code:{node.func.id}", {}
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"system", "popen", "remove", "unlink"}:
                return False, f"FORBIDDEN_ATTR_code:{node.func.attr}", {}

    n_stmts, has_complexity = _count_effective_body_complexity(fn_node)
    if n_stmts < 2 and not has_complexity:
        return False, "TRIVIAL_FUNCTION_BODY", {}
    if not has_complexity:
        return False, "LOW_ALGORITHMIC_COMPLEXITY", {}

    # Check arity compatibility and normalize 1-arg unwrapped inputs
    n_pos = len(fn_node.args.posonlyargs) + len(fn_node.args.args)
    n_defaults = len(fn_node.args.defaults)
    min_arity = n_pos - n_defaults
    max_arity = 99 if fn_node.args.vararg is not None else n_pos

    dedup_inputs: List[Tuple[Any, ...]] = []
    seen_repr: Set[str] = set()
    for raw_args in test_inputs:
        args = raw_args
        # Strict arity check: never auto-wrap 2-tuples (e.g. accidental (input, expected) pairs) into 1-arg tuples
        if not (min_arity <= len(args) <= max_arity):
            continue
        r_str = repr(args)
        if len(r_str) > 400 or r_str in seen_repr:
            continue
        seen_repr.add(r_str)
        dedup_inputs.append(args)

    if len(dedup_inputs) < min_inputs:
        return False, f"INSUFFICIENT_VALID_INPUTS:{len(dedup_inputs)}<{min_inputs}", {}

    return True, "ORACLE_STATIC_OK", {
        "fn_name": fn_name,
        "signature": signature,
        "clean_inputs": dedup_inputs[:8],
    }


_ORACLE_HARNESS_CODE = r"""
import copy, json, math, os, sys

def _is_safe_val(v, depth=0):
    if depth > 5:
        return False
    if v is None or isinstance(v, (bool, int, str)):
        return True
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, (list, tuple)):
        return len(v) <= 200 and all(_is_safe_val(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return len(v) <= 200 and all(isinstance(k, (str, int, float, bool, tuple)) and _is_safe_val(k, depth + 1) and _is_safe_val(val, depth + 1) for k, val in v.items())
    if isinstance(v, set):
        return len(v) <= 200 and all(_is_safe_val(x, depth + 1) for x in v)
    return False

def main():
    payload = json.load(open(sys.argv[1], "r", encoding="utf-8"))
    ns = {}
    exec(payload["code"], ns)
    fn = ns[payload["fn_name"]]
    results = []
    for args_repr in payload["inputs_repr"]:
        args = eval(args_repr, {"__builtins__": {}})
        try:
            o1 = fn(*copy.deepcopy(args))
            o2 = fn(*copy.deepcopy(args))
            if o1 != o2 or type(o1) is not type(o2):
                continue
            if not _is_safe_val(o1):
                continue
            r_out = repr(o1)
            if len(r_out) > 400:
                continue
            results.append({"args_repr": args_repr, "out_repr": r_out, "is_float": isinstance(o1, float)})
        except Exception:
            continue
    print(json.dumps({"ok": True, "io": results}))

if __name__ == "__main__":
    main()
"""


def _format_assert_line(fn_name: str, args_repr: str, out_repr: str, is_float: bool) -> str:
    """Emit a deterministic Python assertion calling `fn_name(*args)` without hand-computed errors."""
    # Strip trailing comma formatting for clean readable assertions `fn(a, b) == y`
    inner = args_repr.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
        if inner.endswith(","):
            inner = inner[:-1]
    call_expr = f"{fn_name}({inner})"
    if is_float:
        return f"import math; assert math.isclose({call_expr}, {out_repr}, rel_tol=1e-6, abs_tol=1e-6)"
    return f"assert {call_expr} == {out_repr}"


def synthesize_oracle_tests_sandbox(
    reference_code: str,
    fn_name: str,
    clean_inputs: Sequence[Tuple[Any, ...]],
    min_passed: int = 5,
    timeout_sec: float = 2.5,
) -> Tuple[bool, str, str, List[Dict[str, Any]]]:
    """
    @brief Execute `reference_code` twice per input inside an isolated subprocess to synthesize exact unit tests.
    @param reference_code [IN] Candidate solution code.
    @param fn_name [IN] Target function name.
    @param clean_inputs [IN] Verified literal argument tuples.
    @param min_passed [IN] Minimum number of deterministic passing inputs required.
    @param timeout_sec [IN] Subprocess wall-clock timeout.
    @invariant Requires 2/2 deterministic equality per input AND >= 2 distinct output values (kills constant stubs).
    """
    inputs_repr = [repr(a) for a in clean_inputs]
    with tempfile.TemporaryDirectory(prefix="azr_oracle_") as tmpdir:
        in_path = os.path.join(tmpdir, "req.json")
        script_path = os.path.join(tmpdir, "oracle.py")
        with open(in_path, "w", encoding="utf-8") as f:
            json.dump({"code": reference_code, "fn_name": fn_name, "inputs_repr": inputs_repr}, f)
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(_ORACLE_HARNESS_CODE)

        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}

        def _limits() -> None:
            if os.name != "posix":
                return
            try:
                import resource
                cpu = max(2, int(math.ceil(timeout_sec)) + 1)
                resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
                resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
            except Exception:
                pass

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", script_path, in_path],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                preexec_fn=_limits if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return False, "ORACLE_TIMEOUT", "", []
        except Exception as e:
            return False, f"ORACLE_ERR:{type(e).__name__}", "", []

        if proc.returncode != 0:
            return False, "ORACLE_EXEC_FAIL", "", []
        try:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            data = json.loads(lines[-1])
        except Exception:
            return False, "ORACLE_BAD_JSON", "", []

    io_list: List[Dict[str, Any]] = data.get("io", [])
    if len(io_list) < min_passed:
        return False, f"ORACLE_TOO_FEW_VALID:{len(io_list)}<{min_passed}", "", []

    distinct_outs = {item["out_repr"] for item in io_list}
    if len(distinct_outs) < 2:
        return False, "ORACLE_CONSTANT_OUTPUTS", "", []

    assert_lines = [
        _format_assert_line(fn_name, item["args_repr"], item["out_repr"], bool(item.get("is_float", False)))
        for item in io_list
    ]
    return True, "ORACLE_SYNTH_OK", "\n".join(assert_lines), io_list


def synthesize_oracle_batch(
    candidates: Sequence[Dict[str, Any]],
    min_passed: int = 5,
    timeout_sec: float = 2.5,
    workers: int = 4,
) -> List[Tuple[bool, str, str, List[Dict[str, Any]]]]:
    """Parallel batch wrapper over `synthesize_oracle_tests_sandbox` for fast Colab execution."""
    def _one(c: Dict[str, Any]) -> Tuple[bool, str, str, List[Dict[str, Any]]]:
        return synthesize_oracle_tests_sandbox(
            c["code"], c["fn_name"], c["clean_inputs"], min_passed=min_passed, timeout_sec=timeout_sec
        )
    if workers <= 1 or len(candidates) <= 1:
        return [_one(c) for c in candidates]
    with ThreadPoolExecutor(max_workers=min(workers, len(candidates))) as ex:
        return list(ex.map(_one, candidates))


def build_io_disambiguated_prompt(
    base_prompt: str,
    fn_name: str,
    io_examples: Sequence[Dict[str, Any]],
) -> str:
    """
    @brief Append 2 concrete oracle-verified I/O examples to disambiguate `AZR_HARD (0/4)` specifications.
    @param base_prompt [IN] Original dual-format task prompt.
    @param fn_name [IN] Target function name.
    @param io_examples [IN] First 2 `(args_repr, out_repr)` pairs (held-out tests remain unseen!).
    @invariant Never exposes reference code or held-out test cases; cures specification ambiguity cleanly.
    """
    ex_lines = []
    for item in io_examples[:2]:
        inner = item["args_repr"].strip()
        if inner.startswith("(") and inner.endswith(")"):
            inner = inner[1:-1]
            if inner.endswith(","):
                inner = inner[:-1]
        ex_lines.append(f"  - {fn_name}({inner}) -> {item['out_repr']}")
    block = "\n".join(ex_lines)
    return f"{base_prompt.rstrip()}\n\nConcrete input/output examples:\n{block}\n"


# =============================================================================
# 7. Deterministic Unit Self-Check (Gate L3-0 + L3-V2 Oracle Self-Check)
# =============================================================================

def _self_test() -> None:
    """Verify V1 + V2 Execution-Oracle parser, audit, oracle synthesis, mutation-kill, anti-contamination, and bandit."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mvk_gate1"))
    from mvk_self_boost import run_python_sandbox

    raw_good = (
        "PROBLEM:\n"
        "Write a function `merge_adjacent_runs(nums)` that takes a list of integers and returns "
        "a list of tuples `(value, count)` for each maximal contiguous run of equal integers. "
        "Return an empty list for empty input.\n\n"
        "CODE:\n```python\n"
        "def merge_adjacent_runs(nums):\n"
        "    if not nums:\n"
        "        return []\n"
        "    out = []\n"
        "    cur, cnt = nums[0], 1\n"
        "    for x in nums[1:]:\n"
        "        if x == cur:\n"
        "            cnt += 1\n"
        "        else:\n"
        "            out.append((cur, cnt))\n"
        "            cur, cnt = x, 1\n"
        "    out.append((cur, cnt))\n"
        "    return out\n"
        "```\n\n"
        "TESTS:\n```python\n"
        "assert merge_adjacent_runs([]) == []\n"
        "assert merge_adjacent_runs([5]) == [(5, 1)]\n"
        "assert merge_adjacent_runs([1, 1, 2, 3, 3, 3]) == [(1, 2), (2, 1), (3, 3)]\n"
        "assert merge_adjacent_runs([0, 0, -1, 0]) == [(0, 2), (-1, 1), (0, 1)]\n"
        "assert merge_adjacent_runs([7, 7, 7, 7]) == [(7, 4)]\n"
        "```\n"
    )
    parsed = parse_azr_proposal(raw_good)
    assert parsed is not None, "Failed to parse valid AZR proposal"
    prob, code, tests = parsed
    ok_s, reason_s, meta = audit_azr_code_and_tests(prob, code, tests)
    assert ok_s, f"Static audit failed unexpectedly: {reason_s}"
    ok_sbx, reason_sbx = verify_azr_proposal_sandbox(
        code, tests, meta["fn_name"], meta["signature"], run_python_sandbox
    )
    assert ok_sbx, f"Sandbox verification failed unexpectedly: {reason_sbx}"

    # Weak test suite that passes `return []` MUST be killed by mutation check
    weak_tests = (
        "assert isinstance(merge_adjacent_runs([]), list)\n"
        "assert merge_adjacent_runs([]) == []\n"
        "assert len(merge_adjacent_runs([])) == 0\n"
        "assert merge_adjacent_runs([]) is not None\n"
    )
    ok_weak, reason_weak = verify_azr_proposal_sandbox(
        code, weak_tests, meta["fn_name"], meta["signature"], run_python_sandbox
    )
    assert not ok_weak and "WEAK_TESTS_MUTANT_SURVIVED" in reason_weak, f"Expected mutant kill failure, got {reason_weak}"

    # Tautology test MUST be rejected statically
    taut_tests = "\n".join([f"assert merge_adjacent_runs([{i}]) == merge_adjacent_runs([{i}])" for i in range(5)])
    ok_taut, reason_taut, _ = audit_azr_code_and_tests(prob, code, taut_tests)
    assert not ok_taut and reason_taut == "TAUTOLOGICAL_SELF_EQUALITY", f"Expected tautology reject, got {reason_taut}"

    # Anti-contamination guard MUST catch exact prompt replication and allow novel task
    guard = AntiContaminationGuard(
        heldout_prompts=["Write a function `has_close_elements(numbers, threshold)` to check if any two numbers are closer than threshold."],
        heldout_codes=["def has_close_elements(numbers, threshold):\n    for i in range(len(numbers)):\n        for j in range(i+1, len(numbers)):\n            if abs(numbers[i]-numbers[j]) < threshold:\n                return True\n    return False\n"],
    )
    ok_clean, r_clean, ov_n, ov_a = guard.check_and_register(meta["fn_name"], prob, code)
    assert ok_clean, f"Clean novel task falsely rejected: {r_clean}"
    ok_dup, r_dup, _, _ = guard.check_and_register(meta["fn_name"], prob, code)
    assert not ok_dup and "INTRA_POOL" in r_dup, f"Intra-pool duplicate not caught: {r_dup}"
    ok_leak, r_leak, _, _ = guard.check_and_register(
        "has_close_elements",
        "Write a function `has_close_elements(numbers, threshold)` to check if any two numbers are closer than threshold.",
        "def has_close_elements(a, t):\n    return False\n",
    )
    assert not ok_leak and "HELDOUT" in r_leak, f"Held-out contamination not caught: {r_leak}"

    # Bandit update moves probability mass to higher-reward category
    bandit = AZRProposerBandit()
    p0 = bandit.probs()
    bandit.update({"str_sliding": [1.0, 1.0, 0.75], "mat_grid": [0.0, 0.0, 0.0]}, round_idx=1)
    p1 = bandit.probs()
    assert p1["str_sliding"] > p0["str_sliding"] and p1["mat_grid"] < p0["mat_grid"], "Bandit update direction failed"
    assert min(p1.values()) >= bandit.min_prob - 1e-6, "Entropy floor violated"

    # Dual-format check never leaks function body
    doc_prompt = build_azr_dual_format_prompt(meta["fn_name"], meta["signature"], prob, code, style="docstring")
    assert "cur, cnt = nums[0], 1" not in doc_prompt and '"""' in doc_prompt, "Docstring prompt leaked body!"

    # V2 Execution-Oracle self-test (NO hand-computed outputs!)
    raw_oracle = (
        "PROBLEM:\n"
        "Write a function `sliding_window_max(nums, k)` that returns a list containing the maximum value "
        "in each contiguous window of size `k`. Return an empty list if `nums` is empty or `k <= 0` or `k > len(nums)`.\n\n"
        "CODE:\n```python\n"
        "from collections import deque\n"
        "def sliding_window_max(nums, k):\n"
        "    if not nums or k <= 0 or k > len(nums):\n"
        "        return []\n"
        "    dq = deque()\n"
        "    out = []\n"
        "    for i, x in enumerate(nums):\n"
        "        while dq and dq[0] <= i - k:\n"
        "            dq.popleft()\n"
        "        while dq and nums[dq[-1]] <= x:\n"
        "            dq.pop()\n"
        "        dq.append(i)\n"
        "        if i >= k - 1:\n"
        "            out.append(nums[dq[0]])\n"
        "    return out\n"
        "```\n\n"
        "INPUTS:\n```python\n"
        "TEST_INPUTS = [\n"
        "    ([], 3),\n"
        "    ([1, 3, -1, -3, 5, 3, 6, 7], 3),\n"
        "    ([4, 2, 12, 3], 1),\n"
        "    ([5, 5, 5, 5], 2),\n"
        "    ([9, 8, 7, 6], 4),\n"
        "    ([1, 2], 5),\n"
        "]\n"
        "```\n"
    )
    op = parse_oracle_azr_proposal(raw_oracle)
    assert op is not None, "Failed to parse V2 Execution-Oracle proposal!"
    op_prob, op_code, op_fn, op_inps = op
    ok_os, r_os, ometa = audit_oracle_code_and_inputs(op_prob, op_code, op_inps, min_inputs=5)
    assert ok_os, f"V2 Oracle static audit failed: {r_os}"
    ok_syn, r_syn, synth_tests, io_list = synthesize_oracle_tests_sandbox(op_code, op_fn, ometa["clean_inputs"], min_passed=5)
    assert ok_syn and len(io_list) == 6, f"V2 Oracle synthesis failed: {r_syn}"
    ok_mut_o, r_mut_o = verify_azr_proposal_sandbox(op_code, synth_tests, op_fn, ometa["signature"], run_python_sandbox)
    assert ok_mut_o, f"V2 Oracle synthesized tests failed mutation check: {r_mut_o}"
    disambig = build_io_disambiguated_prompt(op_prob, op_fn, io_list[:2])
    assert "sliding_window_max" in disambig and "->" in disambig, "I/O disambiguation failed!"

    print(
        f"[Gate L3-0 + L3-V2 PASS] AZR self-check passed "
        f"(clean_ngram={ov_n}, clean_ast={ov_a}, oracle_io={len(io_list)}, top_cat={max(p1.items(), key=lambda x: x[1])})"
    )


if __name__ == "__main__":
    _self_test()
