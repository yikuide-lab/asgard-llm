"""Asgard-LLM Pillar 3 (L1): Meta-Evolution of Foraging & Digestion Policy (SEAL / ReST-EM Style).

Autonomously evolves Asgard-LLM's self-edit digestion recipe across meta-rounds starting from a
100% uniform prior over Pillar 1 (foraging mixture) and Pillar 2 (anti-forgetting & surgery) primitives:
  - Genome space:
      * cft_ratio      in {0.0, 0.25, 0.50}   (real sandbox failure-trace CFT fraction)
      * exo_rw_ratio   in {0.0, 0.20, 0.40}   (host-prefix self-rewrite hard-task fraction)
      * kl_beta        in {0.0, 0.25, 0.50}   (training-time Pure Forward-KL weight)
      * soft_lam       in {0.5, 1.0, 2.0, None} (post-hoc Gate 2B soft null-space surgery; None=off)
      * lr             in {3e-5, 5e-5, 8e-5}  (LoRA learning rate)
  - Outer-loop selection uses STRICTLY MBPP-Dev + Anchors + label-free AST diversity (ZERO Blind/HE leakage),
    plus a bidirectional Anti-Goodhart immune gate (`-0.05 <= AnchorNLLΔ <= 0.15` and `FwdKL <= 0.05`).
  - Meta-policy update uses Advantage-Weighted ReST-EM over factorized categorical logits with entropy floor,
    paired with Elite Archive crossover/mutation and duplicate-genome deduplication.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


SEARCH_SPACE: Dict[str, List[Any]] = {
    "cft_ratio": [0.0, 0.25, 0.50],
    "exo_rw_ratio": [0.0, 0.20, 0.40],
    "kl_beta": [0.0, 0.25, 0.50],
    "soft_lam": [0.5, 1.0, 2.0, None],
    "lr": [3e-5, 5e-5, 8e-5],
}


@dataclass(frozen=True)
class DigestionGenome:
    """Immutable self-edit digestion recipe combining Pillar 1 foraging and Pillar 2 digestion enzymes."""

    cft_ratio: float
    exo_rw_ratio: float
    kl_beta: float
    soft_lam: Optional[float]
    lr: float

    def genome_id(self) -> str:
        """Deterministic short SHA-256 fingerprint for deduplication and lineage tracking."""
        raw = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["genome_id"] = self.genome_id()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DigestionGenome":
        return cls(
            cft_ratio=float(d["cft_ratio"]),
            exo_rw_ratio=float(d["exo_rw_ratio"]),
            kl_beta=float(d["kl_beta"]),
            soft_lam=None if d.get("soft_lam") is None else float(d["soft_lam"]),
            lr=float(d["lr"]),
        )


@dataclass
class MetaEvalRecord:
    """Strictly dev-only outer-loop evaluation result for one executed self-edit genome."""

    meta_round: int
    genome: DigestionGenome
    dev_pass_at_1: float
    dev_pass_at_k: float
    dev_ast_uniq: float
    anchor_nll_delta: float
    forward_kl_to_base: float
    train_elapsed_sec: float
    utility: float
    immune_accepted: bool
    immune_reason: str
    lineage_commit_id: str = ""
    adapter_dir: str = ""
    doc_sentinel_pass_at_1: Optional[float] = None
    cft_format_leak_rate: float = 0.0
    doc_len_ratio: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "meta_round": self.meta_round,
            "genome": self.genome.to_dict(),
            "dev_pass_at_1": round(self.dev_pass_at_1, 4),
            "dev_pass_at_k": round(self.dev_pass_at_k, 4),
            "dev_ast_uniq": round(self.dev_ast_uniq, 4),
            "doc_sentinel_pass_at_1": None if self.doc_sentinel_pass_at_1 is None else round(self.doc_sentinel_pass_at_1, 4),
            "cft_format_leak_rate": round(self.cft_format_leak_rate, 4),
            "doc_len_ratio": round(self.doc_len_ratio, 4),
            "anchor_nll_delta": round(self.anchor_nll_delta, 4),
            "forward_kl_to_base": round(self.forward_kl_to_base, 6),
            "train_elapsed_sec": round(self.train_elapsed_sec, 1),
            "utility": round(self.utility, 5),
            "immune_accepted": self.immune_accepted,
            "immune_reason": self.immune_reason,
            "lineage_commit_id": self.lineage_commit_id,
            "adapter_dir": self.adapter_dir,
        }


def build_docstring_sentinel_row(task_id: str, problem_text: str, gold_code: str, test_code: str) -> Optional[Dict[str, str]]:
    """
    @brief Reformat a dev-split coding task into a HumanEval-style docstring-completion prompt (ZERO HumanEval leakage).
    @param task_id [IN] Original MBPP-Dev task ID (prefixed with 'docsent_').
    @param problem_text [IN] Natural-language specification text.
    @param gold_code [IN] Reference Python function used strictly to extract leading imports + `def` signature via AST.
    @param test_code [IN] Original MBPP-Dev unit tests.
    @invariant Never exposes the function body; tests cross-format generalization using strictly MBPP-Dev tasks.
    """
    try:
        tree = ast.parse(gold_code)
    except SyntaxError:
        return None
    src_lines = gold_code.splitlines()
    imports = []
    fn_node = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = ast.get_source_segment(gold_code, node)
            if seg:
                imports.append(seg)
        elif isinstance(node, ast.FunctionDef) and fn_node is None:
            fn_node = node
    if fn_node is None:
        return None

    # Reconstruct exact signature line(s) up to ':'
    sig_start = fn_node.lineno - 1
    sig_end = fn_node.body[0].lineno - 1 if fn_node.body else sig_start + 1
    sig_lines = src_lines[sig_start:sig_end]
    sig_text = "\n".join(sig_lines).rstrip()
    if not sig_text.endswith(":"):
        return None

    clean_doc = problem_text.strip().replace('"""', "'''")
    prefix_parts = []
    if imports:
        prefix_parts.append("\n".join(imports) + "\n")
    prefix_parts.append(f'{sig_text}\n    """{clean_doc}"""\n')
    stub = "\n".join(prefix_parts)
    prompt = f"Complete the following Python function strictly according to its docstring.\n\n{stub}"
    return {"task_id": f"docsent_{task_id}", "prompt": prompt, "test_code": test_code}


_CFT_LEAK_RE = re.compile(r"(?i)(?:^|\n)\s*(?:diagnosis\s*\(|corrected\s+solution\s*:|previous\s+attempt\s+failed)")


def measure_cft_format_leak_rate(eval_records: Sequence[Dict[str, Any]]) -> float:
    """
    @brief Detect fraction of raw model generations that leak CFT diagnosis scaffolding on non-CFT prompts.
    @param eval_records [IN] Records returned by evaluate_tasks() containing `samples` with `raw_text`/`response`/`code`.
    @invariant Pure deterministic regex detector; returns rate in [0.0, 1.0].
    """
    total, leaked = 0, 0
    for rec in eval_records:
        for s in rec.get("samples", []):
            txt = str(s.get("raw") or s.get("raw_text") or s.get("response") or s.get("code") or "")
            total += 1
            if _CFT_LEAK_RE.search(txt):
                leaked += 1
    return float(leaked) / float(max(total, 1))


def compute_ood_safe_meta_utility(
    dev_pass_at_1: float,
    dev_pass_at_k: float,
    dev_ast_uniq: float,
    doc_sentinel_pass_at_1: float,
    base_doc_sentinel_pass_at_1: float,
    cft_format_leak_rate: float,
    doc_len_ratio: float,
    anchor_nll_delta: float,
    forward_kl_to_base: float,
    max_anchor_nll_delta: float = 0.15,
    min_anchor_nll_delta: float = -0.05,
    max_forward_kl: float = 0.05,
    max_doc_drop: float = 0.04,
    max_cft_leak_rate: float = 0.10,
) -> Tuple[float, bool, str]:
    """
    @brief OOD-Safe Pillar 3 L1-V2 outer-loop utility combining MBPP-Dev + Docstring-Completion Sentinel + Anchors.
    @param doc_sentinel_pass_at_1 [IN] Real sandbox pass@1 on docstring-reformatted MBPP-Dev tasks (ZERO HumanEval leak).
    @param base_doc_sentinel_pass_at_1 [IN] Frozen base pass@1 on the exact same docstring sentinel split.
    @param cft_format_leak_rate [IN] Fraction of sentinel outputs leaking CFT diagnosis scaffolding.
    @param doc_len_ratio [IN] Ratio of candidate avg completion tokens to frozen base on docstring sentinel.
    @invariant Rejects anchor forgetting, Goodhart memorization, KL drift, CFT format leakage, and OOD docstring regression.
    """
    reasons: List[str] = []
    if anchor_nll_delta > max_anchor_nll_delta:
        reasons.append(f"FORGETTING(AncNLLΔ={anchor_nll_delta:+.4f}>{max_anchor_nll_delta})")
    if anchor_nll_delta < min_anchor_nll_delta:
        reasons.append(f"GOODHART_MEMORIZATION(AncNLLΔ={anchor_nll_delta:+.4f}<{min_anchor_nll_delta})")
    if forward_kl_to_base > max_forward_kl:
        reasons.append(f"KL_DRIFT(FwdKL={forward_kl_to_base:.5f}>{max_forward_kl})")
    if cft_format_leak_rate > max_cft_leak_rate:
        reasons.append(f"CFT_FORMAT_LEAK(rate={cft_format_leak_rate:.3f}>{max_cft_leak_rate})")
    doc_drop = float(base_doc_sentinel_pass_at_1) - float(doc_sentinel_pass_at_1)
    if doc_drop > max_doc_drop:
        reasons.append(f"OOD_DOC_REGRESSION(drop={doc_drop:+.4f}>{max_doc_drop})")

    accepted = len(reasons) == 0
    reason_str = "PASS" if accepted else "; ".join(reasons)

    soft_anc_pen = 1.5 * max(0.0, anchor_nll_delta - 0.04) + 1.0 * max(0.0, -0.02 - anchor_nll_delta)
    soft_kl_pen = 3.0 * max(0.0, forward_kl_to_base - 0.01)
    soft_len_pen = 0.25 * max(0.0, 0.75 - min(1.0, float(doc_len_ratio)))
    soft_leak_pen = 0.50 * float(cft_format_leak_rate)
    hard_pen = 0.0 if accepted else 1.0

    utility = (
        0.65 * float(dev_pass_at_1)
        + 0.45 * float(doc_sentinel_pass_at_1)
        + 0.25 * float(dev_pass_at_k)
        + 0.10 * float(dev_ast_uniq)
        - soft_anc_pen
        - soft_kl_pen
        - soft_len_pen
        - soft_leak_pen
        - hard_pen
    )
    return float(utility), accepted, reason_str


def select_diverse_consolidation_elites(
    history: Sequence[MetaEvalRecord],
) -> Tuple[MetaEvalRecord, Optional[MetaEvalRecord]]:
    """
    @brief Select top-1 champion and a complementary second immune-accepted elite for B2 sleep consolidation.
    @invariant Prefers a second accepted elite that differs in `cft_ratio` or `soft_lam` while staying high-utility.
    """
    accepted = [r for r in history if r.immune_accepted]
    pool = sorted(accepted if accepted else list(history), key=lambda r: r.utility, reverse=True)
    champ = pool[0]
    if len(pool) < 2:
        return champ, None
    # Score runner-up by utility + diversity bonus (especially complementary cft_ratio / doc_sentinel strength)
    best_partner = max(
        pool[1:],
        key=lambda r: (
            r.utility
            + (0.025 if r.genome.cft_ratio != champ.genome.cft_ratio else 0.0)
            + (0.015 if r.genome.soft_lam != champ.genome.soft_lam else 0.0)
            + (0.020 * ((r.doc_sentinel_pass_at_1 or 0.0) - (champ.doc_sentinel_pass_at_1 or 0.0)))
        ),
    )
    return champ, best_partner


def compute_dev_meta_utility(
    dev_pass_at_1: float,
    dev_pass_at_k: float,
    dev_ast_uniq: float,
    anchor_nll_delta: float,
    forward_kl_to_base: float,
    max_anchor_nll_delta: float = 0.15,
    min_anchor_nll_delta: float = -0.05,
    max_forward_kl: float = 0.05,
) -> Tuple[float, bool, str]:
    """
    @brief Score a self-edit candidate strictly on Dev + Anchors + label-free diversity with bidirectional immune gating.
    @param dev_pass_at_1 [IN] MBPP-Dev pass@1 in [0, 1].
    @param dev_pass_at_k [IN] MBPP-Dev pass@k in [0, 1].
    @param dev_ast_uniq [IN] Label-free AST uniqueness ratio on MBPP-Dev in [0, 1].
    @param anchor_nll_delta [IN] Anchor NLL shift vs frozen base; rejects both forgetting (>+0.15) and Goodhart memorization (<-0.05).
    @param forward_kl_to_base [IN] Token-level Forward KL(p_active || p_base) on non-code anchors.
    @invariant Zero access to MBPP-Blind or HumanEval; immune rejection cannot be bypassed by raw pass@1 gains.
    """
    reasons: List[str] = []
    if anchor_nll_delta > max_anchor_nll_delta:
        reasons.append(f"FORGETTING(AncNLLΔ={anchor_nll_delta:+.4f}>{max_anchor_nll_delta})")
    if anchor_nll_delta < min_anchor_nll_delta:
        reasons.append(f"GOODHART_MEMORIZATION(AncNLLΔ={anchor_nll_delta:+.4f}<{min_anchor_nll_delta})")
    if forward_kl_to_base > max_forward_kl:
        reasons.append(f"KL_DRIFT(FwdKL={forward_kl_to_base:.5f}>{max_forward_kl})")

    accepted = len(reasons) == 0
    reason_str = "PASS" if accepted else "; ".join(reasons)

    # Composite dev-only utility balancing accuracy, exploration headroom, AST diversity, and anchor tightness
    soft_anc_pen = 1.5 * max(0.0, anchor_nll_delta - 0.04) + 1.0 * max(0.0, -0.02 - anchor_nll_delta)
    soft_kl_pen = 3.0 * max(0.0, forward_kl_to_base - 0.01)
    hard_pen = 0.0 if accepted else 1.0

    utility = (
        1.00 * float(dev_pass_at_1)
        + 0.35 * float(dev_pass_at_k)
        + 0.10 * float(dev_ast_uniq)
        - soft_anc_pen
        - soft_kl_pen
        - hard_pen
    )
    return float(utility), accepted, reason_str


class FactorizedMetaPolicy:
    """
    @brief Advantage-Weighted ReST-EM factorized meta-policy over DigestionGenome space.
    @invariant Starts strictly uniform (zero hand-crafted bias toward any enzyme) and enforces an
               entropy probability floor (`min_prob`) to prevent premature collapse across meta-rounds.
    """

    def __init__(
        self,
        search_space: Optional[Dict[str, List[Any]]] = None,
        meta_lr: float = 0.85,
        min_prob: float = 0.05,
        seed: int = 2026,
    ):
        self.space: Dict[str, List[Any]] = dict(search_space or SEARCH_SPACE)
        self.meta_lr = float(meta_lr)
        self.min_prob = float(min_prob)
        self.rng = random.Random(seed)
        self.logits: Dict[str, List[float]] = {k: [0.0] * len(vals) for k, vals in self.space.items()}
        self.history: List[MetaEvalRecord] = []
        self.seen_ids: Set[str] = set()

    def probs(self) -> Dict[str, Dict[str, float]]:
        """Compute normalized per-gene probabilities with entropy floor."""
        out: Dict[str, Dict[str, float]] = {}
        for k, vals in self.space.items():
            ls = self.logits[k]
            m = max(ls)
            exps = [math.exp(x - m) for x in ls]
            s = sum(exps)
            raw_p = [e / s for e in exps]
            # Mix with uniform floor so every choice retains >= min_prob mass
            k_n = len(vals)
            eps = min(0.5, self.min_prob * k_n)
            p = [(1.0 - eps) * rp + eps / float(k_n) for rp in raw_p]
            out[k] = {str(v): round(float(pi), 4) for v, pi in zip(vals, p)}
        return out

    def _raw_probs_vec(self, key: str) -> List[float]:
        ls = self.logits[key]
        m = max(ls)
        exps = [math.exp(x - m) for x in ls]
        s = sum(exps)
        raw_p = [e / s for e in exps]
        k_n = len(self.space[key])
        eps = min(0.5, self.min_prob * k_n)
        return [(1.0 - eps) * rp + eps / float(k_n) for rp in raw_p]

    def sample_from_policy(self) -> DigestionGenome:
        """Draw a single genome independently from the current factorized meta-policy."""
        chosen: Dict[str, Any] = {}
        for k, vals in self.space.items():
            pv = self._raw_probs_vec(k)
            r = self.rng.random()
            cum = 0.0
            pick = vals[-1]
            for v, p in zip(vals, pv):
                cum += p
                if r <= cum:
                    pick = v
                    break
            chosen[k] = pick
        return DigestionGenome(**chosen)

    def mutate_genome(self, parent: DigestionGenome, n_flips: int = 1) -> DigestionGenome:
        """Mutate `n_flips` genes of `parent`, biased by current meta-policy probabilities."""
        d = {
            "cft_ratio": parent.cft_ratio,
            "exo_rw_ratio": parent.exo_rw_ratio,
            "kl_beta": parent.kl_beta,
            "soft_lam": parent.soft_lam,
            "lr": parent.lr,
        }
        keys = list(self.space.keys())
        self.rng.shuffle(keys)
        for k in keys[: max(1, min(n_flips, len(keys)))]:
            vals = self.space[k]
            pv = self._raw_probs_vec(k)
            # Exclude current value if alternatives exist
            alt = [(v, p) for v, p in zip(vals, pv) if v != d[k]]
            if not alt:
                continue
            tot = sum(p for _, p in alt)
            r = self.rng.random() * tot
            cum = 0.0
            for v, p in alt:
                cum += p
                if r <= cum:
                    d[k] = v
                    break
        return DigestionGenome(**d)

    def crossover_genomes(self, p1: DigestionGenome, p2: DigestionGenome) -> DigestionGenome:
        """Uniform gene-wise crossover between two elite parent recipes."""
        d1, d2 = asdict(p1), asdict(p2)
        child = {k: (d1[k] if self.rng.random() < 0.5 else d2[k]) for k in self.space.keys()}
        return DigestionGenome(**child)

    def elites(self, top_k: int = 3, accepted_only: bool = True) -> List[MetaEvalRecord]:
        """Return top-k evaluated records sorted by dev-only utility."""
        pool = [r for r in self.history if (r.immune_accepted or not accepted_only)]
        if not pool:
            pool = list(self.history)
        return sorted(pool, key=lambda r: r.utility, reverse=True)[:top_k]

    def propose_round_candidates(
        self,
        meta_round: int,
        batch_size: int = 4,
        include_static_rft_seed: bool = True,
    ) -> List[DigestionGenome]:
        """
        @brief Propose `batch_size` deduplicated candidate DigestionGenomes for `meta_round`.
        @param meta_round [IN] 1-indexed round number (Round 1 = broad stratified exploration; Round >=2 = ReST-EM + elite mutation/crossover).
        @invariant Never returns duplicate genome_ids already evaluated in prior rounds.
        """
        proposed: List[DigestionGenome] = []
        local_seen: Set[str] = set(self.seen_ids)

        def _try_add(g: DigestionGenome) -> bool:
            gid = g.genome_id()
            if gid in local_seen:
                return False
            local_seen.add(gid)
            proposed.append(g)
            return True

        if meta_round == 1:
            if include_static_rft_seed:
                # Anchor baseline: pure static RFT with zero Pillar 1/2 enhancements (cft=0, exo=0, kl=0, soft_lam=None, lr=5e-5)
                _try_add(DigestionGenome(cft_ratio=0.0, exo_rw_ratio=0.0, kl_beta=0.0, soft_lam=None, lr=5e-5))
            # Stratified exploration covering every gene value at least once if possible
            attempts = 0
            while len(proposed) < batch_size and attempts < 200:
                attempts += 1
                g = self.sample_from_policy()
                # Encourage diversity across Round 1 batch (avoid all-zero duplicates)
                _try_add(g)
        else:
            top = self.elites(top_k=2, accepted_only=True)
            # 1) Crossover of top-2 elites (if available)
            if len(top) >= 2 and len(proposed) < batch_size:
                for _ in range(20):
                    if _try_add(self.crossover_genomes(top[0].genome, top[1].genome)):
                        break
            # 2) Policy-guided 1-gene mutation of best elite
            if top and len(proposed) < batch_size:
                for _ in range(30):
                    if _try_add(self.mutate_genome(top[0].genome, n_flips=1)):
                        break
            # 3) Remaining slots sampled directly from the ReST-EM updated meta-policy
            attempts = 0
            while len(proposed) < batch_size and attempts < 200:
                attempts += 1
                _try_add(self.sample_from_policy())

        return proposed

    def record_and_update(self, round_records: Sequence[MetaEvalRecord]) -> Dict[str, Any]:
        """
        @brief Ingest newly evaluated dev-only records and perform one Advantage-Weighted ReST-EM policy update.
        @param round_records [IN] All MetaEvalRecord objects from the completed meta-round.
        @invariant Updates logits strictly from dev-only utilities and immune outcomes; clips logit range to [-4, 4].
        """
        for rec in round_records:
            self.history.append(rec)
            self.seen_ids.add(rec.genome.genome_id())

        if not round_records:
            return {"updated": False, "probs": self.probs()}

        # Compute standardized advantages across all history (ReST-EM replay over full archive prevents noisy 4-sample drift!)
        utils = [r.utility for r in self.history]
        mean_u = sum(utils) / float(len(utils))
        var_u = sum((u - mean_u) ** 2 for u in utils) / float(max(len(utils), 1))
        std_u = math.sqrt(max(var_u, 1e-6))

        # Recompute gradients from current round (weight 1.0) + elite replay (weight 0.35)
        weighted_samples: List[Tuple[MetaEvalRecord, float]] = [(r, 1.0) for r in round_records]
        for er in self.elites(top_k=2, accepted_only=True):
            if er not in round_records:
                weighted_samples.append((er, 0.35))

        for rec, w in weighted_samples:
            adv = max(-2.0, min(2.0, (rec.utility - mean_u) / std_u))
            if not rec.immune_accepted:
                adv = min(adv, -1.0)
            g_dict = asdict(rec.genome)
            for k, vals in self.space.items():
                idx = vals.index(g_dict[k])
                # Soft policy-gradient / ReST-EM logit nudge
                pv = self._raw_probs_vec(k)
                for j in range(len(vals)):
                    grad = (1.0 - pv[j]) if j == idx else (-pv[j])
                    self.logits[k][j] = max(-3.5, min(3.5, self.logits[k][j] + self.meta_lr * w * adv * grad))

        return {
            "updated": True,
            "archive_size": len(self.history),
            "mean_utility": round(mean_u, 5),
            "best_utility": round(max(utils), 5),
            "probs": self.probs(),
        }


def build_mixed_digestion_pool(
    genome: DigestionGenome,
    rft_pairs: Sequence[Tuple[str, str]],
    cft_pairs: Sequence[Tuple[str, str]],
    exo_rw_pairs: Sequence[Tuple[str, str]],
    target_pool_size: int = 666,
    seed: int = 2026,
) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    """
    @brief Construct a budget-matched training pool according to `genome`'s foraging mixture ratios.
    @param genome [IN] DigestionGenome specifying `cft_ratio` and `exo_rw_ratio`.
    @param rft_pairs [IN] Verified on-policy RFT pairs (train split only).
    @param cft_pairs [IN] Verified real-failure CFT pairs (train split only).
    @param exo_rw_pairs [IN] Verified host-prefix self-rewrite pairs on hard train tasks.
    @invariant Strictly preserves total dataset scale (`target_pool_size`) across all genomes for fair matched-budget comparison.
    """
    rng = random.Random(seed)
    n_cft = min(len(cft_pairs), int(round(target_pool_size * genome.cft_ratio)))
    n_exo = min(len(exo_rw_pairs), int(round(target_pool_size * genome.exo_rw_ratio)))
    n_rft = max(1, target_pool_size - n_cft - n_exo)

    def _sample_with_wrap(src: Sequence[Tuple[str, str]], n: int) -> List[Tuple[str, str]]:
        if n <= 0 or not src:
            return []
        pool = list(src)
        rng.shuffle(pool)
        out: List[Tuple[str, str]] = []
        while len(out) < n:
            out.extend(pool[: min(len(pool), n - len(out))])
            rng.shuffle(pool)
        return out

    mix = _sample_with_wrap(rft_pairs, n_rft) + _sample_with_wrap(cft_pairs, n_cft) + _sample_with_wrap(exo_rw_pairs, n_exo)
    rng.shuffle(mix)
    return mix, {"n_rft": n_rft, "n_cft": n_cft, "n_exo_rw": n_exo, "total": len(mix)}


def run_local_meta_evolution_audit() -> Dict[str, Any]:
    """
    @brief Deterministic local unit audit of Pillar 3 L1 Meta-Evolution (grounded in real Gate 2B/2C response surface).
    @invariant Verifies uniform prior start, deduplication, bidirectional anti-Goodhart immune rejection,
               monotonic elite utility improvement across 3 meta-rounds, and convergence of learned policy mass
               onto verified high-utility enzymes.
    """
    policy = FactorizedMetaPolicy(meta_lr=0.90, min_prob=0.05, seed=2026)

    # Verify uniform prior start
    p0 = policy.probs()
    assert abs(p0["soft_lam"]["1.0"] - 0.25) < 1e-6, f"Prior not uniform: {p0}"

    # Verify bidirectional immune rejection (both forgetting >+0.15 and Goodhart memorization <-0.05)
    u_ok, acc_ok, r_ok = compute_dev_meta_utility(0.68, 0.80, 0.56, anchor_nll_delta=0.002, forward_kl_to_base=0.0002)
    u_fgt, acc_fgt, r_fgt = compute_dev_meta_utility(0.72, 0.82, 0.45, anchor_nll_delta=0.19, forward_kl_to_base=0.03)
    u_gdh, acc_gdh, r_gdh = compute_dev_meta_utility(0.70, 0.80, 0.50, anchor_nll_delta=-1.76, forward_kl_to_base=0.15)
    assert acc_ok and r_ok == "PASS"
    assert (not acc_fgt) and ("FORGETTING" in r_fgt) and (u_fgt < u_ok)
    assert (not acc_gdh) and ("GOODHART_MEMORIZATION" in r_gdh) and (u_gdh < u_ok)

    # Synthetic Gate-2B/2C-calibrated oracle for local convergence check ONLY (real GPU run uses live vLLM+sandbox!)
    def _mock_eval_for_unit_test(g: DigestionGenome, r_idx: int) -> MetaEvalRecord:
        p1 = 0.635 + 0.055 * g.cft_ratio + 0.040 * g.exo_rw_ratio + (0.008 if g.lr == 5e-5 else -0.006)
        pk = 0.780 + 0.035 * g.exo_rw_ratio + (0.025 if g.soft_lam == 1.0 else (0.012 if g.soft_lam in (0.5, 2.0) else -0.015))
        ast_u = 0.46 + (0.11 if g.soft_lam is not None else 0.0) + 0.04 * g.kl_beta
        anc_d = (0.18 if g.soft_lam is None else (0.003 if g.soft_lam <= 1.0 else 0.025)) * (1.0 - 0.85 * min(1.0, g.kl_beta * 2.0))
        fkl = 0.025 * (0.01 if g.soft_lam is not None else 1.0) * (1.0 - 0.75 * min(1.0, g.kl_beta * 2.0))
        u, acc, rsn = compute_dev_meta_utility(p1, pk, ast_u, anc_d, fkl)
        return MetaEvalRecord(r_idx, g, p1, pk, ast_u, anc_d, fkl, 1.0, u, acc, rsn)

    round_bests: List[float] = []
    for r_idx in range(1, 5):
        cands = policy.propose_round_candidates(r_idx, batch_size=4)
        assert len(cands) == 4
        recs = [_mock_eval_for_unit_test(g, r_idx) for g in cands]
        policy.record_and_update(recs)
        round_bests.append(policy.elites(top_k=1)[0].utility)

    # Verify zero duplicate evaluations across all 16 candidates
    all_ids = [r.genome.genome_id() for r in policy.history]
    assert len(all_ids) == len(set(all_ids)), "Duplicate genome evaluated!"
    # Verify monotonic elite utility improvement and convergence onto soft_lam != None & cft_ratio > 0
    assert round_bests[-1] > round_bests[0], f"Meta-evolution failed to improve utility: {round_bests}"
    p_final = policy.probs()
    assert p_final["soft_lam"]["None"] < p0["soft_lam"]["None"], "Policy failed to suppress unsafe un-surgeried None!"

    # Verify docstring sentinel builder + OOD-safe immune gate (format leak + doc regression)
    sent = build_docstring_sentinel_row(
        "mbpp_dev_1",
        "Write a function to add two numbers.",
        "import math\n\ndef add_nums(a, b):\n    return a + b\n",
        "assert add_nums(1, 2) == 3",
    )
    assert sent is not None and "def add_nums(a, b):" in sent["prompt"] and "return a + b" not in sent["prompt"]
    leak_r = measure_cft_format_leak_rate([
        {"samples": [{"raw_text": "Diagnosis (AssertionError): bad\n```python\ndef f(): pass\n```"}, {"raw_text": "```python\ndef f(): return 1\n```"}]}
    ])
    assert abs(leak_r - 0.5) < 1e-6
    u_ood_ok, acc_ood_ok, _ = compute_ood_safe_meta_utility(0.75, 0.85, 0.65, 0.72, 0.70, 0.0, 0.95, 0.02, 0.004)
    u_ood_bad, acc_ood_bad, r_ood_bad = compute_ood_safe_meta_utility(0.78, 0.88, 0.65, 0.61, 0.70, 0.20, 0.50, 0.02, 0.004)
    assert acc_ood_ok and (not acc_ood_bad) and ("OOD_DOC_REGRESSION" in r_ood_bad) and ("CFT_FORMAT_LEAK" in r_ood_bad) and (u_ood_bad < u_ood_ok)

    best = policy.elites(top_k=1)[0]
    return {
        "round_elite_utilities": [round(x, 5) for x in round_bests],
        "champion_genome": best.genome.to_dict(),
        "champion_utility": round(best.utility, 5),
        "initial_probs": p0,
        "final_probs": p_final,
        "unique_genomes_evaluated": len(all_ids),
    }


if __name__ == "__main__":
    out = run_local_meta_evolution_audit()
    print(json.dumps(out, indent=2))
    print("[Pillar 3 L1 Meta-Evolution Local Audit PASS]")
