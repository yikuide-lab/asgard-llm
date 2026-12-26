#!/usr/bin/env python3
"""
Asgard-LLM Minimal Viable Self-Boost Kernel (MVK v2 - Gate 0 & Gate 1)
新增特性：
  1. 每代原子写入 state.json（记录 last_completed_gen、cumulative_pool、model_id、train_mode）并 fsync 刷盘至 Google Drive
  2. 代内训练集采样结果缓存（gen_{g}_train_samples.jsonl），避免在训练/盲测阶段断连后重复采样
  3. 统一使用 PEFT "default" 适配器平铺保存，支持 --resume 从 lora_gen_{k} 无缝恢复续训
  4. 恢复时自动清理 metrics.csv 中未完成代次的残留/重复行
"""
from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


# =============================================================================
# 1. 数据与原子落盘原语（适配 Google Drive FUSE 挂载防损坏）
# =============================================================================

@dataclass
class CodeTask:
    task_id: str
    prompt: str
    test_code: str


CSV_FIELDNAMES = [
    "generation", "train_mode", "train_tasks_solved", "train_pass_at_1", "train_pass_at_k",
    "train_samples_used", "train_opt_steps", "train_loss",
    "dev_pass_at_1", "blind_pass_at_1", "blind_pass_at_k",
    "blind_ast_unique_ratio", "blind_avg_tokens", "humaneval_pass_at_1",
    "anchor_nll", "forward_kl_to_base", "elapsed_sec",
]


def atomic_write_text(path: Path, content: str) -> None:
    """先写临时文件 + flush + fsync，再原子 os.replace，避免断连产生半截 JSON/CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def atomic_write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def sanitize_metrics_csv(csv_path: Path, max_completed_gen: int) -> None:
    """恢复时裁剪 metrics.csv：仅保留 generation <= max_completed_gen 且按代去重。"""
    kept_by_gen: Dict[int, Dict[str, str]] = {}
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    g = int(row["generation"])
                except Exception:
                    continue
                if 0 <= g <= max_completed_gen:
                    kept_by_gen[g] = row
    tmp = csv_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for g in sorted(kept_by_gen.keys()):
            writer.writerow(kept_by_gen[g])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, csv_path)


def append_metrics_row(csv_path: Path, row: Dict[str, Any]) -> None:
    """读取去重后原子重写，确保不会出现同代重复行且立即可见于 Drive。"""
    rows_by_gen: Dict[int, Dict[str, Any]] = {}
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    rows_by_gen[int(r["generation"])] = r
                except Exception:
                    pass
    rows_by_gen[int(row["generation"])] = row
    tmp = csv_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for g in sorted(rows_by_gen.keys()):
            writer.writerow(rows_by_gen[g])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, csv_path)


def resolve_peft_ckpt_dir(ckpt_dir: Path) -> Path:
    """兼容平铺目录 (adapter_config.json) 与嵌套命名子目录。"""
    if (ckpt_dir / "adapter_config.json").exists():
        return ckpt_dir
    for sub in sorted(ckpt_dir.iterdir()):
        if sub.is_dir() and (sub / "adapter_config.json").exists():
            return sub
    raise FileNotFoundError(f"No adapter_config.json found under {ckpt_dir}")


def load_tasks_jsonl(path: str, limit: int = 0) -> List[CodeTask]:
    tasks: List[CodeTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            tasks.append(CodeTask(str(obj["task_id"]), str(obj["prompt"]), str(obj["test_code"])))
            if limit > 0 and len(tasks) >= limit:
                break
    return tasks


def load_anchors_jsonl(path: str) -> List[str]:
    texts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts.append(str(obj["text"] if isinstance(obj, dict) else obj))
    return texts


def default_anchors() -> List[str]:
    """Offline fallback anchor set (36 diverse passages). For formal Gate 1 runs pass --anchor-jsonl with >=128 fixed passages."""
    return [
        "In thermodynamics, the second law states that the total entropy of an isolated system can never decrease over time, though local decreases are possible when coupled to a larger entropy increase elsewhere.",
        "Archaea possess ether-linked isoprenoid membrane lipids that resist thermal hydrolysis and minimize transmembrane proton leakage compared to bacterial ester-linked fatty acid membranes.",
        "When designing a relational database schema, third normal form eliminates transitive dependencies of non-key attributes on candidate keys while preserving lossless join decompositions.",
        "The time complexity of binary search on a sorted array of length n is O(log n) in the worst case, because each comparison halves the remaining candidate interval.",
        "Bayesian inference updates a prior probability distribution over latent hypotheses into a posterior distribution proportional to the product of the prior and the observed data likelihood.",
        "Byzantine fault tolerance requires more than two-thirds honest participants in asynchronous partially connected consensus networks when no external trusted coordinator exists.",
        "Linear algebra represents transformations between finite-dimensional vector spaces as matrices, where composition corresponds to matrix multiplication and invertibility corresponds to non-zero determinant.",
        "In operating systems, virtual memory translates logical addresses into physical frames via page tables, accelerating repeated lookups with a translation lookaside buffer.",
        "Photosynthesis converts solar energy into chemical energy inside chloroplasts, fixing atmospheric carbon dioxide into carbohydrates while releasing molecular oxygen.",
        "The central limit theorem states that the properly normalized sum of independent identically distributed random variables with finite variance converges in distribution to a normal distribution.",
        "Public-key cryptography relies on trapdoor one-way functions so that encryption can use a published key while decryption requires a privately held secret key.",
        "In macroeconomics, monetary policy adjusts short-term interest rates and reserve requirements to stabilize inflation expectations and smooth cyclical fluctuations in output.",
        "DNA replication proceeds semiconservatively in the five-prime to three-prime direction, requiring Okazaki fragments on the lagging strand joined by DNA ligase.",
        "TCP congestion control balances link utilization and fairness through slow start, congestion avoidance, fast retransmit, and additive-increase multiplicative-decrease dynamics.",
        "In differential geometry, a geodesic generalizes the notion of a straight line to curved manifolds as a locally length-minimizing curve with zero covariant acceleration.",
        "Spectral graph theory relates structural properties such as connectivity, cuts, and expansion to the eigenvalues and eigenvectors of the graph Laplacian matrix.",
        "Cache coherency protocols like MESI ensure multiple processor cores observe a consistent view of shared memory locations by tracking modified, exclusive, shared, and invalid states.",
        "The principle of least action derives equations of motion by finding trajectories along which the action integral is stationary with respect to small perturbations.",
        "In compiler construction, static single assignment form ensures every variable is assigned exactly once, simplifying data-flow analysis, dead-code elimination, and register allocation.",
        "Ocean thermohaline circulation transports heat from equatorial latitudes toward the poles, driven by global gradients in seawater temperature and salinity.",
        "Convex optimization guarantees that any local minimum of a convex objective over a convex feasible set is also a global minimum, enabling efficient interior-point solvers.",
        "In linguistics, morphology studies the internal structure of words and how morphemes combine through inflection, derivation, and compounding to express grammatical meaning.",
        "Protein folding transforms a linear polypeptide sequence into a three-dimensional native conformation governed by hydrophobic collapse, hydrogen bonding, and disulfide bridges.",
        "Distributed consensus algorithms such as Raft achieve replicated state machine safety by electing a single leader per term and committing log entries once replicated on a quorum.",
        "Fourier analysis decomposes a periodic or square-integrable signal into orthogonal sinusoidal components, revealing its frequency spectrum and energy distribution.",
        "In game theory, a Nash equilibrium is a strategy profile where no player can strictly improve their expected payoff by unilaterally deviating from their chosen action.",
        "Electrochemical cells convert chemical free energy into electrical work by coupling oxidation at the anode with reduction at the cathode across an ion-conducting electrolyte.",
        "Statistical hypothesis testing controls the Type I error rate through the significance level alpha, while statistical power measures the probability of rejecting a false null hypothesis.",
        "In computer architecture, out-of-order execution hides memory and arithmetic latency by dispatching independent instructions dynamically while committing results in program order.",
        "Tectonic plates move atop the ductile asthenosphere, forming mountain ranges at convergent boundaries, mid-ocean ridges at divergent boundaries, and faults along transform margins.",
        "Information theory defines Shannon entropy as the expected number of bits needed to encode outcomes from a discrete probability distribution using an optimal prefix-free code.",
        "In probability theory, a Markov chain satisfies the memoryless property because the distribution of the next state depends solely on the current state rather than the full history.",
        "Numerical linear algebra favors QR factorization and singular value decomposition over forming normal equations explicitly, because squaring the condition number amplifies rounding error.",
        "In urban planning, transit-oriented development concentrates mixed-use housing and commerce near high-capacity public rail stations to reduce commute distances and emissions.",
        "Quantum entanglement creates non-classical correlations between composite system subsystems that cannot be factored into independent local state descriptions.",
        "In software engineering, idempotent operations produce the same final state whether executed once or multiple times, simplifying retries and recovery after transient network failures.",
    ]


def build_resume_fingerprint(args: argparse.Namespace) -> Dict[str, Any]:
    """Canonical config fingerprint stored in state.json to block accidental cross-config resume."""
    eff_alpha = args.lora_alpha if args.lora_alpha > 0 else (2 * args.lora_r)
    return {
        "model_id": args.model_id,
        "train_mode": args.train_mode,
        "limit_train": args.limit_train,
        "limit_eval": args.limit_eval,
        "eval_k": args.eval_k,
        "lora_r": args.lora_r,
        "lora_alpha": eff_alpha,
        "target_modules": args.target_modules,
        "max_steps_per_gen": args.max_steps_per_gen,
    }


def verify_resume_fingerprint(saved: Dict[str, Any], current: Dict[str, Any], state_path: Path) -> None:
    """Raise ValueError on any mismatched critical field between saved checkpoint and current CLI args."""
    mismatches = []
    for k, cur_v in current.items():
        if k in saved and saved[k] != cur_v:
            mismatches.append(f"{k}: saved={saved[k]!r} != current={cur_v!r}")
    if mismatches:
        raise ValueError(
            f"Checkpoint config mismatch in {state_path}: "
            + "; ".join(mismatches)
            + ". Use --no-resume or a distinct --output-dir."
        )


def select_rft_pairs_for_gen(
    train_mode: str,
    train_tasks: List[CodeTask],
    tr_records: List[Dict[str, Any]],
    cumulative_pool: Dict[str, Dict[str, str]],
    seen_train_fps: Dict[str, List[str]],
    max_sols_per_task: int,
) -> List[Tuple[str, str]]:
    """Build per-generation RFT training pairs for cumulative, continual, or continual-new-only mode."""
    gen_pairs: List[Tuple[str, str]] = []
    for task, rec in zip(train_tasks, tr_records):
        kept: Dict[str, str] = {}
        new_kept: Dict[str, str] = {}
        seen_set = set(seen_train_fps.get(task.task_id, []))
        for s in rec["samples"]:
            if not s["passed"]:
                continue
            fp = str(s["ast_fp"])
            resp = f"```python\n{s['code']}\n```"
            if fp not in kept and len(kept) < max_sols_per_task:
                kept[fp] = resp
            if fp not in seen_set and fp not in new_kept and len(new_kept) < max_sols_per_task:
                new_kept[fp] = resp
            bucket = cumulative_pool.setdefault(task.task_id, {})
            if fp not in bucket and len(bucket) < max_sols_per_task:
                bucket[fp] = resp
        if train_mode == "continual":
            for resp in kept.values():
                gen_pairs.append((task.prompt, resp))
        elif train_mode == "continual-new-only":
            for fp, resp in new_kept.items():
                gen_pairs.append((task.prompt, resp))
                seen_set.add(fp)
            if seen_set:
                seen_train_fps[task.task_id] = sorted(seen_set)
    if train_mode == "cumulative":
        pmap = {t.task_id: t.prompt for t in train_tasks}
        for tid, bucket in cumulative_pool.items():
            if tid in pmap:
                for resp in bucket.values():
                    gen_pairs.append((pmap[tid], resp))
    return gen_pairs


# =============================================================================
# 2. 代码提取、AST 指纹与隔离沙箱
# =============================================================================

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def extract_python_code(raw_output: str) -> str:
    text = _THINK_RE.sub("", raw_output).strip()
    matches = _CODE_FENCE_RE.findall(text)
    return matches[-1].strip() if matches else text


def canonical_ast_fingerprint(code: str) -> str:
    try:
        return ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        return code.strip()


@dataclass
class SandboxResult:
    passed: bool
    status: str
    stderr_snippet: str = ""


def _posix_limit_fn(cpu_sec: int) -> None:
    if os.name != "posix":
        return
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
        mem_bytes = 1024 * 1024 * 1024  # 1 GiB cap prevents runaway allocations from OOM-killing parent
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass


def run_python_sandbox(code: str, test_code: str, timeout_sec: float = 3.0) -> SandboxResult:
    if not code.strip():
        return SandboxResult(False, "EMPTY")
    try:
        ast.parse(code)
    except SyntaxError as e:
        return SandboxResult(False, "SYNTAX_ERROR", str(e)[:200])

    script = f"{code}\n\n# --- HIDDEN UNIT TESTS ---\n{test_code}\n"
    with tempfile.TemporaryDirectory(prefix="mvk_sbx_") as tmpdir:
        script_path = os.path.join(tmpdir, "solution_test.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script)
        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
        cpu_limit = max(2, int(math.ceil(timeout_sec)) + 1)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", script_path],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                preexec_fn=(lambda: _posix_limit_fn(cpu_limit)) if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, "TIMEOUT", f"Exceeded {timeout_sec}s")
        except Exception as e:
            return SandboxResult(False, "ERROR", str(e)[:200])

        if proc.returncode == 0:
            return SandboxResult(True, "PASS")
        if proc.returncode in (-24, -9, 137, 152):
            return SandboxResult(False, "TIMEOUT", f"Killed by CPU limit (rc={proc.returncode})")
        return SandboxResult(False, "FAIL", (proc.stderr or proc.stdout).strip()[-1500:])


# Persistent lightweight fork-server script (plain stdlib, zero torch/CUDA COW overhead).
_FORK_SANDBOX_WORKER_CODE = r"""
import ast, json, math, os, signal, sys, tempfile, time, traceback

def _apply_limits(cpu_sec):
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
        mem_bytes = 1024 * 1024 * 1024  # 1 GiB virtual memory cap
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass

def _run_one(code, test_code, timeout_sec):
    if not code.strip():
        return {"passed": False, "status": "EMPTY", "stderr_snippet": ""}
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {"passed": False, "status": "SYNTAX_ERROR", "stderr_snippet": str(e)[:200]}

    script = f"{code}\n\n# --- HIDDEN UNIT TESTS ---\n{test_code}\n"
    cpu_limit = max(2, int(math.ceil(timeout_sec)) + 1)
    with tempfile.TemporaryDirectory(prefix="mvk_fk_") as tmpdir:
        out_path = os.path.join(tmpdir, "out.txt")
        err_path = os.path.join(tmpdir, "err.txt")
        pid = os.fork()
        if pid == 0:
            try:
                _apply_limits(cpu_limit)
                os.chdir(tmpdir)
                os.environ.clear()
                os.environ["PATH"] = "/usr/bin:/bin"
                os.environ["PYTHONHASHSEED"] = "0"
                with open(out_path, "wb") as fout, open(err_path, "wb") as ferr:
                    os.dup2(fout.fileno(), 1)
                    os.dup2(ferr.fileno(), 2)
                sys.stdout = open(1, "w", encoding="utf-8", errors="replace", closefd=False)
                sys.stderr = open(2, "w", encoding="utf-8", errors="replace", closefd=False)
                sys.path[:] = [tmpdir] + [p for p in sys.path if "site-packages" not in p]
                ns = {"__name__": "__main__", "__file__": "solution_test.py"}
                exec(compile(script, "solution_test.py", "exec"), ns)
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(0)
            except BaseException:
                try:
                    traceback.print_exc()
                    sys.stderr.flush()
                except Exception:
                    pass
                os._exit(1)

        deadline = time.monotonic() + float(timeout_sec)
        status = 0
        timed_out = False
        while True:
            got, st = os.waitpid(pid, os.WNOHANG)
            if got == pid:
                status = st
                break
            if time.monotonic() >= deadline:
                timed_out = True
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
                break
            time.sleep(0.003)

        if timed_out:
            return {"passed": False, "status": "TIMEOUT", "stderr_snippet": f"Exceeded {timeout_sec}s"}
        if os.WIFEXITED(status):
            rc = os.WEXITSTATUS(status)
            if rc == 0:
                return {"passed": True, "status": "PASS", "stderr_snippet": ""}
            if rc in (137, 152):
                return {"passed": False, "status": "TIMEOUT", "stderr_snippet": f"Killed by CPU limit (rc={rc})"}
        elif os.WIFSIGNALED(status):
            sig = os.WTERMSIG(status)
            if sig in (signal.SIGXCPU, signal.SIGKILL):
                return {"passed": False, "status": "TIMEOUT", "stderr_snippet": f"Killed by signal {sig}"}
        err_txt = ""
        out_txt = ""
        try:
            if os.path.exists(err_path):
                err_txt = open(err_path, "r", encoding="utf-8", errors="replace").read()
            if os.path.exists(out_path):
                out_txt = open(out_path, "r", encoding="utf-8", errors="replace").read()
        except Exception:
            pass
        return {"passed": False, "status": "FAIL", "stderr_snippet": (err_txt or out_txt).strip()[-1500:]}

def main():
    for line in sys.stdin:
        if not line:
            break
        req = json.loads(line)
        res = _run_one(req["code"], req["test_code"], req["timeout_sec"])
        res["id"] = req["id"]
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
"""


def run_sandbox_batch_fast(
    jobs: Dict[Tuple[int, str], Tuple[str, str]], timeout_sec: float = 3.0, workers: int = 2
) -> Dict[Tuple[int, str], SandboxResult]:
    """Execute unique (code, test_code) jobs via lightweight fork-server workers with safe subprocess fallback."""
    if not jobs:
        return {}
    keys = list(jobs.keys())
    n_workers = max(1, min(int(workers), len(keys)))

    if os.name != "posix" or not hasattr(os, "fork"):
        out: Dict[Tuple[int, str], SandboxResult] = {}
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(run_python_sandbox, jobs[k][0], jobs[k][1], timeout_sec) for k in keys]
            for k, fut in zip(keys, futs):
                out[k] = fut.result()
        return out

    # Partition jobs round-robin across n_workers plain-Python fork-server processes.
    shards: List[List[int]] = [[] for _ in range(n_workers)]
    for idx in range(len(keys)):
        shards[idx % n_workers].append(idx)

    def _run_shard(indices: List[int]) -> Dict[int, SandboxResult]:
        shard_res: Dict[int, SandboxResult] = {}
        if not indices:
            return shard_res
        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-u", "-c", _FORK_SANDBOX_WORKER_CODE],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env=clean_env,
                bufsize=1,
            )
            assert proc.stdin is not None and proc.stdout is not None
            for idx in indices:
                k = keys[idx]
                payload = json.dumps({"id": idx, "code": jobs[k][0], "test_code": jobs[k][1], "timeout_sec": timeout_sec})
                try:
                    proc.stdin.write(payload + "\n")
                    proc.stdin.flush()
                    reply = proc.stdout.readline()
                    if not reply:
                        raise BrokenPipeError("fork worker EOF")
                    obj = json.loads(reply)
                    shard_res[idx] = SandboxResult(bool(obj["passed"]), str(obj["status"]), str(obj.get("stderr_snippet", "")))
                except Exception:
                    shard_res[idx] = run_python_sandbox(jobs[k][0], jobs[k][1], timeout_sec)
            try:
                proc.stdin.close()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
        except Exception:
            for idx in indices:
                if idx not in shard_res:
                    k = keys[idx]
                    shard_res[idx] = run_python_sandbox(jobs[k][0], jobs[k][1], timeout_sec)
        return shard_res

    out = {}
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for shard_map in ex.map(_run_shard, shards):
            for idx, res in shard_map.items():
                out[keys[idx]] = res
    return out


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - (math.comb(n - c, k_eff) / math.comb(n, k_eff))


# =============================================================================
# 3. 提示词、采样、锚点 NLL 与 Prompt-Masked RFT
# =============================================================================

SYSTEM_INSTRUCTION = (
    "You are a concise Python coding assistant. "
    "Output only the requested Python implementation inside a single ```python``` code block."
)


def format_prompt(tokenizer: Any, user_prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_INSTRUCTION}, {"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"System: {SYSTEM_INSTRUCTION}\n\nUser: {user_prompt}\n\nAssistant:\n"


def tokenize_rft_pair(
    tokenizer: Any,
    user_prompt: str,
    assistant_response: str,
    max_seq_len: int,
) -> Optional[Tuple[List[int], List[int]]]:
    prompt_str = format_prompt(tokenizer, user_prompt)
    add_bos = not bool(getattr(tokenizer, "chat_template", None))
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=add_bos)
    resp_ids = tokenizer.encode(assistant_response, add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        resp_ids = resp_ids + [int(tokenizer.eos_token_id)]
    input_ids = (prompt_ids + resp_ids)[:max_seq_len]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = ([-100] * prompt_len) + input_ids[prompt_len:]
    if all(lbl == -100 for lbl in labels):
        return None
    return input_ids, labels


def sample_candidates_vllm(
    vllm_llm: Any,
    tokenizer: Any,
    tasks: List[CodeTask],
    num_k: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    lora_path: Optional[str] = None,
) -> Tuple[List[List[str]], float]:
    """High-throughput batched sampling using vLLM with optional LoRA adapter hot-load."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    prompts = [format_prompt(tokenizer, t.prompt) for t in tasks]
    do_sample = temperature > 1e-5
    sp = SamplingParams(
        n=num_k if do_sample else 1,
        temperature=temperature if do_sample else 0.0,
        top_p=top_p if do_sample else 1.0,
        max_tokens=max_new_tokens,
    )
    lora_req = None
    if lora_path:
        # Deterministic unique integer ID per path so vLLM reloads updated weights cleanly.
        lora_id = max(1, abs(hash(f"{lora_path}:{os.path.getmtime(lora_path)}")) % 1_000_000)
        lora_req = LoRARequest(f"asgard_{lora_id}", lora_id, lora_path)

    print(f"[sample:vllm] n_tasks={len(tasks)} k={num_k} lora={'on' if lora_req else 'off'}", flush=True)
    outputs = vllm_llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)
    all_responses: List[List[str]] = []
    total_gen_tokens, total_seqs = 0, 0
    for out in outputs:
        group = [cand.text for cand in out.outputs]
        for cand in out.outputs:
            total_gen_tokens += len(cand.token_ids)
            total_seqs += 1
        while len(group) < num_k:
            group.append(group[0] if group else "")
        all_responses.append(group[:num_k])
    return all_responses, total_gen_tokens / max(total_seqs, 1)


@torch.no_grad()
def sample_candidates(
    model: Any,
    tokenizer: Any,
    tasks: List[CodeTask],
    num_k: int,
    gen_batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    sample_chunk_k: int = 4,
) -> Tuple[List[List[str]], float]:
    model.eval()
    model.config.use_cache = True
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    all_responses: List[List[str]] = []
    total_gen_tokens, total_seqs = 0, 0
    chunk_k = max(1, min(int(sample_chunk_k), num_k))
    try:
        for start in range(0, len(tasks), gen_batch_size):
            batch_tasks = tasks[start : start + gen_batch_size]
            prompts = [format_prompt(tokenizer, t.prompt) for t in batch_tasks]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            prompt_len = input_ids.shape[1]
            do_sample = temperature > 1e-5
            batch_groups: List[List[str]] = [[] for _ in range(len(batch_tasks))]
            remaining = num_k
            while remaining > 0:
                cur_k = min(chunk_k, remaining) if do_sample else 1
                gen_kwargs = dict(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    num_return_sequences=cur_k,
                    do_sample=do_sample,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p
                out_ids = model.generate(**gen_kwargs)
                gen_only = out_ids[:, prompt_len:]
                for b_idx in range(len(batch_tasks)):
                    for k_idx in range(cur_k):
                        seq = gen_only[b_idx * cur_k + k_idx]
                        total_gen_tokens += int((seq != tokenizer.pad_token_id).sum().item())
                        total_seqs += 1
                        decoded = tokenizer.decode(seq, skip_special_tokens=True)
                        batch_groups[b_idx].append(decoded)
            if not do_sample:
                for b_idx in range(len(batch_tasks)):
                    while len(batch_groups[b_idx]) < num_k:
                        batch_groups[b_idx].append(batch_groups[b_idx][0])
                remaining = 0
            else:
                remaining -= cur_k
            all_responses.extend(batch_groups)
            done_n = min(start + len(batch_tasks), len(tasks))
            if done_n == len(tasks) or (start // max(gen_batch_size, 1)) % 4 == 0:
                print(f"[sample:hf] progress {done_n}/{len(tasks)} tasks", flush=True)
    finally:
        tokenizer.padding_side = orig_side
    return all_responses, total_gen_tokens / max(total_seqs, 1)


def summarize_records(records: List[Dict[str, Any]], avg_tokens: float = 0.0) -> Dict[str, float]:
    pass1_scores, passk_scores, ast_unique_ratios = [], [], []
    solved_tasks = 0
    for rec in records:
        k = max(int(rec["num_k"]), 1)
        c = int(rec["pass_count"])
        if c > 0:
            solved_tasks += 1
        pass1_scores.append(unbiased_pass_at_k(k, c, 1))
        passk_scores.append(unbiased_pass_at_k(k, c, k))
        all_fps = {str(s["ast_fp"]) for s in rec.get("samples", [])}
        ast_unique_ratios.append(len(all_fps) / float(k))
    n = max(len(records), 1)
    return {
        "solved_tasks": solved_tasks,
        "pass_at_1": sum(pass1_scores) / n,
        "pass_at_k": sum(passk_scores) / n,
        "ast_unique_ratio": sum(ast_unique_ratios) / n,
        "avg_tokens": avg_tokens,
    }


def evaluate_tasks(
    model: Any,
    tokenizer: Any,
    tasks: List[CodeTask],
    num_k: int,
    gen_batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    timeout_sec: float,
    device: torch.device,
    sample_chunk_k: int = 4,
    vllm_llm: Any = None,
    lora_path: Optional[str] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    t_sample = time.time()
    if vllm_llm is not None:
        responses_per_task, avg_tokens = sample_candidates_vllm(
            vllm_llm, tokenizer, tasks, num_k, max_new_tokens, temperature, top_p, lora_path=lora_path
        )
    else:
        responses_per_task, avg_tokens = sample_candidates(
            model, tokenizer, tasks, num_k, gen_batch_size, max_new_tokens, temperature, top_p, device, sample_chunk_k=sample_chunk_k
        )
    sample_sec = time.time() - t_sample

    t_sbx = time.time()
    extracted_all: List[List[Tuple[str, str, str]]] = []
    unique_jobs: Dict[Tuple[int, str], Tuple[str, str]] = {}
    total_samples = 0
    for ti, (task, raw_list) in enumerate(zip(tasks, responses_per_task)):
        row_items: List[Tuple[str, str, str]] = []
        for raw in raw_list:
            code = extract_python_code(raw)
            fp = canonical_ast_fingerprint(code)
            row_items.append((raw, code, fp))
            key = (ti, code)
            if key not in unique_jobs:
                unique_jobs[key] = (code, task.test_code)
            total_samples += 1
        extracted_all.append(row_items)

    workers = min(8, max(2, os.cpu_count() or 2))
    sbx_cache = run_sandbox_batch_fast(unique_jobs, timeout_sec=timeout_sec, workers=workers)

    records: List[Dict[str, Any]] = []
    for ti, (task, row_items) in enumerate(zip(tasks, extracted_all)):
        pass_count = 0
        pass_fps = set()
        task_samples = []
        for raw, code, fp in row_items:
            sbx = sbx_cache[(ti, code)]
            if sbx.passed:
                pass_count += 1
                pass_fps.add(fp)
            task_samples.append({
                "raw": raw, "code": code, "passed": sbx.passed,
                "status": sbx.status, "stderr": sbx.stderr_snippet, "ast_fp": fp,
            })
        records.append({
            "task_id": task.task_id, "prompt": task.prompt, "pass_count": pass_count,
            "num_k": num_k, "unique_passing_asts": len(pass_fps), "samples": task_samples,
        })
    sbx_sec = time.time() - t_sbx
    print(
        f"[eval] n_tasks={len(tasks)} total={total_samples} unique={len(unique_jobs)} "
        f"workers={workers} sample_sec={sample_sec:.1f}s sandbox_sec={sbx_sec:.1f}s",
        flush=True,
    )
    return summarize_records(records, avg_tokens=avg_tokens), records


@torch.no_grad()
def compute_anchor_nll(
    model: Any, tokenizer: Any, anchor_texts: List[str], max_seq_len: int, device: torch.device
) -> float:
    if not anchor_texts:
        return 0.0
    model.eval()
    model.config.use_cache = False
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    total_nll, total_tokens = 0.0, 0
    try:
        for text in anchor_texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len)
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            out = model(input_ids=input_ids, use_cache=False)
            shift_logits = out.logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:].to(shift_logits.device)
            loss_sum = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_tokens += int(shift_labels.numel())
    finally:
        tokenizer.padding_side = orig_side
    return total_nll / max(total_tokens, 1)


@torch.no_grad()
def compute_forward_kl_to_base(
    model: Any, tokenizer: Any, anchor_texts: List[str], max_seq_len: int, device: torch.device
) -> float:
    """Mean token-level forward KL(p_active || p_base) over anchor texts using zero-copy disable_adapter()."""
    if not anchor_texts or not hasattr(model, "disable_adapter"):
        return 0.0
    model.eval()
    model.config.use_cache = False
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    total_kl, total_tokens = 0.0, 0
    try:
        for text in anchor_texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len)
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            log_p = F.log_softmax(model(input_ids=input_ids, use_cache=False).logits[:, :-1, :].float(), dim=-1)
            with model.disable_adapter():
                log_q = F.log_softmax(model(input_ids=input_ids, use_cache=False).logits[:, :-1, :].float(), dim=-1)
            kl_tok = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
            total_kl += float(kl_tok.sum().item())
            total_tokens += int(kl_tok.numel())
    finally:
        tokenizer.padding_side = orig_side
    return total_kl / max(total_tokens, 1)


def train_rft_epoch(
    model: Any, tokenizer: Any, rft_pairs: List[Tuple[str, str]],
    max_seq_len: int, lr: float, epochs: int, grad_accum: int, max_grad_norm: float, device: torch.device,
    use_fp16_scaler: bool = False, max_opt_steps: int = 0, train_batch_size: int = 1,
    step_probe_interval: int = 0, step_probe_fn: Optional[Callable[[int], None]] = None,
) -> Tuple[float, int, int]:
    t0 = time.time()
    encoded = []
    for prompt, resp in rft_pairs:
        pair = tokenize_rft_pair(tokenizer, prompt, resp, max_seq_len=max_seq_len)
        if pair is not None:
            encoded.append(pair)
    if not encoded:
        return 0.0, 0, 0
    bs = max(1, int(train_batch_size))
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    model.train()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_fp16_scaler and device.type == "cuda"))
    total_loss, total_micro_steps, opt_steps = 0.0, 0, 0
    for _ in range(epochs):
        perm = torch.randperm(len(encoded)).tolist()
        batches = [perm[i : i + bs] for i in range(0, len(perm), bs)]
        opt.zero_grad(set_to_none=True)
        for step_idx, b_indices in enumerate(batches, start=1):
            max_len = max(len(encoded[i][0]) for i in b_indices)
            b_ids, b_mask, b_lbls = [], [], []
            for i in b_indices:
                ids, lbls = encoded[i]
                pad_n = max_len - len(ids)
                b_ids.append(ids + [pad_id] * pad_n)
                b_mask.append([1] * len(ids) + [0] * pad_n)
                b_lbls.append(lbls + [-100] * pad_n)
            input_ids = torch.tensor(b_ids, dtype=torch.long, device=device)
            attention_mask = torch.tensor(b_mask, dtype=torch.long, device=device)
            labels = torch.tensor(b_lbls, dtype=torch.long, device=device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
            loss_scaled = out.loss / float(grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            total_loss += float(out.loss.item())
            total_micro_steps += 1
            if step_idx % grad_accum == 0 or step_idx == len(batches):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                if step_probe_fn is not None and step_probe_interval > 0 and (opt_steps % step_probe_interval == 0):
                    step_probe_fn(opt_steps)
                    model.train()
                    model.config.use_cache = False
                if max_opt_steps > 0 and opt_steps >= max_opt_steps:
                    print(
                        f"[train] n_samples={len(encoded)} bs={bs} ga={grad_accum} opt_steps={opt_steps} "
                        f"loss={total_loss / max(total_micro_steps, 1):.4f} train_sec={time.time() - t0:.1f}s",
                        flush=True,
                    )
                    return total_loss / max(total_micro_steps, 1), len(encoded), opt_steps
    print(
        f"[train] n_samples={len(encoded)} bs={bs} ga={grad_accum} opt_steps={opt_steps} "
        f"loss={total_loss / max(total_micro_steps, 1):.4f} train_sec={time.time() - t0:.1f}s",
        flush=True,
    )
    return total_loss / max(total_micro_steps, 1), len(encoded), opt_steps


def reset_default_lora_adapter(model: Any, lora_cfg: Any) -> None:
    """
    cumulative 模式：重置 "default" 适配器为全新随机初始化，
    并始终保持适配器名为 "default"，保证 save_pretrained 始终平铺输出 adapter_config.json。
    """
    tmp_name = "_tmp_reset_guard"
    if tmp_name in model.peft_config:
        model.delete_adapter(tmp_name)
    model.add_adapter(tmp_name, lora_cfg)
    model.set_adapter(tmp_name)
    if "default" in model.peft_config:
        model.delete_adapter("default")
    model.add_adapter("default", lora_cfg)
    model.set_adapter("default")
    model.delete_adapter(tmp_name)
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name)


# =============================================================================
# 4. Gate 0 本地自检（含断点状态持久化与 CSV 去重自检）
# =============================================================================

def run_gate0_self_check() -> None:
    assert run_python_sandbox("def add(a, b):\n    return a + b", "assert add(2, 3) == 5").passed
    assert run_python_sandbox("def add(a, b):\n    return a - b", "assert add(2, 3) == 5").status == "FAIL"
    assert run_python_sandbox("def add(a, b)\n    return a + b", "assert add(2, 3) == 5").status == "SYNTAX_ERROR"
    assert run_python_sandbox("while True: pass", "", timeout_sec=1.0).status == "TIMEOUT"
    c1 = extract_python_code("<think>ok</think>```python\ndef f(x):\n    # c\n    return x+1\n```")
    assert canonical_ast_fingerprint(c1) == canonical_ast_fingerprint("def f(x):\n    return x + 1")
    assert abs(unbiased_pass_at_k(8, 2, 1) - 0.25) < 1e-9

    # Verify extended stderr preservation for CFT failure-trace collection
    long_fail = run_python_sandbox("def f():\n    raise ValueError('X' * 500)", "f()")
    assert long_fail.status == "FAIL" and len(long_fail.stderr_snippet) > 240

    # Verify persistent fork-server sandbox batch matches single-run semantics
    fk_jobs = {
        (0, "pass"): ("def add(a, b):\n    return a + b", "assert add(2, 3) == 5"),
        (1, "fail"): ("def add(a, b):\n    return a - b", "assert add(2, 3) == 5"),
        (2, "syn"): ("def add(a, b)\n    return a + b", "assert add(2, 3) == 5"),
        (3, "to"): ("while True: pass", ""),
        (4, "long"): ("def f():\n    raise ValueError('Y' * 500)", "f()"),
        (5, "oom"): ("x = bytearray(2 * 1024 * 1024 * 1024)", ""),
    }
    fk_res = run_sandbox_batch_fast(fk_jobs, timeout_sec=1.0, workers=2)
    assert fk_res[(0, "pass")].passed and fk_res[(0, "pass")].status == "PASS"
    assert fk_res[(1, "fail")].status == "FAIL"
    assert fk_res[(2, "syn")].status == "SYNTAX_ERROR"
    assert fk_res[(3, "to")].status == "TIMEOUT"
    assert fk_res[(4, "long")].status == "FAIL" and len(fk_res[(4, "long")].stderr_snippet) > 240
    assert not fk_res[(5, "oom")].passed

    # Verify continual-new-only filters already-seen (task_id, ast_fp) pairs
    t_demo = [CodeTask("t1", "p1", "assert True")]
    rec_g1 = [{"samples": [{"passed": True, "ast_fp": "fp1", "code": "x=1"}, {"passed": True, "ast_fp": "fp2", "code": "x=2"}]}]
    rec_g2 = [{"samples": [{"passed": True, "ast_fp": "fp1", "code": "x=1"}, {"passed": True, "ast_fp": "fp3", "code": "x=3"}]}]
    pool: Dict[str, Dict[str, str]] = {}
    seen: Dict[str, List[str]] = {}
    p1 = select_rft_pairs_for_gen("continual-new-only", t_demo, rec_g1, pool, seen, max_sols_per_task=2)
    p2 = select_rft_pairs_for_gen("continual-new-only", t_demo, rec_g2, pool, seen, max_sols_per_task=2)
    assert len(p1) == 2 and len(p2) == 1 and "x=3" in p2[0][1]

    # Verify config fingerprint mismatch guard
    try:
        verify_resume_fingerprint({"model_id": "m", "limit_eval": 40}, {"model_id": "m", "limit_eval": 0}, Path("state.json"))
        raise AssertionError("Expected fingerprint mismatch ValueError")
    except ValueError:
        pass

    assert len(default_anchors()) >= 30

    with tempfile.TemporaryDirectory(prefix="mvk_resume_chk_") as td:
        p = Path(td)
        st_path = p / "state.json"
        csv_path = p / "metrics.csv"
        atomic_write_json(st_path, {"last_completed_gen": 1, "cumulative_pool": {"t1": {"fp1": "code"}}})
        loaded = json.loads(st_path.read_text(encoding="utf-8"))
        assert loaded["last_completed_gen"] == 1 and "t1" in loaded["cumulative_pool"]
        for g in (0, 1, 1, 2):
            row = {k: 0 for k in CSV_FIELDNAMES}
            row["generation"] = g
            row["train_mode"] = "cumulative"
            append_metrics_row(csv_path, row)
        sanitize_metrics_csv(csv_path, max_completed_gen=1)
        with open(csv_path, "r", encoding="utf-8") as f:
            gens = [int(r["generation"]) for r in csv.DictReader(f)]
        assert gens == [0, 1], f"Unexpected sanitized CSV gens: {gens}"
    print("[Gate 0 PASS] Sandbox isolation, AST dedup, unbiased pass@k & atomic resume state verified.")


# =============================================================================
# 5. Gate 1 主循环（带每代 Drive 自动断点续训 + 代内采样缓存）
# =============================================================================

def run_gate1_loop(args: argparse.Namespace) -> None:
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    csv_path = out_dir / "metrics.csv"

    train_tasks = load_tasks_jsonl(args.train_jsonl, limit=args.limit_train)
    eval_tasks = load_tasks_jsonl(args.eval_jsonl, limit=args.limit_eval)
    dev_tasks = load_tasks_jsonl(args.dev_jsonl) if args.dev_jsonl else []
    humaneval_tasks = load_tasks_jsonl(args.humaneval_jsonl) if args.humaneval_jsonl else []
    anchors = load_anchors_jsonl(args.anchor_jsonl) if args.anchor_jsonl else default_anchors()

    overlap = set(t.task_id for t in train_tasks) & set(t.task_id for t in eval_tasks)
    if overlap:
        raise ValueError(f"Train/Blind task_id overlap detected ({len(overlap)}): {sorted(overlap)[:5]}")

    last_completed_gen = -1
    cumulative_pool: Dict[str, Dict[str, str]] = {}
    seen_train_fps: Dict[str, List[str]] = {}
    cur_fp = build_resume_fingerprint(args)

    if args.resume and state_path.exists():
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        verify_resume_fingerprint(saved, cur_fp, state_path)
        last_completed_gen = int(saved.get("last_completed_gen", -1))
        cumulative_pool = saved.get("cumulative_pool", {})
        seen_train_fps = saved.get("seen_train_fps", {})
        if last_completed_gen >= args.generations:
            print(f"[RESUME] {out_dir} already completed up to Gen {last_completed_gen} >= target {args.generations}. Skipping.")
            return
        sanitize_metrics_csv(csv_path, max_completed_gen=last_completed_gen)
        print(f"[RESUME] Restored state from {state_path}: last_completed_gen={last_completed_gen}, pool_tasks={len(cumulative_pool)}")
    else:
        sanitize_metrics_csv(csv_path, max_completed_gen=-1)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        # Require native hardware BF16 (SM 8.0+); T4 (SM 7.5) reports emulated BF16 and breaks vLLM.
        has_native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
        dtype = torch.bfloat16 if (has_native_bf16 and torch.cuda.is_bf16_supported()) else torch.float16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    print(f"[Gate 1] model={args.model_id} | mode={args.train_mode} | train={len(train_tasks)} | eval={len(eval_tasks)} | dtype={dtype}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype).to(device)
    for p in base_model.parameters():
        p.requires_grad_(False)

    eff_lora_alpha = args.lora_alpha if args.lora_alpha > 0 else (2 * args.lora_r)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=eff_lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
    )

    if last_completed_gen >= 1:
        ckpt_dir = resolve_peft_ckpt_dir(out_dir / f"lora_gen_{last_completed_gen}")
        model = PeftModel.from_pretrained(base_model, str(ckpt_dir), adapter_name="default", is_trainable=True)
        print(f"[RESUME] Loaded PEFT adapter weights from {ckpt_dir}")
    else:
        model = get_peft_model(base_model, lora_cfg, adapter_name="default")

    if args.grad_checkpointing:
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def persist_state(completed_gen: int) -> None:
        atomic_write_json(state_path, {
            "last_completed_gen": completed_gen,
            **cur_fp,
            "seed": args.seed,
            "cumulative_pool": cumulative_pool,
            "seen_train_fps": seen_train_fps,
            "updated_at_epoch": round(time.time(), 1),
        })

    def seed_all(s: int) -> None:
        random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def _trim_host_ram() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def _detect_low_ram_gb() -> float:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) / (1024.0 * 1024.0)
        except Exception:
            pass
        return 64.0

    def create_vllm_engine() -> Any:
        if args.sample_backend != "vllm":
            return None
        from vllm import LLM
        ram_gb = _detect_low_ram_gb()
        eager = bool(args.vllm_enforce_eager or ram_gb < 24.0)
        print(
            f"[Gate 1] Initializing vLLM engine (max_lora_rank={args.lora_r}, "
            f"gpu_mem_util={args.vllm_gpu_mem_util}, enforce_eager={eager}, host_ram={ram_gb:.1f}GiB)",
            flush=True,
        )
        return LLM(
            model=args.model_id,
            dtype="bfloat16" if dtype == torch.bfloat16 else "float16",
            enable_lora=True,
            max_lora_rank=args.lora_r,
            max_model_len=args.max_seq_len + args.max_new_tokens,
            gpu_memory_utilization=args.vllm_gpu_mem_util,
            enforce_eager=eager,
        )

    vllm_state: Dict[str, Any] = {"llm": None, "base_on_cpu": False}

    def acquire_vllm() -> Any:
        if args.sample_backend != "vllm":
            return None
        if vllm_state["llm"] is None:
            # Free training model VRAM once per generation while vLLM samples all splits.
            base_model.to("cpu")
            vllm_state["base_on_cpu"] = True
            _trim_host_ram()
            vllm_state["llm"] = create_vllm_engine()
        return vllm_state["llm"]

    def release_vllm() -> None:
        if vllm_state["llm"] is not None:
            llm_obj = vllm_state["llm"]
            vllm_state["llm"] = None
            print("[Gate 1] Releasing vLLM engine for PyTorch step...", flush=True)
            try:
                engine_core = getattr(getattr(llm_obj, "llm_engine", None), "engine_core", None)
                if engine_core is not None and hasattr(engine_core, "shutdown"):
                    engine_core.shutdown()
            except Exception:
                pass
            del llm_obj
            _trim_host_ram()
        if vllm_state["base_on_cpu"]:
            base_model.to(device)
            vllm_state["base_on_cpu"] = False
            _trim_host_ram()

    def eval_split(
        tasks_to_eval: List[CodeTask], num_k: int, temp: float, lora_path: Optional[str]
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        active_llm = acquire_vllm()
        return evaluate_tasks(
            model, tokenizer, tasks_to_eval, num_k, args.gen_batch_size,
            args.max_new_tokens, temp, args.top_p, args.timeout_sec, device,
            sample_chunk_k=args.sample_chunk_k, vllm_llm=active_llm, lora_path=lora_path,
        )

    try:
        if last_completed_gen < 0:
            seed_all(args.seed)
            t0 = time.time()
            print("[Gen 0] Evaluating baseline...", flush=True)
            with model.disable_adapter():
                anchor_0 = compute_anchor_nll(model, tokenizer, anchors, args.max_seq_len, device)
                blind_0, blind_recs_0 = eval_split(eval_tasks, args.eval_k, args.eval_temp, lora_path=None)
                dev_p1_0 = 0.0
                if dev_tasks:
                    dev_0, dev_recs_0 = eval_split(dev_tasks, args.eval_k, args.eval_temp, lora_path=None)
                    dev_p1_0 = dev_0["pass_at_1"]
                    atomic_write_jsonl(out_dir / "gen_0_dev_samples.jsonl", dev_recs_0)
                he_p1_0 = 0.0
                if humaneval_tasks:
                    he_0, he_recs_0 = eval_split(humaneval_tasks, args.eval_k, args.eval_temp, lora_path=None)
                    he_p1_0 = he_0["pass_at_1"]
                    atomic_write_jsonl(out_dir / "gen_0_humaneval_samples.jsonl", he_recs_0)
            atomic_write_jsonl(out_dir / "gen_0_blind_samples.jsonl", blind_recs_0)

            row0 = {
                "generation": 0, "train_mode": args.train_mode, "train_tasks_solved": 0,
                "train_pass_at_1": 0.0, "train_pass_at_k": 0.0, "train_samples_used": 0,
                "train_opt_steps": 0, "train_loss": 0.0,
                "dev_pass_at_1": round(dev_p1_0, 4),
                "blind_pass_at_1": round(blind_0["pass_at_1"], 4), "blind_pass_at_k": round(blind_0["pass_at_k"], 4),
                "blind_ast_unique_ratio": round(blind_0["ast_unique_ratio"], 4),
                "blind_avg_tokens": round(blind_0["avg_tokens"], 1),
                "humaneval_pass_at_1": round(he_p1_0, 4),
                "anchor_nll": round(anchor_0, 4), "forward_kl_to_base": 0.0,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            append_metrics_row(csv_path, row0)
            persist_state(0)
            last_completed_gen = 0
            print(f"[Gen 0 SAVED] blind@1={row0['blind_pass_at_1']:.4f} | blind@K={row0['blind_pass_at_k']:.4f} | he@1={row0['humaneval_pass_at_1']:.4f} | ast_uniq={row0['blind_ast_unique_ratio']:.4f} | anchor_nll={row0['anchor_nll']:.4f}", flush=True)
        else:
            print("[RESUME] Skipping Gen 0 baseline (already persisted in Drive).", flush=True)

        for gen in range(last_completed_gen + 1, args.generations + 1):
            seed_all(args.seed + gen * 1009)
            tg = time.time()

            tr_cache_path = out_dir / f"gen_{gen}_train_samples.jsonl"
            cached_tr = load_jsonl(tr_cache_path) if args.resume else []
            if len(cached_tr) == len(train_tasks) and len(cached_tr) > 0:
                tr_records = cached_tr
                tr_summary = summarize_records(tr_records)
                print(f"[Gen {gen} RESUME] Loaded cached train samples from {tr_cache_path} ({len(tr_records)} tasks).", flush=True)
            else:
                prev_lora_path = str(resolve_peft_ckpt_dir(out_dir / f"lora_gen_{gen - 1}")) if gen > 1 else None
                tr_summary, tr_records = eval_split(train_tasks, args.train_k, args.train_temp, lora_path=prev_lora_path)
                atomic_write_jsonl(tr_cache_path, tr_records)

            release_vllm()

            gen_pairs = select_rft_pairs_for_gen(
                args.train_mode, train_tasks, tr_records, cumulative_pool, seen_train_fps, args.max_sols_per_task
            )
            if args.train_mode == "cumulative":
                reset_default_lora_adapter(model, lora_cfg)

            if not gen_pairs:
                print(f"[Gen {gen}] 0 passing/new samples; stopping.", flush=True)
                break

            step_probe_cb = None
            if getattr(args, "step_probe_interval", 0) > 0:
                probe_anchors = anchors[: min(len(anchors), 8)]
                probe_log_path = out_dir / "step_telemetry.jsonl"
                src_dir = Path(__file__).resolve().parent.parent / "src"
                if str(src_dir) not in sys.path:
                    sys.path.insert(0, str(src_dir))
                from asgard_telemetry_2a import TelemetryAdapter, compute_live_lora_norm_stats
                t_adapter = TelemetryAdapter(model, max_probe_tokens=512)
                t_adapter.attach()
                probe_enc = tokenizer(probe_anchors, return_tensors="pt", padding=True, truncation=True, max_length=min(256, args.max_seq_len))
                probe_batches = [{"input_ids": probe_enc["input_ids"], "attention_mask": probe_enc["attention_mask"]}]

                def _run_step_probe(opt_step_num: int) -> None:
                    nll_s = compute_anchor_nll(model, tokenizer, probe_anchors, args.max_seq_len, device)
                    kl_s = compute_forward_kl_to_base(model, tokenizer, probe_anchors, args.max_seq_len, device)
                    hid_s = t_adapter.collect_from_batches(probe_batches, device=device)["summary"]
                    lora_s = compute_live_lora_norm_stats(model)
                    rec = {
                        "generation": gen,
                        "opt_step": opt_step_num,
                        "anchor_nll": round(nll_s, 5),
                        "anchor_nll_delta": round(nll_s - base_anchor, 5),
                        "forward_kl_to_base": round(kl_s, 6),
                        "outlier_removed_rankme": round(hid_s["outlier_removed_rankme"], 3),
                        "raw_cov_erank": round(hid_s["raw_cov_erank"], 3),
                        "lora_frob_l2_total": round(lora_s["lora_frob_l2_total"], 4),
                        "lora_rankme_mean": round(lora_s["lora_rankme_mean"], 3),
                    }
                    with probe_log_path.open("a", encoding="utf-8") as pf:
                        pf.write(json.dumps(rec) + "\n")
                step_probe_cb = _run_step_probe

            try:
                tr_loss, n_used, n_opt_steps = train_rft_epoch(
                    model, tokenizer, gen_pairs, args.max_seq_len, args.lr, args.epochs_per_gen, args.grad_accum, 1.0, device,
                    use_fp16_scaler=(dtype == torch.float16), max_opt_steps=args.max_steps_per_gen,
                    train_batch_size=args.train_batch_size,
                    step_probe_interval=getattr(args, "step_probe_interval", 0),
                    step_probe_fn=step_probe_cb,
                )
            finally:
                if getattr(args, "step_probe_interval", 0) > 0:
                    t_adapter.remove()

            ckpt_out = out_dir / f"lora_gen_{gen}"
            model.save_pretrained(str(ckpt_out))
            print(f"[Gen {gen}] Saved LoRA checkpoint -> {ckpt_out}", flush=True)

            # Compute anchor metrics while model is still resident on GPU before spinning up vLLM.
            anchor_g = compute_anchor_nll(model, tokenizer, anchors, args.max_seq_len, device)
            fwd_kl_g = compute_forward_kl_to_base(model, tokenizer, anchors, args.max_seq_len, device)

            blind_g, blind_recs_g = eval_split(eval_tasks, args.eval_k, args.eval_temp, lora_path=str(ckpt_out))
            dev_p1_g = 0.0
            if dev_tasks:
                dev_g, dev_recs_g = eval_split(dev_tasks, args.eval_k, args.eval_temp, lora_path=str(ckpt_out))
                dev_p1_g = dev_g["pass_at_1"]
                atomic_write_jsonl(out_dir / f"gen_{gen}_dev_samples.jsonl", dev_recs_g)
            he_p1_g = 0.0
            if humaneval_tasks:
                he_g, he_recs_g = eval_split(humaneval_tasks, args.eval_k, args.eval_temp, lora_path=str(ckpt_out))
                he_p1_g = he_g["pass_at_1"]
                atomic_write_jsonl(out_dir / f"gen_{gen}_humaneval_samples.jsonl", he_recs_g)
            atomic_write_jsonl(out_dir / f"gen_{gen}_blind_samples.jsonl", blind_recs_g)

            row = {
                "generation": gen, "train_mode": args.train_mode,
                "train_tasks_solved": tr_summary["solved_tasks"],
                "train_pass_at_1": round(tr_summary["pass_at_1"], 4),
                "train_pass_at_k": round(tr_summary["pass_at_k"], 4),
                "train_samples_used": n_used, "train_opt_steps": n_opt_steps, "train_loss": round(tr_loss, 4),
                "dev_pass_at_1": round(dev_p1_g, 4),
                "blind_pass_at_1": round(blind_g["pass_at_1"], 4),
                "blind_pass_at_k": round(blind_g["pass_at_k"], 4),
                "blind_ast_unique_ratio": round(blind_g["ast_unique_ratio"], 4),
                "blind_avg_tokens": round(blind_g["avg_tokens"], 1),
                "humaneval_pass_at_1": round(he_p1_g, 4),
                "anchor_nll": round(anchor_g, 4),
                "forward_kl_to_base": round(fwd_kl_g, 6),
                "elapsed_sec": round(time.time() - tg, 1),
            }
            append_metrics_row(csv_path, row)
            persist_state(gen)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

            print(
                f"[Gen {gen} SAVED] tr@1={row['train_pass_at_1']:.4f} (n={n_used}, steps={n_opt_steps}, loss={row['train_loss']:.4f}) "
                f"| blind@1={row['blind_pass_at_1']:.4f} | blind@K={row['blind_pass_at_k']:.4f} "
                f"| he@1={row['humaneval_pass_at_1']:.4f} | kl={row['forward_kl_to_base']:.5f} | anchor_nll={row['anchor_nll']:.4f}",
                flush=True,
            )
    finally:
        release_vllm()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p.add_argument("--train-jsonl", default="mbpp_train.jsonl")
    p.add_argument("--dev-jsonl", default="")
    p.add_argument("--eval-jsonl", default="mbpp_blind_eval.jsonl")
    p.add_argument("--humaneval-jsonl", default="")
    p.add_argument("--anchor-jsonl", default="")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-eval", type=int, default=0)
    p.add_argument("--output-dir", default="./runs/gate1_cumulative")
    p.add_argument("--train-mode", choices=["continual", "continual-new-only", "cumulative"], default="cumulative")
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--train-k", type=int, default=8)
    p.add_argument("--eval-k", type=int, default=8)
    p.add_argument("--sample-backend", choices=["hf", "vllm"], default="hf", help="Use 'vllm' for 10-30x faster sampling on L4/A100")
    p.add_argument("--vllm-gpu-mem-util", type=float, default=0.75)
    p.add_argument("--vllm-enforce-eager", action="store_true", help="Force vLLM eager mode (auto-enabled when host RAM < 24 GiB)")
    p.add_argument("--sample-chunk-k", type=int, default=4)
    p.add_argument("--max-sols-per-task", type=int, default=2)
    p.add_argument("--train-temp", type=float, default=0.8)
    p.add_argument("--eval-temp", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--gen-batch-size", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=0, help="0 means 2 * lora_r (recommended for code LoRA)")
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs-per-gen", type=int, default=2)
    p.add_argument("--train-batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-steps-per-gen", type=int, default=0, help="Optional optimizer step cap per gen for strict alignment")
    p.add_argument("--step-probe-interval", type=int, default=0, help="Optional Gate 2A step-level telemetry probe interval (0=disabled)")
    p.add_argument("--timeout-sec", type=float, default=3.0)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_gate0_self_check()
    if not args.self_check:
        run_gate1_loop(args)
