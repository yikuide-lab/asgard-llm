#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
GENERATIONS="${GENERATIONS:-4}"
TRAIN_K="${TRAIN_K:-8}"
EVAL_K="${EVAL_K:-8}"
SAMPLE_BACKEND="${SAMPLE_BACKEND:-hf}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.75}"
SAMPLE_CHUNK_K="${SAMPLE_CHUNK_K:-4}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-2}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-0}"
TARGET_MODULES="${TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"
MAX_STEPS_PER_GEN="${MAX_STEPS_PER_GEN:-0}"
RUN_TAG="${RUN_TAG:-full}"
MODES="${MODES:-cumulative continual-new-only}"
ANCHOR_JSONL="${ANCHOR_JSONL:-}"
HUMANEVAL_JSONL="${HUMANEVAL_JSONL:-}"

echo "=== [1/4] Gate 0: Local Sandbox, Resume Fingerprint & New-Only Self-Check ==="
python3 mvk_self_boost.py --self-check

echo "=== [2/4] Export MBPP Splits with Zero-Overlap Check (if missing) ==="
if [[ ! -f mbpp_train.jsonl || ! -f mbpp_dev.jsonl || ! -f mbpp_blind_eval.jsonl ]]; then
python3 - <<'PY'
import json
from datasets import load_dataset

san = load_dataset("google-research-datasets/mbpp", "sanitized")
full = load_dataset("google-research-datasets/mbpp", "full")

def format_row(row):
    tests = "\n".join(row["test_list"])
    prompt_txt = row.get("prompt") or row.get("text")
    prompt = (
        f"{prompt_txt}\n"
        f"Your code must pass tests using the exact function name implied by:\n"
        f"{row['test_list'][0]}"
    )
    return {
        "task_id": f"mbpp_{row['task_id']}",
        "prompt": prompt,
        "test_code": tests,
    }

blind_rows = [format_row(r) for r in san["test"]]
dev_rows = [format_row(r) for r in san["validation"]]
blind_ids = {r["task_id"] for r in blind_rows}
dev_ids = {r["task_id"] for r in dev_rows}

# Use full MBPP train minus any sanitized test/validation overlap so the training pool is not starved
train_rows = []
for split_name in ("train", "validation"):
    for r in full[split_name]:
        rec = format_row(r)
        if rec["task_id"] not in blind_ids and rec["task_id"] not in dev_ids:
            train_rows.append(rec)

# Deduplicate by task_id preserving order
seen = set()
dedup_train = []
for r in train_rows:
    if r["task_id"] not in seen:
        seen.add(r["task_id"])
        dedup_train.append(r)

assert not (seen & blind_ids), "Train/Blind overlap!"
assert not (seen & dev_ids), "Train/Dev overlap!"
assert not (dev_ids & blind_ids), "Dev/Blind overlap!"

for out, rows in [
    ("mbpp_train.jsonl", dedup_train),
    ("mbpp_dev.jsonl", dev_rows),
    ("mbpp_blind_eval.jsonl", blind_rows),
]:
    with open(out, "w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"Exported train={len(dedup_train)}, dev={len(dev_rows)}, blind={len(blind_rows)} (zero overlap verified).")
PY
fi

echo "=== [3/4] Gate 1 Runs: ${MODES} (tag=${RUN_TAG}, auto-resume enabled) ==="
RUN_DIRS=()
for MODE in ${MODES}; do
  OUT_DIR="./runs/gate1_${RUN_TAG}_${MODE}"
  RUN_DIRS+=("${OUT_DIR}")
  EXTRA_ARGS=()
  if [[ -n "${ANCHOR_JSONL}" ]]; then EXTRA_ARGS+=(--anchor-jsonl "${ANCHOR_JSONL}"); fi
  if [[ -n "${HUMANEVAL_JSONL}" ]]; then EXTRA_ARGS+=(--humaneval-jsonl "${HUMANEVAL_JSONL}"); fi
  python3 mvk_self_boost.py \
    --resume \
    --model-id "$MODEL_ID" \
    --train-jsonl mbpp_train.jsonl \
    --dev-jsonl mbpp_dev.jsonl \
    --eval-jsonl mbpp_blind_eval.jsonl \
    --train-mode "$MODE" \
    --generations "$GENERATIONS" \
    --train-k "$TRAIN_K" \
    --eval-k "$EVAL_K" \
    --sample-backend "$SAMPLE_BACKEND" \
    --vllm-gpu-mem-util "$VLLM_GPU_MEM_UTIL" \
    --sample-chunk-k "$SAMPLE_CHUNK_K" \
    --gen-batch-size "$GEN_BATCH_SIZE" \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --target-modules "$TARGET_MODULES" \
    --max-steps-per-gen "$MAX_STEPS_PER_GEN" \
    --grad-checkpointing \
    --output-dir "$OUT_DIR" \
    "${EXTRA_ARGS[@]}"
done

echo "=== [4/4] Generate Multiplicity-Corrected Empirical Report ==="
python3 analyze_gate1.py \
  --runs "${RUN_DIRS[@]}" \
  --out "./runs/gate1_${RUN_TAG}_report.md"

echo "Note: E2-E5 in asgard_subtopics_bench.py are synthetic algorithm unit tests, not real-weight evaluations."
echo "Run 'python3 asgard_subtopics_bench.py --require-real-weights' only to verify E1 loads a real Gate 1 LoRA tensor."
