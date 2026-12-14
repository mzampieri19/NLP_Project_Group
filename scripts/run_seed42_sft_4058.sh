#!/usr/bin/env bash
# Execute the nine seed-42 jobs on a Linux machine with two visible A100 40GB cards.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf 'Usage: bash scripts/run_seed42_sft_4058.sh /persistent/4058-root\n' >&2
  exit 2
fi
root=$1
cd "$(dirname "$0")/.."
export SFT_GIT_COMMIT="${SFT_GIT_COMMIT:-$(git rev-parse HEAD)}"
mkdir -p "$root/logs"
for model in qwen llama mistral; do
  python -m src.training.formal_sft_4058 validate-cache --model "$model" --root "$root" >/dev/null
  if [[ ! -f "$root/smoke/$model/batch-1.json" ]]; then
    printf 'Run and verify the batch-1 smoke test for %s first.\n' "$model" >&2
    exit 2
  fi
done

run_one() {
  local model=$1 condition=$2 gpu=$3
  local output="$root/runs/$model/$condition/seed-42"
  if [[ -f "$output/run_summary.json" ]]; then
    python - "$output" <<'PY'
from pathlib import Path
import sys
from src.training.formal_sft_4058 import verify_final_adapter

verify_final_adapter(Path(sys.argv[1]))
PY
    return
  fi
  local -a trainer=(-m src.training.formal_sft_4058 train --micro-batch 1)
  if [[ -d "$output" ]]; then
    trainer=(-m src.training.resume_sft_4058_linux)
  fi
  CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python -u "${trainer[@]}" --root "$root" --model "$model" --condition "$condition" \
    --seed 42 >> "$root/logs/$model-$condition-seed-42.log" 2>&1
}

run_pair() {
  local left_model=$1 left_condition=$2 right_model=$3 right_condition=$4
  local left_pid right_pid failed=0
  run_one "$left_model" "$left_condition" 0 &
  left_pid=$!
  run_one "$right_model" "$right_condition" 1 &
  right_pid=$!
  wait "$left_pid" || failed=1
  wait "$right_pid" || failed=1
  if (( failed )); then
    printf 'Check %s/logs for %s/%s and %s/%s.\n' \
      "$root" "$left_model" "$left_condition" "$right_model" "$right_condition" >&2
    return 1
  fi
}

run_pair qwen neutral qwen empathy
run_pair qwen original llama neutral
python -m src.training.formal_sft_4058 verify-group --root "$root" --model qwen --seed 42
# The standalone training launcher leaves the evaluation handoff to the evaluation workflow.
run_pair llama empathy llama original
python -m src.training.formal_sft_4058 verify-group --root "$root" --model llama --seed 42
run_pair mistral neutral mistral empathy
run_one mistral original 0
python -m src.training.formal_sft_4058 verify-group --root "$root" --model mistral --seed 42
