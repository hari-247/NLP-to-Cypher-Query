#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?Provide a path to the pinned 4-bit MLX base model}"
DATA=${DATA:-data/focus5}
OUT=${OUT:-adapters-scale5-reproduction}
PYTHON=${PYTHON:-../.venv-mlx/bin/python}
[[ -f "$DATA/train.jsonl" && -f "$DATA/valid.jsonl" ]] || { echo "Download both dataset splits to $DATA (see README)." >&2; exit 1; }
[[ -f "$MODEL/config.json" ]] || { echo "MODEL must be the local checkpoint path (see README)." >&2; exit 1; }
[[ ! -e "$OUT" ]] || { echo "Choose a new OUT; path exists: $OUT" >&2; exit 1; }
resume=()
if [[ -n "${STARTER_ADAPTER:-}" ]]; then
  [[ -f "$STARTER_ADAPTER" ]] || { echo "STARTER_ADAPTER must be the archived starter safetensors file." >&2; exit 1; }
  resume=(--resume-adapter-file "$STARTER_ADAPTER")
else
  echo "No archived starter: running a fresh LoRA experiment, not reproducing the released weights."
fi
if [[ "${DENSE_PARITY:-0}" == 1 ]]; then
  mkdir -p runs
  command=("$PYTHON" masked_prefix_train.py)
else
  command=("$PYTHON" -m mlx_lm lora)
fi
exec "${command[@]}" --model "$MODEL" --train --data "$DATA" --mask-prompt \
  --batch-size 1 --num-layers 8 --max-seq-length 384 --grad-checkpoint \
  --iters 60 --steps-per-eval 60 --val-batches 1 --steps-per-report 3 \
  --save-every 5 --learning-rate 0.00015 --seed 0 \
  "${resume[@]}" --adapter-path "$OUT"
