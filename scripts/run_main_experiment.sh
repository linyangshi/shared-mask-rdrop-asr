#!/usr/bin/env bash
# Loops the main comparison (single / independent / encoder_only / full) over all four
# languages and five seeds. Expects `shared_mask_rdrop` to be importable (`pip install -e .`
# from the repo root).
set -euo pipefail

LANGS=(th vi id ja)
SEEDS=(42 43 44 45 46)
MODES=(single independent encoder_only full)

for lang in "${LANGS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for mode in "${MODES[@]}"; do
      echo "=== lang=$lang seed=$seed share_mode=$mode ==="
      python -m shared_mask_rdrop.train \
        --lang "$lang" --seed "$seed" --share_mode "$mode" --lam 0.7 \
        | tee -a "results_${lang}_${mode}.log"
    done
  done
done
