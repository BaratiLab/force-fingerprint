#!/usr/bin/env bash
# The whole study in one command: train the main test (sequence + structure + force, contrastive + residual) and its ablations for every seed -> score every input subset -> gains -> paired comparison of the arms.
# Environment knobs: SEEDS (default "0 1 2"), PY (python to use), CSV (benchmark table), TSV (force table), OUT (output folder). Pick a GPU with CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
CSV="${CSV:-force_modality/out/force_all.csv}"
TSV="${TSV:-normalized-features.tsv}"
OUT="${OUT:-runs/study}"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1
$PY force_modality/run_study.py --table "$CSV" --tsv "$TSV" --out "$OUT" --seeds ${SEEDS:-0 1 2} 2>&1 | tee "$OUT/study.log"
cat "$OUT/comparison/comparison.md"
