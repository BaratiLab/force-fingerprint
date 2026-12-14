#!/usr/bin/env bash
# The whole study in one command: train every variant -> predict (sequence only / training modalities) -> score -> modality ceilings -> gains.
# Environment knobs: PY (python to use), CSV (benchmark table), TSV (force table), OUT (output folder). Pick a GPU with CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
CSV="${CSV:-force_modality/out/force_all.csv}"
TSV="${TSV:-normalized-features.tsv}"
OUT="${OUT:-runs/study}"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1
$PY force_modality/run_study.py --table "$CSV" --tsv "$TSV" --out "$OUT" 2>&1 | tee "$OUT/study.log"
cat "$OUT/inference/scores.md"
