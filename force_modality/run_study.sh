#!/usr/bin/env bash
# Single end-to-end study launcher (train → infer seq / infer train-mods → score → ceilings → gains).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.conda-env/bin/python}"
CSV="${CSV:-force_modality/out/force_all.csv}"
TSV="${TSV:-normalized-features.tsv}"
OUT="${OUT:-runs/study}"
mkdir -p logs "$OUT" "$OUT/cache"

# Reuse PLM / structure / force caches when present
if [[ -d cache/study ]]; then
  for x in plm_esm2_t12_35M_UR50D.pt structures.pt forces structure_report.tsv; do
    if [[ -e cache/study/$x && ! -e $OUT/cache/$x ]]; then
      ln -sfn "$(pwd)/cache/study/$x" "$OUT/cache/$x" || true
    fi
  done
fi

GPU=0
for g in 0 1 3; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 99999)
  if [[ "${used:-99999}" -lt 2000 ]]; then GPU=$g; break; fi
done
echo "[$(date)] using GPU $GPU  out=$OUT"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONUNBUFFERED=1

$PY force_modality/run_study.py --table "$CSV" --tsv "$TSV" --out "$OUT" \
  2>&1 | tee logs/study.log

echo "[$(date)] === DONE ==="
cat "$OUT/scores.md" || true
