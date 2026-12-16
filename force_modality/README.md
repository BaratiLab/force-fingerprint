# Force multi-modality study

Design, variants, phases and how to read the score table: [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

| File | Role |
|---|---|
| `make_force_benchmark.py` | force TSV + DPFunc manifest + sequences -> `out/force_all.csv`: exactly the force table's proteins, DPFunc labels, no split |
| `run_study.py` / `run_study.sh` | train the main test (sequence + structure + force, contrastive + residual) and its ablations for several seeds on one shared split -> shared scoring table -> score every variant on every subset of its modalities -> gains -> paired comparison |
| `analyze_modalities.py` | score a trained variant on every subset of its modalities (sequence, structure, force, sequence+structure, ...) |
| `compare_arms.py` | paired bootstrap of the difference between arms on the same test proteins, per seed and averaged over seeds; two primary comparisons are fixed in advance (the main test against the same model without force, and against sequence only), every other pair is exploratory and uncorrected for the number of intervals |
| `export_gains.py` | residual gain of every GO term |

```bash
bash force_modality/run_study.sh        # default SEEDS="0 1 2"; override e.g. SEEDS="0 1 2 3 4". Results: runs/study/comparison/comparison.md (copied to force_modality/out/)
```
