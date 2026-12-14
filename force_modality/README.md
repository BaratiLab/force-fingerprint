# Force multi-modality study

Design, variants, phases and how to read the score table: [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

| File | Role |
|---|---|
| `make_force_benchmark.py` | force TSV + manifest + sequences -> `out/force_all.csv` (group-aware 80/10/10, no InterPro) |
| `run_study.py` / `run_study.sh` | train every variant -> predict (sequence only, training modalities) -> score -> ceilings -> gains |
| `analyze_modalities.py` | score each modality alone from the trained checkpoints |
| `export_gains.py` | residual gain of every GO term |

```bash
bash force_modality/run_study.sh        # results: runs/study/scores.md (copied to force_modality/out/)
```
