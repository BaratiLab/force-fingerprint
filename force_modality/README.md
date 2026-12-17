# Force multi-modality study

Design, variants, phases and how to read the score table: [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

| File | Role |
|---|---|
| `make_force_benchmark.py` | force TSV + DPFunc manifest + sequences -> `out/force_all.csv`: exactly the force table's proteins, DPFunc labels, no split |
| `run_study.py` / `run_study.sh` | train the main test (sequence + structure + force, contrastive + residual) and its ablations for several seeds and 5 folds (the default) -> shared scoring table -> score every variant on every subset of its modalities -> gains -> paired comparison; `--folds K` for grouped cross-validation, `--sweep` for the teacher sweep, `--extra` for the optional arms (shuffled force of the main test, cross-fitted gains, epoch picked on every input, residue type, other distillation teachers) |
| `pooled_probe.py` | the reference models that need no deep training: logistic regressions on per-protein summaries (length + composition, pooled force channels, the ESM-2 embedding, and combinations). `--study` writes them as arms of a study (the floor for `seq_only`, and the length + composition comparison for force); `--cv K` is a standalone grouped out-of-fold check over all proteins |
| `analyze_modalities.py` | score a trained variant on every subset of its modalities (sequence, structure, force, sequence+structure, ...) |
| `compare_arms.py` | paired bootstrap of the difference between arms on the same test proteins, per seed and averaged over seeds; three primary comparisons are fixed in advance and are about teaching (the main test deployed with the sequence alone, against sequence only and against the same model without force; the sequence-only student distilled from cross-fitted sequence + structure + force models against the student distilled from sequence-only models), every other pair is exploratory and uncorrected for the number of intervals; every arm trained with extra inputs is scored both deployed (sequence only) and with its inputs at inference, and a table gives the cross-modal retrieval of the contrastive arms; also late fusion of the single-input runs (weights fitted on the validation proteins), Fmax at the validation-chosen threshold, Holm-corrected p values, and pooling of the folds of a cross-validation |
| `export_gains.py` | residual gain of every GO term |
| `teacher_sweep.py` | reads the runs of `run_study.py --sweep` (single-input networks of other sizes and lengths): validation Fmax, best epoch and training loss of each, and the teacher chosen by validation only |

```bash
bash force_modality/run_study.sh        # default SEEDS="0 1 2"; override e.g. SEEDS="0 1 2 3 4"; FOLDS=1 for one split instead of the default grouped 5-fold cross-validation. Results: runs/study/comparison/comparison.md (copied to force_modality/out/)
```
