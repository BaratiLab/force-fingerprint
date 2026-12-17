# Low-capacity force/structure teachers and a better-powered evaluation

## Goal
Make the study able to answer one question: does force (and structure) add anything to a sequence model? That needs (a) teachers that can learn from 409 training proteins and (b) an evaluation whose paired intervals are narrow enough to see a gain of about 0.01 Fmax.

## Evidence (real runs on this Mac, 2026-12-16, cheap models only, no network training)
Reproduce with `force_modality/pooled_probe.py` (`--cv 5` for the grouped cross-validation below, `--study <fold dir>` for the study's own split).

Protocol of `pooled_probe.py --cv 5`: all 512 force proteins, grouped 5-fold cross-validation (alignment groups at 40 bits, so relatives are never split), 58 terms with at least 15 positive proteins (label-only choice), logistic regression per term, regularisation chosen by an inner grouped 3-fold on the training part only, 200-resample group bootstrap. Force input: mean and standard deviation over residues of each of the 20 pruned `_z` features (40 numbers per protein; the missing-value flags and the mask are not used).

| Model (out-of-fold Fmax, 512 proteins) | Fmax | 95% CI |
|---|---|---|
| train frequency | 0.407 | 0.391–0.422 |
| length + amino-acid composition | 0.433 | 0.416–0.451 |
| force, pooled | 0.454 | 0.436–0.473 |
| ESM-2 35M, mean over residues | 0.539 | 0.511–0.565 |
| ESM-2 + force | 0.548 | 0.523–0.574 |

Paired differences (same proteins, group bootstrap): force − frequency +0.047 [+0.033, +0.062]; force − (length + composition) +0.021 [+0.006, +0.034]; (ESM-2 + force) − ESM-2 +0.009 [+0.002, +0.014]. Mean per-term AUC: force 0.644, length + composition 0.627, ESM-2 0.774; force exceeds 0.6 on 36 of 58 terms.

On the study's own single split (409/52/51, 78 terms; `pooled_probe.py` on the study's split, force input 80 numbers: mean, standard deviation and 10% and 90% quantiles of the 20 features): frequency 0.425, force pooled 0.488, ESM-2 mean 0.621, ESM-2 + force 0.626 (test Fmax, 51 proteins; one split, no interval).

## What this says
1. **Force carries real but small function signal.** It beats frequency and beats protein length and composition, and it adds about 0.01 Fmax to a sequence embedding.
2. **The graph-network teachers are the wrong size.** A linear model on 40 numbers per protein is 0.047 above frequency; the 6.5M-weight graph networks sit at 0.42–0.45, i.e. at frequency. The failure is capacity against 409 proteins, not absence of signal.
3. **The 49-protein test set cannot see this.** Its paired intervals are about ±0.03; the effect is about 0.01. The study as built measures noise.
4. **The sequence model needs a floor.** On the same split a linear probe on frozen mean-pooled ESM-2 scores 0.621 test Fmax, against 0.569 for the trained `seq_only` model. The two numbers use different groupings and vocabularies (the 0.569 is from the 4-mer split, 92 terms), so they are not comparable yet. Step 3 reruns both on one protocol.

## Context and decisions already made
- Sequence stays the primary input. Structure and force are optional extra inputs.
- Alignment grouping (40 bits), cross-fitted teacher scores, shuffled-force control, influence weights, cube loss and the existing arms are kept.
- Force input is the 23 pruned channels in `config.yaml` (`forces.features`).

## Out of scope
- Upstream benchmark code and the user's earlier GPU outputs.
- The deck (updated after results exist).
- Any change of the label set or the data table.

## Steps
Decision taken: pooled encoders are the default teachers; the graph networks stay as the `_graph` ablations.

| # | Step | Files | Status |
|---|---|---|---|
| 1 | The probes as a permanent tool: grouped K-fold, inner-CV regularisation, paired group bootstrap; arms `probe_lc`, `probe_force`, `probe_esm`, `probe_esm_lc`, `probe_esm_force` (pooled structure geometry is not probed: its structures must be resolved, which may download) | `force_modality/pooled_probe.py`, `tests/smoke.py` | implemented; `--cv 5` executed on the real table and reproduces the numbers above; unit test passes |
| 2 | Pooled encoders as `kind: pooled` (default) next to `kind: graph` | `multipeptide/model.py`, `config.yaml`, `multipeptide/pipeline.py` (guard) | implemented; unit tests pass; one-epoch training on real force rows executed with the defaults, with the frozen-teacher check |
| 3 | Controls and graph ablations: `res_lc`, `res_force_shuf` in the default arms; `res_struct_force_graph`, `cr_struct_force_graph`; sweep over pooled widths and graph sizes | `force_modality/run_study.py`, `force_modality/compare_arms.py` | implemented; dry run and smoke-scale study executed |
| 4 | Grouped 5-fold over all 512 proteins as the default evaluation | `force_modality/run_study.sh`, docs | implemented (`FOLDS=5` default); a 2-fold smoke-scale study executed |
| 5 | The floor: probes are arms of the comparison (`probe_esm` against `seq_only`) | `force_modality/compare_arms.py` | implemented; compared in the smoke-scale study |
| 6 | Teaching-first comparison: every arm with extra inputs is also scored deployed (sequence only); the primary comparisons are about teaching; a retrieval table says whether the contrastive alignment works | `force_modality/compare_arms.py`, `multipeptide/diagnostics.py` | implemented; compared in a 2-fold smoke-scale study |
| 7 | Distillation (`loss.lambda_distill`): the sequence-only score is pulled towards the combined score of the same pass; arms `dis_struct_force`, `cr_dis_struct_force`, extensions `dis_struct`, `dis_force`, `dis_struct_force_oof` | `multipeptide/targets.py`, `losses.py`, `pipeline.py`, `config.yaml`, `force_modality/run_study.py`, `compare_arms.py` | implemented; loss unit-tested for all four target kinds; trained on the demo data and on real force rows (smoke scale); a 1-fold smoke-scale study compared every new arm |
| 8 | Tests, audit, docs, commit and push | all | see the commit |
| 9 | The pooled force encoder reads the three missing-value flags as per-channel masks, not as inputs (their means are the amino-acid composition, a contrastive shortcut); the probe already pooled each channel over its defined residues | `multipeptide/model.py`, `multipeptide/forces.py`, `multipeptide/features.py` | implemented; unit test (a flagged channel is read only where defined, the flag is no input) |
| 10 | Distillation from privileged inputs (`train.kd_folds`): cross-fitted teachers with every input, a sequence-only student on labels + soft targets; arms `kd_struct_force` and its control `kd_seq` (third primary comparison), extensions `kd_cr_struct_force`, `kd_struct`, `kd_force` | `multipeptide/pipeline.py`, `multipeptide/losses.py`, `config.yaml`, `force_modality/run_study.py`, `force_modality/compare_arms.py`, docs | implemented; demo and real-force-row training runs in the smoke suite |
| 11 | The student's capacity: `seq_encoder.kind: pooled` (mean ESM-2 embedding, small MLP) and the arm `seq_only_pooled` | `multipeptide/model.py`, `config.yaml`, `force_modality/run_study.py`, `force_modality/compare_arms.py` | implemented; unit test |

Not done: the teacher sweep and the full-size study (GPU), and the pooled structure probe. The distillation arms are bounded by the residual gains (the target is E_seq + sum g E_m), so at the gain sizes of the earlier runs (at most about 0.07) they may have little to transfer; the study answers that.

## Verification
Cheap, on this Mac:
- `python force_modality/pooled_probe.py --table force_modality/out/force_all.csv --tsv ../normalized-features.tsv` reproduces the table above (same numbers up to the seed of the bootstrap).
- `FORCE_TSV=../normalized-features.tsv python tests/smoke.py` including the new pooled-encoder scenarios.
- Smoke-scale study with `FOLDS=2 SEEDS=0` on the 60-protein subset.

For the GPU machine:
```bash
FOLDS=5 SEEDS="0 1 2" bash force_modality/run_study.sh
```

## Risks and open questions
- **Pooling loses per-residue information** (which residues are stiff). That is the point at 409 proteins; if a pooled encoder turns out to lose a signal the graph network found, the `_graph` arms show it. A middle option is pooling over the 8 A neighbourhood of each residue.
- **The pooled force gain may be length in disguise.** The probe shows force beating length + composition by +0.019 [0.000, +0.035] alone and by +0.014 [+0.002, +0.023] on top of ESM-2; the study carries `res_lc` for the deep arms.
- **The diagnostics chose terms (at least 15 positives) from all 512 proteins' labels.** A label-only choice that cannot favour any arm; the study itself keeps the training-only vocabulary.
- **Cross-validation over the whole table removes the held-out test set.** Model choices (width, learning rate) are fixed from config and made on the validation proteins inside each fold only.
- **Width 64 is a first guess.** The sweep (`--sweep`, `teacher_sweep.py`) decides it on validation scores.
