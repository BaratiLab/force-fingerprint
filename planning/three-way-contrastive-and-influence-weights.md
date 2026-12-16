# Three-way contrastive objective and modality influence weights

## Goal
Test whether (a) a joint three-way contrastive loss over sequence, structure and force, and (b) an explicit influence weight per extra
input, improve on the sequence-only model, with every force model reading the pruned 23-channel force input. A result counts only if the
paired-bootstrap interval of the difference excludes zero.

## Context (read from the code and the runs so far)
- Contrastive before this change: `multipeptide/losses.py::align_loss` averaged symmetric InfoNCE over every pair of inputs (three N x N matrices
  for three inputs, each pushed toward the identity). No joint term.
- Residual head: `logit = e_seq + sum_m g_m * e_m`. `g` is trained (task loss on the combined score, 0.5 x the sequence-only loss, a small L1 on
  g), but the structure and force networks are frozen first, so they cannot learn to complement the sequence model: late fusion.
- Evidence from the earlier runs (46 force channels): structure-only and force-only networks score 0.42 to 0.45 (frequency baseline 0.42); the
  contrastive models score lower than the residual-only ones (0.497 to 0.530 against 0.547 to 0.566; sequence only 0.569). Aligning the sequence
  encoder to chance-level embeddings can only add noise, so a better combination rule cannot help until a teacher carries signal.
- No teacher weight named lambda exists in the repository history; the nearest knob was `loss.lambda_align` (one weight on the whole term).

## Decisions
| Question | Decision |
|---|---|
| Force input | the 20 pruned features plus 3 missing-value flags (23 channels) in every force model (`forces.features`) |
| Three-way loss | `loss.align: cube` (mean of the three pair cosines as the triple score; positive = the same protein in all three; N^3 cost); `both` is available, not in the study |
| Influence | B1: `loss.influence`, a fixed weight per input on the contrastive term, swept over {0, 0.1, 0.3, 1}; not learned (a learned loss weight shrinks to zero) |
| Embedding-side residual (B3) | not built: only worth it once a teacher carries signal (read from the study below) |
| Order | one study run: the existing arms with the pruned input answer "does force rise above chance", the new arms answer the rest |

## Out of scope
The deck's earlier results (they used the 46-channel input), the DPFunc comparison.

## Steps
| # | Step | Files | Status |
|---|------|-------|--------|
| 1 | Pruned force features in every force model | config.yaml, multipeptide/forces.py, tests, docs | implemented; the smoke suite passes with it |
| 2 | `loss.align` (pairs, cube, both) and `loss.influence` | losses.py, pipeline.py, config.yaml | implemented; unit-tested; trained on real force rows (smoke scale) |
| 3 | Study arms `cube_struct_force`, `cr_struct_force_w03`, `cr_struct_force_w01`; paired comparisons | run_study.py, compare_arms.py, docs | implemented; dry run checked; compared in a smoke-scale study |
| 4 | Study run on the GPU, 3 to 5 seeds, same split, every arm reported | run_study.sh | for the user |
| 5 | B3, only if step 4 shows a teacher above chance | model.py | not started |

## Verification
- Mac: `FORCE_TSV=... .venv/bin/python tests/smoke.py`, pyflakes, the study dry run.
- GPU: `SEEDS="0 1 2 3 4" bash force_modality/run_study.sh`.

## Risks and open questions
- Teachers at chance make every contrastive variant a test of noise; the force-only and residual arms of the same run show whether the pruned input changes that.
- The test set has 49 proteins (interval about +/-0.03), so differences of 0.01 to 0.02 cannot be resolved without more seeds or cross-validation over groups.
- The cube needs enough proteins per batch to supply negatives; with 32 it has 32,768 triples, and it costs N^3 memory per batch.
- The 20 features were chosen from all 512 proteins' feature values, without labels; the selection was not repeated on the training proteins alone.
