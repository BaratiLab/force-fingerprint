# Science audit: what the force study can and cannot show, and the changes it calls for

## Goal
Make the force study answer its question: whether force adds anything to sequence (and to structure) beyond chance. A null result is only
informative if every arm could have shown an effect.

## Context (read from the code, the configs and the runs so far)
- Teachers alone (structure only, force only) score 0.42 to 0.45 Fmax, the frequency baseline (0.416). Sequence alone scores about 0.57. With
  teachers at the baseline, a combination rule (contrastive, residual or both) has nothing to combine, so the study is not yet a test of the
  rules either.
- Each graph network (about 6.5M weights) trains from scratch for at most 30 epochs: 409 proteins / batch 32 = 12 updates per epoch, about 360
  updates. A frequency-level score can be "no signal" or "not trained"; the runs so far cannot tell which.
- The graph networks never see the amino-acid type (CA geometry; class-normalised force channels).
- In phase B the gains g are fitted on the training proteins the teachers were trained on (in-sample teacher scores), and model selection uses the
  sequence-only path, so g is never validated.
- The split groups proteins at about 55% identity. Three of the 51 test proteins have a partner in train/validation at 44 to 50% identity over
  84 to 139 residues (rough local alignment, +2/-1/-2 scoring).
- 49 test proteins: paired Fmax intervals are about +/-0.03 wide.

## Done in this pass (code)
| Item | Change |
|---|---|
| Fmax definition | `fmax` evaluates only proteins with at least one true label (CAFA). Training-time validation used to count them with recall 0; the scorer and the comparison already excluded them |
| Duplicate code | the label-matrix loop existed in `benchmark/score.py` and `force_modality/compare_arms.py`; one `label_matrix` now serves both |
| Multiplicity | `compare_arms.py` marks two primary comparisons (fixed in advance) and labels the rest exploratory |
| Docs | `docs/ARCHITECTURE.md` section 8 lists the limits above |

## Proposed next (needs a decision; none is implemented)
| # | Change | Why | Cost |
|---|---|---|---|
| 1 | Teacher positive control: `struct_only` and `force_only` with `train.teacher_epochs=300`, `train.patience=50`; read the validation curves | separates "no signal" from "undertrained"; if a teacher cannot beat 0.42 even when trained long, the encoder (or its inputs) is the problem | one GPU run per teacher |
| 2 | Out-of-fold teacher scores for phase B (k-fold over groups inside the training proteins) | fits g on held-out teacher scores, as at test time | k teacher trainings per run |
| 3 | Shuffled-force control: permute force rows across residues of a protein, or across proteins | any gain or loss of the force arms that survives shuffling is regularisation or noise, not force | small code change, one GPU run |
| 4 | Stricter groups: align-based identity (MMseqs2 `group` column, or a local-alignment rule) at 30 to 40% | removes the three close pairs; the sequence baseline stops borrowing from homologs | changes the split, so earlier runs are not comparable |
| 5 | 5-fold grouped cross-validation over all 512 proteins | every protein is tested once; intervals about 2 to 3 times narrower | 5x the compute |
| 6 | Residue-type input for the graph networks (an optional arm, not a replacement) | tests whether structure and force help once they can see what residue sits where | one more arm |

## Out of scope
The earlier DPFunc comparison and the slides' earlier numbers; no result of the proposed steps exists yet.

## Verification
- Cheap, on the Mac: `FORCE_TSV=... .venv/bin/python tests/smoke.py`; pyflakes; the comparison re-run on the saved smoke-scale study.
- Heavy, on the GPU machine: steps 1 to 5 above.

## Open questions
- Step 1 first? It decides whether steps 2, 3 and 6 are worth their cost.
- Is the earlier 46-channel run meant to be repeated with the 23 pruned channels before any of these?
