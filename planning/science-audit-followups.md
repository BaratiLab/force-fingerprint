# Science audit: what the force study can and cannot show, and the changes it calls for

> Status: the teacher size and the evaluation power are addressed in `pooled-teachers-and-oof-evaluation.md` (small pooled encoders by default, the graph networks as ablations, 5-fold cross-validation by default, probes as a floor). The text below describes the study as it was before that change.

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

## Plan (answer to "do the teachers need scaling up?")
No. 409 training proteins against 6.5M-weight networks is already far past what the labels support, so scaling up would only add overfitting.
The open question is the opposite direction (smaller, regularised) and longer training, and the runs so far cannot say which. Step A decides it.

| Step | Change | Files | Status |
|---|---|---|---|
| A | Teacher sweep: size (256x8, 128x4, 64x3) x length (30 epochs, 150 epochs) for struct_only and force_only (`run_study.py --sweep`); `teacher_sweep.py` prints validation Fmax, best epoch, whether training was still improving and the training loss, and picks each teacher by validation only | `run_study.py`, `teacher_sweep.py` | implemented; the summary ran on a smoke-scale run; the sweep itself has not run (GPU) |
| B | Late fusion of the single-input runs: z = z_seq + w_struct z_struct + w_force z_force, weights fitted on the validation proteins only. Uninformative teachers give w near 0 and the score of seq_only. Needs validation predictions | `analyze_modalities.py`, `compare_arms.py` | implemented; unit test (planted weight recovered, useless input 0); ran in the smoke-scale study |
| C | Fmax at the threshold chosen on the validation proteins (`fmax_valthr`) next to the CAFA test-optimal one | `targets.py`, `compare_arms.py` | implemented; unit test; ran in the smoke-scale study |
| D | Alignment-based homolog groups (Smith-Waterman, BLOSUM62, affine gaps, 40 bits) as the default (`data.group_method`) | `multipeptide/homology.py`, `data.py`, `config.yaml` | implemented; planted homologs grouped, strangers not; on the 512 force proteins: 405 groups (largest 9), the three known close pairs now grouped; **the GO vocabulary shrinks from 92 to 78 terms** (earlier numbers are not comparable; `data.group_method=kmer` reproduces them) |
| E | Grouped K-fold cross-validation (`data.folds`, `data.fold`; `run_study.py --folds`, `FOLDS` in `run_study.sh`); `compare_arms.py --runs` pools the folds | `data.py`, `run_study.py`, `run_study.sh`, `compare_arms.py` | implemented; unit test (every protein tested once, groups whole); a 2-fold smoke-scale study ran end to end |
| F | Training-time shuffled-force control (`forces.shuffle=residues`) and arms `res_force_shuf`, `cr_struct_force_shuf` | `forces.py`, `run_study.py`, `compare_arms.py` | implemented; unit and real-table tests; `res_force_shuf` ran in the smoke-scale study |
| G | Holm-adjusted bootstrap p-values (primary and exploratory tables separately) | `compare_arms.py` | implemented; unit test |
| H | Residue-type input for the graph networks (`struct_encoder.residue_type`, `force_encoder.residue_type`, off by default). The pipeline stops a run that combines it with the contrastive loss, where it would make the alignment trivial. Variants `res_struct_force_aa`, `struct_aa_only`, `force_aa_only` | `data.py`, `model.py`, `pipeline.py`, `run_study.py`, `compare_arms.py`, `config.yaml` | implemented; unit test (read only when asked), demo-data and real-force-row runs |
| I | Cross-fitted teacher scores in phase B (`train.oof_folds=K`): each teacher is also trained on K-1 of K group-respecting folds of the training proteins and scores the fold it did not see; the gains are learned on those. The log prints the in-sample and the cross-fitted score of each teacher on the training proteins. Variants `res_struct_force_oof`, `cr_struct_force_oof` | `pipeline.py`, `data.py`, `model.py`, `run_study.py`, `compare_arms.py` | implemented; unit test (scores replace the teacher's own in training, ignored in evaluation), demo-data and real-force-row runs |
| J | Epoch picked on every input (`train.select_on=all`): the gains are validated by selection. Variant `res_struct_force_selall` | `pipeline.py`, `run_study.py`, `compare_arms.py` | implemented; demo-data run |
| K | Group bootstrap in `benchmark/score.py` (it resampled single proteins): the test proteins are grouped by the table's `group` column or by alignment (`--group-bits`) | `benchmark/score.py`, `homology.py` | implemented; unit test (the group interval is wider when proteins have copies) |
| L | The aligner against a reference: a triple-loop Gotoh implementation gives the same score on 80 random and mutated pairs. One union-find (`homology.components`) serves the split and the bootstrap groups | `tests/smoke.py`, `homology.py`, `data.py` | implemented; the groups of the 512 force proteins are unchanged by the refactor |

Remaining limits (none can be fixed by code alone): the teachers' size and length are decided by the sweep, which needs the GPU; the aligner is
not BLAST or MMseqs2 (a `group` column overrides it); 512 proteins cannot be made larger.

## Out of scope
The earlier DPFunc comparison and the slides' earlier numbers; no result of the proposed steps exists yet.

## Verification
- Cheap, on the Mac: `FORCE_TSV=... .venv/bin/python tests/smoke.py`; pyflakes; the comparison re-run on the saved smoke-scale study.
- Heavy, on the GPU machine: the teacher sweep (A), then `FOLDS=5 SEEDS="0 1 2" bash force_modality/run_study.sh` with the sizes the sweep picks; `EXTRA="res_force_shuf,cr_struct_force_shuf"` adds the shuffled-force controls if a force arm shows a gain, and `EXTRA="res_struct_force_oof,cr_struct_force_oof,res_struct_force_selall,res_struct_force_aa,struct_aa_only,force_aa_only"` the extensions (H to J).

## Open questions
- Keep `data.group_method: align` as the default? It removes the leakage found in the audit but changes the vocabulary (92 to 78 functions), so no earlier number can be compared with a rerun.
- Run the teacher sweep (A) first, then fix the teacher size for every arm, or keep 256 x 8 for continuity with the earlier runs?
- 3 or 5 seeds, and 5 folds (five times the training)?
- Which extensions to run (H to J)? Each is one extra training per seed and fold; the cross-fitted ones also train five more teachers per input.
