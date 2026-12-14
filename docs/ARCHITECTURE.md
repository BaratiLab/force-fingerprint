# Force multi-modality study: design and workflow

## Question

Can structure and/or MD force fingerprints add anything on top of a strong sequence model for multilabel GO Molecular Function prediction, when the structure branch is a plain C-alpha contact graph (no InterPro domains)?
The design rule: **the sequence model is what gets deployed**; structure and force are optional teachers that reach the prediction only through a controlled residual.

## 1. Data

1. `normalized-features.tsv`: one row per simulated residue; `system` is the protein id; the channels are the class-normalised `*_z` features (stiffness, coupling, chi, kurtosis, ...; virial columns are consistency checks, never channels).
2. `force_modality/make_force_benchmark.py` joins those systems to sequences and GO molecular-function labels taken from DPFunc's own benchmark manifest (only the three GO root terms removed), with no curation filters: `force_modality/out/force_all.csv`. Every row is a system of the force table; nothing is added or simulated, and the table carries no split.
3. Structures: the local file where there is one (165 proteins), otherwise the AlphaFold DB model of the protein's UniProt accession (`structure.sources=[file,alphafold]`). The study accepts any pLDDT and any coverage (`structure.min_plddt=0`, `structure.min_coverage=0`), so no model is filtered away.
4. `multipeptide/forces.py` aligns each MD residue string to the structure's C-alpha sequence. Truncated tails and unmatched residues are masked, chi NaNs become 0 plus a missing flag, and the study sets `forces.min_coverage=0`, so any protein with at least one matched residue gets an array.
5. **No filtering, one split.** All proteins of the table are used (`forces.require=false`). A protein whose force array cannot be built (no structure found, or no matched residue) simply has its force input masked. The proteins are split group-aware 80/10/10 (seed 0; relatives by 4-mer similarity stay together). The count and the split are printed by the study (`[study] N proteins ...`) and listed in each run's `proteins.csv`.

Labels, the GO vocabulary (terms seen in at least `--min-count` training proteins) and the metrics (protein-centric Fmax and AUPR, as in CAFA and DPFunc) are the same as in the DPFunc benchmark of `benchmark/`, so numbers are produced by the same scorer.

## 2. Encoders

```
sequence  frozen ESM-2 -> small transformer adapter
structure C-alpha contact graph -> geometry-only graph network          (only when structure.as_modality=true)
force     the same graph + per-residue force channels -> graph network   (modality `force`)
```

`structure.as_modality=false` still loads coordinates, because the force array needs a residue graph, but creates no structure encoder or expert. That is how "sequence + force" runs without a structure teacher.
Study sizes: structure and force networks 256 wide, 8 layers; the sequence adapter is smaller; ESM-2 stays frozen.

## 3. Prediction head

Residual head (the default; used by every `res_*` variant):

    logit[GO term] = E_seq + sum over m of  g[GO term, m] * E_m

`E_seq` and `E_m` are each modality's own expert head, and `g` is one gain per GO term and modality, initialised at 0 and penalised by `loss.gain_l1`. At initialisation the model is exactly the sequence model.
There is no interaction network on this path. A modality that is not used (hidden, absent or outside `use`) has weight 0, so a structure-only or force-only path contains no sequence logits; a path without sequence gives each modality weight 1.

Gated head (`model.head=gated`): softmax weights over the experts plus a zero-initialised interaction network. The study uses it only for the modality ceilings (`struct_only`, `force_only`, `force_*`), where a modality alone may own the prediction.

## 4. Training

Per modality, in order (`multipeptide/pipeline.py`, `train_model`):

| Phase | What happens |
|---|---|
| A | Each listed teacher (`train.teachers`) is trained alone on its expert loss; early stopping on its own validation score. |
| J | Only when a non-sequence teacher is listed, `train.joint_epochs > 0` and `loss.lambda_align > 0`: all modalities train together with a pairwise contrastive loss; selection on the sequence-only path. |
| freeze | Non-sequence teachers (encoder, norm, expert) are frozen; their projection heads stay trainable. |
| B | Sequence side, gains and heads train on the task loss (+ expert and contrastive terms); teachers are hidden with probability `train.teacher_dropout`. Model selection always uses the sequence-only validation score. |

The study turns phase J and the contrastive term off in every variant (`joint_epochs=0`, `lambda_align=0`), so a teacher influences the sequence path only through the task loss and the gains. The default `config.yaml` keeps them on.

## 5. Variants

One protein set, one split, one scorer. Every variant trains, validates and tests on all proteins of the table, with the same split. Each run writes `proteins.csv` (id, split, group); `run_study.py` stops if two variants differ, then writes the scoring table and the test proteins from that shared split. A sequence-only or structure-only prediction does not need force data.

| Variant | Trained with | Head | Question |
|---|---|---|---|
| `seq` | sequence | residual | baseline |
| `res_struct` | sequence + structure | residual | does structure help? |
| `res_force` | sequence + force | residual | does force help? |
| `res_struct_force` | sequence + structure + force | residual | both together |
| `struct_only`, `force_only` | that modality | gated | how much signal does it carry alone? |
| `force_stiffness`, `force_coupling`, `force_chi` | one force channel group | gated | which channels carry signal? |

## 6. Evaluation

Each multimodal checkpoint is scored twice on the same test proteins and GO vocabulary:

| Row name | Meaning |
|---|---|
| `res_force  [train: sequence+force \| infer: sequence]` | trained with force, given only the sequence at test time (the deployed path) |
| `res_force  [train: sequence+force \| infer: sequence+force]` | the same checkpoint, given sequence and force |

That separates "did multimodal training improve the sequence-only product" from "does the modality help when it is available". `force_modality/analyze_modalities.py` additionally scores each modality alone (structure-only, force-only forward passes), and `force_modality/export_gains.py` writes the learned gain of every GO term.
Metrics: Fmax, micro/macro AUPR and bootstrap intervals (`benchmark/score.py`).

## 7. Run it

```bash
python force_modality/make_force_benchmark.py \
  --features normalized-features.tsv \
  --manifest data_branch/mf_manifest_from_data_dpfunc.tsv \
  --table benchmark_tables/slide11/full.csv \
  --structure-dir data_branch/filtered_mf_reshuffled/structures \
  --out force_modality/out/force_all.csv

bash force_modality/run_study.sh          # PY=..., CSV=..., TSV=..., OUT=... override the defaults; choose a GPU with CUDA_VISIBLE_DEVICES
```

| Output | Content |
|---|---|
| `runs/study/scores.md`, `scores.csv` | Fmax / AUPR of every row above |
| `runs/study/modality_analysis/` | each modality alone |
| `runs/study/gains/` | residual gains per GO term |
| `force_modality/out/` | copies of the main tables |

Training is heavy (256-wide, 8-layer graph networks); run it on the GPU machine. The deployed sequence-only path reads neither structures nor the force table, so a trained checkpoint predicts without them. Checks that run on a laptop: `python tests/smoke.py`.

## 8. Known limits

- **In-sample teacher logits.** In phase B the gains and the sequence expert are fitted on the same proteins the frozen teachers were trained on, so the teacher logits seen there are more confident than on new proteins. This can inflate the gains and can teach the sequence expert to lean on what the teacher already covers. Out-of-fold teacher logits would remove it; they are not implemented, and the effect has not been measured.
- **What is selected.** Early stopping and model choice use only the sequence-only validation path; the path with modalities is never tuned on validation, so its rows are context, not a tuned result.
- **Many gains, few proteins.** One gain per GO term and modality on a few hundred training proteins can overfit; `loss.gain_l1` is the only regulariser.
- **Force normalisation is transductive.** The class-normalised `*_z` channels are produced upstream over all simulated proteins, so their statistics include validation and test proteins (no labels are involved). The model then standardises the channels again with training-split statistics only.
- **Single split and seed.** Differences between rows should be read against the bootstrap intervals, not as exact gaps.
