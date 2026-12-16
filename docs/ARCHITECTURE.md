# Force multi-modality study: design and workflow

## Question

Can structure and/or MD force fingerprints add anything on top of a strong sequence model for multilabel GO Molecular Function prediction, when the structure branch is a plain C-alpha contact graph (no InterPro domains)?
The design rule: **the sequence model is what gets deployed**; structure and force are optional teachers that reach the prediction only through a controlled residual.

## 1. Data

1. `normalized-features.tsv`: one row per simulated residue; `system` is the protein id; the channels are 20 class-normalised `*_z` features listed in `forces.features` (`config.yaml`) plus a missing-value flag for each of three of them, 23 channels in all. The 20 were pruned from the 39 candidate features (virial columns and the raw chi mean columns are consistency checks, never candidates) for redundancy, by the R² of each feature from the others, and for stability between the two halves of each trajectory. Every model that reads force uses only these channels; `forces.features: null` would use every feature column.
2. `force_modality/make_force_benchmark.py` joins those systems to sequences and GO molecular-function labels taken from DPFunc's own benchmark manifest (only the three GO root terms removed), with no curation filters: `force_modality/out/force_all.csv`. Every row is a system of the force table; nothing is added or simulated, and the table carries no split.
3. Structures: the local file where there is one, otherwise the AlphaFold DB model of the protein's UniProt accession (`structure.sources=[file,alphafold]`). The study accepts any pLDDT and any coverage (`structure.min_plddt=0`, `structure.min_coverage=0`), so no model is filtered away. How many proteins have a local file is printed when the table is built and again in the training log (`with structure=…`).
4. `multipeptide/forces.py` aligns each MD residue string to the structure's C-alpha sequence. Truncated tails and unmatched residues are masked, chi NaNs become 0 plus a missing flag, and the study sets `forces.min_coverage=0`, so any protein with at least one matched residue gets an array. Cached arrays are keyed by channel settings **and** the structure sequence, so a change of structure source/length cannot reuse a stale file of the wrong residue count.
5. **No filtering, one split.** All proteins of the table are used (`forces.require=false`). A protein whose force array cannot be built (no structure found, or no matched residue) simply has its force input masked. The proteins are split group-aware 80/10/10 (`data.split_seed`). A group is a set of relatives that never straddles two splits: proteins that share a PDB entry, or whose best local alignment (Smith-Waterman, BLOSUM62, gap 11 + 1 per residue, `multipeptide/homology.py`) scores at least `data.group_bits` = 40 bits, about 30% identity over 100 residues (`data.group_method: kmer` is the older 4-mer rule, about 55% identity, which missed distant relatives). On the 512 force proteins the alignment rule alone gives 405 groups (largest 9 proteins) against 508 for the 4-mer rule, and each of the three proteins whose partner had crossed the old split now has that partner in its group. `data.folds: K` switches to grouped K-fold cross-validation: fold `data.fold` is the test split, the validation split (10% of all proteins) comes from the other folds, the rest trains, and over the K folds every protein is a test protein once. The count and the split are printed by the study (`[study] N proteins ...`) and listed in each run's `proteins.csv`.

Labels, the GO vocabulary (terms seen in at least `--min-count` training proteins) and the metrics (protein-centric Fmax and AUPR, as in CAFA and DPFunc) are the same as in the DPFunc benchmark of `benchmark/`, so numbers are produced by the same scorer.

## 2. Encoders

```
sequence  frozen ESM-2 -> small transformer adapter
structure C-alpha trace -> mean, std, 10% / 90% quantile over residues of 7 geometry descriptors, plus size and compactness -> small MLP   (only when structure.as_modality=true)
force     the force channels -> mean, std, 10% / 90% quantile of each channel over the residues that have values -> small MLP                (modality `force`)
```

These are the *pooled* encoders (`struct_encoder.kind: pooled`, `force_encoder.kind: pooled`, 64 wide): about 6,000 weights each. The earlier encoders, 256-wide, 8-layer message-passing networks on the residue contact graph (about 6.5M weights each), remain as `kind: graph` and are the `_graph` ablations of the study. The reason for the change is capacity against data. With 409 training proteins the graph networks scored at the training-frequency baseline (Fmax 0.42 to 0.45), while a logistic regression on the 80 pooled force numbers of a protein is clearly above it: on all 512 proteins out-of-fold (grouped 5-fold, 58 terms seen in at least 15 proteins; `pooled_probe.py --cv 5`), Fmax 0.452 against 0.407 for the training frequency and 0.433 for protein length and amino-acid composition (difference to the latter +0.019, 95% interval [0.000, +0.035]); on top of the frozen ESM-2 embedding force adds +0.012 [+0.003, +0.021], and +0.014 [+0.002, +0.023] over ESM-2 plus length and composition. The signal is real and small, and a small model can use it.

The structure descriptors are the backbone angle and torsion features, the number of C-alpha neighbours within 8 and 12 A, and the distance from the centroid in units of the radius of gyration; they carry no residue identity. `structure.as_modality=false` still loads coordinates, because the force array needs a residue graph, but creates no structure encoder or expert. That is how "sequence + force" runs without a structure teacher.

`force_encoder.stats` chooses what is pooled: any of `mean`, `std`, `p10`, `p90` of the force channels, and `length` and `composition` of the structure's chain. With only `length` and `composition` the force input is replaced by the size and amino-acid fractions of the protein: the control `res_lc`, which says how much of a force gain is just protein size and composition.

Sizes (all in `config.yaml`, the single place to change them): pooled encoders 64 wide; sequence adapter 256 wide, 2 layers on top of the frozen 35M ESM-2. `--set struct_encoder.kind=graph struct_encoder.dim=256 force_encoder.kind=graph force_encoder.dim=256` restores the graph networks (256 wide, 8 layers, 8 heads, 24 neighbours within 10 A).

## 3. Prediction head

Residual head (the default; used by every `res_*` variant):

    logit[GO term] = E_seq + sum over m of  g[GO term, m] * E_m

`E_seq` and `E_m` are each modality's own expert head, and `g` is one gain per GO term and modality, initialised at 0 and penalised by `loss.gain_l1`. At initialisation the model is exactly the sequence model.
There is no interaction network on this path. A modality that is not used (hidden, absent or outside `use`) has weight 0, so a structure-only or force-only path contains no sequence logits; a path without sequence gives each modality weight 1.

Gated head (`model.head=gated`): softmax weights over the experts plus a zero-initialised interaction network. It is the alternative head of the general tool; the force study uses it in one variant only, `con_struct_force` (contrastive alignment without the residual head).

Which inputs reach the prediction is decided at inference, per call: `use` lists the modalities that are run and given weight. For a model trained on sequence + structure + force, `use=(seq,)` is the deployed model, `use=(struct,)` is the structure teacher alone, `use=(seq, struct)` adds only structure, and so on for every subset.

## 4. Training

Per modality, in order (`multipeptide/pipeline.py`, `train_model`):

| Phase | What happens |
|---|---|
| A | Each listed teacher (`train.teachers`) is trained alone on its expert loss; early stopping on its own validation score. |
| J | Only when a non-sequence teacher is listed, `train.joint_epochs > 0` and `loss.lambda_align > 0`: all modalities train together with the contrastive loss (`loss.align`); selection on the sequence-only path. |
| freeze | Non-sequence teachers (encoder, norm, expert) are frozen; their projection heads stay trainable. |
| B | Sequence side, gains and heads train on the task loss (+ expert, contrastive and distillation terms); teachers are hidden with probability `train.teacher_dropout`. Model selection always uses the sequence-only validation score. |

The two ways of using an extra input are kept apart. *Contrastive* (phase J plus the alignment term in phase B, on by default in `config.yaml`) aligns the inputs in one embedding space, with one term per pair of inputs present: one pair for two inputs, three for sequence + structure + force. `loss.align: cube` replaces the pair terms of a three-input model by one three-way term: a triple of proteins scores the mean of its three pair cosines, the positive is the same protein in all three inputs (an identity cube) and every other triple is a negative; for each input in turn, a softmax over the N x N triples that fix it at protein i must pick (i, i). It costs N^3 per batch (32 proteins: 32,768 triples). `loss.influence` scales how strongly each input teaches, e.g. `{struct: 0.3, force: 0.3}`: a term is weighted by the product of the weights of its inputs, so 0 switches an input off and the default 1 leaves the loss as it was. *Residual* (`model.head=residual`) adds each teacher's own score to the sequence score with a learned gain. They combine: the same run can use both. The study's main test uses both on all three inputs; the residual-only ablations switch the contrastive term off (`joint_epochs=0`, `lambda_align=0`), so that a teacher influences the sequence path only through the task loss and the gains; the other ablations remove force or structure and keep both combinations.

**Distillation** (`loss.lambda_distill`, residual head only, off by default) is a third way to teach the sequence path, next to the contrastive and the residual one. In phase B the sequence-only score E_seq (the deployed prediction) is pulled towards the combined score E_seq + sum g_m E_m of the same forward pass, which is held fixed: KL divergence between the two sigmoid probabilities at temperature `loss.distill_temp` (default 2), multiplied by the squared temperature. Without it the label loss alone lets E_seq leave to the teachers whatever they already explain (the sequence path becomes lazy); with it E_seq is asked to predict the corrected score from the sequence alone, which is the part of a teacher's knowledge a sequence encoder can absorb. It needs the residual head (only there is E_seq a part of the prediction) and at least one more input, and it composes with the contrastive term (`cr_dis_struct_force`). Its strength follows the gains: where the teachers add nothing (g about 0) the two scores are equal, the term costs nothing and teaches nothing, so distillation can only transfer what the residual head already finds useful. The combined score of a training protein uses the frozen teachers' in-sample scores unless `train.oof_folds` is set (`dis_struct_force_oof`).

## 5. Models

One protein set, one split, one scorer. Every variant and every seed trains, validates and tests on all proteins of the table, with the same split: the split depends only on `data.split_seed`, never on the training seed, so repeated seeds share their test proteins. Each run writes `proteins.csv` (id, split, group); `run_study.py` stops if two runs differ, lists any protein that was dropped, then writes the scoring table and the test proteins from that shared split. Models are picked by validation score only (the sequence-only validation path); test proteins are used for scoring and nothing else.

Force rows are aligned to the structure by sequence, because the simulated systems and the structures often differ in length (the simulation can be truncated or carry extra residues). Structure residues with no force row are masked. `cache/forces/alignment_*.csv` records, for every protein, its force rows, structure residues, matched residues and status, and the training log names every protein that ends up without force input.

The main test is sequence + structure + force with the contrastive term and the residual head together (`cr_struct_force`); every other variant is an ablation of it.

| Variant | Trained on | Combination | Ablation of the main test |
|---|---|---|---|
| `cr_struct_force` | sequence + structure + force | contrastive (3 pairs) + residual | **main test** |
| `cube_struct_force` | sequence + structure + force | three-way contrastive (one cube) + residual | replaces the three pair terms by one three-way term |
| `cr_struct_force_w03`, `cr_struct_force_w01` | sequence + structure + force | contrastive (3 pairs, influence 0.3 / 0.1) + residual | weaker teaching: structure and force count 0.3 / 0.1 as much in the contrastive term (0 is `res_struct_force`, 1 is the main test) |
| `res_struct_force` | sequence + structure + force | residual only | removes the contrastive term |
| `dis_struct_force` | sequence + structure + force | residual + distillation | what distillation adds to the residual arm: E_seq imitates the combined score |
| `cr_dis_struct_force` | sequence + structure + force | contrastive + residual + distillation | what distillation adds to the main test |
| `dis_struct`, `dis_force`, `dis_struct_force_oof` | one teacher / both teachers with cross-fitted scores (`train.oof_folds=5`) | residual + distillation | which teacher teaches, and whether honest teacher scores change the transfer |
| `con_struct_force` | sequence + structure + force | contrastive (3 pairs), gated head | removes the residual head: the inputs are aligned, but the scores are combined by the earlier gated head (a learned mix of the scores plus an interaction layer) |
| `cr_struct` | sequence + structure | contrastive (1 pair) + residual | removes force |
| `cr_force` | sequence + force | contrastive (1 pair) + residual | removes structure |
| `res_struct` | sequence + structure | residual only | removes force and contrastive |
| `res_force` | sequence + force | residual only | removes structure and contrastive |
| `seq_only` | sequence only | none | removes structure and force: the baseline |
| `struct_only`, `force_only` | structure only / force only (`train.solo`) | none | single-input baselines next to `seq_only`: the network trained alone on the labels, scored without the sequence |
| `res_struct_force_oof`, `cr_struct_force_oof` | `res_struct_force` / the main test with `train.oof_folds=5` | as their twins | the gains are learned on cross-fitted teacher scores: each teacher is also trained on 4/5 of the training proteins and scores the other 1/5, so no training protein is scored by a teacher that saw it (optional: `--extra`; five more teacher trainings per input) |
| `res_struct_force_selall` | `res_struct_force` with `train.select_on=all` | residual only | the epoch is picked on the validation score of every input instead of the sequence-only path, so the gains are validated (optional: `--extra`) |
| `res_struct_force_aa`, `struct_aa_only`, `force_aa_only` | `res_struct_force` / the single-input baselines with `struct_encoder.residue_type` and `force_encoder.residue_type` | residual only | the encoders also read the amino-acid type (every residue for a graph network, the composition for a pooled encoder): what geometry or force adds to a network that knows the sequence of the structure's chain. Not independent views any more, so no contrastive term (optional: `--extra`) |
| `res_force_stiffness`, `res_force_coupling`, `res_force_chi` | sequence + one force channel group | residual only | which force channels carry signal (optional: `--variants`) |
| `res_struct_force_graph`, `cr_struct_force_graph` | `res_struct_force` / the main test with the 256-wide, 8-layer graph networks | as their twins | the graph networks of the earlier studies in place of the pooled encoders: did the change of encoder matter |
| `res_lc` | sequence + the protein's length and amino-acid composition in place of force | residual only | control: how much of a force gain is protein size and composition (a force arm counts only if it beats this) |
| `res_force_shuf`, `cr_struct_force_shuf` | `res_force` / the main test with `forces.shuffle=residues` | as their twins | controls: every protein's force rows in random order, so the residue correspondence is gone and the protein's force statistics stay. A force gain that the shuffled twin also shows is not force (`res_force_shuf` runs by default, `cr_struct_force_shuf` with `--extra`) |
| `struct_only_*`, `force_only_*` | the single-input baselines at other sizes (128 wide x 4 layers, 64 x 3) and lengths (150 epochs, patience 30) | none | the teacher sweep (`run_study.py --sweep`, read with `teacher_sweep.py`): is a network at the frequency baseline too big, too small or too briefly trained? The choice is made on validation Fmax only |

A teacher is trained alone on the targets (phase A) and early-stopped on its own validation score; in the contrastive variants it is then co-adapted in phase J. It is frozen afterwards and phase B cannot change it. The structure-only and force-only baselines are runs of their own (`train.solo=struct|force`): only that first phase, with no sequence training, no other input and no contrastive term, scored without the sequence.

## 6. Evaluation: what is given at inference

Every variant is scored on every subset of the modalities it was trained with, on the same test proteins and the same GO vocabulary:

| Model | Inputs scored |
|---|---|
| `seq_only` | sequence |
| `struct_only`, `struct_aa_only` | structure |
| `force_only`, `force_aa_only` | force |
| `cr_struct`, `res_struct` | sequence, structure, sequence+structure |
| `cr_force`, `res_force`, `res_force_shuf`, `res_lc` | sequence, force, sequence+force (`res_lc`: its "force" is the protein's length and composition) |
| `cr_struct_force`, `cube_struct_force`, `cr_struct_force_w03`, `cr_struct_force_w01`, `res_struct_force`, `dis_struct_force`, `cr_dis_struct_force`, `con_struct_force`, `res_struct_force_graph`, `cr_struct_force_graph` (and the extension twins `*_oof`, `*_selall`, `*_aa`, `dis_struct`, `dis_force`) | sequence, structure, force, sequence+structure, sequence+force, structure+force, sequence+structure+force |

Row names read `cr_force  [infer: sequence+force]`. This separates three questions: how good each modality is on its own (structure, force), whether training with a teacher improved the deployed sequence-only model (the `sequence` row of a `res_*` variant against `seq_only`), and whether a modality helps when it is available at inference (`sequence+force` against `sequence`).
The study asks two different questions, and every arm trained with extra inputs is scored for both. **Teaching:** does the deployed sequence-only prediction of a model trained with structure and force beat that of a model trained without them? This is the aim of the project (can structure and force make the sequence model better?), and it is read from the `[deployed: sequence only]` rows. **Fusion:** does a model that is also given the inputs at inference beat sequence alone? The residual head acts only here: with the extra inputs absent its gain terms are zero, so a residual-only arm changes the deployed sequence path only through its training (the combined-score loss), which can as easily make the sequence path lazy as better. The contrastive term is the one mechanism that changes the sequence encoder on purpose, so it is what teaching tests. The arms are compared in pairs on the same test proteins by a paired bootstrap: test-protein groups are resampled with replacement, both arms are scored on every resample, and the difference of Fmax (and micro AUPR) is recorded. The two primary comparisons are about teaching: the main test deployed with the sequence alone against `seq_only`, and against the same model trained with structure only (`cr_struct`, deployed), which is what force adds; the other pairs are its ablations, the fusion rows (all inputs at inference) and the controls: without the contrastive term, without structure, against the single-input baselines (structure only, force only), and the residual-only twins. Each seed gets its own interval; the seed average uses the same resamples for all seeds. A gain is claimed only when the 95% interval excludes zero, and every arm and every comparison is reported, including those where force lowers the score. The difference between the two arms also includes the extra force teacher's capacity; `cr_struct_force` scored on sequence+structure alone (force withheld) is in the per-seed score tables as the within-model reference.

The sequence-only row is the deployed path (`mp.py predict` without `--structure on` computes the same thing without reading structures or the force table). `force_modality/export_gains.py` writes the learned gain of every GO term.
Metrics: Fmax, micro/macro AUPR and bootstrap intervals (`benchmark/score.py`; like `compare_arms.py` it resamples groups of related test proteins, not single proteins: relatives are not independent test cases). `compare_arms.py` reports three: Fmax (CAFA convention: the threshold is chosen on the test proteins), Fmax at the threshold chosen on the validation proteins (`fmax_valthr`, the clean counterpart) and micro AUPR.

**Probes** (`force_modality/pooled_probe.py`, run by the study on every fold's split) are the reference models that need no deep training: one regularised logistic regression per GO term on per-protein summaries, the regularisation chosen on the training proteins only. `probe_esm` (the frozen ESM-2 embedding averaged over residues) is the floor for `seq_only`: a trained sequence model that does not beat it has a problem to fix before any force result is read. `probe_force` (the pooled force channels) against `probe_lc` (length and amino-acid composition), and `probe_esm_force` against `probe_esm_lc`, ask the force question at a size 400 proteins can fit, with narrow intervals. A force gain of any deep arm counts only if it also beats the length + composition control (`res_lc`) and the shuffled-force control (`res_force_shuf`).

**Late fusion** is the baseline with no joint training: the three single-input runs are blended as z = z_sequence + w_structure z_structure + w_force z_force (z is the logit of the predicted probability), with the two weights fitted on the validation proteins only. If the structure and force networks carry nothing beyond the sequence, the weights go to about 0 and the blend scores like `seq_only`. Every joint-training arm (contrastive, residual or both) has to beat it to justify its training, and it is the one place where the weights are validated: the gains of the residual head are fitted on training proteins the teachers were trained on.

**Does the contrastive alignment work?** `compare_arms.py` also reports, for every contrastive arm, the cross-modal retrieval on the test proteins (mean over folds and seeds), written by training: the share of proteins whose own structure or force is the nearest of all test proteins, next to chance, next to the same among candidates of similar length (the honest number: length alone identifies a protein), and next to a length-only ranking. Training batches are length-bucketed, so the negatives of a batch have nearly the same length as the positive and the loss cannot be satisfied by matching length. Retrieval above the length-matched chance says the vectors of one protein agree across inputs; it does not say that the agreement carries function, which only the deployed comparison can.

**Multiple comparisons.** Two comparisons are primary and fixed in advance; every other pair is exploratory. Each seed-averaged difference also gets a two-sided bootstrap p value, Holm-corrected within the primary and within the exploratory table (`p_holm`). **Cross-validation.** With `--folds K`, `compare_arms.py` pools the test proteins of the K fold folders (the GO terms every fold keeps), so the intervals come from every protein, not from 49.

## 7. Run it

```bash
python force_modality/make_force_benchmark.py \
  --features normalized-features.tsv \
  --manifest data_branch/mf_manifest_from_data_dpfunc.tsv \
  --table benchmark_tables/slide11/full.csv \
  --structure-dir data_branch/filtered_mf_reshuffled/structures \
  --out force_modality/out/force_all.csv

bash force_modality/run_study.sh          # SEEDS="0 1 2" (3-5 recommended), FOLDS=5 (the default; FOLDS=1 is one split) grouped cross-validation: every protein is a test protein once, PY=..., CSV=..., TSV=..., OUT=... override the defaults; choose a GPU with CUDA_VISIBLE_DEVICES

python force_modality/run_study.py --table force_modality/out/force_all.csv --tsv normalized-features.tsv --out runs/sweep --sweep   # first: the teacher sweep
python force_modality/teacher_sweep.py --runs runs/sweep --seeds 0 1 2                                                               # picks each teacher by validation Fmax
```

| Output | Content |
|---|---|
| `runs/study/seed<N>/inference/scores.md`, `scores.csv` | Fmax / AUPR of every row above, per seed |
| `runs/study/comparison/comparison.md`, `comparison.csv`, `arms_by_seed.csv` | every arm, and the paired differences with intervals |
| `runs/study/seed<N>/gains/` | residual gains per GO term |
| `force_modality/out/` | copies of the main tables |

Training is light for the pooled encoders and heavy for the graph arms (nineteen runs times several seeds times the folds (`FOLDS`, default 5), the contrastive arms with an extra joint phase; `EXTRA="res_struct_force_oof,..."` adds the optional variants); run it on the GPU machine. The deployed sequence-only path reads neither structures nor the force table, so a trained checkpoint predicts without them. Checks that run on a laptop: `python tests/smoke.py`.

## 8. Known limits

- **In-sample teacher logits.** A frozen teacher fits the training proteins far better than it fits anyone else, so in phase B the gains are learned on teacher scores that are more confident than the ones they will meet on new proteins. This inflates the gains and can teach the sequence expert to lean on what the teacher already covers. `train.oof_folds=K` removes it: each teacher is also trained on K-1 of K groups-respecting folds of the training proteins, scores the fold it did not see, and phase B uses those scores for the training proteins (the log prints the teacher's score on the training proteins in-sample and cross-fitted: the gap is the problem). It costs K more teacher trainings per input and is off by default (variants `res_struct_force_oof`, `cr_struct_force_oof`). The cross-fitted teachers still use the class weights of the loss (computed from all training labels, held-out fold included), a small leak of label frequencies, not of any protein's labels. The cross-fitted teachers are plain label-trained teachers, so in a contrastive run (which co-adapts the teachers in phase J) their scores differ somewhat from those of the final teachers. Late fusion fits its two weights on validation proteins and needs none of this.
- **What is selected.** Early stopping and model choice use the sequence-only validation path by default, so the gains are never validated by selection. `train.select_on=all` picks the epoch on every input instead (variant `res_struct_force_selall`); the sequence-only deployed path is then not the one that was tuned.
- **Distillation is bounded by the gains.** Its target is E_seq + sum g_m E_m, so it can move the sequence path only as far as the residual head lets the teachers move the prediction; earlier runs had gains of at most about 0.07. If the distillation arms equal their twins, the likely reason is that there was nothing to transfer, not that the term failed: the `distill` value in the training log (0 when g is 0) shows the size of what is being imitated.
- **Many gains, few proteins.** One gain per GO term and modality on a few hundred training proteins can overfit; `loss.gain_l1` is the only regulariser.
- **Force normalisation is transductive.** The class-normalised `*_z` channels are produced upstream over all simulated proteins, so their statistics include validation and test proteins (no labels are involved). The model then standardises the channels again with training-split statistics only. The choice of the 20 features was made upstream in the same way, from the feature values of all simulated proteins and without labels; it was not repeated on the training proteins alone.
- **The teachers' size and length are set by evidence from probes, not yet by the sweep.** The pooled encoders (64 wide) replace the graph networks because 6.5M weights on 409 proteins sat at the frequency baseline while a linear model on pooled features did not. Whether 64 is the right width, and whether the encoders are trained long enough, is for the sweep (`run_study.py --sweep`, then `teacher_sweep.py`: the pooled encoder at 32 to 256 wide and the graph network at three sizes, each also trained longer); it has not been run. The choice is made on the validation score only.
- **The encoders do not see the amino-acid type by default.** Structure enters as C-alpha geometry only, and the force channels are class-normalised, which removes most of the residue type; the sequence encoder is the only path that sees it. This is deliberate: with the residue type in all three inputs the contrastive alignment would be solved by matching residues and stop being a cross-modal task. `struct_encoder.residue_type` and `force_encoder.residue_type` add the amino-acid type (an embedding of every residue in a graph network, the composition in a pooled encoder; the pipeline stops a run that combines it, or `force_encoder.stats` with `length` or `composition`, with the contrastive loss); the residual-only variants `res_struct_force_aa`, `struct_aa_only` and `force_aa_only` use it. They answer a different question: what geometry or force adds to a network that already knows the sequence of the structure's chain.
- **Close relatives and the grouping threshold.** Relatives are grouped by local alignment at 40 bits (about 30% identity over 100 residues). Relatives below that, and relatives that share function without sharing sequence, can still cross the split; results from before this rule (the 4-mer rule) are not comparable. The aligner is a plain numpy Smith-Waterman, not BLAST or MMseqs2: it reproduces a triple-loop Gotoh implementation exactly on random and mutated pairs (a test), groups planted homologs and not strangers, and gives 405 groups on the 512 force proteins; a `group` column from BLAST, MMseqs2 or a clustering overrides it.
- **Few test proteins.** One split has 49 test proteins, and the paired intervals of a three-seed run were about plus or minus 0.03 Fmax wide, so smaller differences cannot be resolved. `run_study.sh` therefore defaults to `FOLDS=5`: every protein is tested once (about 100 test proteins per fold, 512 pooled) at five times the training cost, which the small pooled encoders can afford. Fmax with a threshold chosen on the test proteins is the CAFA convention and optimistic by the same amount for every arm; `fmax_valthr` is the validation-threshold counterpart.
- **Many intervals.** `compare_arms.py` fixes two primary comparisons (the main test deployed with the sequence alone, against sequence only and against the same model without force); the other pairs are exploratory. Their bootstrap p values are Holm-corrected within each table (`p_holm`), but the intervals themselves are 95% intervals, so one lone interval that excludes zero among them can still be chance.
- **One split, several training seeds.** The train/valid/test split is fixed by `data.split_seed`; `train.seed` only changes optimisation. Arm differences are judged by the paired bootstrap over test-protein groups (and the seed-averaged interval), not by a single point estimate.
