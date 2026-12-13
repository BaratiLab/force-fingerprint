# Force fingerprints as a third modality

The per-residue force table from `aksimentievlab/force-fingerprint-analysis` (`normalize_features.py` output, `normalized-features.tsv`) is read by the core code
(`multipeptide/forces.py`) as a per-residue modality named `force`, next to `seq` and `struct`.

```bash
python mp.py train --csv table.csv --targets go_terms:multilabel --structure on --force-tsv normalized-features.tsv \
    --set 'train.teachers=[struct,force]'          # forces as a second teacher
python mp.py train ... --force-tsv normalized-features.tsv --set 'train.teachers=[struct]'   # forces as an input (student)
```

**How the data is used** (settings under `forces:` in `config.yaml`)
* `system` in the TSV = the table's protein id. With `forces.require: true` (default) the run uses only the proteins that have force data.
* Channels: the class-normalised `<feature>_z` columns (z-scored within residue type) + 3 missing-value flags (chi1, chi2, side-chain axis). `virial_*` are consistency checks and are not channels. `forces.groups` selects feature families (stiffness, coupling, facf, chi, kurtosis, slow, motion).
* Truncated tails: MD residues are aligned to the structure's sequence; structure residues without an MD residue are NaN = masked. A protein is used only if >= `forces.min_coverage` (0.6) of its structure gets values.
* NaN dihedrals / rare residue classes: 0 plus a flag. The model standardises channels with training-split statistics.

**Teacher or student** (`train.teachers`, default `[struct]`)
* Teacher modalities are each trained alone on the targets, then frozen; the sequence side is trained to agree with all of them (contrastive). The deployed model needs the sequence only, no MD.
* A modality not in the list is a student: trained jointly, and needed at prediction time. `forces.modality: false` uses the force data only to pick the proteins (control run).

**What the force branch sees.** Force values are placed on the structure's residues and passed through the same contact-graph network as the structure branch (edges come from the C-alpha geometry). So `force` is *forces on the structure graph*, not forces alone: a `force`-only score includes the geometry. The structure branch sees C-alpha geometry only (never residue identity or forces), but when the table has an `interpro` column its pooling is guided by the protein's InterPro domains (DPFunc-style), so the structure teacher is geometry + domains. The force branch has no such guide.

**Residual head** (`--set model.head=residual`, default `gated`). `logit = E_seq + sum_m g[target, m] * E_m`, every gain `g` starts at 0 and the sequence expert is never hidden or down-weighted, so training starts exactly at the sequence-only model and a modality only moves a GO term where it helps. `loss.gain_l1` adds an L1 penalty on the gains. With `gated` (the default) the experts are softmax-averaged, so a weaker modality dilutes the sequence expert wherever it is present.

**Controls written to `results.json`** (`_controls`): `struct_shuffled` and `<group>_shuffled` (every protein gets another protein's structure / force array: a head that uses the input must get worse), and `without_<group>`. If the shuffled score is not lower than the full score, the model is not using that input.

**Compare** (same proteins, split and settings): `python force_modality/run_force.py --table force_modality/out/reduced_resplit_force.csv --tsv normalized-features.tsv --out runs/force`
runs `struct` (no force input), `force_student` and `force_teacher` (add `--variants ...,force_student_res,force_teacher_res` for the residual head), predicts with sequence only (and with structure + forces at inference for the force variants), and scores them.
`make_force_table.py` writes the table of proteins with force data and points `structure_file` at local copies.

**All 512 force proteins, no curation filters.** `make_force_benchmark.py` builds the table from every protein in the force TSV (sequences/accessions from the DPFunc UniProt cache, DPFunc's own labels minus the three GO roots, group-aware 80/10/10 split). Run it with the filters off:
`--set structure.min_plddt=0 forces.require=false forces.min_coverage=0` (every protein stays; one without a usable structure or force array is simply masked for that modality).
`run_force.py --variants seq_only,struct,force_student,force_teacher` adds the plain sequence model (`--structure off`, no forces) as the reference row.

**Bigger teachers.** The structure and force teachers are small by default (0.85M and 0.12M weights) and plateau at a validation Fmax of ~0.40. Their size is set by `struct_encoder.{dim,layers,heads}` and `force_encoder.{dim,layers,heads}`;
`train.grad_checkpoint=true` recomputes the graph layers in the backward pass (about 2x slower, a fraction of the memory), which keeps batch size 32 for e.g. dim 256 x 8 layers (6.5M weights each, about 6 GB at the longest batch). `train.teacher_epochs` bounds the teacher phase (early stopping inside it).

**Limits.** 166 of the 635 curated proteins are in the TSV; after the coverage check about 165 remain (127 train / 20 valid / 18 test) with 22 GO terms of >= 10 training proteins. The test set is too small for
conclusions: read the scores as a code check, and enlarge the set before comparing.
