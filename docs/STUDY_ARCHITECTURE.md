# Force multi-modality study

**Full design narrative:** [`ARCHITECTURE.md`](ARCHITECTURE.md)

One pipeline. Train a model with some modalities, then score it at inference with either **sequence alone** (deploy) or the **same modalities it was trained with**.

---

## 1. Goal

Predict **GO Molecular Function** on the 512 proteins that have MD force fingerprints.

Compare residual fusion of sequence + structure + force against sequence alone, without DPFunc InterPro domains (structure is a naive CA-contact GNN).

---

## 2. Train vs infer (how to read the score table)

Every non-seq row is a **single trained checkpoint**. The bracket is the **inference input**, not a second training recipe.

```
train  →  model sees sequence (+ structure / force teachers as configured)
infer  →  at test time we either
            (a) feed sequence only, or
            (b) feed the same modalities used in training
```

Example:

| Score-table name | Meaning |
|---|---|
| `res_force  [train: sequence+force \| infer: sequence]` | Trained with force residual; **at inference only the AA sequence** is given |
| `res_force  [train: sequence+force \| infer: sequence+force]` | Same checkpoint; **at inference sequence + force** are given |

So “force … infer: sequence” is intentional: multimodal pretraining / residual training, sequence-only deploy.

---

## 3. Data

1. `normalized-features.tsv` — per-residue MD force channels (`*_z`), 512 systems.
2. `force_modality/make_force_benchmark.py` → `force_modality/out/force_all.csv` (group-aware 80/10/10, no InterPro).
3. Structures via local file → PDB → AFDB; study uses `structure.min_plddt=0`.

Force alignment / NaN masking: `multipeptide/forces.py` (MD seq → CA seq; uncovered residues masked).

---

## 4. Model

| Modality | Encoder |
|---|---|
| sequence | frozen ESM-2 → small SeqEncoder |
| structure | CA-contact GNN (`structure.as_modality`) |
| force | same graph + ArrayEncoder over force channels |

**Residual head (default):**  
\(\mathrm{logit} = E_{\mathrm{seq}} + \sum_m g_{\mathrm{GO},m}\, E_m\) with \(g\) init 0 (per term × modality). No InfoNCE align in the study (`lambda_align=0`, `joint_epochs=0`).

**Gated head:** used only for modality ceilings (`struct_only`, `force_*`).

---

## 5. Variants (what `run_study.py` trains)

| Name | Train modalities | Role |
|---|---|---|
| `seq` | sequence | baseline |
| `res_struct` | sequence + structure | residual add-on |
| `res_force` | sequence + force | residual add-on |
| `res_struct_force` | sequence + structure + force | full residual |
| `struct_only` / `force_only` | gated ceiling | upper bound for that modality |
| `force_stiffness` / `force_coupling` / `force_chi` | force channel groups | which force channels carry GO signal |

Each (except pure `seq`) is scored twice: `infer: sequence` and `infer: <train mods>`.

---

## 6. Reproduce

```bash
# Table (once)
python force_modality/make_force_benchmark.py \
  --features normalized-features.tsv \
  --manifest data_branch/mf_manifest_from_data_dpfunc.tsv \
  --table benchmark_tables/slide11/full.csv \
  --structure-dir data_branch/filtered_mf_reshuffled/structures \
  --out force_modality/out/force_all.csv

# Full study (tmux-friendly)
bash force_modality/run_study.sh
# or:  python force_modality/run_study.py --table force_modality/out/force_all.csv \
#          --tsv normalized-features.tsv --out runs/study
```

Outputs:

| Path | Content |
|---|---|
| `runs/study/scores.md` | Main Fmax / AUPR table |
| `runs/study/modality_analysis/` | Per-modality inference ceilings |
| `runs/study/gains/` | Residual \(g\) per GO term |
| `force_modality/out/scores.md` | Copy of the main table |

---

## 7. Layout

```
mp.py / multipeptide / config.yaml   core train & predict
force_modality/
  make_force_benchmark.py            build force_all.csv
  run_study.py                       train → dual infer → score → ceilings → gains
  run_study.sh                       GPU pick + tmux-friendly wrapper
  analyze_modalities.py              modality-alone inference from checkpoints
  export_gains.py                    dump residual gains
  out/                               table + published score copies
benchmark/score.py                   shared Fmax / AUPR scorer
docs/STUDY_ARCHITECTURE.md           this file
```

---

## 8. Design choices

| Choice | Why |
|---|---|
| No InterPro | Fair physical-structure teacher |
| Same 512 force proteins for every arm | Fair comparison |
| Residual per-GO gains, init 0 | Weak modalities cannot dilute sequence by default |
| No contrastive Phase J in this study | Avoid negative transfer from weak teachers |
| Dual inference scoring | Separates “did training help the deploy path?” from “does the modality help when available?” |
