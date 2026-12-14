# Force multi-modality architecture

## What the system is for

You have ~512 proteins with MD **force fingerprints**. The task is multilabel **GO Molecular Function** prediction. The architectural question is: can structure and/or force add anything on top of a strong sequence model, without InterPro domain shortcuts (naive CA geometry only)?

The design answers that with one rule: **sequence is the deploy path**; structure and force are optional teachers that may only help through a controlled residual.

---

## Data path (before any neural net)

1. **Force TSV** (`normalized-features.tsv`): one row per simulated residue, `system` = protein id, channels = class-normalized `*_z` features (stiffness / coupling / χ / etc.; virials excluded).
2. **Benchmark table** (`force_all.csv`): those systems joined to sequences + GO-MF labels, **group-aware 80/10/10** split, **no InterPro column**.
3. **Structures**: local PDB/CIF → PDB id → AFDB. The study sets `min_plddt=0` so AF models are not filtered away for this comparison.
4. **Force ↔ structure alignment** (`multipeptide/forces.py`): MD residue string is aligned to the structure CA sequence. Truncated tails / unmatched residues are **masked**. χ NaNs become 0 plus a missing-flag channel. Proteins with force coverage below ~0.6 are dropped.

So every protein that enters training has: sequence, optional 3D graph, optional per-residue force array on that graph.

---

## Three encoders (modalities)

```
sequence  → frozen ESM-2 (35M) → small SeqEncoder adapter
structure → CA contact graph GNN (StructEncoder)          [only if as_modality=true]
force     → same graph + ArrayEncoder over force channels
```

Important switch: `structure.as_modality=false` still loads coordinates so the force array has a residue graph, but **there is no structure encoder/expert**. That is how “seq + force” works without pretending you have a structure teacher.

Sizes in the study: adapters ~256-dim × 8 layers for struct/force; sequence adapter is smaller. ESM stays frozen.

---

## How predictions are formed (the head)

**Residual head (study default):**

\[
\text{logit}_{\text{GO}} = E_{\text{seq}} + \sum_m g_{\text{GO},m}\, E_m
\]

- \(E_{\text{seq}}\) = sequence expert logits
- \(E_m\) = structure / force expert logits
- \(g\) = **per GO term × modality gains**, initialized at **0**, lightly L1-penalized (`gain_l1≈1e-3`)

At init, the model is exactly the sequence model. Structure/force can only move a GO term’s logit if that term learns a useful nonzero gain. There is **no interaction MLP** on the residual path, so other modalities cannot sneak signal in when \(g=0\).

**Gated head:** softmax mixture of experts + interaction MLP. Used only for **ceilings** (`struct_only`, `force_only`, channel groups) so a weak modality can own the prediction and show its upper bound.

---

## Training schedule

The codebase supports a three-phase recipe (A → J → B):

| Phase | Idea |
|---|---|
| **A** teacher warmup | Train structure/force expert alone, then freeze encoder (seq never freezes) |
| **J** joint align | Full pairwise InfoNCE into one embedding space |
| **B** student / residual | Task loss on the deploy path; early-stop on **seq-only** validation |

**This study turns Phase J off** (`joint_epochs=0`, `lambda_align=0`). Reason: structure/force alone are near the frequency baseline (~0.4 Fmax vs seq ~0.59); contrastive distillation was causing negative transfer. So training is: optional short teacher warmup → residual student with gains, teacher dropout so the seq-only deploy path is exercised.

Early stopping and model selection always care about **sequence-only** validation — matching how you ship the model.

---

## Study arms (what gets compared)

One protein set, one split, one scorer:

| Arm | Train | Role |
|---|---|---|
| `seq` | sequence only | baseline |
| `res_struct` | seq + structure residual | does structure help? |
| `res_force` | seq + force residual | does force help? |
| `res_struct_force` | all three residual | full fusion |
| `struct_only` / `force_only` | gated ceilings | how good is this modality alone? |
| `force_stiffness` / `coupling` / `chi` | force channel subsets | which MD channels carry GO signal |

---

## Evaluation (why the table has two rows per model)

Each multimodal checkpoint is scored twice:

1. **`infer: sequence`** — drop structure/force at test time (**deploy**)
2. **`infer: train modalities`** — feed what it was trained with

That separates two questions:

- Did multimodal training improve the **sequence-only** product?
- Does the modality help **when you have it** at inference?

`force_modality/analyze_modalities.py` goes further and scores true modality-alone paths (structure-only / force-only forwards). `force_modality/export_gains.py` dumps the learned \(g\) per GO term so you can see which functions “wanted” force or structure.

Metrics: Fmax + micro/macro AUPR + bootstrap CIs on the same test proteins / GO vocabulary.

Example score-table names:

| Name | Meaning |
|---|---|
| `res_force  [train: sequence+force \| infer: sequence]` | Trained with force residual; at inference only the AA sequence is given |
| `res_force  [train: sequence+force \| infer: sequence+force]` | Same checkpoint; at inference sequence + force are given |

---

## What the results say about the design

- Sequence carries almost all GO-MF signal.
- Residual + structure+force is a small bump (~0.591 → ~0.611 Fmax); CIs overlap.
- Force residual **without** structure hurts the seq deploy path — exactly the failure mode the residual was meant to soften, and why gains start at 0 and align is off.
- Channel ablations: χ least harmful; coupling alone can hurt.

---

## End-to-end repo flow

```
normalized-features.tsv
        ↓ make_force_benchmark.py
force_all.csv
        ↓ run_study.py / run_study.sh
train each arm → predict (seq + train-mods) → score → ceilings → gains
        ↓
runs/study/scores.md
```

Core library: `multipeptide/` + `mp.py`. Study orchestration: `force_modality/`. Shared scorer: `benchmark/score.py`.

**Summary:** strong seq deploy model, optional physical teachers admitted only through per-GO residual gains, evaluated both as a sequence product and with modalities available.

See also [`STUDY_ARCHITECTURE.md`](STUDY_ARCHITECTURE.md) for the compact study map and reproduce commands.
