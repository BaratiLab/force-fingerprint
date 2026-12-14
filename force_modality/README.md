# Force multi-modality study

**Architecture:** [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) · [`docs/STUDY_ARCHITECTURE.md`](../docs/STUDY_ARCHITECTURE.md)

Same proteins, same split, **no InterPro** (naive structure GNN).

## Train vs infer

Each variant is **one trained model**. Score rows differ only by what you feed at **inference**:

| Bracket | Meaning |
|---------|---------|
| `infer: sequence` | Deploy path — AA sequence only (structure/force dropped) |
| `infer: sequence+force` (etc.) | Same checkpoint — feed the modalities used in training |

So `res_force  [train: sequence+force | infer: sequence]` means: trained with force, evaluated sequence-only.

## Run

```bash
# Build the table once
python force_modality/make_force_benchmark.py \
    --features normalized-features.tsv \
    --manifest data_branch/mf_manifest_from_data_dpfunc.tsv \
    --table benchmark_tables/slide11/full.csv \
    --structure-dir data_branch/filtered_mf_reshuffled/structures \
    --out force_modality/out/force_all.csv

# Full study → runs/study/
bash force_modality/run_study.sh
```

Results: `runs/study/scores.md` (also copied to `force_modality/out/scores.md`).

## Defaults

- `structure.domains=false` — plain CA-contact GNN
- `structure.as_modality=false` on force-only arms — coords load for the force graph; no structure encoder
- Residual head, `lambda_align=0`, no contrastive Phase J
- Force channels from `normalized-features.tsv`, aligned to structure residues
