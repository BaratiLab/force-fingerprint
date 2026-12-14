"""Benchmark table of EVERY protein that has force data (no curation filters: monomer / membrane / homolog / pLDDT filters are not applied).

  python force_modality/make_force_benchmark.py --features ../normalized-features.tsv --manifest ../force-fingerprint/mf_manifest_from_data_dpfunc.tsv \
      --uniprot ../force-fingerprint/dpfunc_filter_cache/uniprot.tsv --structure-dir ../force-fingerprint/filtered_mf/structures \
      --out force_modality/out/force_all.csv

Rows: the `system`s of the force table. Sequence + accession: the UniProt cache of the DPFunc filter. Labels: DPFunc's own molecular-function terms
for the protein (only the three GO root terms are removed, as in build_benchmark_tables.py's `full` table). Structure: the local file when there is
one, else empty (the model then looks the protein up by UniProt id: PDB / AlphaFold). Split: the pipeline's group-aware 80/10/10 split (proteins with
shared PDB entries or >= ~50-60% identity by 4-mer containment stay on the same side), seed 0."""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from multipeptide.data import assign_groups, assign_split     # noqa: E402

ROOTS = {'GO:0003674', 'GO:0008150', 'GO:0005575'}
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--features', required=True)
ap.add_argument('--manifest', required=True)
ap.add_argument('--uniprot', default=None, help='UniProt cache (query_id, accession, sequence); optional if --table is set')
ap.add_argument('--table', default=None, help='CSV with protein_id, sequence, uniprot_id (alternative to --uniprot)')
ap.add_argument('--structure-dir', action='append', default=[])
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
assert a.uniprot or a.table, 'pass --uniprot and/or --table with sequences'
ids = list(dict.fromkeys(pd.read_csv(a.features, sep='\t', usecols=['system'], dtype=str).system))
man = pd.read_csv(a.manifest, sep='\t', dtype=str).fillna('').drop_duplicates('protein_id').set_index('protein_id')
if a.table:
    uni = pd.read_csv(a.table, dtype=str).fillna('').drop_duplicates('protein_id').set_index('protein_id')
    uni = uni.rename(columns={'uniprot_id': 'accession'})
    if 'accession' not in uni.columns:
        uni['accession'] = ''
else:
    uni = pd.read_csv(a.uniprot, sep='\t', dtype=str).fillna('')
    uni = uni[uni.sequence != ''].drop_duplicates('query_id').set_index('query_id')
miss = [i for i in ids if i not in man.index or i not in uni.index]
assert not miss, f'no manifest row / sequence for {len(miss)} proteins: {miss[:5]}'
rows = []
for pid in ids:
    terms = ';'.join(t for t in man.loc[pid, 'go_terms'].split(';') if t and t not in ROOTS)
    sf = next((os.path.abspath(os.path.join(d, pid + '.pdb')) for d in a.structure_dir if os.path.exists(os.path.join(d, pid + '.pdb'))), '')
    ipr_col = 'interpro_terms' if 'interpro_terms' in man.columns else 'interpro'
    rows.append(dict(protein_id=pid, sequence=uni.loc[pid, 'sequence'], uniprot_id=uni.loc[pid, 'accession'], structure_file=sf,
                     chain_id=man.loc[pid, 'chain_id'] or 'A', interpro=man.loc[pid, ipr_col] if ipr_col in man.columns else '',
                     go_terms=terms))
df = pd.DataFrame(rows)
recs = [dict(seq=s, struct=None, user_group='') for s in df.sequence]
assign_split(assign_groups(recs), None, [0.8, 0.1, 0.1], a.seed)
df.insert(5, 'split', [r['split'] for r in recs])
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
df.to_csv(a.out, index=False)
print(f'{len(df)} proteins -> {a.out}\nsplits: {df.split.value_counts().to_dict()}; groups: {len({r["group"] for r in recs})}; '
      f'local structure file: {(df.structure_file != "").sum()}; empty labels: {(df.go_terms == "").sum()}')
