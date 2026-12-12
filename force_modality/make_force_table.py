"""Table of the proteins that have force data (optional: the core code can also filter by itself with forces.require=true).

  python force_modality/make_force_table.py --features normalized-features.tsv --table benchmark_tables/reduced_resplit.csv \
      --structure-dir <folder with the table's PDB files> --out force_modality/out/reduced_resplit_force.csv

Keeps the rows whose protein_id is a `system` in the TSV, keeps their split, and points structure_file at the local copy of the files."""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--features', required=True)
ap.add_argument('--table', required=True)
ap.add_argument('--structure-dir')
ap.add_argument('--out', required=True)
a = ap.parse_args()
sysn = set(pd.read_csv(a.features, sep='\t', usecols=['system'], keep_default_na=False).system)
t = pd.read_csv(a.table, dtype=str).fillna('')
t = t[t.protein_id.isin(sysn)].copy()
if a.structure_dir:
    loc = [os.path.abspath(os.path.join(a.structure_dir, os.path.basename(x))) for x in t.structure_file]
    t['structure_file'] = [l if os.path.exists(l) else x for l, x in zip(loc, t.structure_file)]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
t.to_csv(a.out, index=False)
print(f'{len(t)} of the table\'s proteins have force data; splits: {t.split.value_counts().to_dict()} -> {a.out}')
