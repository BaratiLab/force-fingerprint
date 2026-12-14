"""End-to-end force multi-modality study (one linear pipeline).

Data: exactly the proteins of the force table (every row of --table is a `system` of --tsv; labels are DPFunc's molecular-function
annotations), with no filtering. The table's own split column is ignored: the proteins are split group-aware 80/10/10 by the training
code, and every variant sees the same proteins and splits. Structures: local files, then AlphaFold DB.

Models (every one trained with the sizes of config.yaml; the graph networks of structure and force are 256 wide, 8 layers)
  seq               sequence only                          (no structure, no force)
  res_struct        sequence + structure                   residual head
  res_force         sequence + force                       residual head
  res_struct_force  sequence + structure + force           residual head
  res_force_stiffness | res_force_coupling | res_force_chi   sequence + one force channel group
There is no separate structure-only or force-only training: a teacher is first trained alone on the targets and then frozen, and that
frozen teacher scored alone is the structure-only / force-only model.

Flow
  1. Train every variant on the same proteins and split.
  2. Check the variants share proteins; write the scoring table (the proteins with their split) and the test proteins.
  3. Score every variant on every subset of its modalities as inference input (analyze_modalities.py): sequence, structure, force,
     sequence+structure, ... Fmax / AUPR with bootstrap intervals, DPFunc-style protein-centric.
  4. Export the learned residual gains.

  python force_modality/run_study.py \
      --table force_modality/out/force_all.csv \
      --tsv normalized-features.tsv \
      --out runs/study
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
TARGET = 'go_terms'

# Settings shared by every variant (model sizes and training schedule are those of config.yaml). Nothing filters proteins: structures come from
# the local files and AlphaFold DB (any pLDDT, any coverage), and `forces.require=false` keeps proteins whose force array cannot be built
# (their force input is masked), so every variant sees all proteins of the table. No contrastive term and no joint phase: a teacher reaches
# the sequence path only through the task loss and the residual gains.
COMMON = [
    'data.min_label_count=10',
    'structure.domains=false',
    'structure.sources=[file,alphafold]', 'structure.min_plddt=0', 'structure.min_coverage=0',
    'forces.require=false', 'forces.min_coverage=0',
    'model.head=residual', 'loss.gain_l1=0.001', 'train.teacher_dropout=0.5',
    'train.joint_epochs=0', 'loss.lambda_align=0',
]
STRUCT = ['train.teachers=[struct]', 'structure.as_modality=true']
FORCE = ['train.teachers=[force]', 'structure.as_modality=false']              # coordinates still load: they are the force array's residue graph

# name -> (structure flag of `mp.py train`, uses the force table, extra --set)
VARIANTS = {
    'seq':                 ('off', False, ['train.teachers=[]']),
    'res_struct':          ('on', False, STRUCT),
    'res_force':           ('on', True, FORCE),
    'res_struct_force':    ('on', True, ['train.teachers=[struct,force]', 'structure.as_modality=true']),
    'res_force_stiffness': ('on', True, [*FORCE, 'forces.groups=[stiffness]']),
    'res_force_coupling':  ('on', True, [*FORCE, 'forces.groups=[coupling]']),
    'res_force_chi':       ('on', True, [*FORCE, 'forces.groups=[chi]']),
}

DEFAULT_VARIANTS = ','.join(VARIANTS)


def run(cmd, dry):
    print('$', ' '.join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True, help='benchmark table of the force proteins (make_force_benchmark.py); its split column is ignored')
    ap.add_argument('--tsv', required=True, help='normalized-features.tsv (force fingerprints)')
    ap.add_argument('--out', default='runs/study')
    ap.add_argument('--cache-dir', default='cache', help='embeddings, structures and force arrays; shared between studies so nothing is downloaded twice')
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--variants', default=DEFAULT_VARIANTS)
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--skip-train', action='store_true', help='reuse trained variants that already exist')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    out, py, tsv, dry = os.path.abspath(a.out), sys.executable, os.path.abspath(a.tsv), a.dry_run
    names = [v for v in a.variants.split(',') if v]
    unknown = [n for n in names if n not in VARIANTS]
    assert not unknown, f'unknown variants {unknown}; choose from {list(VARIANTS)}'
    os.makedirs(out, exist_ok=True)
    sets = [f'data.min_label_count={a.min_count}', f'data.cache_dir={a.cache_dir}', *COMMON, *a.set]
    table_in = os.path.join(out, 'table_input.csv')
    if not dry:
        pd.read_csv(a.table, dtype=str).fillna('').drop(columns='split', errors='ignore').to_csv(table_in, index=False)
    common = ['--csv', table_in, '--targets', f'{TARGET}:multilabel', '--mode', 'per_target']

    # 1. train
    for name in names:
        d = os.path.join(out, name)
        if not (a.skip_train and os.path.exists(os.path.join(d, 'per_target', TARGET, 'results.json'))):
            structure, uses_force, extra = VARIANTS[name]
            run([py, 'mp.py', 'train', *common, '--structure', structure, *(['--force-tsv', tsv] if uses_force else []), '--out', d, '--set', *sets, *extra], dry)

    # 2. one protein set and split for everything that follows
    table_used, test_csv = os.path.join(out, 'table_used.csv'), os.path.join(out, 'test_proteins.csv')
    if not dry:
        write_scoring_tables(out, names, table_in, table_used, test_csv)

    # 3. score every variant on every subset of its modalities
    inference = os.path.join(out, 'inference')
    run([py, 'force_modality/analyze_modalities.py', '--tsv', tsv, '--runs', out, '--out', inference,
         '--cache-dir', a.cache_dir, '--min-count', str(a.min_count), '--variants', a.variants], dry)

    # 4. residual gains
    run([py, 'force_modality/export_gains.py', '--runs', out, '--out', os.path.join(out, 'gains'), '--variants', a.variants], dry)
    if dry:
        return
    dest = os.path.join(ROOT, 'force_modality', 'out')                     # copies of the main tables
    os.makedirs(dest, exist_ok=True)
    for src, name in ((os.path.join(inference, 'scores.md'), 'scores.md'), (os.path.join(inference, 'scores.csv'), 'scores.csv'),
                      (os.path.join(out, 'gains', 'gains_top15.csv'), 'gains_top15.csv')):
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dest, name))


def write_scoring_tables(out, names, table_in, table_used, test_csv):
    """All variants must have trained and validated on the same proteins, or their scores are not comparable. The shared split (proteins.csv)
    becomes the scoring table (the proteins that were used, with their split) and the list of test proteins to predict."""
    runs = {}
    for n in names:
        p = os.path.join(out, n, 'proteins.csv')
        assert os.path.exists(p), f'{p} is missing: train variant {n!r} first'
        df = pd.read_csv(p, dtype=str)
        runs[n] = df.set_index('id').split.to_dict()
    if any(r != next(iter(runs.values())) for r in runs.values()):
        raise SystemExit(f'variants were trained on different proteins {({n: len(r) for n, r in runs.items()})}: scores are not comparable. Retrain them with the same settings.')
    split = next(iter(runs.values()))
    table = pd.read_csv(table_in, dtype=str).fillna('')
    table = table[table.protein_id.isin(split)].assign(split=lambda t: t.protein_id.map(split))
    table.to_csv(table_used, index=False)
    table[table.split == 'test'].to_csv(test_csv, index=False)
    print(f'[study] {len(table)} proteins ({len(pd.read_csv(table_in))} in the force table), shared by all {len(names)} variants: '
          f'{table.split.value_counts().to_dict()}', flush=True)


if __name__ == '__main__':
    main()
