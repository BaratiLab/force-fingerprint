"""End-to-end force multi-modality study (one linear pipeline).

Data: exactly the proteins of the force table (every row of --table is a `system` of --tsv; labels are DPFunc's molecular-function
annotations), with no filtering. The table's own split column is ignored: the proteins are split group-aware 80/10/10 by the training
code, and every variant sees the same proteins and splits. Structures: local files, then AlphaFold DB.

Models (every one trained with the sizes of config.yaml; the graph networks of structure and force are 256 wide, 8 layers)
  seq               sequence only                          (no structure, no force)
  res_struct        sequence + structure                   residual head
  res_force         sequence + force                       residual head
  res_struct_force  sequence + structure + force           residual head
  res_force_stiffness | res_force_coupling | res_force_chi   sequence + one force channel group (optional, via --variants)
There is no separate structure-only or force-only training: a teacher is first trained alone on the targets and then frozen, and that
frozen teacher scored alone is the structure-only / force-only model.

Flow
  1. Train every variant for every seed (--seeds, default 0 1 2) on the same proteins and the same split (data.split_seed, independent
     of the training seed). Models are picked by their sequence-only validation score; the test proteins are never used for selection.
  2. Check that all variants and seeds share proteins and split; write the scoring table and the test proteins (any dropped protein is listed).
  3. Score every variant on every subset of its modalities as inference input (analyze_modalities.py): sequence, structure, force,
     sequence+structure, ... Fmax / AUPR, DPFunc-style protein-centric.
  4. Export the learned residual gains; compare the four arms with a paired bootstrap on the same test proteins (compare_arms.py).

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

ARMS = ['seq', 'res_struct', 'res_force', 'res_struct_force']          # the four arms of the comparison; the channel-group variants are optional
DEFAULT_VARIANTS = ','.join(ARMS)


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
    ap.add_argument('--variants', default=DEFAULT_VARIANTS, help=f'comma-separated, from {list(VARIANTS)}')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help='training seeds; the split is fixed (data.split_seed) so every seed has the same test proteins')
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

    # 1. train every variant for every seed; the split does not depend on the seed
    for seed in a.seeds:
        for name in names:
            d = os.path.join(out, f'seed{seed}', name)
            if not (a.skip_train and os.path.exists(os.path.join(d, 'per_target', TARGET, 'results.json'))):
                structure, uses_force, extra = VARIANTS[name]
                run([py, 'mp.py', 'train', *common, '--structure', structure, *(['--force-tsv', tsv] if uses_force else []), '--out', d,
                     '--set', *sets, f'train.seed={seed}', *extra], dry)

    # 2. one protein set and split for everything that follows: identical across variants and seeds
    table_used, test_csv = os.path.join(out, 'table_used.csv'), os.path.join(out, 'test_proteins.csv')
    if not dry:
        write_scoring_tables(out, a.seeds, names, table_in, table_used, test_csv)

    # 3. score every variant on every subset of its modalities, per seed
    for seed in a.seeds:
        sd = os.path.join(out, f'seed{seed}')
        if not dry:
            shutil.copy2(table_used, sd), shutil.copy2(test_csv, sd)
        run([py, 'force_modality/analyze_modalities.py', '--tsv', tsv, '--runs', sd, '--out', os.path.join(sd, 'inference'),
             '--cache-dir', a.cache_dir, '--min-count', str(a.min_count), '--variants', a.variants], dry)

    # 4. residual gains (per seed) and the paired comparison of the arms
    for seed in a.seeds:
        sd = os.path.join(out, f'seed{seed}')
        run([py, 'force_modality/export_gains.py', '--runs', sd, '--out', os.path.join(sd, 'gains'), '--variants', a.variants], dry)
    if set(ARMS) <= set(names):
        run([py, 'force_modality/compare_arms.py', '--runs', out, '--seeds', *map(str, a.seeds), '--out', os.path.join(out, 'comparison'),
             '--min-count', str(a.min_count)], dry)
    if dry:
        return
    dest = os.path.join(ROOT, 'force_modality', 'out')                     # copies of the main tables
    os.makedirs(dest, exist_ok=True)
    for src in ('comparison/comparison.md', 'comparison/comparison.csv', 'comparison/arms_by_seed.csv'):
        if os.path.exists(os.path.join(out, src)):
            shutil.copy2(os.path.join(out, src), os.path.join(dest, os.path.basename(src)))


def write_scoring_tables(out, seeds, names, table_in, table_used, test_csv):
    """Every variant of every seed must have trained and validated on the same proteins, or their scores are not comparable. The shared
    split (proteins.csv) becomes the scoring table (the proteins that were used, with their split) and the list of test proteins."""
    runs = {}
    for s in seeds:
        for n in names:
            p = os.path.join(out, f'seed{s}', n, 'proteins.csv')
            assert os.path.exists(p), f'{p} is missing: train variant {n!r} (seed {s}) first'
            runs[s, n] = pd.read_csv(p, dtype=str).set_index('id').split.to_dict()
    first = next(iter(runs.values()))
    if any(r != first for r in runs.values()):
        raise SystemExit(f'variants/seeds were trained on different proteins or splits {({k: len(r) for k, r in runs.items()})}: scores are not comparable.')
    table = pd.read_csv(table_in, dtype=str).fillna('')
    dropped = table[~table.protein_id.isin(first)].protein_id.tolist()
    table = table[table.protein_id.isin(first)].assign(split=lambda t: t.protein_id.map(first))
    table.to_csv(table_used, index=False)
    table[table.split == 'test'].to_csv(test_csv, index=False)
    print(f'[study] {len(table)} proteins used of {len(table) + len(dropped)} in the force table, shared by all {len(names)} variants and {len(seeds)} seeds: '
          f'{table.split.value_counts().to_dict()}; dropped: {dropped or "none"}', flush=True)


if __name__ == '__main__':
    main()
