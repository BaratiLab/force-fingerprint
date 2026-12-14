"""End-to-end force multi-modality study (one linear pipeline).

Data: exactly the proteins of the force table (every row of --table is a `system` of --tsv; labels are DPFunc's molecular-function
annotations), with no filtering. The table's own split column is ignored: the proteins are split group-aware 80/10/10 by the training
code, and every variant sees the same proteins and splits. Structures: local files, then AlphaFold DB.

Flow
  1. Train each variant (naive CA GNN, no InterPro) on the force proteins.
  2. Check that all variants trained on the same proteins; write the scoring table and the test proteins from that split.
  3. For every trained checkpoint, predict twice:
       infer=sequence     - drop structure/force at prediction (deploy path)
       infer=<train mods> - feed the same modalities used in training
  4. Score (Fmax / AUPR, DPFunc-style protein-centric), then modality-alone ceilings and residual gains.

Variants (residual by default; ceilings use a gated head)
  seq                 train sequence only
  res_struct          train sequence + structure residual
  res_force           train sequence + force residual
  res_struct_force    train sequence + structure + force residual
  struct_only         gated ceiling on structure
  force_only          gated ceiling on force
  force_stiffness|coupling|chi   force channel-group ceilings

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

# Settings shared by every variant. Nothing filters proteins: structures come from the local files and AlphaFold DB (any pLDDT, any coverage),
# `forces.require=false` keeps proteins whose force array cannot be built (their force input is masked), so every variant sees all proteins of
# the table. The study aligns nothing contrastively (no joint phase, no InfoNCE): a teacher can only reach the sequence path through the
# task loss and the residual gains.
COMMON = [
    'data.min_label_count=10',
    'train.grad_checkpoint=true',
    'structure.domains=false',
    'structure.sources=[file,alphafold]', 'structure.min_plddt=0', 'structure.min_coverage=0',
    'forces.require=false', 'forces.min_coverage=0',
    'struct_encoder.dim=256', 'struct_encoder.layers=8', 'struct_encoder.heads=8',
    'force_encoder.dim=256', 'force_encoder.layers=8', 'force_encoder.heads=8',
    'train.teacher_dropout=0.5',
    'train.joint_epochs=0', 'loss.lambda_align=0',
]
RESIDUAL = ['model.head=residual', 'loss.gain_l1=0.001']                       # sequence + teachers weighted by learned gains
CEILING = ['model.head=gated', 'train.teacher_dropout=0.0']                    # a teacher alone may own the prediction (upper bound of that modality)
STRUCT = ['train.teachers=[struct]', 'structure.as_modality=true']
FORCE = ['train.teachers=[force]', 'structure.as_modality=false']              # coordinates still load: they are the force array's residue graph

# name -> (structure flag of `mp.py train`, uses the force table, what was trained, extra --set)
VARIANTS = {
    'seq':              ('off', False, 'sequence', ['train.teachers=[]', 'model.head=residual']),
    'res_struct':       ('on', False, 'sequence+structure', [*STRUCT, *RESIDUAL]),
    'res_force':        ('on', True, 'sequence+force', [*FORCE, *RESIDUAL]),
    'res_struct_force': ('on', True, 'sequence+structure+force', ['train.teachers=[struct,force]', 'structure.as_modality=true', *RESIDUAL]),
    'struct_only':      ('on', False, 'structure_ceiling', [*STRUCT, *CEILING]),
    'force_only':       ('on', True, 'force_ceiling', [*FORCE, *CEILING]),
    'force_stiffness':  ('on', True, 'force_ceiling[stiffness]', [*FORCE, *CEILING, 'forces.groups=[stiffness]']),
    'force_coupling':   ('on', True, 'force_ceiling[coupling]', [*FORCE, *CEILING, 'forces.groups=[coupling]']),
    'force_chi':        ('on', True, 'force_ceiling[chi]', [*FORCE, *CEILING, 'forces.groups=[chi]']),
}

DEFAULT_VARIANTS = ','.join(VARIANTS)


def score_label(name: str, train_mods: str, infer: str) -> str:
    """One linear row name: what was trained, what was fed at inference."""
    return f'{name}  [train: {train_mods} | infer: {infer}]'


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
    ap.add_argument('--skip-analyze', action='store_true')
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
            structure, uses_force, _, extra = VARIANTS[name]
            run([py, 'mp.py', 'train', *common, '--structure', structure, *(['--force-tsv', tsv] if uses_force else []), '--out', d, '--set', *sets, *extra], dry)

    # 2. one protein set and split for everything that follows
    table_used, test_csv = os.path.join(out, 'table_used.csv'), os.path.join(out, 'test_proteins.csv')
    if not dry:
        write_scoring_tables(out, names, table_in, table_used, test_csv)

    # 3. predict: sequence only, and the modalities the variant was trained with
    preds = {}
    for name in names:
        _, needs_force, train_mods, extra = VARIANTS[name]
        d = os.path.join(out, name)
        lab = score_label(name, train_mods, 'sequence')
        preds[lab] = os.path.join(out, f'pred_{name}_seq_{TARGET}_probs.npz')
        if not os.path.exists(preds[lab]):
            run([py, 'mp.py', 'predict', '--run', d, '--csv', test_csv, '--structure', 'off',
                 '--out', os.path.join(out, f'pred_{name}_seq.csv'), '--set', *sets, *extra], dry)
        if name == 'seq':
            continue
        # residual arms: the training modalities; gated ceilings: "train_inputs" (the true modality-alone scores are in modality_analysis/)
        lab = score_label(name, train_mods, train_mods if name.startswith('res_') else 'train_inputs')
        preds[lab] = os.path.join(out, f'pred_{name}_full_{TARGET}_probs.npz')
        if not os.path.exists(preds[lab]):
            cmd = [py, 'mp.py', 'predict', '--run', d, '--csv', test_csv, '--structure', 'on',
                   '--out', os.path.join(out, f'pred_{name}_full.csv'), '--set', *sets, *extra]
            run(cmd + (['--force-tsv', tsv] if needs_force else []), dry)

    # 4. score, ceilings, gains
    cmd = [py, 'benchmark/score.py', '--table', table_used, '--min-count', str(a.min_count), '--out', os.path.join(out, 'scores')]
    for k, v in preds.items():
        cmd += ['--pred', f'{k}={v}']
    run(cmd, dry)
    if dry or a.skip_analyze:
        return
    run([py, 'force_modality/analyze_modalities.py', '--tsv', tsv, '--runs', out, '--out', os.path.join(out, 'modality_analysis'),
         '--cache-dir', a.cache_dir, '--variants', a.variants], False)
    run([py, 'force_modality/export_gains.py', '--runs', out, '--out', os.path.join(out, 'gains'), '--variants', a.variants], False)
    dest = os.path.join(ROOT, 'force_modality', 'out')                     # copies of the main tables
    os.makedirs(dest, exist_ok=True)
    for src, name in ((os.path.join(out, 'scores.md'), 'scores.md'), (os.path.join(out, 'scores.csv'), 'scores.csv'),
                      (os.path.join(out, 'modality_analysis', 'scores.md'), 'modality_ceilings.md'),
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
