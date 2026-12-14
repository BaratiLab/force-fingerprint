"""End-to-end force multi-modality study (single pipeline).

Flow
  1. Train each variant on the force-protein table (naive CA GNN, no InterPro).
  2. For every trained checkpoint, score **two inference modes**:
       infer=sequence     — drop structure/force at prediction (deploy path)
       infer=<train mods> — feed the same modalities used in training
  3. Write Fmax/AUPR tables, modality-alone ceilings, and residual gains.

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
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
TARGET = 'go_terms'

COMMON = [
    'data.min_label_count=10',
    'model.head=residual',
    'train.grad_checkpoint=true',
    'structure.domains=false',
    'structure.min_plddt=0',
    'struct_encoder.dim=256', 'struct_encoder.layers=8', 'struct_encoder.heads=8',
    'force_encoder.dim=256', 'force_encoder.layers=8', 'force_encoder.heads=8',
    'train.teacher_dropout=0.5',
]

# name -> (structure_cli, need_force, train_mods_label, extra --set)
VARIANTS = {
    'seq': ('off', False, 'sequence', [
        'train.teachers=[]', 'train.joint_epochs=0', 'structure.as_modality=false', 'loss.lambda_align=0',
    ]),
    'res_struct': ('on', False, 'sequence+structure', [
        'train.teachers=[struct]', 'train.joint_epochs=0', 'structure.as_modality=true',
        'loss.lambda_align=0', 'loss.gain_l1=0.001',
    ]),
    'res_force': ('on', True, 'sequence+force', [
        'train.teachers=[force]', 'train.joint_epochs=0', 'structure.as_modality=false',
        'loss.lambda_align=0', 'loss.gain_l1=0.001',
    ]),
    'res_struct_force': ('on', True, 'sequence+structure+force', [
        'train.teachers=[struct,force]', 'train.joint_epochs=0', 'structure.as_modality=true',
        'loss.lambda_align=0', 'loss.gain_l1=0.001',
    ]),
    'struct_only': ('on', False, 'structure_ceiling', [
        'train.teachers=[struct]', 'train.joint_epochs=0', 'structure.as_modality=true',
        'loss.lambda_align=0', 'model.head=gated', 'train.teacher_dropout=0.0',
    ]),
    'force_only': ('on', True, 'force_ceiling', [
        'train.teachers=[force]', 'train.joint_epochs=0', 'structure.as_modality=false',
        'loss.lambda_align=0', 'model.head=gated', 'train.teacher_dropout=0.0',
    ]),
    'force_stiffness': ('on', True, 'force_ceiling[stiffness]', [
        'train.teachers=[force]', 'train.joint_epochs=0', 'structure.as_modality=false',
        'loss.lambda_align=0', 'model.head=gated', 'train.teacher_dropout=0.0',
        'forces.groups=[stiffness]',
    ]),
    'force_coupling': ('on', True, 'force_ceiling[coupling]', [
        'train.teachers=[force]', 'train.joint_epochs=0', 'structure.as_modality=false',
        'loss.lambda_align=0', 'model.head=gated', 'train.teacher_dropout=0.0',
        'forces.groups=[coupling]',
    ]),
    'force_chi': ('on', True, 'force_ceiling[chi]', [
        'train.teachers=[force]', 'train.joint_epochs=0', 'structure.as_modality=false',
        'loss.lambda_align=0', 'model.head=gated', 'train.teacher_dropout=0.0',
        'forces.groups=[chi]',
    ]),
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
    ap.add_argument('--table', required=True)
    ap.add_argument('--tsv', required=True)
    ap.add_argument('--out', default='runs/study')
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--variants', default=DEFAULT_VARIANTS)
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--skip-analyze', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    out, py = os.path.abspath(a.out), sys.executable
    os.makedirs(out, exist_ok=True)
    sets = [f'data.min_label_count={a.min_count}', f'data.cache_dir={out}/cache', *COMMON, *a.set]
    common = ['--csv', os.path.abspath(a.table), '--targets', f'{TARGET}:multilabel', '--mode', 'per_target']
    test_csv = test_csv_for(a, out, a.dry_run)
    preds = {}

    for name in [v for v in a.variants.split(',') if v]:
        assert name in VARIANTS, f'unknown {name!r}; choose from {list(VARIANTS)}'
        struct_flag, need_force, train_mods, extra = VARIANTS[name]
        d = os.path.join(out, name)
        if not a.skip_train and not (os.path.isdir(d) and os.path.exists(os.path.join(d, 'per_target', TARGET, 'results.json'))):
            cmd = [py, 'mp.py', 'train', *common, '--structure', struct_flag, '--out', d, '--set', *sets, *extra]
            if need_force:
                cmd += ['--force-tsv', os.path.abspath(a.tsv)]
            run(cmd, a.dry_run)

        # Inference A: sequence only (deploy path). Always scored.
        lab_seq = score_label(name, train_mods, 'sequence')
        stem_seq = os.path.join(out, f'pred_{name}_seq')
        preds[lab_seq] = f'{stem_seq}_{TARGET}_probs.npz'
        if not os.path.exists(preds[lab_seq]) and not a.dry_run:
            run([py, 'mp.py', 'predict', '--run', d, '--csv', test_csv, '--structure', 'off',
                 '--out', stem_seq + '.csv', '--set', *sets, *extra], a.dry_run)

        # Inference B: feed train-time inputs (skip when identical to A).
        # For residual arms this is the train modality set; for gated ceilings it is
        # "train_inputs" (coords/force available — true modality-alone scores are in modality_analysis/).
        if name == 'seq':
            continue
        infer_full = train_mods if name.startswith('res_') else 'train_inputs'
        lab_full = score_label(name, train_mods, infer_full)
        stem_full = os.path.join(out, f'pred_{name}_full')
        preds[lab_full] = f'{stem_full}_{TARGET}_probs.npz'
        if not os.path.exists(preds[lab_full]) and not a.dry_run:
            pcmd = [py, 'mp.py', 'predict', '--run', d, '--csv', test_csv, '--structure', 'on',
                    '--out', stem_full + '.csv', '--set', *sets, *extra]
            if need_force:
                pcmd += ['--force-tsv', os.path.abspath(a.tsv)]
            run(pcmd, a.dry_run)

    cmd = [py, 'benchmark/score.py', '--table', os.path.join(out, 'table_used.csv'),
           '--min-count', str(a.min_count), '--out', os.path.join(out, 'scores')]
    for k, v in preds.items():
        cmd += ['--pred', f'{k}={v}']
    run(cmd, a.dry_run)

    if not a.skip_analyze and not a.dry_run:
        run([py, 'force_modality/analyze_modalities.py', '--table', os.path.abspath(a.table),
             '--tsv', os.path.abspath(a.tsv), '--runs', out, '--out', os.path.join(out, 'modality_analysis'),
             '--cache-dir', f'{out}/cache', '--variants', a.variants], False)
        run([py, 'force_modality/export_gains.py', '--runs', out, '--out', os.path.join(out, 'gains'),
             '--variants', a.variants], False)

    # Canonical copies for the study folder
    if not a.dry_run:
        import shutil
        dest = os.path.join(ROOT, 'force_modality', 'out')
        os.makedirs(dest, exist_ok=True)
        for src, name in (
            (os.path.join(out, 'scores.md'), 'scores.md'),
            (os.path.join(out, 'scores.csv'), 'scores.csv'),
            (os.path.join(out, 'modality_analysis', 'scores.md'), 'modality_ceilings.md'),
            (os.path.join(out, 'gains', 'gains_top15.csv'), 'gains_top15.csv'),
        ):
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dest, name))


def test_csv_for(a, out, dry):
    import pandas as pd
    p = os.path.join(out, 'test_proteins.csv')
    if not dry and not os.path.exists(p):
        df = pd.read_csv(a.table, dtype=str).fillna('')
        df[df.split == 'test'].to_csv(p, index=False)
        df.to_csv(os.path.join(out, 'table_used.csv'), index=False)
    return p


if __name__ == '__main__':
    main()
