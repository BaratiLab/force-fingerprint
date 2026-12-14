"""Score each modality alone from study checkpoints (ceiling table).

For every trained run under --runs, dump inference paths and score them:

  infer: sequence
  infer: structure   (if that run has a structure encoder)
  infer: force       (if that run has force)
  infer: all train modalities

  python force_modality/analyze_modalities.py \
      --table force_modality/out/force_all.csv \
      --tsv normalized-features.tsv \
      --runs runs/study \
      --out runs/study/modality_analysis
"""
from __future__ import annotations

import argparse
import functools
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)

from multipeptide.data import ProteinSet, build_records, collate  # noqa: E402
from multipeptide.pipeline import apply_overrides, device, forward_all, get_plm, load_run  # noqa: E402

TARGET = 'go_terms'


def dump_probs(acc, targets, path):
    """Write score.py-compatible npz for the multilabel target."""
    t = next(x for x in targets if x.name == TARGET)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez_compressed(path, ids=np.asarray(acc['ids']), classes=np.asarray(t.classes),
                        probs=np.asarray(acc['pred'][t.name]))


def predict_paths(run_dir, test_csv, out_dir, tsv, cache_dir, dry=False):
    """Load one trained run; write one npz per available path. -> {label: npz path}"""
    name = os.path.basename(run_dir.rstrip('/'))
    if dry:
        return {}
    dev = device()
    members = load_run(run_dir, dev)
    model, targets, ck = members[0]
    cfg = apply_overrides(dict(ck['cfg']), [f'data.cache_dir={cache_dir}', 'structure.min_plddt=0', 'structure.domains=false'])
    cfg['data']['csv'] = test_csv
    if tsv and any(st.get('name') == 'force' for st in (ck.get('features') or [])):
        cfg.setdefault('forces', {})['tsv'] = tsv
        cfg['forces']['require'] = False

    need_struct = model.use_struct or any(model.needs_structure(m) for m in model.mods)
    recs, _, _ = build_records(cfg, print, with_targets=False, feature_state=ck['features'],
                               lookup_structures=need_struct)
    for r in recs:
        r['split'] = 'test'
    plm = get_plm(cfg, recs, print)
    ld = DataLoader(ProteinSet(recs, None, plm, False, 0, ck['domains'], ck['features']),
                    batch_size=cfg['train']['batch_size'],
                    collate_fn=functools.partial(collate, targets=targets, fstates=ck['features']))

    outs = {}
    paths = {'sequence': ('seq',)}
    if 'struct' in model.mods:
        paths['structure'] = ('struct',)
    if 'force' in model.mods:
        paths['force'] = ('force',)
    if len(model.mods) > 1:
        paths['all_train_modalities'] = None  # full forward

    for infer, use in paths.items():
        stem = os.path.join(out_dir, f'{name}__infer_{infer}')
        npz = f'{stem}_{TARGET}_probs.npz'
        if not os.path.exists(npz):
            acc = forward_all(model, ld, targets, dev, use=use, skip_unused=use is not None)
            dump_probs(acc, targets, npz)
            print(f'[analyze] {name}: infer={infer} -> {npz}', flush=True)
        outs[f'{name}  [infer: {infer}]'] = npz
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True)
    ap.add_argument('--tsv', default='normalized-features.tsv')
    ap.add_argument('--runs', default='runs/study')
    ap.add_argument('--out', default='runs/study/modality_analysis')
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--cache-dir', default='cache/study')
    ap.add_argument('--variants',
                    default='seq,res_struct,res_force,res_struct_force,struct_only,force_only,force_stiffness,force_coupling,force_chi')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(a.table, dtype=str).fillna('')
    test_csv = os.path.join(out, 'test_proteins.csv')
    table_used = os.path.join(out, 'table_used.csv')
    if not a.dry_run:
        df[df.split == 'test'].to_csv(test_csv, index=False)
        df.to_csv(table_used, index=False)

    preds = {}
    for name in [v for v in a.variants.split(',') if v]:
        run_dir = os.path.join(a.runs, name)
        if not os.path.isdir(run_dir):
            print(f'[analyze] skip missing run {run_dir}', flush=True)
            continue
        preds.update(predict_paths(run_dir, test_csv, out, os.path.abspath(a.tsv), a.cache_dir, a.dry_run))

    cmd = [sys.executable, 'benchmark/score.py', '--table', table_used,
           '--min-count', str(a.min_count), '--out', os.path.join(out, 'scores')]
    for k, v in preds.items():
        cmd += ['--pred', f'{k}={v}']
    print('$', ' '.join(cmd), flush=True)
    if not a.dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)
        # Compact modality-ceiling summary
        sc = pd.read_csv(os.path.join(out, 'scores.csv'))
        ceil = sc[sc.method.str.contains(r'infer: (sequence|structure|force)\]', regex=True)]
        print('\n=== modality ceilings (from study checkpoints) ===')
        print(ceil[['method', 'n_proteins', 'n_terms', 'fmax', 'aupr_micro']].to_string(index=False))


if __name__ == '__main__':
    main()
