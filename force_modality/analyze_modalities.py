"""Score every trained variant on every input it can be given at inference (one scoring table).

For each run under --runs and every non-empty subset of the modalities that run was trained with, the model is run with exactly those
inputs, e.g. for a sequence + structure + force model:
  sequence | structure | force | sequence+structure | sequence+force | structure+force | sequence+structure+force
A modality that is not given is not run and has weight 0 in the prediction. A structure-only or force-only row is the frozen teacher
scored alone (the model it was trained as); the sequence row is the deployed model. Each path is run on the validation and the test proteins (the
validation predictions fit the late-fusion weights and the Fmax threshold); all rows are scored on the same test proteins with
benchmark/score.py (the DPFunc-style protein-centric Fmax and AUPR).

  python force_modality/analyze_modalities.py \
      --tsv normalized-features.tsv \
      --runs runs/study \
      --out runs/study/inference
"""
from __future__ import annotations

import argparse
import functools
import itertools
import os
import subprocess
import sys

import numpy as np
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)  # so `run_study` resolves whether this file is run as a script or imported

from multipeptide.data import ProteinSet, build_records, collate  # noqa: E402
from multipeptide.pipeline import apply_overrides, device, forward_all, get_plm, load_run  # noqa: E402
from run_study import DEFAULT_VARIANTS  # noqa: E402  (the variant list lives in one place)

TARGET = 'go_terms'
NAMES = {'seq': 'sequence', 'struct': 'structure'}


def dump_probs(acc, targets, path):
    """Write score.py-compatible npz for the multilabel target."""
    t = next(x for x in targets if x.name == TARGET)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez_compressed(path, ids=np.asarray(acc['ids']), classes=np.asarray(t.classes),
                        probs=np.asarray(acc['pred'][t.name]))


def predict_paths(run_dir, eval_csv, out_dir, tsv, cache_dir, dry=False):
    """Load one trained run; write one npz per available path. -> {label: npz path}"""
    name = os.path.basename(run_dir.rstrip('/'))
    if dry:
        return {}
    dev = device()
    members = load_run(run_dir, dev)
    model, targets, ck = members[0]
    cfg = apply_overrides(dict(ck['cfg']), [f'data.cache_dir={cache_dir}', 'structure.min_plddt=0'])
    cfg['data']['csv'] = eval_csv
    if tsv and any(st.get('name') == 'force' for st in (ck.get('features') or [])):
        cfg.setdefault('forces', {})['tsv'] = tsv
        cfg['forces']['require'] = False

    need_struct = model.use_struct or any(model.needs_structure(m) for m in model.mods)
    recs, _, _ = build_records(cfg, print, with_targets=False, feature_state=ck['features'],
                               lookup_structures=need_struct)
    plm = get_plm(cfg, recs, print)
    ld = DataLoader(ProteinSet(recs, None, plm, False, 0, ck['domains'], ck['features']),
                    batch_size=cfg['train']['batch_size'],
                    collate_fn=functools.partial(collate, targets=targets, fstates=ck['features']))

    outs = {}
    solo = cfg['train'].get('solo')                                  # a single-input baseline has only its own modality trained
    mods = (solo,) if solo else model.mods
    for k in range(1, len(mods) + 1):
        for use in itertools.combinations(mods, k):
            infer = '+'.join(NAMES.get(m, m) for m in use)
            npz = os.path.join(out_dir, f'{name}__infer_{infer}_{TARGET}_probs.npz')
            if not os.path.exists(npz):
                dump_probs(forward_all(model, ld, targets, dev, use=use), targets, npz)
                print(f'[analyze] {name}: infer={infer} -> {npz}', flush=True)
            outs[f'{name}  [infer: {infer}]'] = npz
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tsv', default='normalized-features.tsv')
    ap.add_argument('--runs', default='runs/study')
    ap.add_argument('--out', default='runs/study/inference')
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--cache-dir', default='cache')
    ap.add_argument('--variants', default=DEFAULT_VARIANTS)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    eval_csv, table_used = (os.path.abspath(os.path.join(a.runs, f)) for f in ('eval_proteins.csv', 'table_used.csv'))     # written by run_study.py
    assert os.path.exists(eval_csv) and os.path.exists(table_used), f'{a.runs}: run run_study.py first (it writes the shared split)'

    preds = {}
    for name in [v for v in a.variants.split(',') if v]:
        run_dir = os.path.join(a.runs, name)
        if not os.path.isdir(run_dir):
            print(f'[analyze] skip missing run {run_dir}', flush=True)
            continue
        preds.update(predict_paths(run_dir, eval_csv, out, os.path.abspath(a.tsv), a.cache_dir, a.dry_run))

    cmd = [sys.executable, 'benchmark/score.py', '--table', table_used,
           '--min-count', str(a.min_count), '--out', os.path.join(out, 'scores')]
    for k, v in preds.items():
        cmd += ['--pred', f'{k}={v}']
    print('$', ' '.join(cmd), flush=True)
    if not a.dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
