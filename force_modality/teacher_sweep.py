"""Is a single-input network (structure only, force only) at the frequency baseline because it is too big, too small, or too briefly trained?

Read the runs of `run_study.py --sweep` (struct_only and force_only at other sizes and lengths) and print, for each variant, the validation score of
its best epoch, which epoch that was, whether training was still improving when it ended, and the training loss at the start, at the best epoch and
at the end. The teacher of each modality is chosen by the mean validation score over seeds: the test proteins are never read.

  python force_modality/teacher_sweep.py --runs runs/sweep --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
from force_modality.run_study import SWEEP, TARGET, VARIANTS  # noqa: E402

BASE = ['struct_only', 'force_only']


def read_run(run_dir):
    """-> one summary row of a single-input run, or None when it has not been trained."""
    res = os.path.join(run_dir, 'per_target', TARGET, 'results.json')
    if not os.path.exists(res):
        return None
    hist = [h for h in json.load(open(res))['history'] if h['phase'].startswith('teacher:')]
    cfg = yaml.safe_load(open(os.path.join(run_dir, 'config.yaml')))
    val = np.array([h['val_score'] for h in hist])
    loss = np.array([h['loss'] for h in hist])
    best = int(val.argmax())
    max_ep = int(cfg['train']['teacher_epochs'])
    return dict(val_fmax=float(val[best]), best_epoch=best + 1, epochs_run=len(hist), max_epochs=max_ep, still_improving=bool(best + 1 == len(hist) == max_ep),
                loss_first=float(loss[0]), loss_best=float(loss[best]), loss_last=float(loss[-1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', required=True, help='the --out folder of run_study.py --sweep (it may also hold the base struct_only / force_only runs)')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    a = ap.parse_args()
    rows = []
    for name in [*BASE, *SWEEP]:
        for s in a.seeds:
            r = read_run(os.path.join(a.runs, f'seed{s}', name))
            if r:
                rows.append(dict(variant=name, seed=s, **r))
    assert rows, f'no trained single-input runs under {a.runs}'
    df = pd.DataFrame(rows)
    summ = df.groupby('variant', sort=False).agg(seeds=('seed', 'count'), val_fmax=('val_fmax', 'mean'), best_epoch=('best_epoch', 'mean'), epochs_run=('epochs_run', 'mean'),
                                                 max_epochs=('max_epochs', 'first'), still_improving=('still_improving', 'mean'), loss_first=('loss_first', 'mean'),
                                                 loss_best=('loss_best', 'mean'), loss_last=('loss_last', 'mean')).round(3)
    print('Single-input networks: validation Fmax of the best epoch, mean over seeds (still_improving = share of seeds whose best epoch was the last allowed one)\n')
    print(summ.to_string())
    for m in ('struct', 'force'):
        mine = summ[[i.startswith(f'{m}_only') for i in summ.index]]
        pick = mine.val_fmax.idxmax()
        keep = [kv for kv in VARIANTS[pick][2] if kv.startswith((f'{m}_encoder.', 'train.teacher_epochs', 'train.patience'))]
        print(f'\n{m}: best validation score {mine.val_fmax.max():.3f} by {pick}' + (f'; adopt with --set {" ".join(keep)}' if keep else ' (the sizes of config.yaml)'))
    print('\nA network is useful only if it clearly beats guessing every term at its training frequency (benchmark/score.py prints that reference).')


if __name__ == '__main__':
    main()
