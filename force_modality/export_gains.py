"""Export residual per-GO-term gains g[term, modality] from trained runs.

  python force_modality/export_gains.py --runs runs/study --out runs/study/gains
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)

from multipeptide.model import MultiPeptide  # noqa: E402
from multipeptide.targets import Target  # noqa: E402


def load_model(run_dir):
    path = os.path.join(run_dir, 'per_target', 'go_terms', 'best.pt')
    if not os.path.exists(path):
        path = os.path.join(run_dir, 'best.pt')
    ck = torch.load(path, map_location='cpu')
    targets = [Target.from_state(s) for s in ck['targets']]
    model = MultiPeptide(ck['cfg'], targets, len(ck.get('domains') or []), ck['features'])
    model.load_state_dict(ck['model'])
    model.eval()
    return model, targets, ck


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--variants', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = [v for v in a.variants.split(',') if v] if a.variants else sorted(
        d for d in os.listdir(a.runs) if os.path.isdir(os.path.join(a.runs, d)))
    rows = []
    for name in names:
        run_dir = os.path.join(a.runs, name)
        pt = os.path.join(run_dir, 'per_target', 'go_terms', 'best.pt')
        if not os.path.exists(pt):
            print(f'[gains] skip {name}: no checkpoint')
            continue
        model, targets, ck = load_model(run_dir)
        if not model.residual:
            print(f'[gains] skip {name}: not residual head')
            continue
        t = next(x for x in targets if x.name == 'go_terms')
        gains = model.residual_gains()['go_terms']
        # also pull controls from results.json if present
        res_path = os.path.join(run_dir, 'per_target', 'go_terms', 'results.json')
        ctrl = {}
        if os.path.exists(res_path):
            ctrl = json.load(open(res_path)).get('results', {}).get('test', {}).get('_controls', {})
        for mod, arr in gains.items():
            for j, g in enumerate(arr):
                rows.append(dict(run=name, modality=mod, term=t.classes[j], gain=float(g),
                                 abs_gain=abs(float(g)),
                                 force_shuffled=ctrl.get('force_shuffled', {}).get('go_terms'),
                                 struct_shuffled=ctrl.get('struct_shuffled', {}).get('go_terms'),
                                 without_force=ctrl.get('without_force', {}).get('go_terms')))
        # summary per modality
        for mod, arr in gains.items():
            a_ = np.asarray(arr)
            print(f'[gains] {name}/{mod}: mean|g|={np.abs(a_).mean():.4f}  '
                  f'frac_|g|>0.05={(np.abs(a_) > 0.05).mean():.2%}  '
                  f'top={t.classes[int(np.argmax(np.abs(a_)))]} ({a_[np.argmax(np.abs(a_))]:+.3f})')
        np.savez_compressed(os.path.join(a.out, f'{name}_gains.npz'),
                            terms=np.asarray(t.classes),
                            **{m: np.asarray(v) for m, v in gains.items()})
    if rows:
        df = pd.DataFrame(rows).sort_values(['run', 'modality', 'abs_gain'], ascending=[True, True, False])
        df.to_csv(os.path.join(a.out, 'gains.csv'), index=False)
        # top terms per run/modality
        top = df.groupby(['run', 'modality'], as_index=False).head(15)
        top.to_csv(os.path.join(a.out, 'gains_top15.csv'), index=False)
        print(f'[gains] wrote {len(df)} rows -> {a.out}/gains.csv')
    else:
        print('[gains] no residual runs found')


if __name__ == '__main__':
    main()
