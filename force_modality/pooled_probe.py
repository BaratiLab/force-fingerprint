"""Cheap reference models on per-protein summaries: a floor for the deep models and a better-powered check of whether force carries signal.

Every probe is one logistic regression per GO term on standardised features of a protein, the regularisation chosen by an inner grouped 3-fold on the
training proteins only. The features:
  lc     log2 of the length (relative to 256) and the amino-acid fractions
  force  mean, standard deviation, 10% and 90% quantiles over the residues of each force channel of config.yaml (forces.features)
  esm    the frozen sequence model's embedding (config.yaml seq_encoder), averaged over the residues
Probes: probe_lc, probe_force, probe_esm, probe_esm_lc, probe_esm_force. A force gain is credible only if probe_esm_force beats probe_esm_lc, and the
deep sequence model should beat probe_esm.

  python force_modality/pooled_probe.py --study runs/study            # writes the probes as extra arms of a study (one folder, or one per fold)
  python force_modality/pooled_probe.py --table force_modality/out/force_all.csv --tsv normalized-features.tsv --cv 5
                                                                     # standalone: grouped K-fold out-of-fold scores of every probe over all proteins
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
from benchmark.score import label_matrix, vocabulary  # noqa: E402
from multipeptide.columns import clean_seq  # noqa: E402
from multipeptide.data import assign_groups  # noqa: E402
from multipeptide.homology import ORDER  # noqa: E402
from multipeptide.model import COMPOSITION_SCALE, LENGTH_REF  # noqa: E402
from multipeptide.plm import embed_sequences, seq_key  # noqa: E402
from multipeptide.targets import fmax  # noqa: E402

PROBES = {'probe_lc': ['lc'], 'probe_force': ['force'], 'probe_esm': ['esm'], 'probe_esm_lc': ['esm', 'lc'], 'probe_esm_force': ['esm', 'force']}
C_GRID = (0.001, 0.01, 0.1)
TARGET = 'go_terms'


def load_features(table, tsv, cfg, cache_dir):
    """-> {'lc': [n, 21], 'force': [n, 4 * channels], 'esm': [n, dim]} in the row order of `table` (protein_id, sequence)."""
    seqs = [clean_seq(s) for s in table.sequence]
    lc = np.array([[np.log2(len(s) / LENGTH_REF), *(COMPOSITION_SCALE * s.count(a) / len(s) for a in ORDER)] for s in seqs])
    fc = cfg['forces']
    cols = [f + fc.get('suffix', '_z') for f in fc['features']]
    t = pd.read_csv(tsv, sep='\t', usecols=['system', *cols], dtype={'system': str})
    g = t.groupby('system')[cols]
    force = pd.concat([g.mean(), g.std(ddof=0), g.quantile(0.1), g.quantile(0.9)], axis=1).reindex(table.protein_id.astype(str))
    miss = force.isna().all(1).to_numpy()
    assert not miss.any(), f'{int(miss.sum())} proteins of the table have no rows in {tsv}'
    force = force.to_numpy()
    force = np.where(np.isnan(force), np.nanmean(force, 0), force)
    s = cfg['seq_encoder']
    emb = embed_sequences(seqs, s['plm_model'], os.path.join(cache_dir, 'plm_' + s['plm_model'].split('/')[-1] + '.pt'), print)
    esm = np.stack([emb[seq_key(x)].float().mean(0).numpy() for x in seqs])
    return {'lc': lc, 'force': force, 'esm': esm}


def fit_terms(X, Y, tr, C):
    """Per-term logistic regression fitted on the rows `tr`, features standardised on them; -> probabilities for every row."""
    m, s = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z, P = (X - m) / s, np.zeros(Y.shape)
    for j in range(Y.shape[1]):
        yj = Y[tr, j]
        P[:, j] = yj.mean() if yj.sum() in (0, tr.sum()) else LogisticRegression(C=C, max_iter=150).fit(Z[tr], yj).predict_proba(Z)[:, 1]
    return P


def choose_C(X, Y, tr, groups):
    """The regularisation with the best Fmax on out-of-fold predictions of an inner grouped 3-fold of the training rows."""
    idx = np.where(tr)[0]
    best = (-1.0, C_GRID[0])
    for C in C_GRID:
        oof = np.zeros(Y.shape)
        for a, b in GroupKFold(3).split(idx, groups=groups[idx]):
            m = np.zeros(len(Y), bool)
            m[idx[a]] = True
            oof[idx[b]] = fit_terms(X, Y, m, C)[idx[b]]
        has = Y[idx].sum(1) > 0
        best = max(best, (fmax(Y[idx][has], oof[idx][has])[0], C))
    return best[1]


def run_probes(feats, Y, tr, groups):
    """-> {probe: probabilities for every row, fitted on the rows `tr`}, {probe: chosen C}"""
    out, chosen = {}, {}
    for name, parts in PROBES.items():
        X = np.hstack([feats[p] for p in parts])
        chosen[name] = choose_C(X, Y, tr, groups)
        out[name] = fit_terms(X, Y, tr, chosen[name])
    return out, chosen


def study(dirs, tsv, cfg, cache_dir, min_count):
    """Score the probes on the split of each study folder and write them as extra arms next to the trained ones."""
    for d in dirs:
        table = pd.read_csv(os.path.join(d, 'table_used.csv'), dtype=str).fillna('')
        seed_dirs = sorted(glob.glob(os.path.join(d, 'seed*')))
        assert seed_dirs, f'{d}: no seed folders (run run_study.py first)'
        grp = pd.read_csv(glob.glob(os.path.join(seed_dirs[0], '*', 'proteins.csv'))[0], dtype=str).set_index('id').group.to_dict()
        groups = pd.factorize(table.protein_id.map(grp))[0]
        terms = vocabulary(table, min_count)
        Y = label_matrix(table.go_terms, terms)
        feats = load_features(table, tsv, cfg, cache_dir)
        probs, chosen = run_probes(feats, Y, (table.split == 'train').to_numpy(), groups)
        ev = (table.split.isin(['valid', 'test'])).to_numpy()
        for sd in seed_dirs:
            os.makedirs(os.path.join(sd, 'inference'), exist_ok=True)
            for name, P in probs.items():
                np.savez_compressed(os.path.join(sd, 'inference', f'{name}__infer_probe_{TARGET}_probs.npz'), ids=table.protein_id.to_numpy()[ev].astype(str),
                                    classes=np.asarray(terms), probs=P[ev].astype(np.float32))
        print(f'[probe] {d}: {len(terms)} terms, regularisation {chosen}; written to {len(seed_dirs)} seed folder(s)', flush=True)


def cross_validate(table_path, tsv, cfg, cache_dir, folds, min_count, n_boot, seed=0):
    """Out-of-fold probes over all proteins of a table (relatives never split), scored with Fmax and paired group-bootstrap differences."""
    table = pd.read_csv(table_path, dtype=str).fillna('')
    seqs = [clean_seq(s) for s in table.sequence]
    recs = assign_groups([dict(seq=s, struct=None, user_group='') for s in seqs], cfg['data']['group_method'], cfg['data']['group_bits'], cache_dir)
    groups = pd.factorize([r['group'] for r in recs])[0]
    terms = vocabulary(table.assign(split='train'), min_count)
    Y = label_matrix(table.go_terms, terms)
    feats = load_features(table, tsv, cfg, cache_dir)
    oof = {k: np.zeros(Y.shape) for k in ('frequency', *PROBES)}
    for k, (a, b) in enumerate(GroupKFold(folds).split(Y, groups=groups)):
        tr = np.zeros(len(Y), bool)
        tr[a] = True
        oof['frequency'][b] = Y[a].mean(0)
        probs, chosen = run_probes(feats, Y, tr, groups)
        for name, P in probs.items():
            oof[name][b] = P[b]
        print(f'[probe] fold {k}: regularisation {chosen}', flush=True)
    has = Y.sum(1) > 0
    rng = np.random.default_rng(seed)
    members = {u: np.where((groups == u) & has)[0] for u in np.unique(groups)}
    draws = [np.concatenate([members[u] for u in rng.choice(list(members), len(members))]) for _ in range(n_boot)]

    def ci(fn):
        return np.percentile([fn(ix) for ix in draws], [2.5, 97.5])
    print(f'\n{len(terms)} terms (seen >= {min_count} times over all proteins), {int(has.sum())} proteins, {len(members)} groups, out-of-fold over {folds} folds\n')
    for name, P in oof.items():
        lo, hi = ci(lambda ix: fmax(Y[ix], P[ix])[0])
        print(f'{name:<16} Fmax {fmax(Y[has], P[has])[0]:.3f}  [{lo:.3f}, {hi:.3f}]')
    print('\npaired differences (95% group-bootstrap interval):')
    for a, b in [('probe_force', 'frequency'), ('probe_force', 'probe_lc'), ('probe_esm', 'frequency'), ('probe_esm_force', 'probe_esm'), ('probe_esm_force', 'probe_esm_lc'),
                 ('probe_esm_lc', 'probe_esm')]:
        d = fmax(Y[has], oof[a][has])[0] - fmax(Y[has], oof[b][has])[0]
        lo, hi = ci(lambda ix: fmax(Y[ix], oof[a][ix])[0] - fmax(Y[ix], oof[b][ix])[0])
        print(f'{a} - {b}: {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--study', nargs='+', help='study folder(s) of run_study.py (one per fold): write the probes as arms')
    ap.add_argument('--table', help='force table (make_force_benchmark.py) for --cv')
    ap.add_argument('--tsv', required=True, help='normalized-features.tsv')
    ap.add_argument('--cv', type=int, default=0, help='K: grouped K-fold out-of-fold scores of every probe over all proteins of --table')
    ap.add_argument('--cache-dir', default='cache')
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--n-boot', type=int, default=200)
    a = ap.parse_args()
    assert bool(a.study) != bool(a.cv), 'give --study DIR... or --cv K (with --table)'
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
    if a.study:
        study(a.study, a.tsv, cfg, a.cache_dir, a.min_count)
    else:
        assert a.table, '--cv needs --table'
        cross_validate(a.table, a.tsv, cfg, a.cache_dir, a.cv, a.min_count, a.n_boot)


if __name__ == '__main__':
    main()
