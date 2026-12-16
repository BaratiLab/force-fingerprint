"""Does force add anything beyond sequence and structure? Paired comparison of the arms on the same test proteins.

Main test: sequence+structure+force with contrastive alignment and the residual head together (`cr_struct_force`). The other arms are its ablations:
remove the contrastive term (`res_struct_force`), remove the residual head (`con_struct_force`: contrastive alignment with the gated head), remove force (`cr_struct`), remove structure (`cr_force`), remove both (`seq_only`), plus the
residual-only two-input arms (`res_struct`, `res_force`), and the structure-only and force-only models (`struct_only`, `force_only`): single-input baselines next to `seq_only`, each trained alone on the labels and scored without the sequence. Each arm is given every modality it was trained with at inference (the inputs come from
analyze_modalities.py). Arms whose runs are missing are left out. Three more arms change the contrastive term of the main test: the three-way loss (`cube_struct_force`) and
weaker teaching by structure and force (`cr_struct_force_w03`, `cr_struct_force_w01`: influence 0.3 and 0.1; 0 is `res_struct_force`, 1 is the main test).

For every pair of arms and every training seed the test proteins are resampled with replacement (by sequence-similarity group, as the
split was made), both arms are scored on the same resample, and the difference of the metric is recorded: a paired bootstrap. The
interval of a seed is the 2.5-97.5 percentile of its differences. The seed average uses the same resamples for every seed, so its interval
is the percentile interval of the seed-averaged difference. A gain (or a loss) is stated only when that interval excludes zero.
The key comparison is the full model against the same model without force (`cr_struct_force` against `cr_struct`).

  python force_modality/compare_arms.py --runs runs/study --seeds 0 1 2 --out runs/study/comparison
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
from benchmark.score import label_matrix, read_predictions, vocabulary  # noqa: E402
from multipeptide.targets import metrics  # noqa: E402

ARMS = {'seq+struct+force, contrastive+residual': ('cr_struct_force', 'sequence+structure+force'),
        'seq+struct+force, residual': ('res_struct_force', 'sequence+structure+force'),
        'seq+struct+force, contrastive': ('con_struct_force', 'sequence+structure+force'),
        'seq+struct+force, cube+residual': ('cube_struct_force', 'sequence+structure+force'),
        'seq+struct+force, contrastive 0.3+residual': ('cr_struct_force_w03', 'sequence+structure+force'),
        'seq+struct+force, contrastive 0.1+residual': ('cr_struct_force_w01', 'sequence+structure+force'),
        'seq+struct, contrastive+residual': ('cr_struct', 'sequence+structure'),
        'seq+force, contrastive+residual': ('cr_force', 'sequence+force'),
        'seq+struct, residual': ('res_struct', 'sequence+structure'),
        'seq+force, residual': ('res_force', 'sequence+force'),
        'sequence': ('seq_only', 'sequence'),
        # the single-input baselines next to the sequence model: runs of their own (train.solo), trained alone on the labels and scored without
        # the sequence
        'structure only': ('struct_only', 'structure'),
        'force only': ('force_only', 'force')}
MAIN = 'seq+struct+force, contrastive+residual'
# The two primary comparisons are fixed in advance: the full model against the same model without force, and against sequence only. Every other
# pair is exploratory (ablations and baselines): about twenty intervals are drawn at 95%, so one of them may exclude zero by chance alone.
PRIMARY = [(MAIN, 'seq+struct, contrastive+residual'), (MAIN, 'sequence')]
PAIRS = [*PRIMARY,
         (MAIN, 'seq+struct+force, residual'), (MAIN, 'seq+struct+force, contrastive'), (MAIN, 'seq+force, contrastive+residual'),
         ('seq+struct+force, contrastive', 'seq+struct+force, residual'), ('seq+struct+force, contrastive', 'sequence'),
         ('seq+struct, contrastive+residual', 'sequence'), ('seq+force, contrastive+residual', 'sequence'),
         ('seq+struct, contrastive+residual', 'seq+struct, residual'), ('seq+force, contrastive+residual', 'seq+force, residual'),
         ('seq+struct+force, residual', 'seq+struct, residual'), ('seq+struct+force, residual', 'sequence'),
         ('seq+force, residual', 'sequence'), ('seq+struct, residual', 'sequence'),
         ('seq+struct+force, cube+residual', MAIN), ('seq+struct+force, cube+residual', 'sequence'),
         ('seq+struct+force, contrastive 0.3+residual', MAIN), ('seq+struct+force, contrastive 0.3+residual', 'sequence'),
         ('seq+struct+force, contrastive 0.1+residual', MAIN), ('seq+struct+force, contrastive 0.1+residual', 'sequence'),
         (MAIN, 'structure only'), (MAIN, 'force only'), ('sequence', 'structure only'), ('sequence', 'force only')]
METRICS = ('fmax', 'aupr_micro')


def npz(seed_dir, variant, infer):
    return os.path.join(seed_dir, 'inference', f'{variant}__infer_{infer}_go_terms_probs.npz')


def verdict(lo, hi):
    return 'gain' if lo > 0 else 'loss' if hi < 0 else 'no clear difference'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', required=True, help='study folder with seed<N>/ subfolders (run_study.py --seeds)')
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--n-boot', type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    arms_in = {k: v for k, v in ARMS.items() if all(os.path.exists(npz(os.path.join(a.runs, f'seed{s}'), v[0], v[1])) for s in a.seeds)}
    assert 'sequence' in arms_in and MAIN in arms_in, f'the main test and the sequence baseline need trained, scored runs in {a.runs}'
    print('arms:', list(arms_in), '| left out (no scored runs):', [k for k in ARMS if k not in arms_in] or 'none')
    pairs = [(x, y) for x, y in PAIRS if x in arms_in and y in arms_in]
    table = pd.read_csv(os.path.join(a.runs, 'table_used.csv'), dtype=str).fillna('')
    group = pd.read_csv(os.path.join(a.runs, f'seed{a.seeds[0]}', arms_in['sequence'][0], 'proteins.csv'), dtype=str).set_index('id').group.to_dict()
    terms = vocabulary(table, a.min_count)
    test = table[table.split == 'test'].set_index('protein_id')
    y = label_matrix(test.go_terms, terms)
    keep = y.sum(1) > 0
    ids, y = np.array(test.index)[keep], y[keep]
    print(f'{len(terms)} terms; {len(test)} test proteins, {len(ids)} with a label in the vocabulary (the same for every arm and seed)')

    probs = {}                                                       # (seed, arm) -> [n, terms]
    for s in a.seeds:
        for arm, (variant, infer) in arms_in.items():
            pred = read_predictions(npz(os.path.join(a.runs, f'seed{s}'), variant, infer), terms)
            assert all(i in pred for i in ids), f'seed {s} {arm}: missing test proteins'
            probs[s, arm] = np.stack([pred[i] for i in ids])

    # resamples: groups drawn with replacement, shared by every arm and seed
    rng = np.random.default_rng(0)
    g = np.array([group.get(i, i) for i in ids])
    members = {u: np.where(g == u)[0] for u in np.unique(g)}
    ug = list(members)
    draws = [np.concatenate([members[ug[k]] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(a.n_boot)]

    def stat(arm, s, ix, m):
        return metrics('multilabel', y[ix], probs[s, arm][ix])[m]

    arm_rows = []
    for s in a.seeds:
        for arm in arms_in:
            full = metrics('multilabel', y, probs[s, arm])
            arm_rows.append(dict(seed=s, arm=arm, n_proteins=len(ids), **{m: full[m] for m in METRICS}))
    arms = pd.DataFrame(arm_rows)
    arms.to_csv(os.path.join(a.out, 'arms_by_seed.csv'), index=False)

    rows = []
    for m in METRICS:
        boot = {(s, arm): np.array([stat(arm, s, ix, m) for ix in draws]) for s in a.seeds for arm in arms_in}
        for arm, ref in pairs:
            per = np.stack([boot[s, arm] - boot[s, ref] for s in a.seeds])          # [seed, boot]
            point = [arms[(arms.seed == s) & (arms.arm == arm)][m].item() - arms[(arms.seed == s) & (arms.arm == ref)][m].item() for s in a.seeds]
            for s, d, b in zip(a.seeds, point, per):
                lo, hi = np.quantile(b, [.025, .975])
                rows.append(dict(metric=m, arm=arm, reference=ref, primary=(arm, ref) in PRIMARY, seed=str(s), diff=d, ci_low=lo, ci_high=hi, verdict=verdict(lo, hi)))
            avg = per.mean(0)
            lo, hi = np.quantile(avg, [.025, .975])
            rows.append(dict(metric=m, arm=arm, reference=ref, primary=(arm, ref) in PRIMARY, seed=f'mean of {len(a.seeds)}', diff=float(np.mean(point)),
                             ci_low=lo, ci_high=hi, verdict=verdict(lo, hi)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, 'comparison.csv'), index=False)

    mean = arms.groupby('arm', sort=False)[list(METRICS)].agg(['mean', 'std']).round(3)
    summ = res[res.seed.str.startswith('mean')].drop(columns='seed').round(3)
    primary, other = summ[summ.primary].drop(columns='primary'), summ[~summ.primary].drop(columns='primary')
    with open(os.path.join(a.out, 'comparison.md'), 'w') as f:
        f.write(f'{len(ids)} test proteins, {len(terms)} GO terms, seeds {a.seeds}; paired bootstrap over test-protein groups ({a.n_boot} resamples).\n\n')
        f.write('Every arm (mean and standard deviation over seeds):\n\n' + mean.to_string() + '\n\n')
        f.write('Primary comparisons (fixed in advance), arm minus reference, seed average with 95% paired-bootstrap interval:\n\n' + primary.to_string(index=False) + '\n\n')
        f.write('Exploratory comparisons (ablations and baselines; no correction for the number of intervals, so read a lone gain with care):\n\n' + other.to_string(index=False) + '\n\n')
        f.write('Per seed:\n\n' + res[~res.seed.str.startswith('mean')].round(3).to_string(index=False) + '\n')
    print(open(os.path.join(a.out, 'comparison.md')).read())


if __name__ == '__main__':
    main()
