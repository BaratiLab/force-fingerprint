"""Does force add anything beyond sequence and structure? Paired comparison of the arms on the same test proteins.

Main test: sequence+structure+force with contrastive alignment and the residual head together (`cr_struct_force`). The other arms are its ablations:
remove the contrastive term (`res_struct_force`), remove the residual head (`con_struct_force`: contrastive alignment with the gated head), remove force
(`cr_struct`), remove structure (`cr_force`), remove both (`seq_only`), plus the residual-only two-input arms (`res_struct`, `res_force`), and the
structure-only and force-only models (`struct_only`, `force_only`): single-input baselines next to `seq_only`, each trained alone on the labels and scored
without the sequence. Each arm is given every modality it was trained with at inference (the inputs come from analyze_modalities.py). Arms whose runs are
missing are left out. Three more arms change the contrastive term of the main test: the three-way loss (`cube_struct_force`) and weaker teaching by structure
and force (`cr_struct_force_w03`, `cr_struct_force_w01`: influence 0.3 and 0.1; 0 is `res_struct_force`, 1 is the main test). Two controls train with the
force rows of every protein shuffled (`res_force_shuf`, `cr_struct_force_shuf`): a gain of a force arm that the shuffled twin also shows is not force.
Four more arms, each one change of the residual-only arm or the main test, are compared when present: the gains learned on cross-fitted teacher scores
(`res_struct_force_oof`, `cr_struct_force_oof`), the epoch picked on every input (`res_struct_force_selall`), and the encoders given the amino-acid type
(`res_struct_force_aa`, `struct_aa_only`, `force_aa_only`).

Two arms swap the pooled structure and force encoders for the 256-wide graph networks of the earlier studies (`res_struct_force_graph`, `cr_struct_force_graph`).
`res_lc` replaces force by the protein's length and amino-acid composition: a force arm counts only if it beats it. The probes (`probe_*`, written by
pooled_probe.py) are logistic regressions on per-protein summaries fitted on the same training proteins: `probe_esm` is the floor for the sequence model, and
`probe_esm_force` against `probe_esm_lc` asks the force question at a size the data can fit.

Distillation arms (`dis_*`, `cr_dis_*`) pull the sequence-only score towards the combined score of the same pass; each is compared with its twin without the
distillation term, which is what the term adds.

Late fusion is the baseline with no joint training at all: the three single-input runs are blended as z = z_sequence + w_structure z_structure +
w_force z_force (z = logit of the predicted probability), the weights fitted on the validation proteins only (two numbers). If the structure and force
networks carry nothing beyond the sequence the weights go to about 0 and the blend scores like `seq_only`; any joint-training arm has to beat it to
justify its training.

For every pair of arms and every training seed the test proteins are resampled with replacement (by sequence-similarity group, as the split was made),
both arms are scored on the same resample, and the difference of the metric is recorded: a paired bootstrap. The interval of a seed is the 2.5-97.5
percentile of its differences. The seed average uses the same resamples for every seed, so its interval is the percentile interval of the seed-averaged
difference. A gain (or a loss) is stated only when that interval excludes zero. The metrics: Fmax (CAFA: the threshold is chosen on the test proteins),
Fmax at the threshold chosen on the validation proteins (`fmax_valthr`, the clean counterpart), and the micro AUPR. `p_holm` is the two-sided bootstrap p
value of the seed-averaged difference after Holm's correction within its table (primary or exploratory).

--runs takes one study folder, or the folders of a K-fold cross-validation (run_study.py --folds): the test proteins of the folds are pooled, so every
protein is a test protein once and the intervals are narrower. The GO terms are those every fold keeps.

What is compared. The aim is to make the sequence model better, so the first question is TEACHING: is the sequence-only prediction of a model trained with
structure and force better than that of a model trained without them? Every arm trained with extra inputs is therefore also scored as it is deployed, with
the sequence alone (`[deployed: sequence only]`), and the three primary comparisons are of that kind: the main test deployed against `seq_only`, against
the same model trained with structure only (what force adds to the teaching), and the sequence-only student distilled from cross-fitted sequence + structure
+ force models against the student distilled from sequence-only models (`kd_struct_force` against `kd_seq`: the same training, so the difference is what
structure and force taught, net of what distillation does by itself). The second question is FUSION: does having the inputs at inference help?
Those are the all-inputs rows against `seq_only`; the residual head acts only there, since its gain terms are zero when the inputs are absent. They are
exploratory. A third table says whether the contrastive alignment itself works: the cross-modal retrieval of the contrastive arms on their test proteins,
read from the training runs, next to chance and next to the length-only baseline.

  python force_modality/compare_arms.py --runs runs/study --seeds 0 1 2 --out runs/study/comparison
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
from benchmark.score import label_matrix, read_predictions, vocabulary  # noqa: E402
from multipeptide.targets import f1_at, fmax, metrics  # noqa: E402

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
        'sequence, pooled encoder': ('seq_only_pooled', 'sequence'),
        # distillation from privileged inputs (train.kd_folds): sequence-only students taught by cross-fitted models with more inputs, and the control
        # taught by sequence-only models
        'student of seq+struct+force': ('kd_struct_force', 'sequence'),
        'student of sequence': ('kd_seq', 'sequence'),
        'student of seq+struct+force, contrastive+residual': ('kd_cr_struct_force', 'sequence'),
        'student of seq+struct': ('kd_struct', 'sequence'),
        'student of seq+force': ('kd_force', 'sequence'),
        # the single-input baselines next to the sequence model: runs of their own (train.solo), trained alone on the labels and scored without
        # the sequence
        'structure only': ('struct_only', 'structure'),
        'force only': ('force_only', 'force'),
        # extensions: the gains learned on cross-fitted teacher scores, the epoch picked on every input, the encoders given the amino-acid type
        'seq+struct+force, residual, cross-fitted': ('res_struct_force_oof', 'sequence+structure+force'),
        'seq+struct+force, contrastive+residual, cross-fitted': ('cr_struct_force_oof', 'sequence+structure+force'),
        'seq+struct+force, residual, epoch picked on all inputs': ('res_struct_force_selall', 'sequence+structure+force'),
        'seq+struct+force, residual, residue type': ('res_struct_force_aa', 'sequence+structure+force'),
        'structure + residue type only': ('struct_aa_only', 'structure'),
        'force + residue type only': ('force_aa_only', 'force'),
        # the graph networks of the earlier studies in place of the pooled encoders
        'seq+struct+force, residual, graph networks': ('res_struct_force_graph', 'sequence+structure+force'),
        'seq+struct+force, contrastive+residual, graph networks': ('cr_struct_force_graph', 'sequence+structure+force'),
        # distillation: the sequence-only score pulled towards the combined score of the same pass
        'seq+struct+force, distillation+residual': ('dis_struct_force', 'sequence+structure+force'),
        'seq+struct+force, contrastive+distillation+residual': ('cr_dis_struct_force', 'sequence+structure+force'),
        'seq+struct, distillation+residual': ('dis_struct', 'sequence+structure'),
        'seq+force, distillation+residual': ('dis_force', 'sequence+force'),
        'seq+struct+force, distillation+residual, cross-fitted': ('dis_struct_force_oof', 'sequence+structure+force'),
        # controls: trained with every protein's force rows in random order, and with the chain's length and composition in place of force
        'seq+struct+force, contrastive+residual, force shuffled': ('cr_struct_force_shuf', 'sequence+structure+force'),
        'seq+force, residual, force shuffled': ('res_force_shuf', 'sequence+force'),
        'seq+length+composition, residual': ('res_lc', 'sequence+force'),
        # probes (pooled_probe.py): logistic regressions on per-protein summaries, fitted on the same training proteins
        'probe: length+composition': ('probe_lc', 'probe'),
        'probe: force': ('probe_force', 'probe'),
        'probe: ESM-2': ('probe_esm', 'probe'),
        'probe: ESM-2 + length+composition': ('probe_esm_lc', 'probe'),
        'probe: ESM-2 + force': ('probe_esm_force', 'probe')}
MAIN = 'seq+struct+force, contrastive+residual'
# Every arm trained with extra inputs is also scored as it is deployed, with the sequence alone: the teaching question (the all-inputs rows are the fusion question).
DEPLOYED = ' [deployed: sequence only]'
for _name, (_variant, _infer) in list(ARMS.items()):
    if _infer.startswith('sequence+'):
        ARMS[_name + DEPLOYED] = (_variant, 'sequence')
D = DEPLOYED
# Late fusion of the single-input runs (no joint training): arm -> the single-input arms it blends, sequence first.
LATE = {'late fusion seq+struct': ('sequence', 'structure only'),
        'late fusion seq+force': ('sequence', 'force only'),
        'late fusion seq+struct+force': ('sequence', 'structure only', 'force only')}
LATE_ALL = 'late fusion seq+struct+force'
# The three primary comparisons are fixed in advance and are about teaching: the main test, deployed with the sequence alone, against the sequence-only
# model and against the same model trained with structure only (what force adds); and the student distilled from sequence + structure + force against the
# student distilled from the sequence alone (what structure and force teach, net of distillation itself). Every other pair is exploratory (fusion at
# inference, ablations, baselines, controls): many intervals are drawn at 95%, so one of them may exclude zero by chance alone (see p_holm).
PRIMARY = [(MAIN + D, 'sequence'), (MAIN + D, 'seq+struct, contrastive+residual' + D), ('student of seq+struct+force', 'student of sequence')]
TEACHING = [(MAIN + D, 'seq+struct+force, residual' + D), ('seq+struct+force, residual' + D, 'sequence'),
            ('seq+struct, contrastive+residual' + D, 'sequence'), ('seq+force, contrastive+residual' + D, 'sequence'),
            ('seq+struct, contrastive+residual' + D, 'seq+struct, residual' + D), ('seq+force, contrastive+residual' + D, 'seq+force, residual' + D),
            ('seq+struct+force, contrastive' + D, 'sequence'), ('seq+struct+force, cube+residual' + D, 'sequence'), ('seq+struct+force, cube+residual' + D, MAIN + D),
            ('seq+struct+force, contrastive 0.3+residual' + D, MAIN + D), ('seq+struct+force, contrastive 0.1+residual' + D, MAIN + D),
            (MAIN + D, 'seq+struct+force, contrastive+residual, force shuffled' + D), ('seq+force, residual' + D, 'seq+length+composition, residual' + D),
            ('seq+struct+force, contrastive+residual, graph networks' + D, MAIN + D), (MAIN + D, 'probe: ESM-2'),
            # distillation: what it adds to the residual arm and to the main test, with one teacher, and on cross-fitted scores
            ('seq+struct+force, distillation+residual' + D, 'sequence'), ('seq+struct+force, distillation+residual' + D, 'seq+struct+force, residual' + D),
            ('seq+struct+force, contrastive+distillation+residual' + D, 'sequence'), ('seq+struct+force, contrastive+distillation+residual' + D, MAIN + D),
            ('seq+struct, distillation+residual' + D, 'sequence'), ('seq+struct, distillation+residual' + D, 'seq+struct, residual' + D),
            ('seq+force, distillation+residual' + D, 'sequence'), ('seq+force, distillation+residual' + D, 'seq+force, residual' + D),
            ('seq+struct+force, distillation+residual, cross-fitted' + D, 'seq+struct+force, distillation+residual' + D),
            # distillation from privileged inputs: against the sequence model, and against the student of sequence-only teachers (what structure and force taught)
            ('student of seq+struct+force', 'sequence'), ('student of sequence', 'sequence'),
            ('student of seq+struct+force, contrastive+residual', 'student of sequence'), ('student of seq+struct+force, contrastive+residual', 'student of seq+struct+force'),
            ('student of seq+struct', 'student of sequence'), ('student of seq+force', 'student of sequence'), ('student of seq+struct+force', 'student of seq+struct'),
            ('student of seq+struct+force', MAIN + D)]
PAIRS = [*PRIMARY, *TEACHING, (MAIN, 'seq+struct, contrastive+residual'), (MAIN, 'sequence'),
         (MAIN, 'seq+struct+force, residual'), (MAIN, 'seq+struct+force, contrastive'), (MAIN, 'seq+force, contrastive+residual'),
         ('seq+struct+force, contrastive', 'seq+struct+force, residual'), ('seq+struct+force, contrastive', 'sequence'),
         ('seq+struct, contrastive+residual', 'sequence'), ('seq+force, contrastive+residual', 'sequence'),
         ('seq+struct, contrastive+residual', 'seq+struct, residual'), ('seq+force, contrastive+residual', 'seq+force, residual'),
         ('seq+struct+force, residual', 'seq+struct, residual'), ('seq+struct+force, residual', 'sequence'),
         ('seq+force, residual', 'sequence'), ('seq+struct, residual', 'sequence'),
         ('seq+struct+force, cube+residual', MAIN), ('seq+struct+force, cube+residual', 'sequence'),
         ('seq+struct+force, contrastive 0.3+residual', MAIN), ('seq+struct+force, contrastive 0.3+residual', 'sequence'),
         ('seq+struct+force, contrastive 0.1+residual', MAIN), ('seq+struct+force, contrastive 0.1+residual', 'sequence'),
         (MAIN, 'structure only'), (MAIN, 'force only'), ('sequence', 'structure only'), ('sequence', 'force only'),
         (LATE_ALL, 'sequence'), ('late fusion seq+struct', 'sequence'), ('late fusion seq+force', 'sequence'), (MAIN, LATE_ALL),
         ('seq+struct+force, residual', LATE_ALL),
         ('seq+force, residual', 'seq+force, residual, force shuffled'), (MAIN, 'seq+struct+force, contrastive+residual, force shuffled'),
         ('seq+force, residual', 'seq+length+composition, residual'), ('seq+length+composition, residual', 'sequence'),
         ('seq+struct+force, residual, graph networks', 'seq+struct+force, residual'), ('seq+struct+force, contrastive+residual, graph networks', MAIN),
         ('seq+struct+force, residual, graph networks', 'sequence'),
         ('sequence', 'probe: ESM-2'), ('sequence, pooled encoder', 'sequence'), ('sequence, pooled encoder', 'probe: ESM-2'), ('probe: ESM-2 + force', 'probe: ESM-2'), ('probe: ESM-2 + force', 'probe: ESM-2 + length+composition'),
         ('probe: ESM-2 + length+composition', 'probe: ESM-2'), ('probe: force', 'probe: length+composition'), (MAIN, 'probe: ESM-2 + force'),
         ('seq+struct+force, residual, cross-fitted', 'seq+struct+force, residual'), ('seq+struct+force, residual, cross-fitted', 'sequence'),
         ('seq+struct+force, contrastive+residual, cross-fitted', MAIN), ('seq+struct+force, contrastive+residual, cross-fitted', 'sequence'),
         ('seq+struct+force, residual, epoch picked on all inputs', 'seq+struct+force, residual'),
         ('seq+struct+force, residual, epoch picked on all inputs', 'sequence'),
         ('seq+struct+force, residual, residue type', 'seq+struct+force, residual'), ('seq+struct+force, residual, residue type', 'sequence'),
         ('structure + residue type only', 'structure only'), ('force + residue type only', 'force only'),
         ('structure + residue type only', 'sequence'), ('force + residue type only', 'sequence')]
METRICS = ('fmax', 'fmax_valthr', 'aupr_micro')


def npz(seed_dir, variant, infer):
    return os.path.join(seed_dir, 'inference', f'{variant}__infer_{infer}_go_terms_probs.npz')


def verdict(lo, hi):
    return 'gain' if lo > 0 else 'loss' if hi < 0 else 'no clear difference'


def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_weights(z_base, z_extra, y, l2=1e-2):
    """Late-fusion weights: w minimising the mean binary cross-entropy of sigmoid(z_base + sum_k w_k z_k) over all (protein, term) cells, plus
    l2/2 |w|^2. Zero extra information gives w near 0."""
    Z = np.stack([z.ravel() for z in z_extra], 1)
    b, t = z_base.ravel(), y.ravel().astype(float)

    def f(w):
        z = b + Z @ w
        p = 1 / (1 + np.exp(-z))
        return np.mean(np.logaddexp(0, z) - t * z) + 0.5 * l2 * w @ w, Z.T @ (p - t) / len(t) + l2 * w
    return minimize(f, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B').x


def alignment_rows(runs, seeds, arms_in):
    """Does the contrastive alignment work on proteins it was not trained on? For every contrastive variant (loss.lambda_align > 0 with a joint phase) the
    cross-modal retrieval on the test proteins, which training writes into results.json, averaged over folds and seeds: R1 = the share of proteins whose
    own structure / force is the nearest of all test proteins, next to chance (1/n), the same among candidates of similar length, and the length-only baseline."""
    keys = ['n', 'R1', 'chance_R1', 'R1_length_matched', 'chance_R1_length_matched', 'length_only_R1', 'cos_positive', 'cos_negative']
    rows = []
    for variant in dict.fromkeys(v for v, _ in arms_in.values()):
        acc = {}
        for d in runs:
            for s in seeds:
                run = os.path.join(d, f'seed{s}', variant)
                cfg_path, res_path = os.path.join(run, 'config.yaml'), os.path.join(run, 'per_target', 'go_terms', 'results.json')
                if not (os.path.exists(cfg_path) and os.path.exists(res_path)):
                    continue
                cfg = yaml.safe_load(open(cfg_path))
                if not (cfg['loss']['lambda_align'] > 0 and cfg['train']['joint_epochs'] > 0):
                    continue
                for pair, v in (json.load(open(res_path))['results']['test'].get('_alignment') or {}).items():
                    acc.setdefault(pair, []).append(v)
        for pair, vs in acc.items():
            rows.append(dict(variant=variant, pair=pair, runs=len(vs), **{k: float(np.mean([v[k] for v in vs if v.get(k) is not None] or [np.nan])) for k in keys}))
    return pd.DataFrame(rows)


def holm(p):
    """Holm's step-down adjusted p values."""
    p = np.asarray(p, dtype=float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def boot_p(diffs):
    """Two-sided bootstrap p value that the mean difference is zero (smoothed so it is never exactly 0)."""
    n = len(diffs)
    return float(min(1.0, 2 * min((np.sum(diffs <= 0) + 1) / (n + 1), (np.sum(diffs >= 0) + 1) / (n + 1))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True, help='study folder with seed<N>/ subfolders (run_study.py), or the folders of the folds of a cross-validation')
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--n-boot', type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    arms_in = {k: v for k, v in ARMS.items() if all(os.path.exists(npz(os.path.join(d, f'seed{s}'), *v)) for d in a.runs for s in a.seeds)}
    assert 'sequence' in arms_in and MAIN in arms_in, f'the main test and the sequence baseline need trained, scored runs in {a.runs}'
    late_in = {k: v for k, v in LATE.items() if all(x in arms_in for x in v)}
    print('arms:', list(arms_in), '| late fusion:', list(late_in), '| left out (no scored runs):', [k for k in ARMS if k not in arms_in] or 'none')
    names = [*arms_in, *late_in]
    pairs = [(x, y) for x, y in PAIRS if x in names and y in names]

    tables = [pd.read_csv(os.path.join(d, 'table_used.csv'), dtype=str).fillna('') for d in a.runs]
    group = {}
    for d in a.runs:
        group.update(pd.read_csv(os.path.join(d, f'seed{a.seeds[0]}', arms_in['sequence'][0], 'proteins.csv'), dtype=str).set_index('id').group.to_dict())
    per_fold = [vocabulary(t, a.min_count) for t in tables]
    terms = [x for x in per_fold[0] if all(x in v for v in per_fold[1:])]          # the terms every fold keeps (all of them with one folder)

    ids, y, thr, probs = [], [], {}, {}                                              # pooled over folds: test proteins in a fixed order
    pool = {}
    for fold, (d, table) in enumerate(zip(a.runs, tables)):
        parts = {}
        for split in ('valid', 'test'):
            part = table[table.split == split].set_index('protein_id')
            yy = label_matrix(part.go_terms, terms)
            keep = yy.sum(1) > 0
            parts[split] = (np.array(part.index)[keep], yy[keep])
        ids += list(parts['test'][0]); y.append(parts['test'][1])
        for s in a.seeds:
            preds = {arm: read_predictions(npz(os.path.join(d, f'seed{s}'), *v), terms) for arm, v in arms_in.items()}
            for split in ('valid', 'test'):
                pid = parts[split][0]
                assert all(i in p for p in preds.values() for i in pid), f'fold {fold} seed {s}: missing {split} proteins'
                pool[fold, s, split] = {arm: np.stack([p[i] for i in pid]) for arm, p in preds.items()}
                assert all(np.isfinite(v).all() for v in pool[fold, s, split].values()), f'fold {fold} seed {s}: a model predicted NaN or infinite probabilities (diverged run)'
            if late_in:                                                              # late fusion: weights from the validation proteins only
                yv = parts['valid'][1]
                for arm, srcs in late_in.items():
                    z = {sp: [logit(pool[fold, s, sp][x]) for x in srcs] for sp in ('valid', 'test')}
                    w = fit_weights(z['valid'][0], z['valid'][1:], yv)
                    print(f'[late] fold {fold} seed {s} {arm}: weights {dict(zip(srcs[1:], w.round(3)))}', flush=True)
                    for sp in ('valid', 'test'):
                        pool[fold, s, sp][arm] = 1 / (1 + np.exp(-(z[sp][0] + sum(wi * zi for wi, zi in zip(w, z[sp][1:])))))
            for arm in names:
                t = fmax(parts['valid'][1], pool[fold, s, 'valid'][arm])[1]
                thr[s, arm] = np.append(thr.get((s, arm), []), np.full(len(parts['test'][0]), t))
    y = np.concatenate(y)
    for s in a.seeds:
        for arm in names:
            probs[s, arm] = np.concatenate([pool[f, s, 'test'][arm] for f in range(len(a.runs))])
    ids = np.array(ids)
    print(f'{len(terms)} terms; {len(ids)} test proteins with a label in the vocabulary over {len(a.runs)} fold(s) (the same for every arm and seed)')

    # resamples: groups drawn with replacement, shared by every arm and seed
    rng = np.random.default_rng(0)
    g = np.array([group.get(i, i) for i in ids])
    members = {u: np.where(g == u)[0] for u in np.unique(g)}
    ug = list(members)
    draws = [np.concatenate([members[ug[k]] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(a.n_boot)]

    def stats(arm, s, ix):
        m = metrics('multilabel', y[ix], probs[s, arm][ix])
        return dict(fmax=m['fmax'], aupr_micro=m['aupr_micro'], fmax_valthr=f1_at(y[ix], probs[s, arm][ix], thr[s, arm][ix]))

    everyone = np.arange(len(ids))
    arms = pd.DataFrame([dict(seed=s, arm=arm, n_proteins=len(ids), **stats(arm, s, everyone)) for s in a.seeds for arm in names])
    arms.to_csv(os.path.join(a.out, 'arms_by_seed.csv'), index=False)

    boot = {(s, arm): pd.DataFrame([stats(arm, s, ix) for ix in draws]) for s in a.seeds for arm in names}
    rows = []
    for m in METRICS:
        for arm, ref in pairs:
            per = np.stack([boot[s, arm][m].to_numpy() - boot[s, ref][m].to_numpy() for s in a.seeds])      # [seed, boot]
            point = [arms[(arms.seed == s) & (arms.arm == arm)][m].item() - arms[(arms.seed == s) & (arms.arm == ref)][m].item() for s in a.seeds]
            for s, d, b in zip(a.seeds, point, per):
                lo, hi = np.quantile(b, [.025, .975])
                rows.append(dict(metric=m, arm=arm, reference=ref, primary=(arm, ref) in PRIMARY, seed=str(s), diff=d, ci_low=lo, ci_high=hi, verdict=verdict(lo, hi), p_holm=np.nan))
            avg = per.mean(0)
            lo, hi = np.quantile(avg, [.025, .975])
            rows.append(dict(metric=m, arm=arm, reference=ref, primary=(arm, ref) in PRIMARY, seed=f'mean of {len(a.seeds)}', diff=float(np.mean(point)),
                             ci_low=lo, ci_high=hi, verdict=verdict(lo, hi), p_holm=boot_p(avg)))
    res = pd.DataFrame(rows)
    align = alignment_rows(a.runs, a.seeds, arms_in)
    align.to_csv(os.path.join(a.out, 'alignment.csv'), index=False)
    for m in METRICS:                                                                  # Holm within each table: primary and exploratory separately
        for prim in (True, False):
            sel = (res.metric == m) & res.seed.str.startswith('mean') & (res.primary == prim)
            res.loc[sel, 'p_holm'] = holm(res.loc[sel, 'p_holm'])
    res.to_csv(os.path.join(a.out, 'comparison.csv'), index=False)

    mean = arms.groupby('arm', sort=False)[list(METRICS)].agg(['mean', 'std']).round(3)
    summ = res[res.seed.str.startswith('mean')].drop(columns='seed').round(3)
    primary, other = summ[summ.primary].drop(columns='primary'), summ[~summ.primary].drop(columns='primary')
    with open(os.path.join(a.out, 'comparison.md'), 'w') as f:
        f.write(f'{len(ids)} test proteins ({len(a.runs)} fold(s)), {len(terms)} GO terms, seeds {a.seeds}; paired bootstrap over test-protein groups ({a.n_boot} resamples).\n\n')
        f.write('Every arm (mean and standard deviation over seeds); fmax_valthr uses the threshold chosen on the validation proteins:\n\n' + mean.to_string() + '\n\n')
        f.write('Primary comparisons (fixed in advance; the deployed sequence-only model, so teaching), arm minus reference, seed average with 95% paired-bootstrap interval; p_holm: Holm-adjusted bootstrap p value:\n\n' + primary.to_string(index=False) + '\n\n')
        f.write('Exploratory comparisons (teaching ablations, fusion at inference, baselines, late fusion, controls; Holm-adjusted over this table, so read a lone gain with care):\n\n' + other.to_string(index=False) + '\n\n')
        if len(align):
            f.write('Cross-modal retrieval of the contrastive arms on their test proteins (mean over folds and seeds). R1: the own structure / force is the nearest of all test proteins; '
                    'chance_R1: 1/n; the length-matched columns restrict the candidates to proteins of similar length (the honest number: length alone identifies a protein); '
                    'length_only_R1: ranking by length alone:\n\n' + align.drop(columns='runs').round(3).to_string(index=False) + '\n\n')
        f.write('Per seed:\n\n' + res[~res.seed.str.startswith('mean')].drop(columns='p_holm').round(3).to_string(index=False) + '\n')
    print(open(os.path.join(a.out, 'comparison.md')).read())


if __name__ == '__main__':
    main()
