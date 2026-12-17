"""End-to-end force multi-modality study (one linear pipeline).

Data: exactly the proteins of the force table (every row of --table is a `system` of --tsv; labels are DPFunc's molecular-function
annotations), with no filtering. The table's own split column is ignored: the proteins are split group-aware 80/10/10 by the training
code, and every variant sees the same proteins and splits. Structures: local files, then AlphaFold DB.

Main test: sequence + structure + force with contrastive alignment AND the residual head together (cr_struct_force). Every other variant is an
ablation of it (remove contrastive, remove the residual head, remove force, remove structure, remove both).

Models (every one trained with the settings of config.yaml: the structure and force encoders are the small pooled ones, per-protein statistics read by an
MLP of a few thousand weights; the graph networks of the earlier studies are the `_graph` ablations)
  main        cr_struct_force   sequence + structure + force   contrastive (all 3 pairs) + residual head
  ablations   res_struct_force  sequence + structure + force   residual head only            (removes the contrastive term)
              cube_struct_force sequence + structure + force   three-way contrastive (loss.align=cube) + residual head   (replaces the 3 pair terms by one three-way term)
              cr_struct_force_w03 | _w01   the main test with loss.influence 0.3 | 0.1 on structure and force (res_struct_force is 0, the main test 1)
              con_struct_force  sequence + structure + force   contrastive (all 3 pairs), gated head, no residual head   (removes the residual head)
              cr_struct         sequence + structure           contrastive + residual         (removes force)
              cr_force          sequence + force               contrastive + residual         (removes structure)
              dis_struct_force  sequence + structure + force   residual head + distillation   (the sequence-only score is pulled towards the combined score of the same pass)
              cr_dis_struct_force  the main test plus distillation   (what distillation adds to the contrastive teaching)
              res_struct        sequence + structure           residual head only
              res_force         sequence + force               residual head only
              res_struct_force_graph | cr_struct_force_graph   the residual-only arm and the main test with 256-wide, 8-layer graph networks instead of the pooled encoders
  teaching    kd_struct_force   a sequence-only student trained on the labels and on the soft targets of cross-fitted sequence + structure + force models
                                (train.kd_folds=5: the residual-only recipe, trained 5 times on 4/5 of the training proteins, scores the other 1/5 with every input)
              kd_seq            its control: the same with sequence-only teachers; what structure and force teach is kd_struct_force minus kd_seq
  baselines   seq_only          sequence only                  (removes structure and force)
              seq_only_pooled   sequence only, the mean ESM-2 embedding read by a small MLP instead of the transformer (the student's capacity)
              struct_only       structure only                 trained alone on the labels, scored without the sequence (single-input baseline)
              force_only        force only                     the same for the force encoder
  controls    res_lc            sequence + length and amino-acid composition in place of force   (residual only): a force gain counts only if it beats this
              res_force_shuf    sequence + force with every protein's force rows in random order  (residual only)
  probes      probe_lc | probe_force | probe_esm | probe_esm_lc | probe_esm_force   logistic regressions on per-protein summaries (pooled_probe.py), written as extra arms
  optional    (--extra; compared by compare_arms.py when present)
              kd_cr_struct_force | kd_struct | kd_force   the distilled student taught by the main-test recipe, by sequence + structure, by sequence + force
              res_struct_force_oof | cr_struct_force_oof   the residual-only arm and the main test with the gains learned on cross-fitted teacher scores
                                                           (train.oof_folds=5: each teacher also trained on 4/5 of the training proteins to score the other 1/5)
              dis_struct | dis_force | dis_struct_force_oof   distillation with one teacher, and with the combined score built on cross-fitted teacher scores
              res_struct_force_selall   residual-only arm whose epoch is picked on every input (train.select_on=all), so the gains are validated
              res_struct_force_aa | struct_aa_only | force_aa_only   the encoders also see the amino-acid type (pooled: the composition; residual-only)
              cr_struct_force_shuf   the main test with the force rows shuffled
              res_force_stiffness | res_force_coupling | res_force_chi   sequence + one force channel group, residual only
"Contrastive" = phase J plus the alignment term in phase B (train.joint_epochs, loss.lambda_align of config.yaml): the inputs are aligned in one
embedding space, every pair of the inputs present (3 pairs for three inputs). "Residual" = model.head=residual: logit = E_seq + sum g_m E_m. "Distillation" = loss.lambda_distill: in the last training step the sequence-only score E_seq is also
pulled towards the combined score E_seq + sum g_m E_m of the same pass (held fixed), so the sequence path absorbs what the other inputs add.
In the other variants a teacher is first trained alone on the targets and then frozen (residual-only), or trained alone and then co-adapted in
phase J before it is frozen (contrastive). struct_only and force_only are runs of their own (train.solo): that first phase alone, with no
sequence training, no other input and no contrastive term, each trained and early-stopped like `seq_only` is.

Flow
  1. Train every variant for every seed (--seeds, default 0 1 2) on the same proteins and the same split (data.split_seed, independent
     of the training seed). With --folds K every protein is a test protein once (K grouped folds). Models are picked by their sequence-only validation score; the test proteins are never used for selection.
  2. Check that all variants and seeds share proteins and split; write the scoring table and the test proteins (any dropped protein is listed).
  3. Score every variant on every subset of its modalities as inference input (analyze_modalities.py): sequence, structure, force,
     sequence+structure, ... Fmax / AUPR, DPFunc-style protein-centric.
  4. Export the learned residual gains; fit the probes on each fold's training proteins (pooled_probe.py); compare the arms with a paired bootstrap on
     the same test proteins, main test first (compare_arms.py).

  python force_modality/run_study.py \
      --table force_modality/out/force_all.csv \
      --tsv normalized-features.tsv \
      --out runs/study
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys

import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
TARGET = 'go_terms'

# Settings shared by every variant (model sizes and training schedule are those of config.yaml). Nothing filters proteins: structures come from
# the local files and AlphaFold DB (any pLDDT, any coverage), and `forces.require=false` keeps proteins whose force array cannot be built
# (their force input is masked), so every variant sees all proteins of the table.
COMMON = [
    'structure.domains=false',
    'structure.sources=[file,alphafold]', 'structure.min_plddt=0', 'structure.min_coverage=0',
    'forces.require=false', 'forces.min_coverage=0',
    'train.teacher_dropout=0.5',
]
RESIDUAL = ['model.head=residual', 'loss.gain_l1=0.001']                       # every variant but the contrastive-only one adds the extra scores with the residual head
GATED = ['model.head=gated']                                                  # contrastive-only: the earlier head (a learned mix of the scores and an interaction layer)
# Contrastive variants keep phase J and the alignment term of config.yaml (run() checks that they are on); residual-only variants switch both
# off, so a teacher reaches the sequence path only through the task loss and the residual gains.
NO_CONTRASTIVE = ['train.joint_epochs=0', 'loss.lambda_align=0']
STRUCT = ['train.teachers=[struct]', 'structure.as_modality=true']
FORCE = ['train.teachers=[force]', 'structure.as_modality=false']              # coordinates still load: they are the force array's residue graph
BOTH = ['train.teachers=[struct,force]', 'structure.as_modality=true']
AA = ['struct_encoder.residue_type=true', 'force_encoder.residue_type=true']   # residual-only: the encoders then also see the sequence of the structure's chain
GRAPH = ['struct_encoder.kind=graph', 'struct_encoder.dim=256', 'force_encoder.kind=graph', 'force_encoder.dim=256']   # the 256-wide, 8-layer graph networks of the earlier studies
DISTILL = ['loss.lambda_distill=1.0']                                          # teaching by imitation: the sequence-only score is pulled towards the combined score (residual head)
LC = ['force_encoder.stats=[length,composition]']                              # the force input replaced by the chain's length and amino-acid composition (control)
KD = ['train.kd_folds=5']                                                      # distillation from privileged inputs: the recipe is the teacher, a sequence-only model the student

# name -> (structure flag of `mp.py train`, uses the force table, extra --set, contrastive)
VARIANTS = {
    'cr_struct_force':     ('on', True, BOTH, True),                           # MAIN TEST
    'res_struct_force':    ('on', True, BOTH, False),
    'cube_struct_force':   ('on', True, [*BOTH, 'loss.align=cube'], True),     # the main test with the three-way contrastive loss instead of three pair terms
    'cr_struct_force_w03': ('on', True, [*BOTH, 'loss.influence={struct: 0.3, force: 0.3}'], True),   # the main test with the teachers teaching at 0.3 / 0.1 of full strength;
    'cr_struct_force_w01': ('on', True, [*BOTH, 'loss.influence={struct: 0.1, force: 0.1}'], True),   # 0 is res_struct_force, 1 is the main test
    'con_struct_force':    ('on', True, BOTH, True),                           # contrastive without the residual head
    'dis_struct_force':    ('on', True, [*BOTH, *DISTILL], False),            # the residual arm plus distillation (no contrastive term)
    'cr_dis_struct_force': ('on', True, [*BOTH, *DISTILL], True),             # the main test plus distillation
    'cr_struct':           ('on', False, STRUCT, True),
    'cr_force':            ('on', True, FORCE, True),
    'res_struct':          ('on', False, STRUCT, False),
    'res_force':           ('on', True, FORCE, False),
    'seq_only':            ('off', False, ['train.teachers=[]'], False),
    'seq_only_pooled':     ('off', False, ['train.teachers=[]', 'seq_encoder.kind=pooled'], False),   # the sequence model with the mean embedding and a small MLP
    'kd_struct_force':     ('on', True, [*BOTH, *KD], False),                 # a sequence-only student taught by cross-fitted sequence + structure + force models
    'kd_seq':              ('off', False, ['train.teachers=[]', *KD], False),  # its control: the same with sequence-only teachers (distillation by itself)
    'struct_only':         ('on', False, [*STRUCT, 'train.solo=struct'], False),                # single-input baselines: the network trained alone, no sequence
    'force_only':          ('on', True, [*FORCE, 'train.solo=force'], False),
    'res_struct_force_graph': ('on', True, [*BOTH, *GRAPH], False),                 # the graph networks instead of the pooled encoders
    'cr_struct_force_graph': ('on', True, [*BOTH, *GRAPH], True),
    'res_lc':              ('on', True, [*FORCE, *LC], False),                       # control: sequence + length and composition where force would be
    'cr_struct_force_shuf': ('on', True, [*BOTH, 'forces.shuffle=residues'], True),      # control: the force rows of every protein are put in random order (the residue
    'res_force_shuf':      ('on', True, [*FORCE, 'forces.shuffle=residues'], False),     # correspondence is destroyed, the protein's force statistics are kept)
    # extensions (--variants): each changes one thing of a residual-only or main-test arm
    'kd_cr_struct_force':  ('on', True, [*BOTH, *KD], True),                  # the student taught by cross-fitted main-test models
    'kd_struct':           ('on', False, [*STRUCT, *KD], False),              # taught by sequence + structure, and by sequence + force
    'kd_force':            ('on', True, [*FORCE, *KD], False),
    'res_struct_force_oof': ('on', True, [*BOTH, 'train.oof_folds=5'], False),            # the gains are learned on cross-fitted teacher scores of the training proteins
    'cr_struct_force_oof': ('on', True, [*BOTH, 'train.oof_folds=5'], True),              # the same for the main test
    'dis_struct':          ('on', False, [*STRUCT, *DISTILL], False),            # distillation with one teacher
    'dis_force':           ('on', True, [*FORCE, *DISTILL], False),
    'dis_struct_force_oof': ('on', True, [*BOTH, *DISTILL, 'train.oof_folds=5'], False),   # distilling the combined score built on cross-fitted teacher scores
    'res_struct_force_selall': ('on', True, [*BOTH, 'train.select_on=all'], False),       # the epoch is picked on every input, so the gains are validated
    'res_struct_force_aa': ('on', True, [*BOTH, *AA], False),                             # both encoders also see the amino-acid type
    'struct_aa_only':      ('on', False, [*STRUCT, 'train.solo=struct', 'struct_encoder.residue_type=true'], False),
    'force_aa_only':       ('on', True, [*FORCE, 'train.solo=force', 'force_encoder.residue_type=true'], False),
    'res_force_stiffness': ('on', True, [*FORCE, 'forces.groups=[stiffness]'], False),
    'res_force_coupling':  ('on', True, [*FORCE, 'forces.groups=[coupling]'], False),
    'res_force_chi':       ('on', True, [*FORCE, 'forces.groups=[chi]'], False),
}

# Teacher sweep (--sweep): is a single-input network that scores at the frequency baseline too small, too large, or too briefly trained? Each variant
# is struct_only / force_only with another size and/or length: the pooled encoder at other widths (_p32 ... _p256) and the graph network at three sizes
# (_graph: 256 wide, 8 layers, the earlier default; _graph_small; _graph_tiny). The choice is made on the validation score only (teacher_sweep.py).
LONG = ['train.teacher_epochs=150', 'train.patience=30']
for _m, _enc in (('struct', 'struct_encoder'), ('force', 'force_encoder')):
    _sizes = {'': [], '_p32': [f'{_enc}.dim=32'], '_p128': [f'{_enc}.dim=128'], '_p256': [f'{_enc}.dim=256'],
              '_graph': [f'{_enc}.kind=graph', f'{_enc}.dim=256', f'{_enc}.layers=8'], '_graph_small': [f'{_enc}.kind=graph', f'{_enc}.dim=128', f'{_enc}.layers=4'],
              '_graph_tiny': [f'{_enc}.kind=graph', f'{_enc}.dim=64', f'{_enc}.layers=3']}
    for _size, _kv in _sizes.items():
        for _long in ('', '_long'):
            if _size or _long:
                VARIANTS[f'{_m}_only{_size}{_long}'] = (*VARIANTS[f'{_m}_only'][:2], [*VARIANTS[f'{_m}_only'][2], *_kv, *(LONG if _long else [])], False)
SWEEP = [n for n in VARIANTS if n.startswith(('struct_only_', 'force_only_'))]

MAIN = 'cr_struct_force'
CONTRASTIVE_ONLY = {'con_struct_force'}
ARMS = ['cr_struct_force', 'cube_struct_force', 'cr_struct_force_w03', 'cr_struct_force_w01', 'res_struct_force', 'dis_struct_force', 'cr_dis_struct_force', 'con_struct_force', 'cr_struct', 'cr_force', 'res_struct', 'res_force',
        'res_struct_force_graph', 'cr_struct_force_graph', 'res_lc', 'res_force_shuf', 'kd_struct_force', 'kd_seq', 'seq_only', 'seq_only_pooled', 'struct_only', 'force_only']
CONTROLS = ['cr_struct_force_shuf']                        # shuffled-force control of the main test: add it (--extra) when a force arm shows a gain
EXTENSIONS = ['kd_cr_struct_force', 'kd_struct', 'kd_force', 'res_struct_force_oof', 'cr_struct_force_oof', 'dis_struct', 'dis_force', 'dis_struct_force_oof', 'res_struct_force_selall', 'res_struct_force_aa', 'struct_aa_only', 'force_aa_only']   # optional, compared when present
DEFAULT_VARIANTS = ','.join(ARMS)


def check_contrastive_on(names, overrides):
    """The contrastive variants rely on the config defaults; stop if config.yaml (or --set) turned the term or phase J off, or they would silently
    be residual-only copies."""
    if not any(VARIANTS[n][3] for n in names):
        return
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
    for kv in overrides:
        key, _, val = kv.partition('=')
        if key in ('loss.lambda_align', 'train.joint_epochs'):
            sec, name = key.split('.')
            cfg[sec][name] = float(val)
    assert cfg['loss']['lambda_align'] > 0 and cfg['train']['joint_epochs'] > 0, \
        'contrastive variants need loss.lambda_align > 0 and train.joint_epochs > 0 (config.yaml defaults); drop them from --variants or turn them on'


def run(cmd, dry):
    print('$', shlex.join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True, help='benchmark table of the force proteins (make_force_benchmark.py); its split column is ignored')
    ap.add_argument('--tsv', required=True, help='normalized-features.tsv (force fingerprints)')
    ap.add_argument('--out', default='runs/study')
    ap.add_argument('--cache-dir', default='cache', help='embeddings, structures and force arrays; shared between studies so nothing is downloaded twice')
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--variants', default=DEFAULT_VARIANTS, help=f'comma-separated, from {list(VARIANTS)}; default: the main test and its ablations')
    ap.add_argument('--extra', default='', help=f'comma-separated variants added to --variants (controls and extensions, e.g. {",".join(CONTROLS[:1] + EXTENSIONS[:1])})')
    ap.add_argument('--sweep', action='store_true', help='train only the teacher sweep (single-input networks of other sizes and lengths), then read it with teacher_sweep.py')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help='training seeds; the split is fixed (data.split_seed) so every seed has the same test proteins')
    ap.add_argument('--folds', type=int, default=1, help='K > 1: K-fold cross-validation over groups (every protein is a test protein once); one study folder per fold, pooled by compare_arms.py')
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--skip-train', action='store_true', help='reuse trained variants that already exist')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    out, py, dry = os.path.abspath(a.out), sys.executable, a.dry_run
    names = list(dict.fromkeys(v for v in ((','.join(SWEEP) if a.sweep else a.variants) + ',' + a.extra).split(',') if v))
    unknown = [n for n in names if n not in VARIANTS]
    assert not unknown, f'unknown variants {unknown}; choose from {list(VARIANTS)}'
    os.makedirs(out, exist_ok=True)
    check_contrastive_on(names, a.set)
    fold_dirs = [out] if a.folds == 1 else [os.path.join(out, f'fold{k}') for k in range(a.folds)]
    for k, fd in enumerate(fold_dirs):
        study_fold(a, names, fd, [] if a.folds == 1 else [f'data.folds={a.folds}', f'data.fold={k}'], py, dry)
    if not a.sweep and {MAIN, 'seq_only'} <= set(names):
        run([py, 'force_modality/compare_arms.py', '--runs', *fold_dirs, '--seeds', *map(str, a.seeds), '--out', os.path.join(out, 'comparison'),
             '--min-count', str(a.min_count)], dry)
    if dry or a.sweep:
        return
    dest = os.path.join(ROOT, 'force_modality', 'out')                     # copies of the main tables
    os.makedirs(dest, exist_ok=True)
    for src in ('comparison/comparison.md', 'comparison/comparison.csv', 'comparison/arms_by_seed.csv', 'comparison/alignment.csv'):
        if os.path.exists(os.path.join(out, src)):
            shutil.copy2(os.path.join(out, src), os.path.join(dest, os.path.basename(src)))


def study_fold(a, names, out, fold_sets, py, dry):
    """Steps 1-3 for one split (the whole study when --folds is 1): train, check the shared split, score every input subset, export gains."""
    tsv = os.path.abspath(a.tsv)
    os.makedirs(out, exist_ok=True)
    sets = [f'data.min_label_count={a.min_count}', f'data.cache_dir={a.cache_dir}', *COMMON, *fold_sets, *a.set]
    table_in = os.path.join(out, 'table_input.csv')
    if not dry:
        pd.read_csv(a.table, dtype=str).fillna('').drop(columns='split', errors='ignore').to_csv(table_in, index=False)
    common = ['--csv', table_in, '--targets', f'{TARGET}:multilabel', '--mode', 'per_target']

    # 1. train every variant for every seed; the split does not depend on the seed
    for seed in a.seeds:
        for name in names:
            d = os.path.join(out, f'seed{seed}', name)
            if not (a.skip_train and os.path.exists(os.path.join(d, 'per_target', TARGET, 'results.json'))):
                structure, uses_force, extra, contrastive = VARIANTS[name]
                run([py, 'mp.py', 'train', *common, '--structure', structure, *(['--force-tsv', tsv] if uses_force else []), '--out', d,
                     '--set', *sets, f'train.seed={seed}', *(GATED if name in CONTRASTIVE_ONLY else RESIDUAL), *extra, *([] if contrastive else NO_CONTRASTIVE)], dry)
    if a.sweep:
        return

    # 2. one protein set and split for everything that follows: identical across variants and seeds
    table_used, eval_csv = os.path.join(out, 'table_used.csv'), os.path.join(out, 'eval_proteins.csv')
    if not dry:
        write_scoring_tables(out, a.seeds, names, table_in, table_used, eval_csv)

    # 3. score every variant on every subset of its modalities, per seed (validation and test proteins; the test proteins alone are compared)
    for seed in a.seeds:
        sd = os.path.join(out, f'seed{seed}')
        if not dry:
            shutil.copy2(table_used, sd), shutil.copy2(eval_csv, sd)
        run([py, 'force_modality/analyze_modalities.py', '--tsv', tsv, '--runs', sd, '--out', os.path.join(sd, 'inference'),
             '--cache-dir', a.cache_dir, '--min-count', str(a.min_count), '--variants', ','.join(names)], dry)

    # 4. residual gains (per seed)
    for seed in a.seeds:
        sd = os.path.join(out, f'seed{seed}')
        run([py, 'force_modality/export_gains.py', '--runs', sd, '--out', os.path.join(sd, 'gains'), '--variants', ','.join(names)], dry)

    # 5. the probes (logistic regressions on per-protein summaries) on this split: the floor the trained models are compared with, and the length + composition control
    run([py, 'force_modality/pooled_probe.py', '--study', out, '--tsv', tsv, '--cache-dir', a.cache_dir, '--min-count', str(a.min_count)], dry)


def write_scoring_tables(out, seeds, names, table_in, table_used, eval_csv):
    """Every variant of every seed must have trained and validated on the same proteins, or their scores are not comparable. The shared
    split (proteins.csv) becomes the scoring table (the proteins that were used, with their split) and the list of validation and test proteins to score."""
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
    table[table.split.isin(['valid', 'test'])].to_csv(eval_csv, index=False)
    print(f'[study] {len(table)} proteins used of {len(table) + len(dropped)} in the force table, shared by all {len(names)} variants and {len(seeds)} seeds: '
          f'{table.split.value_counts().to_dict()}; dropped: {dropped or "none"}', flush=True)


if __name__ == '__main__':
    main()
