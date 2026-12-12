"""Does the force fingerprint help, and is it better as a teacher or as an input?  Same proteins, same split, same settings; one change.

  python force_modality/run_force.py --table force_modality/out/reduced_resplit_force.csv --tsv normalized-features.tsv --out runs/force

Variants (all on exactly the proteins that have force data; forces.require=true):
  seq_only        sequence model alone (no structure, no forces)  (the plain baseline)
  struct          sequence + structure teacher                   (reference: forces only choose the proteins, forces.modality=false)
  force_student   + forces as an input modality                  (teachers=[struct]; forces are needed at prediction time)
  force_teacher   + forces as a second teacher, like structure   (teachers=[struct,force]; the deployed model needs the sequence only)
  *_res           the same two with model.head=residual          (sequence expert is the base, other modalities are added with gains that start at 0)
Each is trained, then predicted on the test proteins with sequence only; the force_* variants are also predicted with structure + forces
at inference. benchmark/score.py scores everything. --dry-run prints the commands.  Extra overrides after --set."""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
TARGET = 'go_terms'
VARIANTS = {'seq_only': ['train.teachers=[struct]'],        # plain sequence model: no structure, no forces (trained with --structure off)
            'struct': ['forces.modality=false', 'train.teachers=[struct]'],
            'force_student': ['train.teachers=[struct]'],
            'force_teacher': ['train.teachers=[struct,force]'],
            'force_student_res': ['train.teachers=[struct]', 'model.head=residual'],        # residual head: logit = E_seq + g * E_other, g starts at 0
            'force_teacher_res': ['train.teachers=[struct,force]', 'model.head=residual']}


def run(cmd, dry):
    print('$', ' '.join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True)
    ap.add_argument('--tsv', required=True, help='normalized-features.tsv')
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-count', type=int, default=10)
    ap.add_argument('--variants', default='struct,force_student,force_teacher', help='comma list of: ' + ', '.join(VARIANTS))
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    out, py = os.path.abspath(a.out), sys.executable
    os.makedirs(out, exist_ok=True)
    sets = [f'data.min_label_count={a.min_count}', *a.set]
    common = ['--csv', os.path.abspath(a.table), '--targets', f'{TARGET}:multilabel', '--mode', 'per_target', '--force-tsv', os.path.abspath(a.tsv)]
    preds = {}
    for name in [v for v in a.variants.split(',') if v]:
        d = os.path.join(out, name)
        plain = name == 'seq_only'
        flags = [x for i, x in enumerate(common) if not (plain and (x == '--force-tsv' or common[i - 1] == '--force-tsv'))]
        if not (os.path.isdir(d) and os.listdir(d)):
            run([py, 'mp.py', 'train', *flags, '--structure', 'off' if plain else 'on', '--out', d, '--set', *sets, *VARIANTS[name]], a.dry_run)
        for mode, label in (('off', 'sequence only'), ('on', 'structure + forces at inference')):
            if mode == 'on' and name in ('struct', 'seq_only'):
                continue
            stem = os.path.join(out, f'pred_{name}_{mode}')
            preds[f'{name} ({label})'] = f'{stem}_{TARGET}_probs.npz'
            if not os.path.exists(preds[f'{name} ({label})']):
                run([py, 'mp.py', 'predict', '--run', d, '--csv', test_csv_for(a, out, a.dry_run), '--structure', mode, '--out', stem + '.csv',
                     '--set', *sets, *VARIANTS[name]], a.dry_run)
    cmd = [py, 'benchmark/score.py', '--table', os.path.join(out, 'table_used.csv'), '--min-count', str(a.min_count), '--out', os.path.join(out, 'scores')]
    for k, v in preds.items():
        cmd += ['--pred', f'{k}={v}']
    run(cmd, a.dry_run)


def test_csv_for(a, out, dry):
    """the test proteins of the table (every prediction row is scored, so hand over only the test rows)."""
    import pandas as pd
    p = os.path.join(out, 'test_proteins.csv')
    if not dry and not os.path.exists(p):
        df = pd.read_csv(a.table, dtype=str).fillna('')
        df[df.split == 'test'].to_csv(p, index=False)
        df.to_csv(os.path.join(out, 'table_used.csv'), index=False)
    return p


if __name__ == '__main__':
    main()
