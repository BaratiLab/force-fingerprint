"""End-to-end smoke test on the demo data (real proteins and structure files; its targets are only for exercising the code; no network, no mock data): every supported option is exercised by one of
two scenarios, plus a few cheap checks. Each model trains 1 epoch through the real command line.  Run:  python tests/smoke.py  (about 10 minutes)

  scenario A  "sequence at inference"   the DEFAULT configuration (naive structure graph network, no InterPro guide): frozen structure teacher -> sequence student, one model per target
                                        (chosen automatically because --mode is omitted), prediction on the sequence alone
  scenario B  "sequence + structure at  the other flags together: one joint model, a tabular feature group, per-residue array features
              inference"                (X, pair, prior, vec), a user `group` column; prediction run both on the sequence alone and
                                        with structures looked up and used (--structure on)
  plus        a force-modality run on real rows of the force table when it is present (same proteins as its sequence-only control, deploy path without the table),
              a pure sequence model (--structure off), the pLDDT filter on real AlphaFold / experimental files, and error handling"""
import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
DEMO = 'examples/demo_only_data'
CSV = DEMO + '/demo_only_curated_mf.csv'
# Small encoders keep the smoke fast; production defaults in config.yaml are larger.
SETS = ['train.epochs=1', 'train.warmup_epochs=1', 'train.n_boot=20', 'train.teacher_epochs=1',
        'train.joint_epochs=1', 'train.grad_checkpoint=false', 'structure.domains=false',
        'struct_encoder.dim=64', 'struct_encoder.layers=2', 'struct_encoder.heads=4',
        'force_encoder.dim=64', 'force_encoder.layers=2', 'force_encoder.heads=4',
        'train.teachers=[struct]']
OUT = tempfile.mkdtemp(prefix='mp_smoke_')
T3 = ['--targets', 'af_plddt', 'is_catalytic', 'go_terms']
T2 = ['--targets', 'is_catalytic', 'go_terms']


def mp(*args, stdin=None):
    return subprocess.run([sys.executable, 'mp.py', *args], cwd=ROOT, capture_output=True, text=True, stdin=stdin)


def train(name, flags, sets=(), csv=CSV, stdin=None):
    out = os.path.join(OUT, name)
    r = mp('train', '--csv', csv, *flags, '--set', *SETS, f'train.out_dir={out}', *sets, stdin=stdin)
    assert r.returncode == 0, f'{name} FAILED:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}'
    return out, r.stdout


def scores(out):
    """Test scores of a run (every per-target model for a per_target run), all finite."""
    files = glob.glob(os.path.join(out, 'results.json')) or sorted(glob.glob(os.path.join(out, 'per_target', '*', 'results.json')))
    got = {}
    for f in files:
        res = json.load(open(f))['results']['test']
        got.update({k: v['score'] for k, v in res.items() if not k.startswith('_')})
    assert got and all(np.isfinite(list(got.values()))), f'bad scores {got}'
    return got


def show(label, out):
    print(f'  ok  {label:<58} {{{", ".join(f"{k}: {v:.2f}" for k, v in scores(out).items())}}}', flush=True)


def predict(label, run_dir, csv, structure, expect):
    p = os.path.join(OUT, f'{label.split()[0]}_{len(os.listdir(OUT))}.csv')
    r = mp('predict', '--run', run_dir, '--csv', csv, '--out', p, *(['--structure', 'on'] if structure else []))
    assert r.returncode == 0 and expect in r.stdout, f'{label} FAILED:\n{r.stdout[-800:]}\n{r.stderr[-800:]}'
    used = pd.read_csv(p).structure_used
    assert (used != 'none (sequence-only)').any() == structure, f'{label}: structure_used = {used.value_counts().to_dict()}'
    print(f'  ok  {label:<58} {expect}', flush=True)


def extended_csv():
    """The demo table plus (a) a `group` column (gene prefix of the id) and (b) a column of per-residue array files built from the
    structure files themselves: X = B-factor, pair = exp(-CA distance/8) (proteins <= 200 residues), prior = B-factor scaled to [0,1],
    vec = [mean, std] of the B-factors; every 7th training protein has no file (that modality is then masked for it)."""
    from multipeptide.structure import load_chains
    df = pd.read_csv(os.path.join(ROOT, CSV))
    d = os.path.join(OUT, 'arrays')
    os.makedirs(d, exist_ok=True)
    files = []
    for r in df.itertuples():
        _, xyz, b = load_chains(os.path.join(ROOT, DEMO, r.structure_file))[r.chain_id]
        if r.split == 'train' and r.Index % 7 == 0:
            files.append('')
            continue
        arr = dict(X=b[:, None].astype(np.float32), prior=(b / max(float(b.max()), 1e-6)).astype(np.float32),
                   vec=np.array([b.mean(), b.std()], dtype=np.float32))
        if len(b) <= 200:
            arr['pair'] = np.exp(-np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) / 8).astype(np.float32)
        files.append(os.path.join(d, f'{r.protein_id}.npz'))
        np.savez(files[-1], **arr)
    df['bfac_file'] = files
    df['structure_file'] = [os.path.join(ROOT, DEMO, f) for f in df.structure_file]      # this table lives in a temp folder, so use absolute paths
    df['group'] = df.protein_id.str.split('_').str[0]
    df = df.drop(columns='interpro')                                                          # scenario B covers the no-domain path
    out = os.path.join(OUT, 'extended.csv')
    df.to_csv(out, index=False)
    return out


FORCE_TSV = os.environ.get('FORCE_TSV', os.path.join(ROOT, 'normalized-features.tsv'))      # the real force table (not part of the repository)
FORCE_TABLE = os.path.join(ROOT, 'force_modality', 'out', 'force_all.csv')


def force_subset():
    """Real force proteins for the end-to-end force test: rows of force_all.csv that have a local structure file, at most 60, no split column.
    -> csv path, or None when the force table / structures are not on this machine."""
    if not (os.path.exists(FORCE_TSV) and os.path.exists(FORCE_TABLE)):
        return None
    df = pd.read_csv(FORCE_TABLE, dtype=str).fillna('')
    df = df[(df.structure_file != '') & df.structure_file.map(os.path.exists)].head(60).drop(columns='split', errors='ignore')
    if len(df) < 30:
        return None
    path = os.path.join(OUT, 'force_subset.csv')
    df.to_csv(path, index=False)
    return path


def structure_confidence():
    """AlphaFold/ESMFold models below the pLDDT threshold are ignored; experimental structures are never filtered (offline, real files)."""
    from multipeptide.fetch import Resolver
    from multipeptide.structure import load_chains, predicted_by
    files = sorted(glob.glob(os.path.join(ROOT, DEMO, 'structures', '*.pdb')))
    af = next(f for f in files if predicted_by(f) == 'alphafold')
    exp = next(f for f in files if predicted_by(f) is None)
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
    cfg['data']['cache_dir'] = os.path.join(OUT, 'conf_cache')

    def resolve(path, min_plddt):
        cfg['structure']['min_plddt'] = min_plddt
        chain, (seq, _, _) = next(iter(load_chains(path).items()))
        return Resolver(cfg, ['/']).resolve(dict(structure_file=path, chain_id=chain), seq, 'k')
    hit, _ = resolve(af, 0)
    assert hit and hit['plddt'] is not None, 'AlphaFold file not recognised as a prediction'
    assert resolve(af, hit['plddt'] - 1)[0], 'structure above the threshold must be kept'
    bad, notes = resolve(af, hit['plddt'] + 1)
    assert bad is None and 'confidence too low' in ' '.join(notes), f'structure below the threshold must be ignored: {notes}'
    assert resolve(exp, 99.9)[0]['plddt'] is None, 'experimental structures must not be gated on B-factors'
    print(f"  ok  pLDDT filter: mean pLDDT {hit['plddt']:.1f} kept at {hit['plddt'] - 1:.1f}, ignored at {hit['plddt'] + 1:.1f}; experimental file never filtered", flush=True)


def force_alignment():
    """Force table -> structure residues: truncated tails and a mismatched residue are masked (NaN), NaN dihedrals become 0 + a flag."""
    from multipeptide import forces
    tsv = os.path.join(OUT, 'f.tsv')
    rows = ['system\tresname\tstiff_a_z\tchi1_stiffness_z']
    for i, (res, chi) in enumerate([('MET', 'nan'), ('ALA', '1.0'), ('GLY', '2.0'), ('SER', '3.0'), ('HSD', '4.0')]):
        rows.append(f'P\t{res}\t{i + 1}.0\t{chi}')
    open(tsv, 'w').write('\n'.join(rows) + '\n')
    data, names = forces.load(dict(tsv=tsv, suffix='_z', groups=None))
    assert names == ['stiff_a_z', 'chi1_stiffness_z', 'chi1_stiffness_missing'], names
    X, cov = forces.build_array(data['P'], 'MAGWHKK')        # structure: one residue differs (W vs S), two extra tail residues
    assert X.shape == (7, 3) and np.isnan(X[3]).all() and np.isnan(X[5:]).all(), 'unmatched/tail residues must be NaN (masked)'
    assert X[0, 1] == 0 and X[0, 2] == 1 and X[1, 2] == 0 and X[4, 0] == 5, 'NaN dihedral -> 0 + flag; HSD aligns to H'
    assert abs(cov - 4 / 7) < 1e-9, cov
    print('  ok  force table alignment: tails masked, NaN dihedral -> 0 + flag, HSD = H', flush=True)


def residual_head_init():
    """model.head=residual starts exactly at the sequence-only prediction, whatever the other modalities see."""
    import torch
    from multipeptide.model import MultiPeptide
    from multipeptide.targets import Target
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
    cfg['model']['head'] = 'residual'
    cfg['seq_encoder'].update(plm_dim=16, dim=32, layers=1, heads=2)
    cfg['struct_encoder'].update(dim=32, layers=1, heads=2)
    t = Target('t', 'binary')
    torch.manual_seed(0)
    model = MultiPeptide(cfg, [t]).eval()
    B, L = 3, 64
    xyz = torch.cumsum(torch.randn(B, L, 3), 1)
    batch = dict(mask=torch.ones(B, L, dtype=torch.bool), plm=torch.randn(B, L, 16), sxyz=xyz, smask=torch.ones(B, L, dtype=torch.bool),
                 has_struct=torch.ones(B, dtype=torch.bool), feat={}, has={})
    with torch.no_grad():
        out = model(batch)
        seq_only = model(batch, use=('seq',))
        for p in model.expert['struct'].parameters():
            torch.nn.init.normal_(p)                        # a loud structure expert must still not move the logits while its gain is 0
        loud = model(batch)
    assert torch.allclose(out['logits']['t'], out['expert']['seq']['t'], atol=1e-6), 'residual head must start at the sequence expert'
    with torch.no_grad():                                                           # a loud sequence expert must not reach a structure-only path
        model.expert['seq'][1].bias.fill_(5.0)
        alone = model(batch, use=('struct',))
        assert torch.allclose(alone['logits']['t'], alone['expert']['struct']['t'], atol=1e-6), 'sequence expert leaked into the structure-only path'
        model.expert['seq'][1].bias.zero_()
    assert torch.allclose(out['logits']['t'], seq_only['logits']['t'], atol=1e-6) and torch.allclose(loud['logits']['t'], out['logits']['t'], atol=1e-6)
    model.gate.data[:, model.mods.index('struct')] = 1.0   # per-logit gains (binary: shape [1,M])
    with torch.no_grad():
        moved = model(batch)
    assert not torch.allclose(moved['logits']['t'], out['logits']['t']), 'a non-zero gain must change the prediction'
    # the interaction MLP must not move residual logits (experts only)
    with torch.no_grad():
        for p in model.int_head.parameters():
            torch.nn.init.normal_(p, std=1.0)
        still = model(batch)
    assert torch.allclose(still['logits']['t'], moved['logits']['t'], atol=1e-5), 'residual must ignore int_head'
    print('  ok  residual head: logits == sequence expert at initialisation; a gain > 0 moves them; no int_head leak', flush=True)


def checkpoint_equivalence():
    """train.grad_checkpoint recomputes the graph layers in the backward pass: same loss and same gradients as without it."""
    import torch
    from multipeptide.model import MultiPeptide
    from multipeptide.targets import Target
    from multipeptide.losses import expert_loss
    t = Target('t', 'binary'); t.pos_weight = torch.ones(1)
    B, L = 3, 64
    torch.manual_seed(0)
    batch = dict(mask=torch.ones(B, L, dtype=torch.bool), plm=torch.randn(B, L, 16), sxyz=torch.cumsum(torch.randn(B, L, 3), 1) * 2,
                 smask=torch.ones(B, L, dtype=torch.bool), has_struct=torch.ones(B, dtype=torch.bool), feat={}, has={},
                 y=dict(t=torch.tensor([[1.], [0.], [1.]])), m=dict(t=torch.ones(B, dtype=torch.bool)))
    res = []
    for ck in (False, True):
        cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
        cfg['seq_encoder'].update(plm_dim=16, dim=32, layers=1, heads=2)
        cfg['struct_encoder'].update(dim=32, layers=3, heads=2)
        cfg['train']['grad_checkpoint'] = ck
        torch.manual_seed(1)
        model = MultiPeptide(cfg, [t]).eval()
        loss = expert_loss(model(batch, use=('struct',)), batch, [t], only=('struct',))
        loss.backward()
        res.append((loss.item(), torch.cat([p.grad.flatten() for p in model.enc['struct'].parameters() if p.grad is not None])))
    assert abs(res[0][0] - res[1][0]) < 1e-6 and torch.allclose(res[0][1], res[1][1], atol=1e-5), 'checkpointed gradients differ'
    print('  ok  grad_checkpoint: same loss and gradients as the plain pass', flush=True)


def joint_align_all_pairs():
    """align_loss includes every modality pair (including teacher–teacher); seq-in-teachers is never frozen."""
    import torch
    from multipeptide.losses import align_loss
    from multipeptide.pipeline import teacher_modules, pick_teachers
    from multipeptide.model import MultiPeptide
    from multipeptide.targets import Target
    B = 4
    z = {k: torch.nn.functional.normalize(torch.randn(B, 8), dim=-1) for k in ('seq', 'struct', 'force')}
    avail = {k: torch.ones(B, dtype=torch.bool) for k in z}
    out = dict(z=z, avail=avail, scale=torch.tensor(10.0))
    groups = torch.arange(B)
    a = align_loss(out, groups)
    assert torch.isfinite(a) and a.item() > 0, a.item()
    out2 = dict(out, z={k: out['z'][k] for k in ('seq', 'struct')})                  # dropping force must change the mean: its pairs count
    assert abs(align_loss(out2, groups).item() - a.item()) > 1e-6, 'every modality pair must contribute'
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
    cfg['seq_encoder'].update(plm_dim=16, dim=32, layers=1, heads=2)
    cfg['struct_encoder'].update(dim=32, layers=1, heads=2)
    cfg['force_encoder'] = dict(dim=32, layers=1, heads=2)
    cfg['train']['teachers'] = ['seq', 'struct', 'force']
    cfg['features'] = [dict(name='force', file_column='__force_file')]
    fstates = [dict(name='force', kind='array', dim=3, has_pair=False, vec_dim=0)]
    model = MultiPeptide(cfg, [Target('t', 'binary')], fstates=fstates)
    teachers = pick_teachers(cfg, model)
    assert teachers == ['seq', 'struct', 'force'], teachers
    cfg['train']['teachers'] = ['force']                                            # a teacher the run does not have is an error, not a silent skip
    no_force = MultiPeptide(cfg, [Target('t', 'binary')])
    try:
        pick_teachers(cfg, no_force)
        raise SystemExit('pick_teachers must reject a teacher the run does not have')
    except AssertionError:
        pass
    cfg['train']['teachers'] = ['struct']
    cfg['structure']['as_modality'] = False
    assert pick_teachers(cfg, MultiPeptide(cfg, [Target('t', 'binary')])) == [], 'struct teacher without a structure encoder = no teacher'
    cfg['structure']['as_modality'] = True
    cfg['train']['teachers'] = ['seq', 'struct', 'force']
    # Seq modules must remain trainable after a freeze of non-seq teachers
    for p in (p for m in teacher_modules(model, 'struct') for p in m.parameters()):
        p.requires_grad_(False)
    assert all(p.requires_grad for p in teacher_modules(model, 'seq')[0].parameters()), 'seq must stay trainable'
    print('  ok  joint align: all pairs contribute; seq teacher stays trainable', flush=True)


def force_table_rows():
    """Every protein of force_all.csv is a system of the real force table, and nothing else was added."""
    if not (os.path.exists(FORCE_TSV) and os.path.exists(FORCE_TABLE)):
        print('  skip force_all.csv check (force table not on this machine; set FORCE_TSV)', flush=True)
        return
    systems = set(pd.read_csv(FORCE_TSV, sep='\t', usecols=['system'], dtype=str).system)
    df = pd.read_csv(FORCE_TABLE, dtype=str).fillna('')
    assert set(df.protein_id) == systems and df.protein_id.is_unique, 'force_all.csv must hold exactly the systems of the force table'
    assert (df.go_terms != '').all(), 'every protein needs DPFunc labels'
    print(f'  ok  force_all.csv: {len(df)} proteins, exactly the systems of the force table', flush=True)


if __name__ == '__main__':
    print('offline checks')
    checkpoint_equivalence()
    force_alignment()
    residual_head_init()
    joint_align_all_pairs()
    force_table_rows()
    r = mp('inspect', '--csv', CSV, '--features', 'plddt=af_plddt')
    assert r.returncode == 0 and 'af_plddt' not in r.stdout.split('=>')[-1] and 'is_catalytic' in r.stdout, r.stdout[-800:]
    print('  ok  inspect: an input feature column is removed from the targets')
    structure_confidence()
    r = mp('train', '--csv', CSV, '--mode', 'joint', *T2, '--set', 'train.epoch=1')
    assert r.returncode != 0 and "unknown setting 'train.epoch'" in r.stdout + r.stderr, r.stdout + r.stderr
    print('  ok  a mistyped setting fails loudly instead of being ignored')

    print('scenario A: sequence at inference (default configuration)')
    a, out = train('A_default', T3, stdin=subprocess.DEVNULL)               # no --mode, no terminal -> recommended per_target; structure on -> staged
    assert 'using the recommended per_target' in out and os.path.isdir(os.path.join(a, 'per_target')), out[-800:]
    assert '[domain] InterPro guide off' in out or 'naive structure GNN' in out, 'structure.domains=false by default → naive GNN'
    assert 'the projection head stays trainable' in out or 'frozen after joint phase' in out
    assert 'teacher weights identical after phase B (frozen)' in out, 'teacher must freeze its encoder/expert and keep a trainable projection'
    assert '[joint]' in out, 'Phase J joint alignment must run when joint_epochs>0'
    show('A  default: staged, --mode omitted -> per_target', a)
    predict('A  predict, default', a, CSV, False, 'sequence-only')

    print('scenario B: sequence + structure at inference (every extra input)')
    ext = extended_csv()
    b, out = train('B_staged_joint', [*T2, '--mode', 'joint', '--features', 'plddt=af_plddt', '--feature-files', 'bfac=bfac_file'], csv=ext)
    assert 'InterPro guide on' not in out, 'no interpro column -> no domain guide'
    show('B  joint, tabular + array features, group column', b)
    predict('B  predict, sequence only', b, ext, False, 'sequence-only')
    predict('B  predict, --structure on', b, ext, True, 'sequence + structure')

    print('seq + struct teachers')
    tj, out = train('A_seq_struct_teachers', T2, sets=['train.teachers=[seq,struct]', 'model.head=residual'], stdin=subprocess.DEVNULL)
    assert "freeze=['struct']" in out and 'kept trainable (deploy path)' in out, out[-1200:]
    show('A  teachers=[seq,struct] (seq stays trainable, struct frozen)', tj)

    print('residual head')
    rr, out = train('A_residual', T2, sets=['model.head=residual', 'loss.gain_l1=0.001'], stdin=subprocess.DEVNULL)
    show('A  default + model.head=residual (+ L1 on the gains)', rr)
    predict('A  predict, residual head', rr, CSV, False, 'sequence-only')

    sub = force_subset()
    if sub is None:
        print('force modality: skipped (needs the real force table and its local structures; set FORCE_TSV)', flush=True)
    else:
        print('force modality (real force rows)')
        link = os.path.join(OUT, 'force_link.tsv')                           # a link, so the real table is never moved
        os.symlink(os.path.abspath(FORCE_TSV), link)
        fargs = ['--targets', 'go_terms', '--structure', 'on', '--force-tsv', link]
        fsets = ['data.min_label_count=3', 'model.head=residual', 'structure.as_modality=false']
        fo, out = train('F_force', fargs, sets=[*fsets, 'train.teachers=[force]'], csv=sub, stdin=subprocess.DEVNULL)
        assert '[forces]' in out and "freeze=['force']" in out, out[-1500:]
        fs, _ = train('F_seq', fargs, sets=[*fsets, 'train.teachers=[]', 'forces.modality=false'], csv=sub, stdin=subprocess.DEVNULL)
        pa, pb = (pd.read_csv(os.path.join(d, 'proteins.csv')) for d in (fo, fs))
        assert pa.equals(pb) and len(pa) >= 30, 'force and sequence arms must train on the same proteins'
        assert set(pa.id) <= set(pd.read_csv(sub).protein_id), 'only proteins of the force table are used'
        show('F  sequence + force teacher (residual head)', fo)
        os.remove(link)                                                     # the deployed sequence path must not need the force table
        predict('F  predict, sequence only, no force table present', fo, sub, False, 'sequence-only')
        r = mp('predict', '--run', fo, '--csv', sub, '--out', os.path.join(OUT, 'F_force_pred.csv'), '--structure', 'on', '--force-tsv', FORCE_TSV)
        assert r.returncode == 0 and '[forces]' in r.stdout, r.stdout[-800:] + r.stderr[-800:]
        print('  ok  F  predict, sequence + structure + force arrays from --force-tsv', flush=True)

    print('pure sequence model')
    s, out = train('seq_only', [*T2, '--mode', 'joint', '--structure', 'off'])
    assert '[domain]' not in out, 'domains guide the structure readout, so they are ignored without structure'
    assert '[joint]' not in out, 'a run without a teacher has no joint phase'
    show('--structure off (no structure lookup, no graph network)', s)
    print('ALL SMOKE CHECKS PASSED  (outputs in %s)' % OUT)
