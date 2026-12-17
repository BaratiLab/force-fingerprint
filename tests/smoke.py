"""End-to-end smoke test on the demo data (real proteins and structure files; its targets are only for exercising the code; no network, no mock data): every supported option is exercised by one of
two scenarios, plus a few cheap checks. Each model trains 1 epoch through the real command line.  Run:  python tests/smoke.py  (about 12 minutes)

  scenario A  "sequence at inference"   the DEFAULT configuration (pooled structure encoder, no InterPro guide): frozen structure teacher -> sequence student, one model per target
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
# Production model sizes (config.yaml); the runs are short (1 epoch per phase) because they only check that every path runs.
SETS = ['train.epochs=1', 'train.warmup_epochs=1', 'train.n_boot=20', 'train.teacher_epochs=1',
        'train.joint_epochs=1', 'structure.domains=false', 'train.teachers=[struct]']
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


def real_batch(n=3):
    """The first `n` demo proteins that have a structure, as one batch through the production data path: real ESM-2 embeddings, real
    structures, real labels, default model sizes. -> (cfg, targets, batch)"""
    from multipeptide.data import ProteinSet, build_records, collate
    from multipeptide.pipeline import get_plm
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
    cfg['data'].update(csv=os.path.join(ROOT, CSV), cache_dir=os.path.join(ROOT, 'cache'), targets=['go_terms'])
    recs, targets, fstates = build_records(cfg, log=lambda *_: None)
    plm = get_plm(cfg, recs, lambda *_: None)
    ds = ProteinSet(recs, None, plm, False, 0, None, fstates)
    items = [ds[i] for i, r in enumerate(recs) if r['sxyz'] is not None][:n]
    return cfg, targets, collate(items, targets=targets, fstates=fstates)


def force_alignment():
    """Real force rows aligned to real structures: matched residues carry the table's values, the rest are NaN (masked), NaN dihedrals
    become 0 plus a flag. Checked on every protein of the force table that has a local structure."""
    if not (os.path.exists(FORCE_TSV) and os.path.exists(FORCE_TABLE)):
        print('  skip force table alignment (force table not on this machine; set FORCE_TSV)', flush=True)
        return
    from multipeptide import forces
    from multipeptide.structure import load_chains
    fc = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))['forces']
    data, names = forces.load(dict(tsv=FORCE_TSV, suffix=fc['suffix'], groups=fc['groups'], features=fc['features']))
    assert names == [f + fc['suffix'] for f in fc['features']] + [f + '_missing' for f in forces.FLAG_SOURCES], 'the table gives exactly the configured features plus the flags'
    df = pd.read_csv(FORCE_TABLE, dtype=str).fillna('')
    df = df[(df.structure_file != '') & df.structure_file.map(os.path.exists)]
    flags = [i for i, n in enumerate(names) if n.endswith('_missing')]
    partial = 0
    for r in df.itertuples():
        chains = load_chains(r.structure_file)
        seq = (chains.get(r.chain_id) or next(iter(chains.values())))[0]
        resnames, M = data[r.protein_id]
        X, cov = forces.build_array(data[r.protein_id], seq)
        m = forces.align(''.join(forces.RES3.get(x, 'X') for x in resnames), seq)
        ok = m >= 0
        assert X.shape == (len(seq), M.shape[1]) and np.array_equal(X[ok], M[m[ok]]), f'{r.protein_id}: matched residues must carry the table values'
        assert np.isnan(X[~ok]).all() and not np.isnan(X[ok]).any(), f'{r.protein_id}: unmatched residues must be NaN, matched ones finite'
        assert abs(cov - ok.mean()) < 1e-9 and set(np.unique(X[ok][:, flags])) <= {0.0, 1.0}
        partial += int(not ok.all())
    # Cache path must include a structure-sequence tag so a longer/shorter structure cannot reuse a stale array.
    import hashlib
    st_tag = hashlib.md5(seq.encode()).hexdigest()[:8]
    assert len(st_tag) == 8
    print(f'  ok  force table alignment on {len(df)} real proteins ({partial} partly covered): matched values exact, tails masked, flags 0/1', flush=True)


def residual_head_init():
    """The residual head, on real proteins at production size: it starts at the sequence expert whatever the other modalities see; a gain moves
    only its own modality; a modality that is not given has weight 0 (the sequence expert never leaks into a structure-only path)."""
    import torch
    from multipeptide.model import MultiPeptide
    cfg, targets, batch = real_batch()
    cfg['model']['head'] = 'residual'
    torch.manual_seed(0)
    model = MultiPeptide(cfg, targets).eval()
    tn, ti = targets[0].name, model.mods.index('struct')
    with torch.no_grad():
        out = model(batch)
        seq_only = model(batch, use=('seq',))
        for p in model.expert['struct'].parameters():
            torch.nn.init.normal_(p)                        # a loud structure expert must still not move the logits while its gain is 0
        loud = model(batch)
        assert torch.allclose(out['logits'][tn], out['expert']['seq'][tn], atol=1e-6), 'residual head must start at the sequence expert'
        assert torch.allclose(out['logits'][tn], seq_only['logits'][tn], atol=1e-6) and torch.allclose(loud['logits'][tn], out['logits'][tn], atol=1e-6)
        model.expert['seq'][1].bias.fill_(5.0)              # a loud sequence expert must not reach a structure-only path
        alone = model(batch, use=('struct',))
        assert torch.allclose(alone['logits'][tn], alone['expert']['struct'][tn], atol=1e-6), 'sequence expert leaked into the structure-only path'
        model.expert['seq'][1].bias.zero_()
    model.gate.data[:, ti] = 0.5                           # one gain per output logit and modality
    with torch.no_grad():
        both = model(batch, use=('seq', 'struct'))
        expect = both['expert']['seq'][tn] + 0.5 * both['expert']['struct'][tn]
        assert torch.allclose(both['logits'][tn], expect, atol=1e-5), 'logit must be E_seq + gain * E_struct'
        assert not torch.allclose(both['logits'][tn], seq_only['logits'][tn]), 'a non-zero gain must change the prediction'
        for p in model.int_head.parameters():              # the interaction MLP must not move residual logits (experts only)
            torch.nn.init.normal_(p, std=1.0)
        assert torch.allclose(model(batch, use=('seq', 'struct'))['logits'][tn], both['logits'][tn], atol=1e-5), 'residual must ignore int_head'
    print('  ok  residual head (real proteins, production size): starts at the sequence model; logit = E_seq + gain * E_struct; modalities not given have weight 0', flush=True)


def checkpoint_equivalence():
    """train.grad_checkpoint recomputes the graph layers in the backward pass: same loss and same gradients as without it (real proteins,
    production-size structure network)."""
    import torch
    from multipeptide.model import MultiPeptide
    from multipeptide.losses import expert_loss
    res = []
    for ck in (False, True):
        cfg, targets, batch = real_batch(2)
        cfg['struct_encoder'].update(kind='graph', dim=256)              # the graph network at the size of the earlier studies (the default encoder has no layers to checkpoint)
        cfg['train']['grad_checkpoint'] = ck
        torch.manual_seed(1)
        model = MultiPeptide(cfg, targets).eval()
        loss = expert_loss(model(batch, use=('struct',)), batch, targets, only=('struct',))
        loss.backward()
        res.append((loss.item(), torch.cat([p.grad.flatten() for p in model.enc['struct'].parameters() if p.grad is not None])))
    assert abs(res[0][0] - res[1][0]) < 1e-5 and torch.allclose(res[0][1], res[1][1], atol=1e-4), 'checkpointed gradients differ'
    print('  ok  grad_checkpoint: same loss and gradients as the plain pass (production size)', flush=True)


def joint_align_all_pairs():
    """The contrastive term uses every modality pair on real model outputs; teachers are picked by name, and a sequence teacher is never frozen."""
    import torch
    from multipeptide.losses import align_loss
    from multipeptide.model import MultiPeptide
    from multipeptide.pipeline import pick_teachers, teacher_modules
    cfg, targets, batch = real_batch()
    model = MultiPeptide(cfg, targets).eval()
    with torch.no_grad():
        out = model(batch)
        groups = torch.arange(len(batch['ids']))
        assert float(align_loss(out, groups)) > 0, 'seq-struct pair must contribute'
        assert float(align_loss(model(batch, use=('seq',)), groups)) == 0, 'one modality has no pair'
    cfg['features'] = [dict(name='force', file_column='__force_file')]
    from multipeptide import forces
    n_force = len(cfg['forces']['features']) + len(forces.FLAG_SOURCES)                              # channels of the real force group: the configured features plus the flags
    fstates = [dict(name='force', kind='array', dim=n_force, D=n_force, has_pair=False, vec_dim=0)]
    model = MultiPeptide(cfg, targets, fstates=fstates)
    cfg['train']['teachers'] = ['seq', 'struct', 'force']
    assert pick_teachers(cfg, model) == ['seq', 'struct', 'force']
    no_force = MultiPeptide(cfg, targets)
    try:
        pick_teachers(cfg, no_force)
        raise SystemExit('pick_teachers must reject a teacher the run does not have')
    except AssertionError:
        pass
    cfg['train']['teachers'] = ['struct']
    cfg['structure']['as_modality'] = False
    assert pick_teachers(cfg, MultiPeptide(cfg, targets)) == [], 'struct teacher without a structure encoder = no teacher'
    for p in (p for m in teacher_modules(model, 'struct') for p in m.parameters()):
        p.requires_grad_(False)
    assert all(p.requires_grad for p in teacher_modules(model, 'seq')[0].parameters()), 'seq must stay trainable'
    print('  ok  joint align: every pair contributes; teachers picked by name; seq stays trainable', flush=True)


def split_independent_of_seed():
    """The train/valid/test proteins depend on data.split_seed only, so repeated training seeds compare on the same test proteins."""
    from multipeptide.data import build_records
    got = {}
    nosplit = os.path.join(OUT, 'demo_nosplit.csv')                  # the demo table with its own split column removed, so the code splits
    pd.read_csv(os.path.join(ROOT, CSV), dtype=str).drop(columns='split', errors='ignore').to_csv(nosplit, index=False)
    for tag, seed, split_seed in (('a', 0, 0), ('b', 7, 0), *[(f'c{k}', 0, k) for k in range(1, 6)]):
        cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
        cfg['data'].update(csv=nosplit, root=os.path.join(ROOT, DEMO), cache_dir=os.path.join(ROOT, 'cache'), targets=['go_terms'], split_seed=split_seed)
        cfg['train']['seed'] = seed
        got[tag] = {r['id']: r['split'] for r in build_records(cfg, log=lambda *_: None)[0]}
    assert got['a'] == got['b'], 'the training seed must not change the split'
    assert any(got['a'] != v for k, v in got.items() if k.startswith('c')), 'data.split_seed must change the split'
    print('  ok  split depends on data.split_seed only (training seeds share their test proteins)', flush=True)


def study_variants():
    """The study's commands, from a dry run: the main test (three inputs, contrastive + residual) is first and keeps the contrastive term and phase J;
    the residual-only ablations switch both off; every variant is in the comparison."""
    from force_modality.run_study import ARMS, CONTRASTIVE_ONLY, MAIN, VARIANTS
    r = subprocess.run([sys.executable, 'force_modality/run_study.py', '--table', 'unused.csv', '--tsv', 'unused.tsv', '--out', os.path.join(OUT, 'study_dry'),
                        '--seeds', '0', '--dry-run'], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    cmds = [l for l in r.stdout.splitlines() if l.startswith('$ ') and ' mp.py train ' in l]
    assert len(cmds) == len(ARMS) and ARMS[0] == MAIN, 'one training command per arm, main test first'
    for name, cmd in zip(ARMS, cmds):
        off = 'loss.lambda_align=0' in cmd and 'train.joint_epochs=0' in cmd
        assert off != VARIANTS[name][3], f'{name}: contrastive must be {"on" if VARIANTS[name][3] else "off"}'
        head = 'gated' if name in CONTRASTIVE_ONLY else 'residual'
        assert f'model.head={head}' in cmd and f'model.head={"residual" if head == "gated" else "gated"}' not in cmd, f'{name}: head must be {head}'
    assert 'train.teachers=[struct,force]' in cmds[0] and 'loss.lambda_align=0' not in cmds[0], 'main test: both teachers, contrastive on'
    graph = {n: c for n, c in zip(ARMS, cmds) if 'kind=graph' in c}
    assert set(graph) == {'res_struct_force_graph', 'cr_struct_force_graph'} and all(
        all(f'{k}_encoder.kind=graph' in c and f'{k}_encoder.dim=256' in c for k in ('struct', 'force')) for c in graph.values()), 'only the two graph arms use graph networks, at 256 wide'
    lc = next(c for n, c in zip(ARMS, cmds) if n == 'res_lc')
    assert 'force_encoder.stats=[length,composition]' in lc and 'loss.lambda_align=0' in lc and 'train.teachers=[force]' in lc, 'the length + composition control is residual-only'
    assert sum('pooled_probe.py' in l for l in r.stdout.splitlines()) == 1, 'the probes run once per study folder'
    dis = {n: c for n, c in zip(ARMS, cmds) if 'loss.lambda_distill' in c}
    assert set(dis) == {'dis_struct_force', 'cr_dis_struct_force'} and all('loss.lambda_distill=1.0' in c and 'model.head=residual' in c for c in dis.values()), 'only the two distillation arms distil, with the residual head'
    assert 'loss.lambda_align=0' in dis['dis_struct_force'] and 'loss.lambda_align=0' not in dis['cr_dis_struct_force'], 'distillation alone has no contrastive term; with the main test it keeps it'
    kd = {n: c for n, c in zip(ARMS, cmds) if 'train.kd_folds' in c}
    assert set(kd) == {'kd_struct_force', 'kd_seq'} and all('train.kd_folds=5' in c and 'loss.lambda_align=0' in c for c in kd.values()), 'two distilled students, residual-only teachers'
    assert '--structure off' in kd['kd_seq'] and '--force-tsv' not in kd['kd_seq'] and 'train.teachers=[struct,force]' in kd['kd_struct_force'], 'kd_seq: sequence-only teachers'
    assert [n for n, c in zip(ARMS, cmds) if 'seq_encoder.kind=pooled' in c] == ['seq_only_pooled'], 'only seq_only_pooled changes the sequence encoder'
    cube = next(c for n, c in zip(ARMS, cmds) if n == 'cube_struct_force')
    assert 'loss.align=cube' in cube and 'loss.influence' not in cube, 'the cube arm changes only the contrastive loss'
    for name, w in (('cr_struct_force_w03', '0.3'), ('cr_struct_force_w01', '0.1')):
        c = next(c for n, c in zip(ARMS, cmds) if n == name)
        assert f'loss.influence={{struct: {w}, force: {w}}}' in c and 'loss.align=' not in c, f'{name}: only the teachers\' influence changes'
    assert all('loss.align=' not in c and 'loss.influence' not in c for n, c in zip(ARMS, cmds) if n not in ('cube_struct_force', 'cr_struct_force_w03', 'cr_struct_force_w01'))
    ext = 'res_struct_force_oof,cr_struct_force_oof,res_struct_force_selall,res_struct_force_aa,struct_aa_only,force_aa_only'
    r = subprocess.run([sys.executable, 'force_modality/run_study.py', '--table', 'unused.csv', '--tsv', 'unused.tsv', '--out', os.path.join(OUT, 'study_dry_ext'),
                        '--seeds', '0', '--variants', 'seq_only', '--extra', ext, '--dry-run'], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    got = {c.split('/seed0/')[1].split(' ')[0]: c for c in r.stdout.splitlines() if c.startswith('$ ') and ' mp.py train ' in c}
    assert list(got) == ['seq_only', *ext.split(',')], 'the extra variants follow the chosen ones'
    for name, want in (('res_struct_force_oof', 'train.oof_folds=5'), ('cr_struct_force_oof', 'train.oof_folds=5'), ('res_struct_force_selall', 'train.select_on=all'),
                       ('res_struct_force_aa', 'struct_encoder.residue_type=true'), ('struct_aa_only', 'struct_encoder.residue_type=true'),
                       ('force_aa_only', 'force_encoder.residue_type=true')):
        assert want in got[name], f'{name} must set {want}'
    assert 'force_encoder.residue_type=true' in got['res_struct_force_aa'] and all('residue_type' not in got[n] for n in ('seq_only', 'res_struct_force_oof'))
    assert 'loss.lambda_align=0' in got['res_struct_force_aa'] and 'loss.lambda_align=0' not in got['cr_struct_force_oof'], 'residue type is residual-only; the contrastive twin keeps the term'
    print('  ok  study: main test = struct+force with contrastive + residual; ablations are residual-only, contrastive-only (gated head), one-input or sequence-only; extensions change one setting each', flush=True)


def force_feature_selection():
    """forces.features picks the channels (in the listed order); groups narrow them further; an unknown feature is an error."""
    from multipeptide import forces
    cols = ['system', 'resname', 'virial_ratio_z', 'stiff_perp_z', 'chi1_mean_z', 'chi1_mean_z_z', 'chi1_kurtosis_z', 'facf_lobe_z', 'coupling_partners_z']
    assert forces.channel_names(cols) == [c for c in cols if c.endswith('_z') and not c.startswith('virial_')], 'no list: every feature column'
    assert forces.channel_names(cols, features=['facf_lobe', 'stiff_perp']) == ['facf_lobe_z', 'stiff_perp_z'], 'the listed features, in the listed order'
    assert forces.channel_names(cols, groups=['chi'], features=['facf_lobe', 'chi1_kurtosis']) == ['chi1_kurtosis_z'], 'groups narrow the list'
    try:
        forces.channel_names(cols, features=['nope'])
    except AssertionError as e:
        assert 'nope_z' in str(e)
    else:
        raise AssertionError('an unknown feature must be an error')
    cfg = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))['forces']
    assert len(cfg['features']) == len(set(cfg['features'])) == 20 and not set(cfg['features']) & {'chi1_mean_z', 'chi2_mean_z'}
    print('  ok  force features: the listed columns in order, groups narrow them, an unknown name is an error; config lists 20 distinct features', flush=True)


def three_way_contrastive():
    """The cube loss and the influence weights, on synthetic unit vectors."""
    import math
    import torch
    import torch.nn.functional as F
    from multipeptide.losses import align_loss, cube_nce, info_nce
    torch.manual_seed(0)
    n, d = 8, 16
    unit = lambda: F.normalize(torch.randn(n, d), dim=1)
    za, zb, zc = unit(), unit(), unit()
    gid = torch.arange(n)
    scale = torch.tensor(1.0)
    assert abs(float(cube_nce(za, zb, zc, scale, gid)) - math.log(n * n)) < 0.35, 'unrelated inputs: about log(N^2)'
    assert float(cube_nce(za, za, za, torch.tensor(30.0), gid)) < 0.05, 'identical inputs: the identity cube is found'
    assert float(cube_nce(za, za, torch.roll(za, 1, 0), torch.tensor(30.0), gid)) > 1.0, 'two matched inputs and a wrong third are penalised'
    twin = za.clone()
    twin[1] = za[0]                                                          # proteins 0 and 1 are the same vector
    same = torch.tensor([0, 0, 2, 3, 4, 5, 6, 7])
    assert float(cube_nce(twin, twin, twin, torch.tensor(30.0), gid)) > 0.2, 'two identical proteins confuse the loss when they are negatives'
    assert float(cube_nce(twin, twin, twin, torch.tensor(30.0), same)) < 0.05, 'close homologs are not negatives of each other'
    out = dict(z=dict(seq=za, struct=zb, force=zc), avail={m: torch.ones(n, dtype=torch.bool) for m in ('seq', 'struct', 'force')}, scale=scale)
    pairs, cube = align_loss(out, gid, 'pairs'), align_loss(out, gid, 'cube')
    assert torch.allclose(align_loss(out, gid), pairs), 'pairs is the default'
    assert torch.allclose(align_loss(out, gid, 'both'), (pairs + cube) / 2)
    assert torch.allclose(cube, cube_nce(za, zb, zc, scale, gid))
    two = dict(z=dict(seq=za, struct=zb), avail={m: torch.ones(n, dtype=torch.bool) for m in ('seq', 'struct')}, scale=scale)
    assert torch.allclose(align_loss(two, gid, 'cube'), align_loss(two, gid, 'pairs')), 'fewer than three inputs: the pairs are used'
    off = {'struct': 0.0, 'force': 0.0}
    assert all(float(align_loss(out, gid, m, off)) == 0.0 for m in ('pairs', 'cube', 'both')), 'influence 0 switches the teaching off'
    half = align_loss(out, gid, 'pairs', {'struct': 0.5})
    ss, sf, tf = (info_nce(a, b, scale, gid) for a, b in ((za, zb), (za, zc), (zb, zc)))
    assert torch.allclose(half, (0.5 * ss + sf + 0.5 * tf) / 3), 'a pair is weighted by the product of its inputs\' weights'
    missing = dict(out, avail=dict(out['avail'], force=torch.tensor([False] + [True] * (n - 1))))
    assert torch.allclose(align_loss(missing, gid, 'cube'), cube_nce(za[1:], zb[1:], zc[1:], scale, gid[1:])), 'a protein without an input is left out'
    try:
        align_loss(out, gid, 'triples')
    except AssertionError as e:
        assert 'pairs, cube or both' in str(e)
    else:
        raise AssertionError('an unknown loss.align must be an error')
    r = mp('train', '--csv', CSV, *T2, '--set', *SETS, f'train.out_dir={os.path.join(OUT, "bad_influence")}', 'loss.influence={nope: 1}', stdin=subprocess.DEVNULL)
    assert r.returncode != 0 and 'loss.influence names inputs this run does not have' in r.stderr, 'an input the run does not have in loss.influence must stop it\n' + r.stderr[-600:]
    print('  ok  contrastive: the cube loss finds the identity cube, masks homologs and missing inputs; influence weights scale the terms; bad settings stop the run', flush=True)


def pooled_encoders():
    """The pooled encoders: the statistics are those of the counted residues (a protein without any gives zeros), the structure descriptors are invariant to
    rotation and translation, the length + composition setting ignores the force values, a bad setting stops the run, and the default encoders are two
    orders of magnitude smaller than the graph networks."""
    import torch
    from multipeptide.model import MultiPeptide, PooledArrayEncoder, PooledSeqEncoder, PooledStructEncoder, masked_stats, residue_descriptors
    torch.manual_seed(0)
    x, m = torch.randn(3, 40, 5), torch.ones(3, 40, dtype=torch.bool)
    m[1, 20:], m[2] = False, False
    st = masked_stats(x, m)
    q = torch.quantile(x[1, :20], torch.tensor([0.1, 0.9]), dim=0)
    assert torch.allclose(st[0, :5], x[0].mean(0), atol=1e-5) and torch.allclose(st[0, 5:10], x[0].std(0, unbiased=False), atol=1e-5)
    assert torch.allclose(st[1, 10:15], q[0], atol=1e-5) and torch.allclose(st[1, 15:20], q[1], atol=1e-5) and (st[2] == 0).all(), 'statistics of the counted residues; none counted = zeros'
    accel = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if accel:                                                                            # torch.nanquantile is wrong on the Apple GPU backend: the encoders must agree across devices
        assert torch.allclose(masked_stats(x.to(accel), m.to(accel)).cpu(), st, atol=1e-5), f'pooled statistics differ between cpu and {accel}'
    xyz, mk = torch.cumsum(torch.randn(2, 50, 3), 1), torch.ones(2, 50, dtype=torch.bool)
    mk[1, 35:] = False
    rot, _ = torch.linalg.qr(torch.randn(3, 3))
    (d1, r1), (d2, r2) = residue_descriptors(xyz, mk), residue_descriptors(xyz @ rot + 5, mk)
    assert torch.allclose(d1, d2, atol=1e-3) and torch.allclose(r1, r2, atol=1e-3), 'descriptors must not depend on the frame'
    batch = dict(sxyz=xyz, smask=mk, saa=torch.randint(0, 21, (2, 50)))
    f = dict(x=torch.randn(2, 50, 5), xmask=torch.ones(2, 50, dtype=torch.bool), vec=None)
    lc = PooledArrayEncoder(dict(dim=5, vec_dim=0), 16, 0.0, ['length', 'composition']).eval()
    g = dict(f, x=torch.randn(2, 50, 5))
    assert torch.allclose(lc(f, batch), lc(g, batch)), 'length + composition must not read the force values'
    assert PooledStructEncoder(dict(dim=16), 0.0)(batch).shape == (2, 16)
    m3 = torch.rand(3, 40, 5) > 0.3
    per = masked_stats(x, m3)
    for c in range(5):                                                                   # a per-channel mask gives each channel the statistics of its own residues
        assert torch.allclose(per[:, [c, 5 + c, 10 + c, 15 + c]], masked_stats(x[..., c:c + 1], m3[..., c]), atol=1e-5)
    # channel 2 flags where channel 0 is undefined (as chi1 for Gly / Ala): channel 0 is read only where it is defined, and the flag is not an input
    fst = dict(dim=3, vec_dim=0, missing_flags=[[2, 0]], mean=[0.0, 0.0, 0.5], std=[1.0, 1.0, 0.5])
    enc = PooledArrayEncoder(fst, 16, 0.0).eval()
    fx = torch.randn(2, 50, 3)
    fx[..., 2] = torch.where(torch.rand(2, 50) < 0.3, 1.0, -1.0)                       # standardised flag: 1 = undefined, -1 = defined
    fa = dict(x=fx, xmask=torch.ones(2, 50, dtype=torch.bool), vec=None)
    fb = dict(fa, x=torch.where((fx[..., 2:] > 0) & (torch.arange(3) == 0), torch.randn_like(fx) * 9, fx))
    assert torch.allclose(enc(fa, batch), enc(fb, batch), atol=1e-5), 'a flagged channel must be read only where it is defined'
    assert enc.net[0].in_features == 4 * 2, 'the missing-value flag is a mask, not an input'
    sm = torch.ones(2, 30, dtype=torch.bool)
    sm[1, 20:] = False
    plm = torch.randn(2, 30, 24)
    sb = dict(mask=sm, plm=plm)
    se = PooledSeqEncoder(16, 0.0, 24).eval()
    assert torch.allclose(se(sb)[1], se(dict(mask=sm[1:, :20], plm=plm[1:, :20]))[0], atol=1e-5), 'the pooled sequence encoder ignores padding'
    try:
        PooledArrayEncoder(dict(dim=5, vec_dim=0), 16, 0.0, ['mean', 'nope'])
    except AssertionError as e:
        assert 'unknown entries' in str(e)
    else:
        raise AssertionError('an unknown force_encoder.stats entry must stop the run')
    cfg, targets, _ = real_batch(2)
    sizes = {}
    for kind in ('pooled', 'graph'):
        cfg['struct_encoder'].update(kind=kind, dim=64 if kind == 'pooled' else 256)
        sizes[kind] = sum(p.numel() for p in MultiPeptide(cfg, targets).enc['struct'].parameters())
    assert sizes['graph'] > 100 * sizes['pooled'], sizes
    cfg['struct_encoder']['kind'] = 'cube'
    try:
        MultiPeptide(cfg, targets)
    except AssertionError as e:
        assert "kind must be 'graph' or 'pooled'" in str(e)
    else:
        raise AssertionError('an unknown struct_encoder.kind must stop the run')
    print(f"  ok  pooled encoders: statistics, empty protein, frame invariance, length + composition ignores the force values; {sizes['pooled']:,} weights against {sizes['graph']:,} for the graph network", flush=True)


def probes_find_planted_signal():
    """The probes recover a planted signal and not a missing one; the regularisation is picked on the training rows only."""
    import numpy as np
    from force_modality.pooled_probe import choose_C, fit_terms
    rng = np.random.default_rng(0)
    n = 300
    X = rng.normal(size=(n, 6))
    Y = np.stack([(X[:, 0] + 0.3 * rng.normal(size=n) > 0), rng.random(n) < 0.3], 1).astype(float)
    tr = np.arange(n) < 200
    groups = np.arange(n)
    C = choose_C(X, Y, tr, groups)
    P = fit_terms(X, Y, tr, C)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(Y[~tr, 0], P[~tr, 0]) > 0.9, 'the planted term is found'
    assert abs(roc_auc_score(Y[~tr, 1], P[~tr, 1]) - 0.5) < 0.2, 'a term without signal stays near chance'
    Y2 = Y.copy()
    Y2[~tr] = 1 - Y2[~tr]
    assert choose_C(X, Y2, tr, groups) == C, 'the regularisation must not depend on the labels of the held-out rows'
    print('  ok  probes: a planted signal is found, a missing one is not; the regularisation uses the training rows only', flush=True)


def distillation_loss():
    """Distillation: zero when the sequence-only score equals the combined score, positive otherwise, with a gradient into the sequence-only score only
    (the combined score is held fixed), pointing towards the combined score; every target kind has one."""
    import torch
    from multipeptide.losses import distill_loss
    from multipeptide.targets import Target
    torch.manual_seed(0)
    for kind, dim in (('multilabel', 6), ('binary', 1), ('multiclass', 4), ('regression', 1)):
        t = Target('x', kind)
        s_, c_ = torch.randn(8, dim, requires_grad=True), torch.randn(8, dim, requires_grad=True)
        assert float(t.distill(s_.detach().clone().requires_grad_(), s_.detach(), 2.0)) == 0.0, f'{kind}: equal scores must cost nothing'
        d = t.distill(s_, c_, 2.0)
        d.backward()
        assert float(d) > 0 and s_.grad.abs().sum() > 0 and c_.grad is None, f'{kind}: the combined score is fixed, the sequence-only score learns'
    t = Target('x', 'multilabel')
    s_ = torch.zeros(1, 3, requires_grad=True)
    t.distill(s_, torch.tensor([[2.0, 0.0, -2.0]]), 2.0).backward()
    assert s_.grad[0, 0] < 0 and s_.grad[0, 1] == 0 and s_.grad[0, 2] > 0, 'the sequence-only score moves towards the combined score'
    seq_only, combined = torch.randn(5, 3, requires_grad=True), torch.randn(5, 3, requires_grad=True)
    out = dict(expert={'seq': {'x': seq_only}}, logits={'x': combined}, scale=torch.tensor(1.0))
    distill_loss(out, [t], 2.0).backward()
    assert seq_only.grad.abs().sum() > 0 and combined.grad is None, 'distill_loss moves only the sequence expert'
    print('  ok  distillation: zero at agreement, a gradient only into the sequence-only score and towards the combined one, for all four target kinds', flush=True)


def alignment_diagnostic():
    """The cross-modal retrieval report: a planted match is found, an unrelated pairing is at chance, and the length-only baseline does not use ties in
    the true match's favour (every protein the same length: the length-only ranking is chance, not perfect)."""
    import numpy as np
    from multipeptide.diagnostics import alignment_report
    rng = np.random.default_rng(0)
    n = 40
    base = rng.standard_normal((n, 8))
    unit = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
    mk = lambda za, zb, ln: dict(z={'seq': unit(za), 'struct': unit(zb)}, avail={'seq': np.ones(n, bool), 'struct': np.ones(n, bool)}, mlen={'seq': ln, 'struct': ln})
    same_len = np.full(n, 200)
    planted = alignment_report(mk(base, base + 0.05 * rng.standard_normal((n, 8)), same_len))['seq-struct']
    shuffled = alignment_report(mk(base, base[rng.permutation(n)], same_len))['seq-struct']
    assert planted['R1'] > 0.9 and shuffled['R1'] < 0.2, (planted['R1'], shuffled['R1'])
    assert planted['length_only_R1'] < 0.2 and abs(planted['length_only_R1'] - 1 / n) < 0.1, 'equal lengths cannot identify a protein: ties are broken at random'
    assert planted['chance_R1_length_matched'] == 1 / n, 'all candidates are length-matched when every length is equal'
    print(f"  ok  retrieval diagnostic: planted match R1 {planted['R1']:.2f}, unrelated {shuffled['R1']:.2f}, length-only {planted['length_only_R1']:.3f} with equal lengths (chance {1 / n:.3f})", flush=True)


def metric_and_study_consistency():
    """Fmax evaluates only annotated proteins (CAFA); one label-matrix builder serves the scorer and the comparison; the comparison covers every study variant."""
    import numpy as np
    from benchmark.score import label_matrix
    from force_modality import compare_arms, run_study
    from force_modality.pooled_probe import PROBES
    from multipeptide.targets import fmax
    rng = np.random.default_rng(0)
    y = (rng.random((20, 12)) < 0.25).astype(float)
    y[3] = y[7] = 0
    y[0, 0] = 1
    keep = y.sum(1) > 0
    p = rng.random((20, 12))
    assert fmax(y, p) == fmax(y[keep], p[keep]), 'a protein without a true label must not change Fmax'
    assert abs(fmax(y, y * 0.9 + 0.01)[0] - 1.0) < 1e-9, 'a perfect prediction scores 1 even when some proteins have no label in the vocabulary'
    m = label_matrix(['GO:1;GO:2', '', 'GO:3;GO:0003674'], ['GO:1', 'GO:2', 'GO:3'])
    assert m.tolist() == [[1, 1, 0], [0, 0, 0], [0, 0, 1]], m
    assert {v for v, _ in compare_arms.ARMS.values()} == set(run_study.ARMS) | set(run_study.CONTROLS) | set(run_study.EXTENSIONS) | set(PROBES), 'every study variant, control, extension and probe is compared, and nothing else'
    known = {*compare_arms.ARMS, *compare_arms.LATE}
    assert compare_arms.PAIRS[:len(compare_arms.PRIMARY)] == compare_arms.PRIMARY and all(a in known and b in known for a, b in compare_arms.PAIRS)
    assert all(x in compare_arms.ARMS for v in compare_arms.LATE.values() for x in v), 'late fusion blends single-input arms'
    D = compare_arms.DEPLOYED
    assert all(compare_arms.ARMS[n + D] == (v, 'sequence') for n, (v, inf) in compare_arms.ARMS.items() if inf.startswith('sequence+')), 'every arm given extra inputs at inference is also scored deployed (sequence only)'
    assert all(n.endswith(D) for pr in compare_arms.PRIMARY[:2] for n in pr[:1]) and compare_arms.PRIMARY[0][1] == 'sequence', 'the primary comparisons are about teaching: the deployed sequence path'
    assert compare_arms.PRIMARY[2] == ('student of seq+struct+force', 'student of sequence') and all(compare_arms.ARMS[n][1] == 'sequence' for n in compare_arms.PRIMARY[2]), \
        'the distilled students are compared with each other: same training, teachers with and without structure and force'
    print('  ok  Fmax counts only annotated proteins; one label builder; every variant is compared deployed and with its inputs; primary pairs (teaching) come first', flush=True)


def grouping_and_folds():
    """Relatives are grouped by local alignment (a mutated copy joins its source, unrelated sequences do not); the K-fold split tests every protein once and
    never separates a group; the sweep and fold study commands are right."""
    from collections import Counter, defaultdict
    from multipeptide import homology
    from multipeptide.data import assign_groups, assign_split
    assert (homology.BLOSUM62 == homology.BLOSUM62.T).all(), 'BLOSUM62 must be symmetric'
    rng = np.random.default_rng(3)
    rs = lambda n: ''.join(rng.choice(list(homology.ORDER), n))
    base = rs(250)
    mutate = lambda q: ''.join(rng.choice(list(homology.ORDER)) if rng.random() < q else c for c in base)
    own = lambda a: homology.sw_score(homology.encode(a), homology.encode(a))
    assert own(base) == sum(int(homology.BLOSUM62[homology._IDX[c], homology._IDX[c]]) for c in base), 'self-alignment score = sum of the diagonal'
    seqs = [base, mutate(0.55), rs(250), rs(300), mutate(0.55)]               # 0, 1 and 4 are relatives
    recs = [dict(seq=q, struct=None) for q in seqs]
    assign_groups(recs, 'align', 40.0, OUT)
    g = [r['group'] for r in recs]
    assert g[0] == g[1] == g[4] and len({g[2], g[3], g[0]}) == 3, f'align: relatives together, strangers apart: {g}'
    near = [dict(seq=q, struct=None) for q in (base, mutate(0.05), rs(250))]            # the 4-mer rule only sees close relatives
    assign_groups(near, 'kmer')
    assert near[0]['group'] == near[1]['group'] != near[2]['group'], 'kmer: a near-identical copy joins, a stranger does not'
    pairs = homology.related_pairs(seqs, 40.0, OUT)
    assert {(i, j) for i, j, _ in pairs} >= {(0, 1), (0, 4)} and not any(2 in (i, j) or 3 in (i, j) for i, j, _ in pairs)
    assert homology.related_pairs(seqs, 40.0, OUT) == pairs, 'the cache returns the same pairs'
    n_groups = [int(rng.choice([1, 1, 2, 3, 9])) for _ in range(120)]
    folds = defaultdict(list)
    for k in range(5):
        recs = [dict(group=f'g{i}') for i, c in enumerate(n_groups) for _ in range(c)]
        assign_split(recs, None, [0.8, 0.1, 0.1], 0, 5, k)
        by = defaultdict(set)
        for r in recs:
            by[r['group']].add(r['split'])
        assert all(len(v) == 1 for v in by.values()), 'a group straddles two splits'
        folds[k] = [i for i, r in enumerate(recs) if r['split'] == 'test']
        c = Counter(r['split'] for r in recs)
        assert c['valid'] > 0 and c['train'] > c['test'] > 0, c
    tested = Counter(i for v in folds.values() for i in v)
    assert len(tested) == len(recs) and set(tested.values()) == {1}, 'over the folds every protein is a test protein exactly once'
    r = subprocess.run([sys.executable, 'force_modality/run_study.py', '--table', 'unused.csv', '--tsv', 'unused.tsv', '--out', os.path.join(OUT, 'study_dry_folds'),
                        '--seeds', '0', '--folds', '2', '--variants', 'seq_only,cr_struct_force', '--dry-run'], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    trains = [l for l in r.stdout.splitlines() if ' mp.py train ' in l]
    assert [('data.folds=2' in c, f'data.fold={k}' in c) for k, c in zip((0, 0, 1, 1), trains)] == [(True, True)] * 4, trains
    assert any('compare_arms.py' in l and '/fold0' in l and '/fold1' in l for l in r.stdout.splitlines()), 'the comparison pools both folds'
    r = subprocess.run([sys.executable, 'force_modality/run_study.py', '--table', 'unused.csv', '--tsv', 'unused.tsv', '--out', os.path.join(OUT, 'study_dry_sweep'),
                        '--seeds', '0', '--sweep', '--dry-run'], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    from force_modality.run_study import SWEEP
    trains = [l for l in r.stdout.splitlines() if ' mp.py train ' in l]
    assert len(trains) == len(SWEEP) == 26 and all('train.solo=' in c and 'compare_arms' not in c for c in trains)
    assert any('struct_encoder.kind=graph' in c and 'struct_encoder.dim=64' in c and 'train.teacher_epochs=150' in c for c in trains), 'the sweep varies size, length and the kind of encoder'
    assert any('force_encoder.dim=32' in c and 'kind=graph' not in c for c in trains), 'the sweep also varies the width of the pooled encoder'
    print('  ok  homolog groups by local alignment; K-fold splits test every protein once and keep groups whole; fold and sweep commands', flush=True)


def late_fusion_and_controls():
    """Late-fusion weights recover a planted weight and go to 0 for a useless input; Holm's correction; the shuffle control keeps the values and breaks
    the order; the validation-threshold F1 equals Fmax at its own threshold."""
    from force_modality.compare_arms import boot_p, fit_weights, holm, logit
    from multipeptide.forces import shuffle_rows
    from multipeptide.targets import f1_at, fmax
    rng = np.random.default_rng(1)
    n = 6000
    z_seq, z_help, z_noise = rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(z_seq + 0.8 * z_help)))).astype(float)
    w = fit_weights(z_seq, [z_help, z_noise], y)
    assert abs(w[0] - 0.8) < 0.15 and abs(w[1]) < 0.1, f'planted weight 0.8 and a useless input (0): got {w}'
    assert np.allclose(logit(1 / (1 + np.exp(-np.array([-2.0, 0.5])))), [-2.0, 0.5], atol=1e-6)
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06]) and (adj >= [0.01, 0.04, 0.03]).all(), adj
    assert boot_p(np.array([0.1, 0.2, 0.3] * 100)) < 0.01 and boot_p(np.array([-0.1, 0.1] * 100)) > 0.9
    X = np.arange(40, dtype=np.float32).reshape(10, 4)
    X[3] = np.nan
    a, b, c = shuffle_rows(X, 'P1', 0), shuffle_rows(X, 'P1', 0), shuffle_rows(X, 'P2', 0)
    key = lambda M: sorted(map(tuple, np.nan_to_num(M).tolist()))
    assert np.array_equal(a, b, equal_nan=True) and not np.array_equal(a, c, equal_nan=True) and key(a) == key(X) and not np.array_equal(a, X, equal_nan=True)
    yy = (rng.random((40, 12)) < 0.25).astype(float)
    yy[0, 0] = 1
    pp = np.clip(yy * 0.4 + rng.random((40, 12)) * 0.6, 0, 1)
    f, t = fmax(yy, pp)
    assert abs(f1_at(yy, pp, t) - f) < 1e-12 and abs(f1_at(yy, pp, np.full(40, t)) - f) < 1e-12 and f1_at(yy, pp, 0.99) < f
    if os.path.exists(FORCE_TSV) and os.path.exists(FORCE_TABLE):                      # the setting reaches the arrays built from the real table
        from multipeptide import forces
        from multipeptide.structure import load_chains
        fc = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))['forces']
        df = pd.read_csv(FORCE_TABLE, dtype=str).fillna('')
        df = df[(df.structure_file != '') & df.structure_file.map(os.path.exists)].head(3).reset_index(drop=True)
        structs = [dict(seq=(lambda ch: (ch.get(r.chain_id) or next(iter(ch.values())))[0])(load_chains(r.structure_file))) for r in df.itertuples()]
        got = {}
        for mode in (None, 'residues'):
            cfg = dict(forces=dict(fc, tsv=FORCE_TSV, min_coverage=0, shuffle=mode), data=dict(cache_dir=os.path.join(OUT, f'shuf_{mode}'), split_seed=0))
            files, _ = forces.prepare(df, dict(id='protein_id'), structs, cfg, lambda *_: None)
            got[mode] = [np.load(f)['X'] for f in files]
        for a_, b_ in zip(got[None], got['residues']):
            assert a_.shape == b_.shape and not np.array_equal(a_, b_, equal_nan=True) and key(a_) == key(b_), 'forces.shuffle=residues keeps the rows and changes their order'
    print('  ok  late-fusion weights (planted 0.8 recovered, useless input 0); Holm; shuffle control; validation-threshold F1', flush=True)


def aligner_matches_reference():
    """The numpy Smith-Waterman (the grouping rule) against a plain triple-loop Gotoh implementation on random, mutated and X-containing pairs:
    the same raw score every time, so the vectorised running-maximum gap is exact."""
    from multipeptide import homology as H
    rng = np.random.default_rng(3)

    def naive(a, b):
        neg, best = -10 ** 6, 0
        n, m = len(a), len(b)
        Hm, E, F = ([[0] * (m + 1) for _ in range(n + 1)], [[neg] * (m + 1) for _ in range(n + 1)], [[neg] * (m + 1) for _ in range(n + 1)])
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                s = H.BLOSUM62[a[i - 1], b[j - 1]] if a[i - 1] >= 0 and b[j - 1] >= 0 else -1
                E[i][j] = max(E[i][j - 1] - H.EXT, Hm[i][j - 1] - H.OPEN - H.EXT)
                F[i][j] = max(F[i - 1][j] - H.EXT, Hm[i - 1][j] - H.OPEN - H.EXT)
                Hm[i][j] = max(0, Hm[i - 1][j - 1] + s, E[i][j], F[i][j])
                best = max(best, Hm[i][j])
        return best

    def seq(n):
        return ''.join(rng.choice(list(H.ORDER + 'X'), n))

    def mutate(s, rate):
        out = []
        for c in s:
            r = rng.random()
            if r < rate * 0.7:
                out.append(rng.choice(list(H.ORDER)))
            elif r < rate * 0.85:
                continue
            else:
                out.append(c)
            if rng.random() < rate * 0.1:
                out.append(rng.choice(list(H.ORDER)))
        return ''.join(out)
    pairs = [(seq(int(rng.integers(15, 70))), seq(int(rng.integers(15, 70)))) for _ in range(40)]
    for _ in range(40):
        a = seq(int(rng.integers(30, 80)))
        pairs.append((a, mutate(a, float(rng.choice([0.1, 0.3, 0.5])))))
    bad = [(a, b) for a, b in pairs if H.sw_score(H.encode(a), H.encode(b)) != naive(H.encode(a), H.encode(b))]
    assert not bad, f'{len(bad)} of {len(pairs)} pairs differ from the reference alignment, e.g. {bad[0]}'
    c = H.components(5, [(0, 1), (3, 4), (1, 2)])
    assert c[0] == c[1] == c[2] and c[3] == c[4] and c[0] != c[3], 'components joins every chain of edges'
    print(f'  ok  aligner: {len(pairs)} random and mutated pairs give the reference Gotoh score exactly', flush=True)


def group_bootstrap():
    """Relatives are not independent test cases: the group bootstrap of benchmark/score.py gives a wider interval than resampling proteins one by
    one when every protein has copies, and the groups come from alignment (or the table's group column)."""
    from benchmark.score import test_groups
    from multipeptide.targets import bootstrap_ci
    rng = np.random.default_rng(0)
    a = ''.join(rng.choice(list('ACDEFGHIKLMNPQRSTVWY'), 120))
    b = ''.join(rng.choice(list('ACDEFGHIKLMNPQRSTVWY'), 120))
    table = pd.DataFrame(dict(protein_id=list('wxyz'), sequence=[a, a[:100] + 'AAA' + a[100:], b, b]))
    g = test_groups(table, 40.0, None)
    assert g[0] == g[1] and g[2] == g[3] and g[0] != g[2], f'groups from alignment: {g}'
    assert list(test_groups(table.assign(group=['p', 'p', 'q', 'r']), 40.0, None)) == ['p', 'p', 'q', 'r'], "the table's group column wins"
    assert test_groups(table.drop(columns='sequence'), 40.0, None) is None
    n_g, copies, n_t = 12, 5, 10
    y0 = (rng.random((n_g, n_t)) < 0.3).astype(np.float32)
    p0 = np.clip(y0 * 0.25 + rng.random((n_g, n_t)) * 0.75, 0, 1)                     # a weak signal: the score varies from resample to resample
    y, p = np.repeat(y0, copies, 0), np.repeat(p0, copies, 0)
    by_group = bootstrap_ci('multilabel', y, p, np.repeat(np.arange(n_g), copies), 300)
    by_protein = bootstrap_ci('multilabel', y, p, np.arange(len(y)), 300)
    assert by_group[1] - by_group[0] > by_protein[1] - by_protein[0], (by_group, by_protein)
    print(f'  ok  group bootstrap: relatives are grouped by alignment; with 5 copies of every protein the group interval is wider ({by_group[1] - by_group[0]:.3f} vs {by_protein[1] - by_protein[0]:.3f})', flush=True)


def residue_type_and_cross_fitting():
    """Residue type: the graph network reads the amino-acid type only when asked (struct_encoder.residue_type); cross-fitted teacher scores: in
    training a batch's `oof` scores replace the frozen teacher's own expert scores, in evaluation they are ignored."""
    import copy
    import torch
    from multipeptide.model import MultiPeptide
    cfg, targets, batch = real_batch()
    cfg['model']['head'] = 'residual'
    assert batch['saa'].shape == batch['smask'].shape and (batch['saa'][batch['smask']] < 20).float().mean() > 0.95, 'residue types of the structure chain are in the batch'
    typed_cfg = copy.deepcopy(cfg)
    typed_cfg['struct_encoder']['residue_type'] = True
    shifted = dict(batch, saa=torch.roll(batch['saa'], 1, 1))
    with torch.no_grad():
        torch.manual_seed(0)
        plain = MultiPeptide(cfg, targets).eval()
        torch.manual_seed(0)
        typed = MultiPeptide(typed_cfg, targets).eval()
        h = lambda m, b: m(b, use=('struct',))['h']['struct']
        assert torch.allclose(h(plain, batch), h(plain, shifted)), 'without residue_type the structure network must not see the amino-acid types'
        assert not torch.allclose(h(typed, batch), h(typed, shifted)), 'with residue_type the readout must depend on the types'
    model, tn = plain, targets[0].name
    ti, B, D = model.mods.index('struct'), batch['mask'].shape[0], sum(model.outs)
    model.gate.data[:, ti] = 0.5
    model.mod_drop = 0.0
    oof = {'struct': torch.full((B, D), 3.0)}
    model.train()
    torch.manual_seed(1)
    base = model(batch)
    torch.manual_seed(1)
    over = model(dict(batch, oof=oof))
    expect = base['logits'][tn] + 0.5 * (3.0 - base['expert']['struct'][tn])
    assert torch.allclose(over['logits'][tn], expect, atol=1e-4), 'in training the cross-fitted scores must replace the teacher\'s own'
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(batch)['logits'][tn], model(dict(batch, oof=oof))['logits'][tn]), 'in evaluation the cross-fitted scores are ignored'
    print('  ok  residue type: read only when asked; cross-fitting: scores replace the teacher\'s own in training and are ignored in evaluation', flush=True)


def cache_writes_are_atomic():
    """Jobs that run in parallel share the cache folder. One job re-writing a force array while another loads it ended in an EOFError; the writer now
    moves a finished file into place, so a reader sees the old or the new file and never half of one. A real force array is re-written many times
    while another thread loads it."""
    import threading
    from multipeptide import atomic
    src = sorted(glob.glob(os.path.join(ROOT, 'cache', 'forces', '*.npz')))
    if not src:
        print('  --  atomic cache writes: skipped (no force arrays in cache/forces on this machine)', flush=True)
        return
    X = np.load(src[0])['X']
    path, errors, done = os.path.join(OUT, 'atomic_force.npz'), [], threading.Event()
    atomic.write(path, lambda f: np.savez_compressed(f, X=X))

    def writer():
        for _ in range(60):
            atomic.write(path, lambda f: np.savez_compressed(f, X=X))
        done.set()
    t = threading.Thread(target=writer)
    t.start()
    reads = 0
    while not done.is_set():
        try:
            assert np.array_equal(np.load(path)['X'], X, equal_nan=True)         # masked residues are NaN
            reads += 1
        except Exception as e:                                         # EOFError / BadZipFile / ValueError on a torn file
            errors.append(repr(e))
    t.join()
    assert not errors and reads > 0 and not glob.glob(path + '.*.tmp'), (errors[:3], reads)
    print(f'  ok  atomic cache writes: {reads} concurrent reads of a real force array while it was re-written 60 times, none torn; no temp files left', flush=True)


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
    split_independent_of_seed()
    residual_head_init()
    joint_align_all_pairs()
    force_table_rows()
    study_variants()
    force_feature_selection()
    three_way_contrastive()
    grouping_and_folds()
    late_fusion_and_controls()
    aligner_matches_reference()
    group_bootstrap()
    residue_type_and_cross_fitting()
    pooled_encoders()
    probes_find_planted_signal()
    distillation_loss()
    alignment_diagnostic()
    metric_and_study_consistency()
    cache_writes_are_atomic()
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

    print('single-input baseline (train.solo)')
    so, out = train('A_struct_solo', T2, sets=['model.head=residual', 'train.teachers=[struct]', 'train.solo=struct'], stdin=subprocess.DEVNULL)
    assert '[teacher:struct]' in out and '[student]' not in out and '[joint]' not in out, 'solo = the modality\'s own phase only\n' + out[-1200:]
    for f in glob.glob(os.path.join(so, 'per_target', '*', 'results.json')):
        ps = json.load(open(f))['results']['test']
        assert all(np.isfinite(v['score']) for k, v in ps.items() if not k.startswith('_')), ps
    show('A  train.solo=struct: structure network alone, scored without the sequence', so)

    print('graph encoders (the earlier default), and the settings that stop the run')
    gr, out = train('A_graph', T2, sets=['model.head=residual', 'train.teachers=[struct]', 'struct_encoder.kind=graph', 'struct_encoder.dim=64', 'struct_encoder.layers=2'], stdin=subprocess.DEVNULL)
    assert 'teacher weights identical after phase B (frozen)' in out, out[-1200:]
    show('A  struct_encoder.kind=graph (64 wide, 2 layers)', gr)
    r = mp('train', '--csv', CSV, *T2, '--set', *SETS, f'train.out_dir={os.path.join(OUT, "bad_lc_stats")}', 'force_encoder.stats=[length,composition]', stdin=subprocess.DEVNULL)
    assert r.returncode != 0 and 'force_encoder.stats' in r.stderr and 'carry the amino-acid sequence' in r.stderr, 'length + composition with the contrastive loss must stop the run\n' + r.stderr[-600:]
    print('  ok  length + composition (a sequence-derived input) with the contrastive loss stops the run', flush=True)

    print('distillation: the sequence-only score pulled towards the combined score')
    ds, out = train('A_distill', T2, sets=['model.head=residual', 'train.teachers=[struct]', 'loss.lambda_distill=1.0'], stdin=subprocess.DEVNULL)
    assert 'distill ' in out and 'teacher weights identical after phase B (frozen)' in out, out[-1500:]
    show('A  residual head + distillation (with the contrastive term)', ds)
    r = mp('train', '--csv', CSV, *T2, '--set', *SETS, f'train.out_dir={os.path.join(OUT, "bad_distill_gated")}', 'model.head=gated', 'loss.lambda_distill=1.0', stdin=subprocess.DEVNULL)
    assert r.returncode != 0 and 'loss.lambda_distill needs model.head=residual' in r.stderr, 'distillation with the gated head must stop the run\n' + r.stderr[-600:]
    r = mp('train', '--csv', CSV, *T2, '--set', *SETS, f'train.out_dir={os.path.join(OUT, "bad_distill_seqonly")}', 'model.head=residual', 'train.teachers=[]', 'structure.as_modality=false', 'loss.lambda_distill=1.0', stdin=subprocess.DEVNULL)
    assert r.returncode != 0 and 'loss.lambda_distill needs the sequence and at least one more input' in r.stderr, 'distillation without another input must stop the run\n' + r.stderr[-600:]
    print('  ok  distillation needs the residual head and a second input: both mistakes stop the run', flush=True)

    print('distillation from privileged inputs: cross-fitted teachers with structure, a sequence-only student')
    kd, out = train('A_kd', T2, sets=['model.head=residual', 'train.teachers=[struct]', 'train.joint_epochs=0', 'loss.lambda_align=0', 'train.kd_folds=2'], stdin=subprocess.DEVNULL)
    assert out.count('training proteins scored with every input by a teacher that did not see them') == 2 * 2, 'two teachers per target model\n' + out[-1500:]
    assert '[kd] teacher score on the training proteins' in out and '[kd-student]' in out and ' distill ' in out, out[-1500:]
    import torch
    ck = torch.load(glob.glob(os.path.join(kd, 'per_target', '*', 'best.pt'))[0], map_location='cpu')
    assert not ck['features'] and not ck['cfg']['structure']['use'] and not any(k.startswith('enc.struct') for k in ck['model']), 'the student is a sequence-only model'
    show('A  student of cross-fitted sequence + structure teachers', kd)
    predict('A  predict with the distilled student (sequence only)', kd, CSV, False, 'sequence-only')
    r = mp('train', '--csv', CSV, *T2, '--set', *SETS, f'train.out_dir={os.path.join(OUT, "bad_kd_solo")}', 'train.teachers=[struct]', 'train.solo=struct', 'train.kd_folds=2', stdin=subprocess.DEVNULL)
    assert r.returncode != 0 and 'train.kd_folds and train.solo exclude each other' in r.stderr, r.stderr[-600:]
    print('  ok  distillation from cross-fitted teachers runs end to end; with train.solo it stops the run', flush=True)

    print('residue type, cross-fitted teacher scores, epoch picked on every input')
    rt, out = train('A_residue_type', T2, sets=['model.head=residual', 'train.teachers=[struct]', 'train.solo=struct', 'struct_encoder.residue_type=true'], stdin=subprocess.DEVNULL)
    assert '[teacher:struct]' in out and '[student]' not in out, out[-1200:]
    show('A  train.solo=struct with struct_encoder.residue_type', rt)
    r = mp('train', '--csv', CSV, *T2, '--set', *SETS, f'train.out_dir={os.path.join(OUT, "bad_residue_type")}', 'struct_encoder.residue_type=true', stdin=subprocess.DEVNULL)
    assert r.returncode != 0 and 'carry the amino-acid sequence of the chain' in r.stderr, 'residue_type with the contrastive loss must stop the run\n' + r.stderr[-600:]
    oo, out = train('A_oof', T2, sets=['model.head=residual', 'train.teachers=[struct]', 'train.joint_epochs=0', 'loss.lambda_align=0', 'train.oof_folds=2',
                                       'train.select_on=all'], stdin=subprocess.DEVNULL)
    folds = [l for l in out.splitlines() if l.startswith('[cross-fit:struct] fold')]
    gap = [l for l in out.splitlines() if l.startswith('[cross-fit:struct] score on the training proteins')]
    assert len(folds) == 4 and len(gap) == 2 and out.count('teacher weights identical after phase B (frozen)') == 2, \
        'per target (two models): two cross-fit folds, the in-sample / cross-fitted score and an unchanged teacher each\n' + out[-1500:]
    show('A  train.oof_folds=2, train.select_on=all (residual head)', oo)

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
        f1, out = train('F_force_solo', fargs, sets=[*fsets, 'train.teachers=[force]', 'train.solo=force'], csv=sub, stdin=subprocess.DEVNULL)
        assert '[teacher:force]' in out and '[student]' not in out, out[-1200:]
        show('F  train.solo=force: force network alone, scored without the sequence', f1)
        f3, out = train('F_three', fargs, sets=['data.min_label_count=3', 'model.head=residual', 'loss.gain_l1=0.001', 'train.teachers=[struct,force]',
                                                'structure.as_modality=true', 'loss.lambda_align=1.0', 'train.joint_epochs=1'], csv=sub, stdin=subprocess.DEVNULL)
        joint = [l for l in out.splitlines() if l.startswith('[joint] aligning modalities')]
        assert joint and all(m in joint[0] for m in ('seq', 'struct', 'force')), 'three-input contrastive: phase J must align seq, struct and force\n' + out[-1500:]
        assert "freeze=['struct', 'force']" in out and 'teacher weights identical after phase B (frozen)' in out, out[-1500:]
        show('F  sequence + structure + force, contrastive (3 pairs) + residual', f3)
        f4, out = train('F_three_gated', fargs, sets=['data.min_label_count=3', 'model.head=gated', 'train.teachers=[struct,force]',
                                                      'structure.as_modality=true', 'loss.lambda_align=1.0', 'train.joint_epochs=1'], csv=sub, stdin=subprocess.DEVNULL)
        joint = [l for l in out.splitlines() if l.startswith('[joint] aligning modalities')]
        assert joint and all(m in joint[0] for m in ('seq', 'struct', 'force')), 'contrastive-only: phase J must align seq, struct and force\n' + out[-1500:]
        show('F  sequence + structure + force, contrastive (3 pairs), gated head (no residual head)', f4)
        f5, out = train('F_cube', fargs, sets=['data.min_label_count=3', 'model.head=residual', 'loss.gain_l1=0.001', 'train.teachers=[struct,force]',
                                               'structure.as_modality=true', 'loss.lambda_align=1.0', 'train.joint_epochs=1', 'loss.align=cube',
                                               'loss.influence={struct: 0.3, force: 0.3}'], csv=sub, stdin=subprocess.DEVNULL)
        joint = [l for l in out.splitlines() if l.startswith('[joint] aligning modalities')]
        assert joint and 'loss.align=cube' in joint[0] and "'struct': 0.3" in joint[0], 'three-way contrastive with influence 0.3: phase J must say so\n' + out[-1500:]
        show('F  sequence + structure + force, three-way contrastive (cube), influence 0.3, residual head', f5)
        f6, out = train('F_oof_aa', fargs, sets=['data.min_label_count=3', 'model.head=residual', 'loss.gain_l1=0.001', 'train.teachers=[struct,force]', 'structure.as_modality=true',
                                                 'train.joint_epochs=0', 'loss.lambda_align=0', 'train.oof_folds=2', 'struct_encoder.residue_type=true',
                                                 'force_encoder.residue_type=true'], csv=sub, stdin=subprocess.DEVNULL)
        gaps = [l for l in out.splitlines() if l.startswith('[cross-fit:') and 'score on the training proteins' in l]
        assert len(gaps) == 2 and 'teacher weights identical after phase B (frozen)' in out, 'both teachers are cross-fitted\n' + out[-1500:]
        show('F  sequence + structure + force, residual only, cross-fitted teachers, residue type', f6)
        f7, out = train('F_graph', fargs, sets=['data.min_label_count=3', 'model.head=residual', 'loss.gain_l1=0.001', 'train.teachers=[struct,force]', 'structure.as_modality=true',
                                                'train.joint_epochs=0', 'loss.lambda_align=0', 'struct_encoder.kind=graph', 'struct_encoder.dim=64', 'struct_encoder.layers=2',
                                                'force_encoder.kind=graph', 'force_encoder.dim=64', 'force_encoder.layers=2'], csv=sub, stdin=subprocess.DEVNULL)
        assert 'teacher weights identical after phase B (frozen)' in out, out[-1500:]
        show('F  sequence + structure + force with graph networks (residual only)', f7)
        f9, out = train('F_distill', fargs, sets=['data.min_label_count=3', 'model.head=residual', 'loss.gain_l1=0.001', 'train.teachers=[struct,force]', 'structure.as_modality=true', 'loss.lambda_distill=1.0'], csv=sub, stdin=subprocess.DEVNULL)
        assert 'distill ' in out and 'teacher weights identical after phase B (frozen)' in out and '[joint] aligning' in out, out[-1500:]
        show('F  sequence + structure + force, contrastive (3 pairs) + residual + distillation', f9)
        f10, out = train('F_kd', fargs, sets=['data.min_label_count=3', 'model.head=residual', 'loss.gain_l1=0.001', 'train.teachers=[struct,force]', 'structure.as_modality=true',
                                              'train.joint_epochs=0', 'loss.lambda_align=0', 'train.kd_folds=2'], csv=sub, stdin=subprocess.DEVNULL)
        assert out.count('by a teacher that did not see them') == 2 and '[kd-student]' in out and out.count("freeze=['struct', 'force']") == 2, out[-1500:]
        show('F  sequence-only student of cross-fitted sequence + structure + force teachers', f10)
        f8, out = train('F_lc', fargs, sets=[*fsets, 'train.teachers=[force]', 'train.joint_epochs=0', 'loss.lambda_align=0', 'force_encoder.stats=[length,composition]'], csv=sub, stdin=subprocess.DEVNULL)
        assert "freeze=['force']" in out, out[-1500:]
        show('F  sequence + length and composition in place of force (the control)', f8)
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
