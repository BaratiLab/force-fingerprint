"""Force fingerprints as a per-residue modality named `force`.

Input: the table written by normalize_features.py (aksimentievlab/force-fingerprint-analysis): one row per residue, a `system` column (= the
protein id of your table), `resname`, and many feature columns plus their class-normalised `<feature>_z` versions.

For each protein the rows are aligned (sequence alignment of the MD residue names) to the C-alpha residues of the structure the model uses,
because every per-residue array is indexed on the structure. Structure residues with no MD residue (the simulated systems are often truncated
at the tails) are NaN = masked, never filled. NaN feature values (dihedrals that are not defined, rare residue classes) become 0 and the
three chi / side-chain-axis columns also get a missing-value flag channel (the pooled encoder uses the flags as per-channel masks, not as inputs). `forces.features` lists the feature columns used as channels (the rest of the table is ignored). A protein whose structure is covered less than `forces.min_coverage`
gets no force input. Arrays are written to <cache_dir>/forces/ and read by the normal per-residue array path (features.py)."""
import difflib
import hashlib
import os

import numpy as np
import pandas as pd

from . import atomic
from .structure import AA3

RES3 = {**AA3, 'HSD': 'H', 'HSE': 'H', 'HSP': 'H', 'HID': 'H', 'HIE': 'H', 'HIP': 'H', 'CYX': 'C', 'CYM': 'C', 'ASH': 'D', 'GLH': 'E', 'LYN': 'K'}
ID_COLS = {'system', 'source', 'segid', 'resid', 'resname', 'terminus', 'res_class'}
# virial_* are checks that the force and coordinate data are consistent: not channels
GROUPS = {'stiffness': ('stiff_', 'stiffness_ratio'), 'coupling': ('coupling_',), 'facf': ('facf_',), 'chi': ('chi1_', 'chi2_'),
          'kurtosis': ('force_kurtosis', 'pos_kurtosis'), 'slow': ('slow_',), 'motion': ('pos_msf',)}
FLAG_SOURCES = ('chi1_stiffness', 'chi2_stiffness', 'stiff_axis_cb_cos')
_CACHE = {}


def channel_names(columns, suffix='_z', groups=None, features=None):
    """The channel columns of the force table: the listed `features` (names without the suffix) when given, else every feature column;
    `groups` then keeps only those channel groups."""
    if features:
        missing = [f + suffix for f in features if f + suffix not in columns]
        assert not missing, f'forces.features: not columns of the force table: {missing}'
        base = [f + suffix for f in features]
    else:
        base = [c for c in columns if c.endswith(suffix) and c not in ID_COLS] if suffix else \
            [c for c in columns if c not in ID_COLS and not c.endswith('_z') and c != 'res_class']
    base = [c for c in base if not c.startswith('virial_')]
    if groups:
        bad = [g for g in groups if g not in GROUPS]
        assert not bad, f'forces.groups {bad}: choose from {list(GROUPS)}'
        pre = tuple(p for g in groups for p in GROUPS[g])
        base = [c for c in base if c.startswith(pre)]
    assert base, 'forces: no feature columns selected'
    return base


def load(fc):
    """-> ({system: (resnames list, matrix [n, D+3] float32)}, channel names). Cached per file and settings."""
    key = (os.path.abspath(fc['tsv']), fc.get('suffix', '_z'), tuple(fc.get('groups') or ()), tuple(fc.get('features') or ()))
    if key in _CACHE:
        return _CACHE[key]
    head = pd.read_csv(fc['tsv'], sep='\t', nrows=0).columns
    sfx = fc.get('suffix', '_z')
    chans = channel_names(list(head), sfx, fc.get('groups'), fc.get('features'))
    flag_cols = [c + sfx for c in FLAG_SOURCES if c + sfx in head]
    f = pd.read_csv(fc['tsv'], sep='\t', keep_default_na=False, na_values=['nan'], usecols=['system', 'resname', *chans, *flag_cols])
    out = {}
    for sysname, g in f.groupby('system', sort=False):
        Z = g[chans].to_numpy(float)
        fl = np.stack([g[c].isna().to_numpy(float) for c in flag_cols], 1) if flag_cols else np.zeros((len(g), 0))
        out[sysname] = (list(g['resname']), np.concatenate([np.nan_to_num(Z, nan=0.0), fl], 1).astype(np.float32))
    names = chans + [c.replace(sfx, '') + '_missing' for c in flag_cols]
    _CACHE[key] = (out, names)
    return _CACHE[key]


def align(md_seq, st_seq):
    """structure position -> MD row index (or -1), from the matching blocks of the two sequences."""
    m = np.full(len(st_seq), -1, int)
    for b in difflib.SequenceMatcher(None, md_seq, st_seq, autojunk=False).get_matching_blocks():
        m[b.b:b.b + b.size] = np.arange(b.a, b.a + b.size)
    return m


def build_array(entry, st_seq):
    """-> (X [L_structure, D] with NaN rows where there is no MD residue, coverage)."""
    resnames, M = entry
    m = align(''.join(RES3.get(r, 'X') for r in resnames), st_seq)
    ok = m >= 0
    X = np.full((len(st_seq), M.shape[1]), np.nan, np.float32)
    X[ok] = M[m[ok]]
    return X, float(ok.mean())


def shuffle_rows(X, pid, seed):
    """Control: the protein's force rows in random order (fixed per protein and seed). The values of each channel and the missing rows are kept
    but no longer belong to their residues, so anything a model gains from the force input beyond the protein's overall force statistics is gone."""
    return X[np.random.default_rng([seed, int(hashlib.md5(str(pid).encode()).hexdigest()[:8], 16)]).permutation(len(X))]


def has_data(fc, ids):
    """Boolean array over `ids`: which proteins appear in the force table."""
    known = load(fc)[0]
    return np.array([i in known for i in ids])


def attach(df, cols, structs, cfg, use_struct, log=print):
    """Add df['__force_file'] (path of the protein's force array, '' = none) and register the `force` feature group
    (unless forces.modality is false: then the force table only chooses the proteins). Arrays need the structure, so without one nothing is built."""
    fc = cfg['forces']
    files, names = prepare(df, cols, structs, cfg, log) if use_struct else ('', load(fc)[1])
    if fc.get('modality', True) and not any(f.get('name') == 'force' for f in cfg.get('features') or []):
        cfg['features'] = (cfg.get('features') or []) + [dict(name='force', file_column='__force_file', missing_flags=missing_flags(names, fc.get('suffix', '_z')))]
    df['__force_file'] = files


def missing_flags(names, suffix):
    """[[flag channel, the channel it flags (-1 = not a channel)], ...] for the `<feature>_missing` channels of `names`: the pooled encoder takes each
    flagged channel's statistics over the residues where it is defined and leaves the flags (functions of the amino-acid type) out."""
    return [[i, names.index(n[:-len('_missing')] + suffix) if n[:-len('_missing')] + suffix in names else -1]
            for i, n in enumerate(names) if n.endswith('_missing')]


def prepare(df, cols, structs, cfg, log=print):
    """Write one array per protein; -> (list of file paths ('' = none), keep mask). structs[i] is the resolved structure (with `seq`) or None."""
    fc = cfg['forces']
    data, names = load(fc)
    outdir = os.path.join(cfg['data']['cache_dir'], 'forces')
    os.makedirs(outdir, exist_ok=True)
    # Channel/table tag (shared). Per-protein file names also include a hash of the structure
    # sequence so a change of structure source/length cannot reuse a stale array of the wrong L.
    tag = hashlib.md5(('|'.join(names) + str(fc.get('suffix')) + str(fc.get('groups')) + str(fc.get('shuffle')) + os.path.abspath(fc['tsv'])).encode()).hexdigest()[:8]
    files, why, rows = [], {}, []
    for i, r in df.iterrows():
        pid, h, path = r[cols['id']], structs[i], ''
        n_md, n_st, n_ok, status = 0, 0, 0, ''
        if pid not in data:
            status = 'no force data'
        elif h is None or 'seq' not in h:
            n_md, status = len(data[pid][0]), 'no structure'
        else:
            X, cov = build_array(data[pid], h['seq'])
            if fc.get('shuffle') == 'residues':
                X = shuffle_rows(X, pid, cfg['data'].get('split_seed', 0))
            n_md, n_st, n_ok = len(data[pid][0]), len(h['seq']), int(round(cov * len(h['seq'])))
            if cov <= 0 or cov < fc.get('min_coverage', 0.6):         # never an array without a single matched residue
                status = 'low coverage'
            else:
                st_tag = hashlib.md5(h['seq'].encode()).hexdigest()[:8]
                path = os.path.join(outdir, f'{pid}_{tag}_{st_tag}.npz')
                atomic.write(path, lambda f: np.savez_compressed(f, X=X))
                status = 'aligned' if n_ok == n_st == n_md else 'aligned, partly masked'
        why[status] = why.get(status, 0) + 1
        rows.append(dict(protein_id=pid, force_residues=n_md, structure_residues=n_st, matched=n_ok, status=status))
        files.append(path)
    have = sum(bool(p) for p in files)
    log(f'[forces] {have}/{len(files)} proteins have force arrays ({len(names)} channels): {why}')
    for r in rows:
        if not r['status'].startswith('aligned'):
            log(f'[forces] no force input for {r["protein_id"]}: {r["status"]}')
    log_path = os.path.join(outdir, f'alignment_{tag}.csv')           # one line per protein: how its force rows met its structure
    pd.DataFrame(rows).to_csv(log_path, index=False)
    log(f'[forces] per-protein alignment log: {log_path}')
    return files, names
