"""Force fingerprints as a per-residue modality named `force`.

Input: the table written by normalize_features.py (aksimentievlab/force-fingerprint-analysis): one row per residue, a `system` column (= the
protein id of your table), `resname`, and many feature columns plus their class-normalised `<feature>_z` versions.

For each protein the rows are aligned (sequence alignment of the MD residue names) to the C-alpha residues of the structure the model uses,
because every per-residue array is indexed on the structure. Structure residues with no MD residue (the simulated systems are often truncated
at the tails) are NaN = masked, never filled. NaN feature values (dihedrals that are not defined, rare residue classes) become 0 and the
three chi / side-chain-axis columns also get a missing-value flag channel. A protein whose structure is covered less than `forces.min_coverage`
gets no force input. Arrays are written to <cache_dir>/forces/ and read by the normal per-residue array path (features.py)."""
import difflib
import hashlib
import os

import numpy as np
import pandas as pd

from .structure import AA3

RES3 = {**AA3, 'HSD': 'H', 'HSE': 'H', 'HSP': 'H', 'HID': 'H', 'HIE': 'H', 'HIP': 'H', 'CYX': 'C', 'CYM': 'C', 'ASH': 'D', 'GLH': 'E', 'LYN': 'K'}
ID_COLS = {'system', 'source', 'segid', 'resid', 'resname', 'terminus', 'res_class'}
# virial_* are checks that the force and coordinate data are consistent: not channels
GROUPS = {'stiffness': ('stiff_', 'stiffness_ratio'), 'coupling': ('coupling_',), 'facf': ('facf_',), 'chi': ('chi1_', 'chi2_'),
          'kurtosis': ('force_kurtosis', 'pos_kurtosis'), 'slow': ('slow_',), 'motion': ('pos_msf',)}
FLAG_SOURCES = ('chi1_stiffness', 'chi2_stiffness', 'stiff_axis_cb_cos')
_CACHE = {}


def channel_names(columns, suffix='_z', groups=None):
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
    key = (os.path.abspath(fc['tsv']), fc.get('suffix', '_z'), tuple(fc.get('groups') or ()))
    if key in _CACHE:
        return _CACHE[key]
    head = pd.read_csv(fc['tsv'], sep='\t', nrows=0).columns
    sfx = fc.get('suffix', '_z')
    chans = channel_names(list(head), sfx, fc.get('groups'))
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


def has_data(fc, ids):
    """Boolean array over `ids`: which proteins appear in the force table."""
    known = load(fc)[0]
    return np.array([i in known for i in ids])


def attach(df, cols, structs, cfg, use_struct, log=print):
    """Add df['__force_file'] (path of the protein's force array, '' = none) and register the `force` feature group
    (unless forces.modality is false: then the force table only chooses the proteins). Arrays need the structure, so without one nothing is built."""
    fc = cfg['forces']
    if fc.get('modality', True) and not any(f.get('name') == 'force' for f in cfg.get('features') or []):
        cfg['features'] = (cfg.get('features') or []) + [dict(name='force', file_column='__force_file')]
    df['__force_file'] = prepare(df, cols, structs, cfg, log)[0] if use_struct else ''


def prepare(df, cols, structs, cfg, log=print):
    """Write one array per protein; -> (list of file paths ('' = none), keep mask). structs[i] is the resolved structure (with `seq`) or None."""
    fc = cfg['forces']
    data, names = load(fc)
    outdir = os.path.join(cfg['data']['cache_dir'], 'forces')
    os.makedirs(outdir, exist_ok=True)
    tag = hashlib.md5(('|'.join(names) + str(fc.get('suffix')) + str(fc.get('groups')) + os.path.abspath(fc['tsv'])).encode()).hexdigest()[:8]
    files, why = [], {}
    for i, r in df.iterrows():
        pid, h, path = r[cols['id']], structs[i], ''
        if pid not in data:
            why['no force data'] = why.get('no force data', 0) + 1
        elif h is None or 'seq' not in h:
            why['no structure'] = why.get('no structure', 0) + 1
        else:
            X, cov = build_array(data[pid], h['seq'])
            if cov <= 0 or cov < fc.get('min_coverage', 0.6):         # never an array without a single matched residue
                why['low coverage'] = why.get('low coverage', 0) + 1
            else:
                path = os.path.join(outdir, f'{pid}_{tag}.npz')
                np.savez_compressed(path, X=X)
        files.append(path)
    have = sum(bool(p) for p in files)
    log(f'[forces] {have}/{len(files)} proteins have force arrays ({len(names)} channels)' + (f'; without: {why}' if why else ''))
    return files, names
