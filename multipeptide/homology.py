"""Which proteins are relatives: Smith-Waterman local alignment (BLOSUM62, affine gaps 11 + 1 per residue), scored in bits.

Proteins whose best local alignment reaches `bits` bits are put in one group, so the split never separates relatives. A bit score of 40
corresponds to about 30% identity over 100 residues, the range where homologs still share function labels; the earlier 4-mer rule only caught
about 55% identity and above. Pure numpy: every row of the dynamic-programming matrix is one vectorised step (the horizontal gap is a running
maximum), so 512 proteins (131k pairs) take a few minutes on a laptop; the result is cached.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import os
from multiprocessing import Pool

import numpy as np

from . import atomic

ORDER = 'ARNDCQEGHILKMFPSTWYV'
N_AA = len(ORDER) + 1                   # the 20 amino acids and one index for any other letter (embeddings of residue types)
_B62 = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4"""
BLOSUM62 = np.array([[int(v) for v in row.split()] for row in _B62.strip().splitlines()], dtype=np.int32)
OPEN, EXT = 11, 1                       # a gap of n residues costs OPEN + n * EXT
LAMBDA, K = 0.267, 0.041                # Karlin-Altschul constants of BLOSUM62 with these gap costs
_IDX = {a: i for i, a in enumerate(ORDER)}


def encode(seq):
    """Amino-acid string -> indices (any other letter counts as the average residue, index 0 scored below)."""
    return np.array([_IDX.get(c, -1) for c in seq], dtype=np.int64)


def _sub(a, b):
    """Substitution scores of a (rows) against b (columns); unknown residues score -1 against everything."""
    s = np.full((len(a), len(b)), -1, dtype=np.int32)
    ka, kb = a >= 0, b >= 0
    s[np.ix_(ka, kb)] = BLOSUM62[np.ix_(a[ka], b[kb])]
    return s


def sw_score(a, b):
    """Best local alignment score of two encoded sequences (raw units of BLOSUM62)."""
    if len(a) > len(b):
        a, b = b, a                                                   # rows = the shorter sequence: fewer numpy steps
    sub = _sub(a, b)
    nb = len(b)
    k = np.arange(nb, dtype=np.int32) * EXT
    neg = -10 ** 6
    h_prev = np.zeros(nb + 1, dtype=np.int32)
    e = np.full(nb, neg, dtype=np.int32)
    best = 0
    for i in range(len(a)):
        e = np.maximum(e - EXT, h_prev[1:] - (OPEN + EXT))             # gap running down the column
        h0 = np.maximum(np.maximum(h_prev[:-1] + sub[i], e), 0)
        f = np.full(nb, neg, dtype=np.int32)                           # gap running along the row, from the best earlier cell
        if nb > 1:
            f[1:] = np.maximum.accumulate(h0 + k)[:-1] - (OPEN + EXT) - k[:-1]
        h = np.maximum(h0, f)
        best = max(best, int(h.max()))
        h_prev[1:] = h
    return best


def bits(raw):
    return (LAMBDA * raw - math.log(K)) / math.log(2)


_SEQS = []


def _init(seqs):
    _SEQS[:] = seqs


def _score_pair(ij):
    i, j = ij
    return bits(sw_score(_SEQS[i], _SEQS[j]))


def pair_bits(seqs, workers=None):
    """-> {(i, j): bit score} for every pair i < j (identical sequences are scored by the same alignment)."""
    enc = [encode(s) for s in seqs]
    pairs = list(itertools.combinations(range(len(seqs)), 2))
    workers = workers or os.cpu_count() or 1
    if len(pairs) < 2000 or workers == 1:
        _init(enc)
        return {p: _score_pair(p) for p in pairs}
    with Pool(workers, initializer=_init, initargs=(enc,)) as pool:
        vals = pool.map(_score_pair, pairs, chunksize=256)
    return dict(zip(pairs, vals))


def related_pairs(seqs, min_bits, cache_dir=None, workers=None):
    """-> list of (i, j, bits) with bits >= min_bits. The scores of all pairs are cached (keyed by the sequences) so a different threshold
    costs nothing."""
    key = hashlib.md5('|'.join(seqs).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, 'homology', f'pairs_{len(seqs)}_{key}.npz') if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path)
        ii, jj, bb = z['i'], z['j'], z['bits']
    else:
        pb = pair_bits(seqs, workers)
        ii, jj = (np.array(v, dtype=np.int32) for v in zip(*pb)) if pb else (np.zeros(0, np.int32),) * 2
        bb = np.array(list(pb.values()), dtype=np.float32)
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            atomic.write(path, lambda f: np.savez_compressed(f, i=ii, j=jj, bits=bb))
    keep = bb >= min_bits
    return list(zip(ii[keep].tolist(), jj[keep].tolist(), bb[keep].tolist()))


def components(n, edges):
    """Connected components of a graph on n nodes -> one root index per node: nodes joined by any chain of edges (i, j, ...) share a root."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in edges:
        parent[find(e[0])] = find(e[1])
    return [find(i) for i in range(n)]
