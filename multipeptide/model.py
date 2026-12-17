import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .homology import N_AA


def view_mask(mask, p, training):
    """Random residue dropout used as a data-augmentation 'view' (training only; always keeps >= 1 residue)."""
    if not training or p <= 0:
        return mask
    keep = mask & (torch.rand(mask.shape, device=mask.device) > p)
    return torch.where(keep.any(1, keepdim=True), keep, mask)


# ----------------------------------------------------------------------------- pooling
INIT_TEMPERATURE, MAX_LOGIT_SCALE = 0.07, 100.0      # contrastive temperature start (CLIP's value) and cap on the learned logit scale


class AttnPool(nn.Module):
    """Masked attention pooling (+ masked mean). Optional guidance:
       * `prior` [B,L]: per-residue weights in [0,1] (any per-residue annotation), added as a log-prior to the attention logits;
       * `guide` [B,G]: a per-protein vector (the InterPro-domain embedding) that queries the residue states, so the pooling
         attends to the residues that fit the protein's known domains (DPFunc-style domain-guided attention)."""
    def __init__(self, dim, guide_dim=None):
        super().__init__()
        self.dim = dim
        self.score = nn.Linear(dim, 1)
        self.key = nn.Linear(dim, dim) if guide_dim else None
        self.query = nn.Linear(guide_dim, dim) if guide_dim else None
        self.out = nn.Linear(2 * dim, dim)

    def forward(self, h, mask, prior=None, guide=None):
        s = self.score(h).squeeze(-1)
        if guide is not None and self.key is not None:
            s = s + (self.key(h) * self.query(guide).unsqueeze(1)).sum(-1) / math.sqrt(self.dim)
        if prior is not None:
            s = s + torch.log(prior.clamp(min=1e-3))
        a = s.masked_fill(~mask, float('-inf')).softmax(-1)
        att = (a.unsqueeze(-1) * h).sum(1)
        mean = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.out(torch.cat([att, mean], -1))


# ----------------------------------------------------------------------------- sequence
class SeqEncoder(nn.Module):
    """Frozen protein-language-model residue embeddings -> projection -> Transformer -> pooled vector."""
    def __init__(self, dim, layers, heads, dropout, plm_dim, max_len=1024, view_drop=0.0):
        super().__init__()
        self.view_drop = view_drop
        self.inp = nn.Sequential(nn.LayerNorm(plm_dim), nn.Linear(plm_dim, dim), nn.Dropout(dropout))
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.pool = AttnPool(dim)

    def forward(self, batch):
        mask = view_mask(batch['mask'], self.view_drop, self.training)
        x = self.inp(batch['plm'])
        x = x + self.pos(torch.arange(x.shape[1], device=x.device))
        return self.pool(self.norm(self.enc(x, src_key_padding_mask=~mask)), mask)


class PooledSeqEncoder(nn.Module):
    """Frozen protein-language-model residue embeddings -> mean over the residues -> small MLP (seq_encoder.kind=pooled). The read-out a linear probe
    on the mean embedding uses, with a few hundred thousand weights instead of the transformer's millions."""
    def __init__(self, dim, dropout, plm_dim, view_drop=0.0):
        super().__init__()
        self.view_drop = view_drop
        self.net = nn.Sequential(nn.LayerNorm(plm_dim), nn.Linear(plm_dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def forward(self, batch):
        m = view_mask(batch['mask'], self.view_drop, self.training).unsqueeze(-1).to(batch['plm'].dtype)
        return self.net((batch['plm'] * m).sum(1) / m.sum(1).clamp(min=1))


# ----------------------------------------------------------------------------- graph
def run_layers(layers, h, args, ckpt):
    """Apply the message-passing layers. ckpt (train.grad_checkpoint): recompute each layer's activations in the backward pass instead of storing them
    (about 2x the compute for a fraction of the memory: lets much deeper/wider graph networks train at the same batch size). Frozen layers store nothing anyway."""
    for layer in layers:
        if ckpt and torch.is_grad_enabled() and any(p.requires_grad for p in layer.parameters()):
            h = checkpoint(layer, h, *args, use_reentrant=False)
        else:
            h = layer(h, *args)
    return h


def rbf(d, n, max_dist):
    mu = torch.linspace(0, max_dist, n, device=d.device)
    return torch.exp(-((d.unsqueeze(-1) - mu) / (max_dist / n)) ** 2)


def ca_geometry(xyz, mask):
    """SE(3)-invariant per-residue backbone features from the CA trace (angle & torsion sin/cos)."""
    v = F.normalize(xyz[:, 1:] - xyz[:, :-1], dim=-1, eps=1e-6)
    B, L, _ = xyz.shape
    feats = xyz.new_zeros(B, L, 4)
    ang = torch.acos((-v[:, :-1] * v[:, 1:]).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6))
    feats[:, 1:-1, 0], feats[:, 1:-1, 1] = torch.sin(ang), torch.cos(ang)
    b0, b1, b2 = -v[:, :-2], v[:, 1:-1], v[:, 2:]
    b1n = F.normalize(b1, dim=-1, eps=1e-6)
    p = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
    q = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
    tor = torch.atan2((torch.cross(b1n, p, dim=-1) * q).sum(-1), (p * q).sum(-1))
    feats[:, 1:-2, 2], feats[:, 1:-2, 3] = torch.sin(tor), torch.cos(tor)
    ok1 = mask & F.pad(mask[:, 1:], (0, 1))
    ok2 = ok1 & F.pad(mask[:, 2:], (0, 2))
    feats[..., :2] *= ok1.unsqueeze(-1)
    feats[..., 2:] *= ok2.unsqueeze(-1)
    return feats


class EdgeBuilder(nn.Module):
    """Dense neighbour lists [B,L,K] with invariant edge features.
    Edge set = structural contacts (k nearest CA within `cutoff` A; DPFunc uses 10 A)
             U optional top-`kc` coupling partners from a pairwise matrix C (typed, so long-range
               couplings are not lost when they are not structural contacts).
    Edge feature = RBF(distance) | clipped sequence offset | coupling value | edge type."""
    def __init__(self, k, cutoff, n_rbf, max_dist, kc=0):
        super().__init__()
        self.k, self.cutoff, self.n_rbf, self.max_dist, self.kc = k, cutoff, n_rbf, max_dist, kc
        self.off = nn.Embedding(65, 16)
        self.typ = nn.Embedding(2, 4)
        self.edge_dim = n_rbf + 16 + 1 + 4

    def forward(self, xyz, mask, C=None):
        B, L, _ = xyz.shape
        d = torch.cdist(xyz, xyz).masked_fill(~(mask.unsqueeze(1) & mask.unsqueeze(2)), float('inf'))
        k = min(self.k, L)
        dist, nbr = d.topk(k, dim=-1, largest=False)
        nmask = torch.isfinite(dist) & mask.unsqueeze(-1)
        if self.cutoff:
            nmask = nmask & ((dist <= self.cutoff) | (nbr == torch.arange(L, device=xyz.device).view(1, L, 1)))
        etype = torch.zeros_like(nbr)
        if C is not None and self.kc:
            c = C.abs().masked_fill(~(mask.unsqueeze(1) & mask.unsqueeze(2)), -1.0)
            c = c.masked_fill(torch.eye(L, dtype=torch.bool, device=xyz.device).unsqueeze(0), -1.0)
            kc = min(self.kc, L)
            cv, cn = c.topk(kc, dim=-1)
            bi = torch.arange(B, device=xyz.device).view(B, 1, 1)
            cd = d[bi, torch.arange(L, device=xyz.device).view(1, L, 1), cn]
            nbr = torch.cat([nbr, cn], 2)
            dist = torch.cat([dist, cd], 2)
            nmask = torch.cat([nmask, (cv >= 0) & mask.unsqueeze(-1) & torch.isfinite(cd)], 2)
            etype = torch.cat([etype, torch.ones_like(cn)], 2)
        dist = torch.where(nmask, dist, torch.zeros_like(dist))
        idx = torch.arange(L, device=xyz.device).view(1, L, 1)
        off = (nbr - idx).clamp(-32, 32) + 32
        bi = torch.arange(B, device=xyz.device).view(B, 1, 1)
        cval = C[bi, idx.expand(B, L, 1), nbr].unsqueeze(-1) if C is not None else torch.zeros_like(dist).unsqueeze(-1)
        e = torch.cat([rbf(dist, self.n_rbf, self.max_dist), self.off(off), cval, self.typ(etype)], -1)
        return e, nbr, nmask


class GeoLayer(nn.Module):
    """Edge-conditioned attention message passing over dense neighbour lists."""
    def __init__(self, dim, edge_dim, heads, dropout):
        super().__init__()
        self.heads, self.dh = heads, dim // heads
        self.q, self.k, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.e = nn.Linear(edge_dim, dim)
        self.o = nn.Linear(dim, dim)
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, nbr, nmask):
        B, L, K = nbr.shape
        x = self.n1(h)
        bi = torch.arange(B, device=h.device).view(B, 1, 1)
        eh = self.e(e)
        q = self.q(x).view(B, L, 1, self.heads, self.dh)
        k = (self.k(x)[bi, nbr] + eh).view(B, L, K, self.heads, self.dh)
        v = (self.v(x)[bi, nbr] + eh).view(B, L, K, self.heads, self.dh)
        s = (q * k).sum(-1) / math.sqrt(self.dh)
        s = torch.nan_to_num(s.masked_fill(~nmask.unsqueeze(-1), float('-inf')).softmax(2))
        h = h + self.drop(self.o((s.unsqueeze(-1) * v).sum(2).reshape(B, L, -1)))
        return h + self.drop(self.ff(self.n2(h)))


class StructEncoder(nn.Module):
    """Residue contact graph (CA-CA < cutoff) -> invariant geometric GNN -> pooled readout (domain-guided when a domain embedding is given).
    Residue features are geometry only (distances, sequence offsets, backbone angles/torsions): the branch cannot see residue identity, so
    sequence<->structure alignment is a genuine cross-modal task and the structure may come from any source. The only non-geometric input
    is an optional InterPro-domain guide of the pooling (off by default: structure.domains=false → naive GNN). With struct_encoder.residue_type the
    residue's amino-acid type is added too (an embedding): the branch then also reads the sequence of the structure's chain, so it is no longer an
    independent view of the protein and the contrastive loss must be off (the pipeline checks)."""
    def __init__(self, g, dropout, guide_dim=None, view_drop=0.0, ckpt=False):
        super().__init__()
        self.view_drop, self.ckpt = view_drop, ckpt
        dim = g['dim']
        self.aa = nn.Embedding(N_AA, dim) if g.get('residue_type') else None
        self.geo = nn.Linear(4, dim)
        self.node0 = nn.Parameter(torch.zeros(dim))
        self.edges = EdgeBuilder(g['k_neighbors'], g.get('cutoff', 10.0), g['rbf'], g['max_dist'])
        self.layers = nn.ModuleList(GeoLayer(dim, self.edges.edge_dim, g['heads'], dropout) for _ in range(g['layers']))
        self.norm = nn.LayerNorm(dim)
        self.pool = AttnPool(dim, guide_dim)

    def forward(self, batch, guide=None):
        xyz, mask = batch['sxyz'], view_mask(batch['smask'], self.view_drop, self.training)
        e, nbr, nmask = self.edges(xyz, mask)
        h = self.geo(ca_geometry(xyz, batch['smask'])) + self.node0
        if self.aa is not None:
            h = h + self.aa(batch['saa'])
        h = run_layers(self.layers, h, (e, nbr, nmask), self.ckpt)
        return self.pool(self.norm(h), mask, guide=guide)


class TabularEncoder(nn.Module):
    """Vector of table columns (standardised values + missing flags) -> readout."""
    def __init__(self, in_dim, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def forward(self, f, batch=None):
        return self.net(f['x'])


class ArrayEncoder(nn.Module):
    """Per-residue values from files (indexed on the structure's residues) -> readout. Values are embedded, refined by a GNN on the structure's
    contact graph (+ typed edges to the strongest `pair` partners when given), then pooled with the optional residue `prior`;
    an optional protein-level `vec` is added to the readout. Which keys exist is decided by the data, not by the code."""
    def __init__(self, st, dim, g, dropout=0.1, layers=2, heads=4, k_pair=8, ckpt=False, residue_type=False):
        super().__init__()
        self.ckpt = ckpt
        self.aa = nn.Embedding(N_AA, dim) if residue_type else None            # force_encoder.residue_type: the residue's amino-acid type, as for the structure network
        self.inp = nn.Sequential(nn.Linear(st['dim'] + 1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.edges = EdgeBuilder(g['k_neighbors'], g.get('cutoff', 10.0), g['rbf'], g['max_dist'], kc=k_pair if st['has_pair'] else 0)
        self.layers = nn.ModuleList(GeoLayer(dim, self.edges.edge_dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.pool = AttnPool(dim)
        self.vec = nn.Sequential(nn.Linear(st['vec_dim'], dim), nn.GELU()) if st['vec_dim'] else None

    def forward(self, f, batch):
        mask = batch['smask']
        h = self.inp(torch.cat([f['x'], f['xmask'].unsqueeze(-1).float()], -1))
        if self.aa is not None:
            h = h + self.aa(batch['saa'])
        e, nbr, nmask = self.edges(batch['sxyz'], mask, f.get('pair'))
        h = run_layers(self.layers, h, (e, nbr, nmask), self.ckpt)
        m = mask & f['xmask']
        m = torch.where(m.any(1, keepdim=True), m, mask)               # never an all-masked row
        out = self.pool(self.norm(h), m, prior=f['prior'])
        return out if self.vec is None else out + self.vec(f['vec'])


# ----------------------------------------------------------------------------- pooled encoders (no message passing)
POOL_STATS = ('mean', 'std', 'p10', 'p90')
LENGTH_REF, COMPOSITION_SCALE = 256.0, 10.0           # length enters as log2(n / 256); amino-acid fractions (about 0.05 each) are scaled to about 0.5


def masked_stats(x, m, stats=POOL_STATS):
    """x [B, L, C] values, m [B, L] the residues that count (or [B, L, C]: per channel) -> [B, len(stats) * C]: the mean, standard deviation and 10% / 90%
    quantiles of every channel over its counted residues, in the order of `stats`. A channel with no counted residue gives zeros."""
    if not stats:
        return x.new_zeros(x.shape[0], 0)
    m = m if m.dim() == 3 else m.unsqueeze(-1).expand_as(x)
    mf = m.to(x.dtype)
    n = mf.sum(1).clamp(min=1)
    mean = (x * mf).sum(1) / n
    out = {'mean': mean}
    if 'std' in stats:
        out['std'] = (((x - mean.unsqueeze(1)) ** 2 * mf).sum(1) / n).sqrt()
    if 'p10' in stats or 'p90' in stats:
        out['p10'], out['p90'] = masked_quantiles(x, m, (0.1, 0.9))
    return torch.cat([out[k] for k in stats], -1)


def masked_quantiles(x, m, qs):
    """x [B, L, C], m [B, L] or [B, L, C] -> one [B, C] tensor per q of `qs`: the linearly interpolated quantile of each channel over its counted residues
    (zeros when none). Sort-based, because torch.nanquantile returns wrong values on the Apple GPU backend."""
    m = m if m.dim() == 3 else m.unsqueeze(-1).expand_as(x)
    n = m.sum(1)                                                                 # [B, C]
    xs = x.masked_fill(~m, float('inf')).sort(1).values                          # the counted values first, ascending
    out = []
    for q in qs:
        pos = q * (n - 1).clamp(min=0).to(x.dtype)
        lo, hi = pos.floor().long(), pos.ceil().long()
        w = pos - lo.to(x.dtype)
        a, b = (xs.gather(1, i.unsqueeze(1)).squeeze(1) for i in (lo, hi))
        out.append(torch.where(n > 0, a + w * (b - a), torch.zeros_like(a)))
    return out


def size_features(smask, saa, length, composition):
    """[B, length + composition]: log2 of the number of residues of the structure's chain relative to 256, and its amino-acid fractions (N_AA types)."""
    n = smask.sum(1, keepdim=True).clamp(min=1).float()
    parts = []
    if length:
        parts.append(torch.log2(n / LENGTH_REF))
    if composition:
        hist = (F.one_hot(saa.clamp(max=N_AA - 1), N_AA).float() * smask.unsqueeze(-1)).sum(1)
        parts.append(COMPOSITION_SCALE * hist / n)
    return torch.cat(parts, -1) if parts else n.new_zeros(smask.shape[0], 0)


def residue_descriptors(xyz, mask):
    """Per-residue, SE(3)-invariant descriptors of a CA trace, all of order 1: the 4 backbone angle / torsion features, the CA neighbours within 8 and
    12 A (sequence separation > 2, divided by 16 and 32), and the distance from the centroid in units of the radius of gyration.
    -> ([B, L, 7], radius of gyration [B, 1])."""
    B, L, _ = xyz.shape
    mf = mask.unsqueeze(-1).float()
    n = mf.sum(1).clamp(min=1)
    rad = (xyz - (xyz * mf).sum(1, keepdim=True) / n.unsqueeze(1)).norm(dim=-1)
    rg = ((rad ** 2 * mask).sum(1, keepdim=True) / n).sqrt().clamp(min=1e-3)
    idx = torch.arange(L, device=xyz.device)
    near = torch.cdist(xyz, xyz).unsqueeze(-1) < torch.tensor([8.0, 12.0], device=xyz.device)                 # [B, L, L, 2]
    near = near & ((idx[:, None] - idx[None]).abs() > 2)[None, :, :, None] & mask[:, None, :, None]
    desc = torch.cat([ca_geometry(xyz, mask), near.sum(2).float() / torch.tensor([16.0, 32.0], device=xyz.device), (rad / rg).unsqueeze(-1)], -1) * mf
    return desc, rg


class PooledStructEncoder(nn.Module):
    """Structure as one short vector: the mean, standard deviation and 10% / 90% quantiles over residues of the CA descriptors (backbone angles, contact
    counts, radial position), plus the chain's size and compactness, read by a small MLP. There is no message passing, so the network has thousands of
    weights, not millions: the size that 400 training proteins can fit. Like the graph network it sees geometry only; struct_encoder.residue_type adds
    the amino-acid composition (then the branch is no longer independent of the sequence: residual head only)."""
    def __init__(self, g, dropout, view_drop=0.0):
        super().__init__()
        self.view_drop, self.typed = view_drop, bool(g.get('residue_type'))
        dim = g['dim']
        self.net = nn.Sequential(nn.Linear(4 * 7 + 2 + (N_AA if self.typed else 0), dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def forward(self, batch, guide=None):
        assert guide is None, 'the pooled structure encoder has no domain-guided pooling (structure.domains must be false)'
        xyz, mask = batch['sxyz'], view_mask(batch['smask'], self.view_drop, self.training)
        desc, rg = residue_descriptors(xyz, mask)
        n = mask.sum(1, keepdim=True).clamp(min=1).float()
        glob = torch.cat([torch.log2(n / LENGTH_REF), rg / (2.2 * n ** 0.38) - 1], -1)                  # size, and compactness (a globular chain has Rg ~ 2.2 n^0.38 A)
        x = [masked_stats(desc, mask), glob]
        if self.typed:
            x.append(size_features(batch['smask'], batch['saa'], False, True))
        return self.net(torch.cat(x, -1))


class PooledArrayEncoder(nn.Module):
    """Per-residue values from files (the force channels) as one short vector: the statistics `stats` of every channel over the residues that have values
    (mean, std, p10, p90), read by a small MLP. A channel that is undefined for some residue types (chi1 / chi2 / the side-chain axis: no side chain, no
    chi2) has a missing-value flag in the files (`missing_flags` of the feature state); its statistics are taken over the residues where it is defined, and
    the flags themselves are not an input: they are functions of the amino-acid type, so their means are the chain's composition, which the sequence encoder
    knows and through which the contrastive term could match a protein's sequence to its force input without any physics. The extra entries of `stats` replace
    or add inputs that do not depend on the values: 'length' and 'composition' (the size and amino-acid fractions of the structure's chain). With only those
    two it is the length + composition control of the study. force_encoder.residue_type adds the composition. A protein-level `vec` is appended when the
    files have one; the residue `prior` is not used."""
    def __init__(self, st, dim, dropout, stats=POOL_STATS, residue_type=False):
        super().__init__()
        self.stats = [x for x in stats if x in POOL_STATS]
        self.length, self.comp = 'length' in stats, 'composition' in stats or bool(residue_type)
        unknown = [x for x in stats if x not in (*POOL_STATS, 'length', 'composition')]
        assert not unknown, f'force_encoder.stats: unknown entries {unknown}; choose from {[*POOL_STATS, "length", "composition"]}'
        flags = [(int(i), int(j)) for i, j in st.get('missing_flags') or []]          # (flag channel, the channel it flags or -1)
        keep = [c for c in range(st['dim']) if c not in {i for i, _ in flags}]
        pos = {j: k for k, (_, j) in enumerate(flags) if j >= 0}
        mean, std = (np.asarray(st[k], np.float32) if flags else None for k in ('mean', 'std'))
        self.register_buffer('keep', torch.tensor(keep, dtype=torch.long), persistent=False)
        self.register_buffer('flag_cols', torch.tensor([i for i, _ in flags], dtype=torch.long), persistent=False)
        self.register_buffer('flag_of', torch.tensor([pos.get(c, len(flags)) for c in keep], dtype=torch.long), persistent=False)   # len(flags) = never missing
        self.register_buffer('flag_thr', torch.tensor([(0.5 - mean[i]) / std[i] for i, _ in flags], dtype=torch.float32), persistent=False)   # flag 1 after standardising
        din = len(self.stats) * len(keep) + int(self.length) + N_AA * int(self.comp) + st['vec_dim']
        assert din > 0, 'force_encoder.stats selects no input'
        self.net = nn.Sequential(nn.Linear(din, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def channel_mask(self, f, m):
        """[B, L, kept channels]: the residues of `m` at which each kept channel is defined."""
        miss = f['x'][..., self.flag_cols] > self.flag_thr                          # [B, L, flags]
        miss = torch.cat([miss, miss.new_zeros(*miss.shape[:2], 1)], -1)
        return m.unsqueeze(-1) & ~miss[..., self.flag_of]

    def forward(self, f, batch):
        m = batch['smask'] & f['xmask']
        m = torch.where(m.any(1, keepdim=True), m, batch['smask'])               # never an all-masked row
        x = [masked_stats(f['x'][..., self.keep], self.channel_mask(f, m), self.stats), size_features(batch['smask'], batch['saa'], self.length, self.comp)]
        if f.get('vec') is not None:
            x.append(f['vec'])
        return self.net(torch.cat(x, -1))


# ----------------------------------------------------------------------------- heads / model
class Projection(nn.Module):
    """Residual projection head -> L2-normalised alignment embedding."""
    def __init__(self, din, dout, dropout):
        super().__init__()
        self.proj, self.fc = nn.Linear(din, dout), nn.Linear(dout, dout)
        self.drop, self.norm = nn.Dropout(dropout), nn.LayerNorm(dout)

    def forward(self, x):
        p = self.proj(x)
        return F.normalize(self.norm(p + self.drop(self.fc(F.gelu(p)))), dim=-1)


class MultiPeptide(nn.Module):
    """Modalities: seq | struct | any feature groups (tabular columns / array files).  Each modality m gives a readout h_m.

    Contrastive space : z_m = normalise(Projection(h_m)); symmetric InfoNCE between every pair of available modalities, or a three-way InfoNCE per triple
                        (loss.align; a frozen teacher's projection head stays trainable, see pipeline.fit_model).
    Prediction        : every modality has an expert head E_m, supervised on its own (auxiliary loss) so every encoder receives gradient even when
                        another modality already fits the training set. Two ways to combine them (model.head):
                        gated    : logits = MLP_int(h) + sum_m w_m * E_m, w_m a per-target softmax over the available modalities; MLP_int is
                                   zero-initialised, so training starts from the expert ensemble;
                        residual : logits = E_seq + sum_m g[logit, m] * E_m, one gain per output logit and modality, initialised at 0, so training
                                   starts from the sequence expert. No interaction MLP (trunk / int_head are then unused).
                        A modality outside `use`, absent for a protein or hidden by dropout has weight 0 in both."""
    def __init__(self, cfg, targets, n_domains=0, fstates=()):
        super().__init__()
        s, g, m, tr = cfg['seq_encoder'], cfg['struct_encoder'], cfg['model'], cfg['train']
        vd = tr.get('view_dropout', 0.0)
        self.use_struct = bool(cfg['structure']['use'])  # structures / coords are available
        # as_modality: when false, coords may still back force arrays, but there is no structure encoder/expert
        self.struct_modality = self.use_struct and bool(cfg['structure'].get('as_modality', True))
        self.fstates = {st['name']: st for st in fstates}
        dd = m.get('domain_dim', 64)
        use_domains = bool(cfg['structure'].get('domains', False)) and n_domains > 0 and self.struct_modality
        self.dom = nn.Sequential(nn.Linear(n_domains, dd), nn.GELU()) if use_domains else None
        self.enc, dims = nn.ModuleDict(), {}
        fdim = m.get('feature_dim', 64)
        assert s.get('kind', 'transformer') in ('transformer', 'pooled'), f"seq_encoder.kind must be 'transformer' or 'pooled', got {s.get('kind')!r}"
        self.enc['seq'] = (PooledSeqEncoder(s['dim'], m['dropout'], s['plm_dim'], view_drop=vd) if s.get('kind', 'transformer') == 'pooled' else
                           SeqEncoder(s['dim'], s['layers'], s['heads'], m['dropout'], s['plm_dim'], view_drop=vd))
        dims['seq'] = s['dim']
        if self.struct_modality:
            assert g.get('kind', 'graph') in ('graph', 'pooled'), f"struct_encoder.kind must be 'graph' or 'pooled', got {g.get('kind')!r}"
            if g.get('kind', 'graph') == 'pooled':
                assert self.dom is None, 'the pooled structure encoder has no domain-guided pooling: structure.domains must be false'
                self.enc['struct'] = PooledStructEncoder(g, m['dropout'], view_drop=vd)
            else:
                self.enc['struct'] = StructEncoder(g, m['dropout'], dd if self.dom is not None else None, view_drop=vd, ckpt=tr.get('grad_checkpoint', False))
            dims['struct'] = g['dim']
        fe = cfg.get('force_encoder') or {}                        # size of the per-residue array encoders (force fingerprints); tabular groups use feature_dim
        for name, st in self.fstates.items():
            assert st['kind'] == 'tabular' or self.use_struct, (
                f"feature group {name!r} holds per-residue arrays, which need structure coordinates "
                f"(structure.use must be true: --structure on; structure.as_modality may be false)")
            if st['kind'] == 'tabular':
                self.enc[name], dims[name] = TabularEncoder(2 * st['dim'], fdim, m['head_dropout']), fdim
            else:
                dims[name] = fe.get('dim', fdim)
                assert fe.get('kind', 'graph') in ('graph', 'pooled'), f"force_encoder.kind must be 'graph' or 'pooled', got {fe.get('kind')!r}"
                if fe.get('kind', 'graph') == 'pooled':
                    self.enc[name] = PooledArrayEncoder(st, dims[name], m['head_dropout'], fe.get('stats') or POOL_STATS, bool(fe.get('residue_type')))
                else:
                    self.enc[name] = ArrayEncoder(st, dims[name], g, m['head_dropout'], layers=fe.get('layers', 2), heads=fe.get('heads', 4),
                                                  ckpt=tr.get('grad_checkpoint', False), residue_type=bool(fe.get('residue_type')))
        self.mods = tuple(dims)
        self.dims = dims
        self.proj = nn.ModuleDict({k: Projection(d, m['proj_dim'], m['head_dropout']) for k, d in dims.items()})
        self.pre_norm = nn.ModuleDict({k: nn.LayerNorm(d) for k, d in dims.items()})
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / INIT_TEMPERATURE)))
        self.max_logit_scale = math.log(MAX_LOGIT_SCALE)
        self.mod_drop = m['modality_dropout']
        self.head = m.get('head', 'gated')
        assert self.head in ('gated', 'residual'), f"model.head must be 'gated' or 'residual', got {self.head!r}"
        self.residual = self.head == 'residual'
        self.drop_p = None
        self.targets = list(targets)
        self.outs = [max(t.dim, 1) for t in targets]
        tot = sum(dims.values())
        self.trunk = nn.Sequential(nn.Dropout(m['head_dropout']), nn.Linear(tot, tot), nn.GELU(), nn.Dropout(m['head_dropout']))
        self.int_head = nn.Linear(tot, sum(self.outs))
        nn.init.zeros_(self.int_head.weight); nn.init.zeros_(self.int_head.bias)
        self.expert = nn.ModuleDict({k: nn.Sequential(nn.Dropout(m['head_dropout']), nn.Linear(d, sum(self.outs))) for k, d in dims.items()})
        # gated: one gate per target column. residual: one gain per output logit × modality (per-GO-term for multilabel), init 0.
        self.gate = nn.Parameter(torch.zeros(sum(self.outs) if self.residual else len(targets), len(dims)))

    def _split(self, x):
        return {t.name: v for t, v in zip(self.targets, torch.split(x, self.outs, -1))}

    def needs_structure(self, k):
        """The structure model and every per-residue array group (indexed on the structure's residues) exist only for proteins that have a structure."""
        return k == 'struct' or (k in self.fstates and self.fstates[k]['kind'] == 'array')

    def available(self, batch):
        B = batch['mask'].shape[0]
        av = {'seq': torch.ones(B, dtype=torch.bool, device=batch['mask'].device)}
        if self.struct_modality:
            av['struct'] = batch['has_struct']
        for name in self.fstates:
            av[name] = batch['has'][name] & (batch['has_struct'] if self.needs_structure(name) else True)
        return av

    def expert_weights(self, keep):
        """Weights for combining experts; every weight is zero for a modality that is not kept.
        gated    -> [B, n_targets, M] softmax over the kept modalities.
        residual -> [B, n_logits, M]: the sequence expert has weight 1, every other modality its learned gain (0 at init).
                    A row without sequence (a teacher alone) gives every kept modality weight 1."""
        if not self.residual:
            gl = self.gate.unsqueeze(0).expand(len(keep), -1, -1).masked_fill(~keep.unsqueeze(1), float('-inf'))
            return torch.nan_to_num(torch.softmax(gl, -1))
        si = self.mods.index('seq')
        no_seq = ~keep[:, si]
        w = self.gate.unsqueeze(0).expand(len(keep), -1, -1)                      # [B,D,M] gains
        w = torch.where(no_seq.view(-1, 1, 1), torch.ones_like(w), w)
        w = torch.cat([w[:, :, :si], torch.ones_like(w[:, :, si:si + 1]), w[:, :, si + 1:]], 2)
        return w * keep.unsqueeze(1).float()

    def gain_penalty(self):
        """Mean |gain| of the non-sequence modalities (residual head); the sequence column of `gate` is unused."""
        cols = [i for i, k in enumerate(self.mods) if k != 'seq']
        return self.gate[:, cols].abs().mean()

    def set_drop(self, probs=None):
        """Per-modality probability of hiding a modality during training (default: model.modality_dropout for all).
        Used in the student phase so the head also learns the structure-free path (probs={'struct': 0.5})."""
        self.drop_p = None if probs is None else torch.tensor([float(probs.get(k, 0.0)) for k in self.mods])

    def residual_gains(self):
        """-> {target_name: {modality: array of per-class gains}} (residual head only; empty for gated)."""
        if not self.residual:
            return {}
        g = self.gate.detach().cpu()
        out, off = {}, 0
        for t, d in zip(self.targets, self.outs):
            block = g[off:off + d]
            out[t.name] = {m: block[:, i].numpy() for i, m in enumerate(self.mods) if m != 'seq'}
            off += d
        return out

    def forward(self, batch, use=None):
        """use: the modalities that run and may reach the prediction (ablation / deployment path). Default: all.
        Encoders outside `use` are not run, so they give no z and no expert output."""
        use = tuple(use) if use is not None else self.mods
        active = [k for k in self.mods if k in use]
        B = batch['mask'].shape[0]
        h = {}
        for k in active:
            if k == 'seq':
                h[k] = self.enc[k](batch)
            elif k == 'struct':
                h[k] = self.enc[k](batch, self.dom(batch['domain']) if self.dom is not None else None)
            else:
                h[k] = self.enc[k](batch['feat'][k], batch)
        z = {k: self.proj[k](v) for k, v in h.items()}
        av = self.available(batch)
        keep = torch.stack([av[k] & (k in use) for k in self.mods], 1)
        p = torch.full((len(self.mods),), float(self.mod_drop)) if self.drop_p is None else self.drop_p
        if self.training and float(p.max()) > 0:
            kept = keep & ~(torch.rand_like(keep.float()) < p.to(keep.device))
            if self.residual:
                si = self.mods.index('seq')
                kept[:, si] = keep[:, si]                                            # the sequence expert is the base: never hidden
            keep = torch.where(kept.any(1, keepdim=True), kept, keep)               # never drop everything
        hn = [self.pre_norm[k](h[k]) if k in h else torch.zeros(B, self.dims[k], device=keep.device) for k in self.mods]
        ex = torch.stack([self.expert[k](hn[i]) if k in h else torch.zeros(B, sum(self.outs), device=keep.device)
                          for i, k in enumerate(self.mods)], 1)                                      # [B,M,D]
        if self.training and 'oof' in batch:                  # cross-fitted teacher scores replace the frozen teacher's own (in-sample) scores of training proteins
            ex = torch.stack([batch['oof'][k] if k in batch['oof'] else ex[:, i] for i, k in enumerate(self.mods)], 1)
        w = self.expert_weights(keep)
        if self.residual:
            logit = (w.transpose(1, 2) * ex).sum(1)          # E_seq + sum_m gain[logit,m] * E_m (no interaction MLP)
        else:
            x = self.trunk(torch.cat([a * keep[:, i:i + 1] for i, a in enumerate(hn)], -1))
            logit = self.int_head(x)
            per_t = torch.split(ex, self.outs, -1)
            logit = logit + torch.cat([(w[:, ti].unsqueeze(-1) * per_t[ti]).sum(1) for ti in range(len(self.outs))], -1)
        return dict(h=h, z=z, avail=av, scale=self.logit_scale.clamp(max=self.max_logit_scale).exp(), gate=w,
                    expert={k: self._split(ex[:, i]) for i, k in enumerate(self.mods) if k in h}, logits=self._split(logit))
