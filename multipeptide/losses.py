import itertools
import math

import torch
import torch.nn.functional as F


def info_nce(za, zb, scale, groups):
    """Symmetric InfoNCE between two modalities of the same proteins (positive = same protein).
    Proteins of the same group (close homologs) are masked out of the negatives."""
    n = za.shape[0]
    if n < 2:
        return za.new_zeros(())
    same = (groups.unsqueeze(0) == groups.unsqueeze(1)) & ~torch.eye(n, dtype=torch.bool, device=za.device)
    logits = (scale * za @ zb.T).masked_fill(same, -1e4)
    tgt = torch.arange(n, device=za.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))


def cube_nce(za, zb, zc, scale, groups):
    """Three-way InfoNCE for the same proteins seen through three inputs: the positive is the triple (i, i, i), the negatives are all the other
    triples. A triple scores the mean of its three pair cosines, so the scale is the one of the pair terms. For each input in turn and each
    protein i, a softmax over the N x N triples that fix that input at i must pick (i, i). Triples in which two different proteins belong to
    one group (close homologs) are masked. The cost grows as N^3 (32 proteins: 32,768 triples)."""
    n = za.shape[0]
    if n < 2:
        return za.new_zeros(())
    logits = scale * ((za @ zb.T)[:, :, None] + (za @ zc.T)[:, None, :] + (zb @ zc.T)[None, :, :]) / 3
    same = (groups.unsqueeze(0) == groups.unsqueeze(1)) & ~torch.eye(n, dtype=torch.bool, device=za.device)
    logits = logits.masked_fill(same[:, :, None] | same[:, None, :] | same[None, :, :], -1e4)
    tgt = torch.arange(n, device=za.device) * (n + 1)                      # flat index of (i, i) in an N x N slice
    return (F.cross_entropy(logits.reshape(n, n * n), tgt) + F.cross_entropy(logits.permute(1, 0, 2).reshape(n, n * n), tgt)
            + F.cross_entropy(logits.permute(2, 0, 1).reshape(n, n * n), tgt)) / 3


def align_loss(out, groups, mode='pairs', influence=None):
    """The contrastive term over the inputs in `out['z']` (only proteins that have all the inputs of a term), so seq / struct / force share one
    space. mode 'pairs': the mean symmetric InfoNCE over every pair of inputs; 'cube': the mean three-way InfoNCE over every triple of inputs
    (a model with fewer than three inputs has no triple and uses the pairs); 'both': the mean of the two. `influence` maps an input to its
    weight (missing = 1): a term is scaled by the product of the weights of its inputs, so 0 switches an input's teaching off."""
    assert mode in ('pairs', 'cube', 'both'), f'loss.align must be pairs, cube or both, not {mode!r}'
    w = influence or {}
    mods = list(out['z'])

    def term(loss, ms):
        return math.prod(w.get(m, 1.0) for m in ms) * loss
    pairs, cubes = [], []
    if mode != 'cube' or len(mods) < 3:
        for ms in itertools.combinations(mods, 2):
            ok = out['avail'][ms[0]] & out['avail'][ms[1]]
            if ok.sum() >= 2:
                pairs.append(term(info_nce(out['z'][ms[0]][ok], out['z'][ms[1]][ok], out['scale'], groups[ok]), ms))
    if mode != 'pairs' and len(mods) >= 3:
        for ms in itertools.combinations(mods, 3):
            ok = out['avail'][ms[0]] & out['avail'][ms[1]] & out['avail'][ms[2]]
            if ok.sum() >= 2:
                cubes.append(term(cube_nce(*(out['z'][m][ok] for m in ms), out['scale'], groups[ok]), ms))
    parts = [torch.stack(p).mean() for p in (pairs, cubes) if p]
    return torch.stack(parts).mean() if parts else groups.new_zeros((), dtype=torch.float)


def distill_loss(out, targets, temp=1.0):
    """Teaching by imitation: the sequence-only score of every target must match the model's combined score of the same forward pass (the structure and
    force scores visible), which is held fixed. With the residual head the sequence-only score is the sequence expert, which is exactly what is deployed
    when only the sequence is given. Where no other input is visible the two scores are equal and nothing is learned. The combined score is the label loss's
    business; this term only removes the incentive for the sequence path to leave to the other inputs what they could tell it."""
    ls = [t.distill(out['expert']['seq'][t.name], out['logits'][t.name], temp) for t in targets]
    return torch.stack(ls).mean() if ls else out['scale'] * 0


def soft_target_loss(out, teacher, targets, temp=1.0):
    """Distillation from another model (train.kd_folds): the prediction of every target must match the teacher's logits `teacher` [B, sum of the outputs],
    in the targets' order, at temperature `temp`."""
    ls = [t.distill(out['logits'][t.name], lg, temp) for t, lg in zip(targets, torch.split(teacher, [max(t.dim, 1) for t in targets], -1))]
    return torch.stack(ls).mean() if ls else out['scale'] * 0


def task_loss(out, batch, targets):
    """Mean over the targets that have labelled rows in the batch (missing labels are masked, not imputed)."""
    ls = [l for t in targets if (l := t.loss(out['logits'][t.name], batch['y'][t.name], batch['m'][t.name])) is not None]
    return torch.stack(ls).mean() if ls else out['scale'] * 0


def expert_loss(out, batch, targets, only=None):
    """Auxiliary loss: every modality's expert head must predict the targets *on its own* (only rows where that modality exists).
    This keeps a gradient flowing into each encoder even when the other modalities already fit the training set."""
    ls = [l for m, lg in out.get('expert', {}).items() if only is None or m in only for t in targets
          if (l := t.loss(lg[t.name], batch['y'][t.name], batch['m'][t.name] & out['avail'][m])) is not None]
    return torch.stack(ls).mean() if ls else out['scale'] * 0
