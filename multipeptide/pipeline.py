import copy
import time
import functools
import json
import math
import os
import random

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .data import LengthBuckets, ProteinSet, balance_groups, build_records, collate, domain_vocab
from .diagnostics import alignment_report
from .losses import align_loss, distill_loss, expert_loss, soft_target_loss, task_loss
from .model import MultiPeptide
from .plm import embed_sequences
from .targets import PRIMARY, Target, bootstrap_ci, metrics, score


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


def to_dev(b, dev):
    """Move a (possibly nested) batch to the device; non-tensors (ids, groups) pass through."""
    if torch.is_tensor(b):
        return b.to(dev)
    if isinstance(b, dict):
        return {k: to_dev(v, dev) for k, v in b.items()}
    return b


def apply_overrides(cfg, sets):
    for kv in sets:
        k, v = kv.split('=', 1)
        node = cfg
        *path, last = k.split('.')
        for p in path:
            if not isinstance(node, dict) or p not in node:
                raise ValueError(f'unknown setting {k!r} (see config.yaml for the available settings)')
            node = node[p]
        if not isinstance(node, dict) or (last not in node and path[-1:] != ['columns']):
            raise ValueError(f'unknown setting {k!r} (see config.yaml for the available settings)')
        node[last] = yaml.safe_load(v)
    return cfg


def get_plm(cfg, recs, log=print):
    s = cfg['seq_encoder']
    path = os.path.join(cfg['data']['cache_dir'], 'plm_' + s['plm_model'].split('/')[-1] + '.pt')
    os.makedirs(cfg['data']['cache_dir'], exist_ok=True)
    emb = embed_sequences([r['seq'] for r in recs], s['plm_model'], path, log)
    dim = int(next(iter(emb.values())).shape[-1])
    if s['plm_dim'] != dim:
        log(f"[plm] {s['plm_model']} has {dim}-d embeddings; using plm_dim={dim} instead of {s['plm_dim']}")
        s['plm_dim'] = dim
    return emb


# ----------------------------------------------------------------------------- predict / evaluate
@torch.no_grad()
def forward_all(model, loader, targets, dev, use=None, control=None):
    """-> dict(ids, groups, pred{t: [N,...] natural scale}, y{t}, m{t}, z{mod}, avail{mod})."""
    model.eval()
    acc = dict(ids=[], groups=[], plen=[], slen=[], pred={t.name: [] for t in targets}, y={t.name: [] for t in targets},
               m={t.name: [] for t in targets}, z={}, avail={})
    gsum = gn = 0
    for b in loader:
        if control == 'shuffle_struct':     # give every protein another protein's structure: heads that use structure must get worse
            for k in ('sxyz', 'smask', 'has_struct'):
                b[k] = b[k].roll(1, 0)
        if control and control.startswith('shuffle_feat:'):   # give every protein another protein's per-residue array (e.g. its force fingerprint)
            k = control.split(':', 1)[1]
            b['feat'][k] = {kk: v.roll(1, 0) for kk, v in b['feat'][k].items()}
            b['has'][k] = b['has'][k].roll(1, 0)
        o = model(to_dev(b, dev), use)
        acc['ids'] += b['ids']; acc['groups'] += b['groups']
        acc['plen'].append(b['mask'].sum(1)); acc['slen'].append(b['smask'].sum(1))
        for t in targets:
            acc['pred'][t.name].append(t.to_pred(o['logits'][t.name]).cpu())
            acc['y'][t.name].append(b['y'][t.name]); acc['m'][t.name].append(b['m'][t.name])
        for k in o['z']:
            acc['z'].setdefault(k, []).append(o['z'][k].cpu()); acc['avail'].setdefault(k, []).append(o['avail'][k].cpu())
        av = torch.stack([o['avail'][k] for k in model.mods], 1).float()                      # [B,M]
        gsum, gn = gsum + (o['gate'] * av.unsqueeze(1)).sum(0).cpu(), gn + av.sum(0).cpu()
    cat = lambda d: {k: torch.cat(v).numpy() for k, v in d.items()}
    for k in ('pred', 'y', 'm', 'z', 'avail'):
        acc[k] = cat(acc[k])
    acc['plen'], acc['slen'] = torch.cat(acc['plen']).numpy(), torch.cat(acc['slen']).numpy()
    acc['mlen'] = {k: acc['slen'] if model.needs_structure(k) else acc['plen'] for k in model.mods}
    w = (gsum / gn.clamp(min=1)).numpy()
    if model.residual:
        # w is [n_logits, M]; report mean |gain| per target column / modality (seq is always 1)
        acc['gates'] = {}
        off = 0
        for t, d in zip(model.targets, model.outs):
            block = w[off:off + d]
            acc['gates'][t.name] = {k: float(abs(block[:, mi]).mean()) for mi, k in enumerate(model.mods)}
            off += d
        acc['residual_gains'] = model.residual_gains()
    else:
        acc['gates'] = {t.name: {k: float(w[ti, mi]) for mi, k in enumerate(model.mods)} for ti, t in enumerate(model.targets)}
    return acc


def score_split(acc, targets, with_ci=0):
    out = {}
    for t in targets:
        m = acc['m'][t.name]
        if m.sum() < 3:
            continue
        y, p = acc['y'][t.name][m], acc['pred'][t.name][m]
        y = t.true_natural(torch.from_numpy(y)).numpy()
        r = metrics(t.kind, y, p)
        r['score'] = score(t.kind, y, p)
        if with_ci:
            r['score_ci95'] = bootstrap_ci(t.kind, y, p, np.asarray(acc['groups'])[m], with_ci)
        out[t.name] = r
    return out


def mean_score(res):
    return float(np.mean([v['score'] for v in res.values()])) if res else -1.0


# ----------------------------------------------------------------------------- training
def teacher_modules(model, k):
    """The modules a teacher modality trains alone and then freezes: encoder, norm, expert head (and the domain embedding that belongs to struct).
    Its contrastive projection head is not among them: it gets no gradient while the teacher trains, so it stays trainable for the student phase."""
    return [model.enc[k], model.pre_norm[k], model.expert[k]] + ([model.dom] if k == 'struct' and model.dom is not None else [])


def pick_teachers(cfg, model):
    """train.teachers as a list of this run's modalities. `struct` (the config default) just means 'no teacher' when the run has no structure
    encoder; any other name the run does not have is an error, so a missing --force-tsv cannot silently turn into a sequence-only run.
    An empty list means no teachers (single-phase training)."""
    want = [k for k in (cfg['train'].get('teachers') or []) if k != 'struct' or 'struct' in model.mods]
    unknown = [k for k in want if k not in model.mods]
    assert not unknown, f'train.teachers {want} names modalities this run does not have: {unknown} (have {list(model.mods)})'
    return [k for k in model.mods if k in want]


def make_opt(model, params, t_, l_):
    """AdamW with four groups: weights (decayed), biases/norms (not decayed), and two scalar-like control parameters that need a larger
    step than the encoders to move within a few hundred updates -- the contrastive temperature and the modality gates."""
    special = {id(model.logit_scale): ('temp', l_['control_lr']), id(model.gate): ('gate', l_['control_lr'])}
    ps = [p for p in {id(p): p for p in params}.values() if id(p) not in special]
    groups = [dict(params=[p for p in ps if p.ndim > 1], weight_decay=t_['weight_decay']),
              dict(params=[p for p in ps if p.ndim <= 1], weight_decay=0.0)]
    groups += [dict(params=[p], weight_decay=0.0, lr=lr) for p in params if id(p) in special for _, lr in [special[id(p)]]]
    return torch.optim.AdamW([g for g in groups if g['params']], lr=t_['lr'])


def fit(model, name, params, epochs, loss_fn, val_use, loaders, targets, cfg, dev, log, frozen=()):
    """Generic training phase: AdamW + warm-up/cosine, early stopping on the mean validation score of path `val_use`.
    Restores the best weights. `frozen` modules are kept in eval mode (deterministic teacher)."""
    t_, l_ = cfg['train'], cfg['loss']
    tr_l, va_l = loaders
    opt = make_opt(model, params, t_, l_)
    total, warm = epochs * len(tr_l), t_['warmup_epochs'] * len(tr_l)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, best_state, bad, hist = -1e9, copy.deepcopy(model.state_dict()), 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        for m in frozen:
            m.eval()
        agg, nb = np.zeros(5), 0
        for b in tr_l:
            bd = to_dev(b, dev)
            gid = torch.tensor([hash(g) % (2 ** 31) for g in b['groups']], device=dev)
            loss, parts = loss_fn(model, bd, gid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
            opt.step(); sched.step()
            agg += [loss.item(), *parts, *[0.0] * (4 - len(parts))]; nb += 1
        agg /= max(nb, 1)
        if dev.type == 'mps':          # the MPS allocator fragments over epochs with varying shapes; releasing keeps epoch time flat
            torch.mps.empty_cache()
        t_train = time.time() - t0
        va = score_split(forward_all(model, va_l, targets, dev, val_use), targets)
        sc = mean_score(va)
        hist.append(dict(phase=name, epoch=ep, loss=agg[0], task=agg[1], align=agg[2], expert=agg[3], distill=agg[4], val_score=sc, val={k: v['score'] for k, v in va.items()}))
        log(f'[{name}] ep{ep:03d} loss {agg[0]:.3f} (task {agg[1]:.3f} align {agg[2]:.3f} expert {agg[3]:.3f}' + (f' distill {agg[4]:.3f}' if (l_.get('lambda_distill', 0) > 0 and name in ('student', 'train')) or name == 'kd-student' else '') + ') | val ' +
            ' '.join(f"{k}={v['score']:.3f}" for k, v in va.items()) + f' | T={1 / model.logit_scale.exp().item():.3f} | {t_train:.0f}s train + {time.time() - t0 - t_train:.0f}s val')
        if sc > best:
            best, bad, best_state = sc, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= t_['patience']:
                log(f'[{name}] early stop'); break
    model.load_state_dict(best_state)
    return hist, best


def fit_teacher(model, tk, loaders, targets, cfg, dev, log, freeze=True):
    """Phase A for one teacher modality: train its encoder/norm/expert alone on the targets.
    When freeze=True (struct/force), those modules are frozen afterwards. Seq is warmed up but never frozen."""
    params = [p for m in teacher_modules(model, tk) for p in m.parameters()]

    def loss_fn(m_, bd, gid):
        out = m_(bd, use=(tk,))
        lu = expert_loss(out, bd, targets, only=(tk,))
        return lu, [0.0, 0.0, lu.item()]
    hist, score = fit(model, f'teacher:{tk}', params, cfg['train']['teacher_epochs'], loss_fn, (tk,), loaders, targets, cfg, dev, log)
    if freeze:
        for p in params:
            p.requires_grad_(False)
        log(f'[teacher:{tk}] best validation score {score:.3f} -> frozen (the projection head stays trainable)')
    else:
        log(f'[teacher:{tk}] best validation score {score:.3f} -> kept trainable (deploy path)')
    return hist


def fit_joint(model, loaders, targets, cfg, dev, log):
    """Phase J: all modalities trainable; expert loss on every modality + the contrastive loss (loss.align) into one joint space.
    Early-stops on the sequence-only validation path (the eventual deploy path)."""
    t_, l_ = cfg['train'], cfg['loss']
    epochs = int(t_.get('joint_epochs', 0) or 0)
    if epochs <= 0 or l_.get('lambda_align', 0) <= 0:
        return []
    params = [p for p in model.parameters() if p.requires_grad]
    log(f'[joint] aligning modalities {list(model.mods)} for up to {epochs} epochs (InfoNCE, loss.align={l_["align"]}, influence {l_["influence"] or "1 for every input"})')

    def loss_fn(m_, bd, gid):
        out = m_(bd)
        lu = expert_loss(out, bd, targets)
        la = align_loss(out, gid, l_['align'], l_['influence'])
        loss = l_['lambda_expert'] * lu + l_['lambda_align'] * la
        return loss, [0.0, la.item(), lu.item()]

    hist, score = fit(model, 'joint', params, epochs, loss_fn, ('seq',), loaders, targets, cfg, dev, log)
    log(f'[joint] best seq-only validation score {score:.3f}')
    return hist


def make_loader(recs, split, plm, dv, fstates, targets, t_, train=False, oof=None):
    """Data loader of one split. Training batches are length-bucketed; evaluation batches are length-sorted (same results, far less padding;
    the order is carried by the ids). `oof`: cross-fitted teacher scores for the batches (see ProteinSet)."""
    col = functools.partial(collate, targets=targets, fstates=fstates)
    ds = ProteinSet(recs, split, plm, train, t_['coord_noise'] if train else 0, dv, fstates, oof)
    lengths = [len(r['seq']) for r in ds.recs]
    if not train:
        o = np.argsort(lengths).tolist()
        return DataLoader(ds, batch_sampler=[o[i:i + t_['batch_size']] for i in range(0, len(o), t_['batch_size'])], collate_fn=col)
    if len(ds) > t_['batch_size']:
        return DataLoader(ds, batch_sampler=LengthBuckets(lengths, t_['batch_size'], seed=t_['seed']), collate_fn=col)
    return DataLoader(ds, batch_size=t_['batch_size'], shuffle=True, collate_fn=col)


def make_loaders(recs, plm, dv, fstates, targets, t_):
    """-> (train, valid, test) data loaders."""
    return tuple(make_loader(recs, s, plm, dv, fstates, targets, t_, train=s == 'train') for s in ('train', 'valid', 'test'))


@torch.no_grad()
def collect_logits(model, loader, dev, use=None, expert=None):
    """Logits [proteins, sum of the targets' outputs] with the protein ids: the prediction before the output link on path `use`, or the expert head of
    modality `expert` alone."""
    model.eval()
    ids, rows = [], []
    for b in loader:
        o = model(to_dev(b, dev), (expert,) if expert else use)
        ids += b['ids']
        rows.append(torch.cat([(o['expert'][expert] if expert else o['logits'])[t.name] for t in model.targets], -1).cpu())
    return ids, torch.cat(rows).numpy() if rows else np.zeros((0, sum(model.outs)), np.float32)


def cross_fit_gap(model, loader, oof, tk, targets, dev):
    """(in-sample score, cross-fitted score) of teacher tk on the training proteins: how much the frozen teacher flatters itself there."""
    acc = forward_all(model, loader, targets, dev, use=(tk,))
    lg = torch.from_numpy(np.stack([oof[tk][i] for i in acc['ids']]))
    alt = dict(acc, pred={t.name: t.to_pred(x).numpy() for t, x in zip(targets, torch.split(lg, model.outs, -1))})
    return mean_score(score_split(acc, targets)), mean_score(score_split(alt, targets))


def training_folds(cfg, recs, k, setting, salt):
    """{training protein id: fold 0 .. k-1}: the training proteins split by relative group into k folds of similar size (a group never straddles two)."""
    train = [r for r in recs if r['split'] == 'train']
    members = {}
    for i, r in enumerate(train):
        members.setdefault(r['group'], []).append(i)
    assert 2 <= k <= len(members), f'{setting}={k} must be between 2 and the number of training groups ({len(members)})'
    where = balance_groups(list(members.values()), [len(train) / k] * k, np.random.default_rng(cfg['data'].get('split_seed', 0) + salt))
    return {train[i]['id']: where[j] for j, ix in enumerate(members.values()) for i in ix}


def cross_fit_teachers(cfg, recs, plm, dv, fstates, targets, teachers, dev, log):
    """Teacher scores of the training proteins that no teacher was trained on (stacking). A frozen teacher fits the training proteins far better
    than it will fit anyone else, so the gains g of the residual head, learned on those in-sample scores, over-trust it. For each teacher modality
    the training proteins are split by relative group into train.oof_folds folds; a fresh network is trained on the other folds (early-stopped on
    the validation proteins, like any teacher) and scores the held-out fold. -> {modality: {protein id: expert logits}}; the teachers kept for
    validation, test and deployment are still the ones trained on all training proteins."""
    t_ = cfg['train']
    k = int(t_['oof_folds'])
    fold = training_folds(cfg, recs, k, 'train.oof_folds', 17)
    out = {}
    for tk in teachers:
        out[tk] = {}
        for f in range(k):
            held = {i for i, w in fold.items() if w == f}
            sub = [dict(r, split='held') if r['id'] in held else r for r in recs]
            torch.manual_seed(t_['seed'] + 1000 + f)
            m = MultiPeptide(cfg, targets, len(dv), fstates).to(dev)
            tr_l, va_l = (make_loader(sub, s, plm, dv, fstates, targets, t_, train=s == 'train') for s in ('train', 'valid'))
            fit_teacher(m, tk, (tr_l, va_l), targets, cfg, dev, lambda msg, f=f: log(f'[cross-fit {f + 1}/{k}] ' + msg), freeze=False)
            ids, lg = collect_logits(m, make_loader(sub, 'held', plm, dv, fstates, targets, t_), dev, expert=tk)
            out[tk].update(zip(ids, lg))
            log(f'[cross-fit:{tk}] fold {f + 1}/{k}: {len(held)} training proteins scored by a teacher that did not see them')
            del m
    return out


def evaluate_run(model, targets, loaders, student, dev, t_, out_dir):
    """Scores of the trained model on valid and test (+ test_predictions.csv). The headline (and summary.csv, and test_predictions.csv) is the
    DEPLOYED, structure-free path `student`; everything else is context: every modality together, each modality alone, and the controls."""
    path_scores = lambda ld, **kw: {k: v['score'] for k, v in score_split(forward_all(model, ld, targets, dev, **kw), targets).items()}
    res = {}
    for name, ld in (('valid', loaders[1]), ('test', loaders[2])):
        if len(ld.dataset) == 0:
            continue
        full = forward_all(model, ld, targets, dev)                  # every modality, structure where a protein has one
        head = forward_all(model, ld, targets, dev, student)         # the deployed path
        res[name] = score_split(head, targets, t_['n_boot'])
        # train-modality path (= everything the model was trained with) vs seq-only deploy path
        if set(model.mods) != {'seq'}:
            res[name]['_train_modalities'] = score_split(full, targets, t_['n_boot'])
        res[name]['_only'] = {u: path_scores(ld, use=(u,)) for u in model.mods}
        ctrl = {}
        if model.struct_modality:
            ctrl['struct_shuffled'] = path_scores(ld, control='shuffle_struct')
        for u in model.fstates:
            ctrl[f'without_{u}'] = path_scores(ld, use=tuple(m_ for m_ in model.mods if m_ != u))
            if model.fstates[u]['kind'] == 'array':
                ctrl[f'{u}_shuffled'] = path_scores(ld, control=f'shuffle_feat:{u}')
        res[name]['_controls'] = ctrl
        res[name]['_alignment'] = alignment_report(full)
        res[name]['_gates'] = full['gates']
        if name == 'test':
            write_predictions(head, targets, os.path.join(out_dir, 'test_predictions.csv'))
    return res


def write_predictions(head, targets, path):
    """One row per protein: its id and the predicted value (or one column per class) of every target."""
    cols = {'id': head['ids']}
    for t in targets:
        v = head['pred'][t.name]
        if v.ndim == 1:
            cols[t.name] = v
        else:
            cols.update({f'{t.name}[{t.classes[j]}]': v[:, j] for j in range(v.shape[1])})
    pd.DataFrame(cols).to_csv(path, index=False)


def save_and_evaluate(model, cfg, targets, fstates, dv, loaders, student, hist, dev, out_dir):
    """Write the checkpoint and the validation / test scores of the deployed path `student` (plus every context path)."""
    torch.save(dict(model=model.state_dict(), cfg=cfg, targets=[t.state() for t in targets], features=fstates, domains=dv), os.path.join(out_dir, 'best.pt'))
    res = evaluate_run(model, targets, loaders, student, dev, cfg['train'], out_dir)
    json.dump(dict(results=res, history=hist), open(os.path.join(out_dir, 'results.json'), 'w'), indent=1, default=float)
    return res


def fit_model(cfg, recs, targets, plm, fstates, out_dir, log=print):
    """Three-phase multi-teacher training when train.teachers is set:

      A) expert warmup per listed teacher modality (seq included when listed);
      J) joint alignment (only with a non-seq teacher): all modalities co-adapt under the contrastive loss (loss.align);
      freeze) struct/force (never seq) encoder/norm/expert locked; their projection heads stay trainable;
      B) deploy-path training: task + contrastive align + student experts; model selection on seq-only.

    Seq is always part of the deploy path even when listed as a teacher. Without teachers: a single phase.
    -> (model, loaders, deployed path, history, domain vocabulary)."""
    t_, l_ = cfg['train'], cfg['loss']
    random.seed(t_['seed']); np.random.seed(t_['seed']); torch.manual_seed(t_['seed'])
    dev = device()
    use_domains = bool(cfg['structure'].get('domains', False)) and bool(cfg['structure'].get('as_modality', True))
    dv = domain_vocab(recs, cfg['data']['domain_min_count']) if use_domains and any(r['ipr'] for r in recs) else []
    if dv:
        log(f'[domain] InterPro guide on: {len(dv)} domains (train split, seen >= {cfg["data"]["domain_min_count"]}x)')
    elif cfg['structure'].get('use') and cfg['structure'].get('as_modality', True):
        log('[domain] InterPro guide off (structure.domains=false): naive structure GNN')
    if cfg['structure'].get('use') and not cfg['structure'].get('as_modality', True):
        log('[structure] as_modality=false: coords loaded for force/geometry only; no structure encoder')
    typed = [k for k in ('struct_encoder', 'force_encoder') if (cfg.get(k) or {}).get('residue_type')]
    if {'length', 'composition'} & set((cfg.get('force_encoder') or {}).get('stats') or ()):
        typed.append('force_encoder.stats')
    assert not typed or t_.get('solo') or l_['lambda_align'] == 0, \
        f'{typed}: these inputs carry the amino-acid sequence of the chain (its types, composition or length), so aligning them with the sequence encoder is trivial; use them with loss.lambda_align=0 (residual head only)'
    assert t_.get('select_on', 'seq') in ('seq', 'all'), f"train.select_on must be 'seq' or 'all', got {t_.get('select_on')!r}"
    loaders = make_loaders(recs, plm, dv, fstates, targets, t_)
    model = MultiPeptide(cfg, targets, len(dv), fstates).to(dev)
    bad = sorted(set(l_['influence']) - set(model.mods))
    assert not bad, f'loss.influence names inputs this run does not have: {bad} (have {list(model.mods)})'
    solo = t_.get('solo')
    if l_['lambda_distill'] > 0:
        assert model.residual, "loss.lambda_distill needs model.head=residual: only there is the sequence-only score a part of the prediction that the combined score adds to"
        assert not solo and len(model.mods) > 1, 'loss.lambda_distill needs the sequence and at least one more input (it teaches the sequence path what they add)'
        assert l_['distill_temp'] > 0, 'loss.distill_temp must be positive'
    if solo:            # a single-input baseline: the modality's network trained alone (phase A), scored without the sequence
        assert solo != 'seq' and solo in model.mods, f"train.solo must name a non-sequence modality of this run ({list(model.mods)}), got {solo!r}"
        log(f'[train] {out_dir}: solo {solo}: trained alone on the targets, scored without the sequence')
        return model, loaders, (solo,), fit_teacher(model, solo, loaders[:2], targets, cfg, dev, log, freeze=False), dv
    teacher = pick_teachers(cfg, model)
    # Seq is never frozen: even if listed as a teacher it remains the deploy / student path.
    freeze_teachers = [k for k in teacher if k != 'seq']
    student = tuple(dict.fromkeys(['seq'] + [m for m in model.mods if m not in freeze_teachers]))
    log(f'[train] {out_dir}: targets={[t.name for t in targets]} modalities={list(model.mods)} '
        + (f'teacher={teacher} freeze={freeze_teachers} student={list(student)} ' if teacher else 'single phase ') +
        f'params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M device={dev}')

    # ---- phase A: expert warmup per teacher (seq stays trainable)
    hist = []
    for tk in teacher:
        hist += fit_teacher(model, tk, loaders[:2], targets, cfg, dev, log, freeze=False)

    # ---- phase J: joint pairwise alignment into one embedding space (all still trainable); only meaningful with a teacher to freeze afterwards
    if freeze_teachers:
        hist += fit_joint(model, loaders[:2], targets, cfg, dev, log)

    # ---- freeze the non-seq teachers (their projection heads stay trainable)
    frozen, frozen_params, snapshot = [], [], []
    for k in freeze_teachers:
        mods = teacher_modules(model, k)
        frozen.extend(mods)
        for p in (p for m_ in mods for p in m_.parameters()):
            p.requires_grad_(False)
            frozen_params.append(p)
            snapshot.append(p.detach().clone())
        log(f'[teacher:{k}] frozen after joint phase (the projection head stays trainable)')

    # cross-fitted scores of the frozen teachers for the training proteins (train.oof_folds): the residual gains are learned on scores no teacher fitted
    if freeze_teachers and t_.get('oof_folds', 0):
        oof = cross_fit_teachers(cfg, recs, plm, dv, fstates, targets, freeze_teachers, dev, log)
        eval_train = make_loader(recs, 'train', plm, dv, fstates, targets, t_)
        for tk in freeze_teachers:
            ins, cross = cross_fit_gap(model, eval_train, oof, tk, targets, dev)
            log(f'[cross-fit:{tk}] score on the training proteins: in-sample {ins:.3f}, cross-fitted {cross:.3f} (the gap is what the gains would otherwise be fitted on)')
        loaders = (make_loader(recs, 'train', plm, dv, fstates, targets, t_, train=True, oof=oof), *loaders[1:])

    # Hide frozen teachers at teacher_dropout; non-seq students at modality_dropout. Sequence is never hidden.
    drop = {k: model.mod_drop for k in student if k != 'seq'}
    drop.update({k: t_['teacher_dropout'] for k in freeze_teachers})
    if freeze_teachers:
        model.set_drop(drop)

    # ---- phase B: distill into the seq deploy path under the contrastive loss (loss.align, loss.influence)
    gain_l1 = l_.get('gain_l1', 0.0) if model.residual else 0.0
    distill = l_['lambda_distill'] > 0

    def student_loss(m_, bd, gid):
        out = m_(bd)
        lt = task_loss(out, bd, targets)
        la = align_loss(out, gid, l_['align'], l_['influence']) if l_['lambda_align'] > 0 else lt * 0
        lu = expert_loss(out, bd, targets, only=student)
        ld = distill_loss(out, targets, l_['distill_temp']) if distill else lt * 0
        loss = lt + l_['lambda_expert'] * lu + l_['lambda_align'] * la + l_['lambda_distill'] * ld
        if gain_l1 > 0:
            loss = loss + gain_l1 * model.gain_penalty()
        return loss, [lt.item(), la.item(), lu.item(), ld.item()]
    select = ('seq',) if t_.get('select_on', 'seq') == 'seq' else None            # the validation path that picks the epoch: the deployed sequence path, or every input
    h, _ = fit(model, 'student' if teacher else 'train', [p for p in model.parameters() if p.requires_grad], t_['epochs'], student_loss,
               select, loaders[:2], targets, cfg, dev, log, frozen=frozen)
    hist += h
    if freeze_teachers:
        model.set_drop(None)
        assert all(torch.equal(a.cpu(), p.detach().cpu()) for a, p in zip(snapshot, frozen_params)), 'BUG: the frozen teacher changed during phase B'
        log('[teacher] verified: teacher weights identical after phase B (frozen)')
    return model, loaders, ('seq',), hist, dv


def cross_fit_fusion(cfg, recs, plm, fstates, targets, dev, log, out_dir):
    """The teacher of train.kd_folds: soft targets for the training proteins from a model that did not see them. The training proteins are split by
    relative group into K folds; for each fold the run's own recipe (its inputs, head and phases) is trained on the other folds, its epoch picked on the
    validation proteins with every input (train.select_on=all: the teacher is the best fusion model, not the best sequence model), and it scores the held-out
    fold with every input. -> ({protein id: logits}, cross-fitted score of the teacher on the training proteins)."""
    t_ = cfg['train']
    k = int(t_['kd_folds'])
    fold = training_folds(cfg, recs, k, 'train.kd_folds', 29)
    tc = copy.deepcopy(cfg)
    tc['train'].update(kd_folds=0, select_on='all')
    soft, preds = {}, []
    for f in range(k):
        # the held-out fold is the teacher's 'test' split; the run's own test proteins take no part
        sub = [dict(r, split='test' if fold.get(r['id']) == f else ('unused' if r['split'] == 'test' else r['split'])) for r in recs]
        tc['train']['seed'] = t_['seed'] + 2000 + f
        msg = lambda x, f=f: log(f'[kd-teacher {f + 1}/{k}] ' + x)
        model, loaders = fit_model(tc, sub, targets, plm, fstates, out_dir, msg)[:2]
        ids, lg = collect_logits(model, loaders[2], dev)
        soft.update(zip(ids, lg))
        preds.append(forward_all(model, loaders[2], targets, dev))
        msg(f'{len(ids)} training proteins scored with every input by a teacher that did not see them')
        del model
    acc = {key: {t.name: np.concatenate([p[key][t.name] for p in preds]) for t in targets} for key in ('pred', 'y', 'm')}
    acc['groups'] = sum((p['groups'] for p in preds), [])
    return soft, mean_score(score_split(acc, targets))


def train_kd(cfg, recs, targets, plm, fstates, out_dir, log=print):
    """Distillation from privileged inputs (train.kd_folds = K >= 2; Vapnik & Izmailov 2015, Lopez-Paz et al. 2016). The teacher is the run's recipe with
    every input it names (cross_fit_fusion: K models, each scoring the training proteins it did not train on, so its soft targets are not memorised labels);
    the student is a sequence-only model, the architecture of `seq_only`, trained on (1 - loss.kd_weight) x the labels + loss.kd_weight x the teacher's soft
    targets at temperature loss.distill_temp, and early-stopped on its validation score. The same run with a sequence-only recipe is the control: its
    teacher knows nothing the student cannot see, so it measures what distillation does by itself (smoothing the labels); any difference between the two
    students is what structure and force taught."""
    t_, l_ = cfg['train'], cfg['loss']
    assert not t_.get('solo'), 'train.kd_folds and train.solo exclude each other'
    assert 0 < l_['kd_weight'] <= 1 and l_['distill_temp'] > 0, 'loss.kd_weight must be in (0, 1] and loss.distill_temp positive'
    dev = device()
    os.makedirs(out_dir, exist_ok=True)
    soft, teacher_score = cross_fit_fusion(cfg, recs, plm, fstates, targets, dev, log, out_dir)
    log(f'[kd] teacher score on the training proteins (cross-fitted, every input): {teacher_score:.3f}')
    sc = copy.deepcopy(cfg)                                   # the student: the sequence encoder alone, as in seq_only
    sc['structure'].update(use=False, as_modality=False)
    sc['forces']['tsv'] = None
    sc['features'] = []
    sc['train'].update(teachers=[], kd_folds=0)
    random.seed(t_['seed']); np.random.seed(t_['seed']); torch.manual_seed(t_['seed'])
    model = MultiPeptide(sc, targets, 0, ()).to(dev)
    tr = make_loader(recs, 'train', plm, [], (), targets, t_, train=True, oof={'kd': soft})
    loaders = (tr, *(make_loader(recs, s_, plm, [], (), targets, t_) for s_ in ('valid', 'test')))
    a = l_['kd_weight']
    log(f'[kd] {out_dir}: sequence-only student, loss = {1 - a:.2f} x labels + {a:.2f} x soft targets (T={l_["distill_temp"]}) '
        f'params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M device={dev}')

    def kd_loss(m_, bd, gid):
        out = m_(bd)
        lt = task_loss(out, bd, targets)
        ld = soft_target_loss(out, bd['oof']['kd'], targets, l_['distill_temp'])
        return (1 - a) * lt + a * ld, [lt.item(), 0.0, 0.0, ld.item()]
    hist = [dict(phase='kd-teacher', epoch=0, val_score=teacher_score)]
    h, _ = fit(model, 'kd-student', [p for p in model.parameters() if p.requires_grad], t_['epochs'], kd_loss, ('seq',), loaders[:2], targets, sc, dev, log)
    return save_and_evaluate(model, sc, targets, (), [], loaders, ('seq',), hist + h, dev, out_dir)


def train_model(cfg, recs, targets, plm, fstates, out_dir, log=print):
    """Train one model (fit_model, or the distilled sequence model of train.kd_folds) and write its checkpoint and validation / test scores."""
    if int(cfg['train'].get('kd_folds') or 0):
        return train_kd(cfg, recs, targets, plm, fstates, out_dir, log)
    model, loaders, path, hist, dv = fit_model(cfg, recs, targets, plm, fstates, out_dir, log)
    os.makedirs(out_dir, exist_ok=True)
    return save_and_evaluate(model, cfg, targets, fstates, dv, loaders, path, hist, device(), out_dir)


def run_training(cfg, log=print):
    """mode joint: one model, one head per target column.  mode per_target: one independent model per target column."""
    recs, targets, fstates = build_records(cfg, log)
    plm = get_plm(cfg, recs, log)
    out = cfg['train']['out_dir']
    os.makedirs(out, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out, 'config.yaml'), 'w'))
    pd.DataFrame(dict(id=[r['id'] for r in recs], split=[r['split'] for r in recs], group=[r['group'] for r in recs])
                 ).to_csv(os.path.join(out, 'proteins.csv'), index=False)          # which proteins each split holds (provenance; compared across study variants)
    rows = []
    groups = [(None, targets)] if cfg['mode'] == 'joint' else [(t.name, [t]) for t in targets]
    for name, ts in groups:
        d = out if name is None else os.path.join(out, 'per_target', name.replace('/', '_'))
        res = train_model(cfg, recs, ts, plm, fstates, d, log)
        for split, r in res.items():
            for tn, v in r.items():
                if not tn.startswith('_'):
                    rows.append(dict(model=name or 'joint', split=split, target=tn, kind=next(t.kind for t in ts if t.name == tn),
                                     primary=PRIMARY[next(t.kind for t in ts if t.name == tn)], **{k: v[k] for k in v if not isinstance(v[k], (list, tuple, dict))}))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out, 'summary.csv'), index=False)
    log('\n' + summary[summary.split == 'test'][['model', 'target', 'kind', 'primary', 'score', 'n']].to_string(index=False))
    return summary


# ----------------------------------------------------------------------------- inference on a new CSV
def load_run(run_dir, dev):
    """A joint run dir (best.pt) or a per_target run dir (per_target/<t>/best.pt) -> list of (model, targets, ckpt)."""
    paths = [os.path.join(run_dir, 'best.pt')] if os.path.exists(os.path.join(run_dir, 'best.pt')) else \
        sorted(os.path.join(run_dir, 'per_target', d, 'best.pt') for d in os.listdir(os.path.join(run_dir, 'per_target')))
    out = []
    for p in paths:
        ck = torch.load(p, map_location='cpu')
        ck['cfg']['structure'].setdefault('domains', bool(ck['domains']))      # runs from before this setting existed: the guide was on whenever it had domains
        targets = [Target.from_state(s) for s in ck['targets']]
        model = MultiPeptide(ck['cfg'], targets, len(ck['domains'] or []), ck['features']).to(dev)
        model.load_state_dict(ck['model']); model.eval()
        out.append((model, targets, ck))
    return out


def predict(run_dir, csv, out_csv, structure='off', sets=(), log=print):
    """structure 'off' (default): sequence model only -- no structure lookup, no graph network. 'on': also look up PDB/AlphaFold structures
    and use those that pass the pLDDT filter. 'generate': additionally fold proteins with no structure using ESMFold. A protein without an
    accepted structure always falls back to the sequence model. `sets` are config overrides such as structure.min_plddt=80."""
    dev = device()
    members = load_run(run_dir, dev)
    ck0 = members[0][2]
    cfg = apply_overrides(copy.deepcopy(ck0['cfg']), sets)
    cfg['data']['csv'] = csv
    cfg['structure']['generate'] = structure == 'generate'
    seq_only = structure == 'off' or not members[0][0].use_struct
    if seq_only or not any(f['name'] == 'force' for f in ck0['features']):
        cfg.setdefault('forces', {})['tsv'] = None        # the force table is only needed to build force inputs: the deployed sequence path never reads it
    recs, _, _ = build_records(cfg, log, with_targets=False, feature_state=ck0['features'], lookup_structures=not seq_only)
    for r in recs:
        r['split'] = 'test'
    plm = get_plm(cfg, recs, log)
    res = pd.DataFrame({'id': [r['id'] for r in recs]})
    res['structure_used'] = ['none (sequence-only)' if (seq_only or not r['struct']) else r['struct']['source'] for r in recs]
    for model, targets, ck in members:
        c = ck['cfg']
        use = tuple(m for m in model.mods if not model.needs_structure(m)) if seq_only else None     # without a structure only the sequence (and table columns) exist
        ld = DataLoader(ProteinSet(recs, None, plm, False, 0, ck['domains'], ck['features']),
                        batch_size=c['train']['batch_size'], collate_fn=functools.partial(collate, targets=targets, fstates=ck['features']))
        acc = forward_all(model, ld, targets, dev, use)
        for t in targets:
            p = acc['pred'][t.name]
            if t.kind in ('regression', 'binary'):
                res[f'{t.name}_pred'] = p
            elif t.kind == 'multiclass':
                res[f'{t.name}_pred'] = [t.classes[i] for i in p.argmax(1)]
                for i, c_ in enumerate(t.classes):
                    res[f'{t.name}_p[{c_}]'] = p[:, i]
            else:
                res[f'{t.name}_pred'] = [';'.join(t.classes[j] for j in np.where(row >= 0.5)[0]) for row in p]
                np.savez_compressed(out_csv.rsplit('.', 1)[0] + f'_{t.name}_probs.npz', ids=acc['ids'], classes=t.classes, probs=p)
    res.to_csv(out_csv, index=False)
    log(f'[predict] wrote {len(res)} rows -> {out_csv}  ({"sequence-only" if seq_only else "sequence + structure when available"})')
    return res
