"""Collaborative filtering with balanced item embeddings (implicit feedback, MovieLens), GPU version.

Item embeddings are the columns of Q in R^{d x n}. Score of item i for user u:
  free   : <p_u, q_i> + b_i                          (matrix factorization, Adam on everything)
  others : s <p_u/|p_u|, q_i> + b_i, with Q constrained (cosine, oblique, parseval, penalty, UNTF methods)
Losses: 'softmax' (multinomial likelihood over all items, Liang et al. 2018) or 'bpr' (Rendle et al. 2009).
Metrics: Recall@20 and NDCG@20 over all items not seen in training, on a validation split (model selection)
and a test split; the recall of the 80% least popular items ('tail') and catalogue coverage.
"""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from isotropyadam.core import FastIsotropyAdam, random_untf, penalty, coherence
from run_vq import ObliqueAdam, ParsevalAdam

DATA = os.environ.get('REC_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
UNTF_OPT = ('isotropyadam', 'radam', 'rsgd', 'projadam')


def load(name):
    if name == 'ml1m':
        raw = np.array([l.split('::')[:2] for l in open(os.path.join(DATA, 'ml-1m', 'ratings.dat'), encoding='latin1')], dtype=np.int64)
    else:
        raw = np.loadtxt(os.path.join(DATA, 'ml-100k', 'u.data'), dtype=np.int64, usecols=(0, 1))
    u, i = raw[:, 0], raw[:, 1]
    _, u = np.unique(u, return_inverse=True)
    _, i = np.unique(i, return_inverse=True)
    return u, i, int(u.max() + 1), int(i.max() + 1)


def split(u, i, nu, frac_test=0.2, frac_val=0.1, seed=0):
    rng = np.random.default_rng(seed)
    tr, va, te = [[] for _ in range(nu)], [[] for _ in range(nu)], [[] for _ in range(nu)]
    by = [[] for _ in range(nu)]
    for a, b in zip(u, i):
        by[a].append(b)
    for a in range(nu):
        items = np.array(by[a]); rng.shuffle(items)
        nt = max(1, int(round(frac_test * len(items))))
        nv = max(1, int(round(frac_val * len(items))))
        te[a] = items[:nt].tolist(); va[a] = items[nt:nt + nv].tolist(); tr[a] = items[nt + nv:].tolist()
    return tr, va, te


def to_dense(lists, nu, ni, dev):
    M = torch.zeros(nu, ni, device=dev)
    for a, l in enumerate(lists):
        if l:
            M[a, torch.tensor(l, device=dev)] = 1.0
    return M


@torch.no_grad()
def evaluate(score_fn, nu, Rtr, Rev, head, k=20):
    disc = 1.0 / torch.log2(torch.arange(2, k + 2, dtype=torch.float32, device=Rtr.device))
    rec_sum = ndcg_sum = 0.0
    n = 0
    tail_hits = tail_total = 0.0
    cover = torch.zeros(Rtr.shape[1], dtype=torch.bool, device=Rtr.device)
    for s in range(0, nu, 1024):
        idx = torch.arange(s, min(nu, s + 1024), device=Rtr.device)
        sc = score_fn(idx).float().masked_fill(Rtr[idx] > 0, -1e9)
        top = sc.topk(k, dim=1).indices
        cover[top.flatten()] = True
        rel = Rev[idx].gather(1, top)
        npos = Rev[idx].sum(1)
        m = npos > 0
        rec_sum += (rel.sum(1)[m] / npos[m].clamp_max(k)).sum().item()
        ideal = torch.cumsum(disc, 0)[(npos[m].clamp_max(k) - 1).long()]
        ndcg_sum += ((rel[m] * disc).sum(1) / ideal).sum().item()
        n += int(m.sum())
        tail_hits += (rel * (~head[top]).float()).sum().item()
        tail_total += (Rev[idx] * (~head).float()).sum().item()
    return dict(recall=rec_sum / n, ndcg=ndcg_sum / n, tail_recall=tail_hits / max(1.0, tail_total), coverage=cover.float().mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='ml1m')
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--method', default='isotropyadam')
    ap.add_argument('--loss', default='softmax')
    ap.add_argument('--lr', type=float, default=1e-3)      # item embeddings
    ap.add_argument('--ulr', type=float, default=1e-3)     # users, biases, scale (Adam)
    ap.add_argument('--wd', type=float, default=0.0)       # L2 on user (and free item) embeddings
    ap.add_argument('--bias', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=512)         # users per step (softmax) or triples per step (bpr)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--s0', type=float, default=10.0)
    ap.add_argument('--fdtype', default='float32')
    ap.add_argument('--eval_every', type=int, default=20)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = a.device
    u, i, nu, ni = load(a.dataset)
    tr, va, te = split(u, i, nu)
    Rtr, Rva, Rte = to_dense(tr, nu, ni, dev), to_dense(va, nu, ni, dev), to_dense(te, nu, ni, dev)
    Rtrva = ((Rtr + Rva) > 0).float()
    pop = Rtr.sum(0)
    head = torch.zeros(ni, dtype=torch.bool, device=dev)
    head[torch.argsort(pop, descending=True)[:int(0.2 * ni)]] = True
    gen = torch.Generator().manual_seed(0)
    d = a.d
    U = nn.Parameter((0.1 * torch.randn(nu, d, generator=gen)).to(dev))
    b = nn.Parameter(torch.zeros(ni, device=dev))
    logs = nn.Parameter(torch.tensor(math.log(a.s0), device=dev))
    if a.method == 'free':
        Q0 = 0.1 * torch.randn(d, ni, generator=gen)
    elif a.method == 'parseval':
        G = torch.randn(d, ni, generator=gen, dtype=torch.float64)
        w, V = torch.linalg.eigh(G @ G.T)
        Q0 = (math.sqrt(ni / d) * ((V * w.rsqrt()) @ V.T) @ G).float()
    else:
        Q0 = random_untf(d, ni, generator=gen).float()
    Q = nn.Parameter(Q0.to(dev))
    params = [U, logs] + ([b] if a.bias else [])
    opt = torch.optim.Adam(params, lr=a.ulr)
    if a.method in ('free', 'cosine', 'penalty'):
        qopt = torch.optim.Adam([Q], lr=a.lr)
    elif a.method == 'oblique':
        qopt = ObliqueAdam(Q, a.lr)
    elif a.method == 'parseval':
        qopt = ParsevalAdam(Q, a.lr)
    else:
        qopt = FastIsotropyAdam([Q], lr=a.lr, method=a.method, dtype=getattr(torch, a.fdtype))

    def items():
        return Q / Q.norm(dim=0, keepdim=True) if a.method == 'cosine' else Q

    def score(idx, Qm=None):
        Qm = items() if Qm is None else Qm
        if a.method == 'free':
            s = U[idx] @ Qm
        else:
            pu = U[idx]
            s = logs.exp() * (pu / (pu.norm(dim=1, keepdim=True) + 1e-8)) @ Qm
        return s + b[None, :] if a.bias else s

    # training pairs for BPR
    pu_idx, pi_idx = Rtr.nonzero(as_tuple=True)
    npairs = pu_idx.shape[0]
    groups = [(g, g['lr']) for g in opt.param_groups] + [(g, g['lr']) for g in qopt.param_groups]
    spe = math.ceil((nu if a.loss == 'softmax' else npairs) / a.bs)
    total = a.epochs * spe
    mult = lambda s: 0.5 * (1 + math.cos(math.pi * s / total))
    g2 = torch.Generator(device=dev); g2.manual_seed(1)
    log, best, step, t0 = [], None, 0, time.time()
    for ep in range(1, a.epochs + 1):
        if a.loss == 'softmax':
            perm = torch.randperm(nu, device=dev, generator=g2)
            batches = [perm[s:s + a.bs] for s in range(0, nu, a.bs)]
        else:
            perm = torch.randperm(npairs, device=dev, generator=g2)
            batches = [perm[s:s + a.bs] for s in range(0, npairs, a.bs)]
        for bidx in batches:
            m_ = mult(step)
            for g, base in groups:
                g['lr'] = base * m_
            Qm = items()
            if a.loss == 'softmax':
                logits = score(bidx, Qm)
                pos = Rtr[bidx]
                loss = -((Fnn.log_softmax(logits, 1) * pos).sum(1) / pos.sum(1).clamp_min(1)).mean()
            else:
                uu, ii = pu_idx[bidx], pi_idx[bidx]
                jj = torch.randint(0, ni, ii.shape, device=dev, generator=g2)
                if a.method == 'free':
                    pu = U[uu]
                    sp = (pu * Qm[:, ii].T).sum(1); sn = (pu * Qm[:, jj].T).sum(1)
                else:
                    pu = U[uu]; pu = pu / (pu.norm(dim=1, keepdim=True) + 1e-8)
                    sp = logs.exp() * (pu * Qm[:, ii].T).sum(1); sn = logs.exp() * (pu * Qm[:, jj].T).sum(1)
                if a.bias:
                    sp = sp + b[ii]; sn = sn + b[jj]
                loss = -Fnn.logsigmoid(sp - sn).mean()
            reg = a.wd * (U[bidx if a.loss == 'softmax' else pu_idx[bidx]] ** 2).sum(1).mean()
            if a.method == 'free':
                reg = reg + a.wd * (Qm ** 2).sum() / ni
            if a.method == 'penalty':
                reg = reg + a.lam * penalty(Q)
            opt.zero_grad(set_to_none=True)
            if hasattr(qopt, 'zero_grad'):
                qopt.zero_grad()
            (loss + reg).backward()
            opt.step()
            qopt.step()
            step += 1
        if ep % a.eval_every == 0 or ep == a.epochs or ep == 1:
            with torch.no_grad():
                Qm = items().detach()
                rv = evaluate(lambda idx: score(idx, Qm), nu, Rtr, Rva, head)
                rt = evaluate(lambda idx: score(idx, Qm), nu, Rtrva, Rte, head)
            rec = dict(epoch=ep, time=time.time() - t0, loss=loss.item(), val_recall=rv['recall'], val_ndcg=rv['ndcg'], **rt)
            Qd = Q.detach().double().cpu()
            if a.method == 'cosine':
                Qd = Qd / Qd.norm(dim=0, keepdim=True)
            rec['tight'] = (Qd @ Qd.T - (ni / d) * torch.eye(d, dtype=Qd.dtype)).norm().item()
            nr = Qd.norm(dim=0)
            rec['norm_ratio'] = (nr.max() / nr.min()).item()
            sv = torch.linalg.svdvals(Qd)
            rec['cond'] = (sv.max() / sv.min()).item()
            if best is None or rv['ndcg'] > best['val_ndcg']:
                best = dict(rec)
            rec['best'] = best
            log.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != 'best'}), flush=True)
            json.dump(dict(args=vars(a), log=log), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
