"""Collaborative filtering with balanced item embeddings (implicit feedback, MovieLens).

Item embeddings form a frame Q in R^{d x n_items}; user embeddings are free. Scores s * <u_hat, q_i>
(unit-norm users) for the constrained models, <u, q_i> for plain matrix factorization. Training loss:
softmax over all items with the user's training items as positives. Metrics: Recall@20 and NDCG@20 on
held-out interactions (training items masked).
"""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from isotropyadam.core import FrameOptimizer, random_untf, feasibility, penalty, coherence

DATA = os.environ.get('REC_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))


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


def to_dense(lists, nu, ni):
    M = torch.zeros(nu, ni)
    for a, l in enumerate(lists):
        if l:
            M[a, l] = 1.0
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='ml1m')
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--method', default='isotropyadam')   # free | oblique | parseval | isotropyadam | radam | rsgd | projadam | penalty
    ap.add_argument('--lr', type=float, default=1e-3)    # frame / item learning rate
    ap.add_argument('--ulr', type=float, default=1e-3)   # user embeddings (Adam)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--final', type=int, default=0)     # 1: train on train+val, report test
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--eval_every', type=int, default=100)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    dev = a.device
    u, i, nu, ni = load(a.dataset)
    tr, va, te = split(u, i, nu)
    if a.final:
        tr = [x + y for x, y in zip(tr, va)]
        ev = te
    else:
        ev = va
    Rtr = to_dense(tr, nu, ni).to(dev)
    Rev = to_dense(ev, nu, ni).to(dev)
    item_pop = Rtr.sum(0)
    gen = torch.Generator().manual_seed(0)
    d = a.d
    U = nn.Parameter((0.1 * torch.randn(nu, d, generator=gen)).to(dev))
    if a.method == 'free':
        Q = nn.Parameter((0.1 * torch.randn(d, ni, generator=gen)).to(dev))
    else:
        Q = nn.Parameter(random_untf(d, ni, generator=gen).float().to(dev))
    logs = nn.Parameter(torch.tensor(math.log(10.0), device=dev))
    opts = [torch.optim.Adam([U, logs], lr=a.ulr)]
    if a.method in ('free', 'penalty'):
        opts.append(torch.optim.Adam([Q], lr=a.lr))
    else:
        opts.append(FrameOptimizer([Q], lr=a.lr, method=a.method))

    def scores(ub):
        if a.method == 'free':
            return ub @ Q
        return logs.exp() * (ub / (ub.norm(dim=1, keepdim=True) + 1e-8)) @ Q

    log = []
    t0 = time.time()
    g = torch.Generator().manual_seed(1)
    steps = math.ceil(nu / a.bs)
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(nu, generator=g)
        for s in range(steps):
            idx = perm[s * a.bs:(s + 1) * a.bs].to(dev)
            logits = scores(U[idx])
            pos = Rtr[idx]
            lsm = Fnn.log_softmax(logits, dim=1)
            loss = -((lsm * pos).sum(1) / pos.sum(1).clamp_min(1)).mean()
            if a.method == 'penalty':
                loss = loss + a.lam * penalty(Q)
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            rec = evaluate(scores, U, Rtr, Rev, item_pop)
            rec.update(epoch=ep, loss=loss.item(), time=time.time() - t0)
            Qd = Q.detach().double().cpu()
            rec['feas'] = feasibility(Qd)
            nr = Qd.norm(dim=0)
            rec['norm_ratio'] = (nr.max() / nr.min()).item()
            sv = torch.linalg.svdvals(Qd)
            rec['cond'] = (sv.max() / sv.min()).item()
            log.append(rec)
            print(json.dumps(rec), flush=True)
            json.dump(dict(args=vars(a), log=log), open(a.out, 'w'), indent=1)


@torch.no_grad()
def evaluate(scores, U, Rtr, Rev, item_pop, k=20):
    nu = U.shape[0]
    rec_sum, ndcg_sum, n = 0.0, 0.0, 0
    tail_hits, tail_total = 0.0, 0.0
    pop_rank = torch.argsort(item_pop, descending=True)
    head = torch.zeros_like(item_pop, dtype=torch.bool)
    head[pop_rank[:int(0.2 * len(item_pop))]] = True
    disc = 1.0 / torch.log2(torch.arange(2, k + 2, dtype=torch.float32, device=U.device))
    cover = torch.zeros_like(item_pop, dtype=torch.bool)
    for s in range(0, nu, 512):
        idx = torch.arange(s, min(nu, s + 512), device=U.device)
        sc = scores(U[idx]).float()
        sc = sc.masked_fill(Rtr[idx] > 0, -1e9)
        top = sc.topk(k, dim=1).indices
        cover[top.flatten()] = True
        rel = Rev[idx].gather(1, top)
        npos = Rev[idx].sum(1)
        m = npos > 0
        rec_sum += (rel.sum(1)[m] / npos[m].clamp_max(k)).sum().item()
        idcg = torch.stack([disc[:int(min(p, k))].sum() for p in npos[m].tolist()]) if m.any() else torch.tensor([])
        ndcg_sum += ((rel[m] * disc).sum(1) / idcg).sum().item()
        n += int(m.sum())
        tail_rel = rel * (~head[top]).float()
        tail_hits += tail_rel.sum().item()
        tail_total += (Rev[idx] * (~head).float()).sum().item()
    return dict(recall=rec_sum / n, ndcg=ndcg_sum / n, tail_recall=tail_hits / max(1.0, tail_total), coverage=cover.float().mean().item())


if __name__ == '__main__':
    main()
