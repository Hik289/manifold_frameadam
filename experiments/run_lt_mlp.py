"""Long-tailed classification with more classes than feature dimensions (MLP backbone, CPU).

Backbone: MLP 784 -> 512 -> 256 -> d (no final activation) with BatchNorm; head: K class vectors in R^d.
The head geometry and its optimizer vary; the backbone is always trained by Adam.
"""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from isotropyadam.core import FrameOptimizer, FastIsotropyAdam, LeanIsotropyAdam, design_frame, random_untf, tyler_retract, feasibility, penalty, coherence, frame_gap
from run_erasure import load


def long_tail(y, imb, K, rng, kind='exp', nmax=0):
    n_max = min(int((y == k).sum()) for k in range(K))
    if nmax:
        n_max = min(n_max, nmax)
    idx = []
    for k in range(K):
        if kind == 'step':
            n_k = n_max if k < K // 2 else max(1, int(n_max / imb))
        else:
            n_k = int(n_max * (1.0 / imb) ** (k / (K - 1)))
        cand = np.where(y == k)[0]
        idx.append(rng.choice(cand, n_k, replace=False))
    return np.concatenate(idx)


class MLP(nn.Module):
    def __init__(self, din, d, h1=512, h2=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, h1), nn.BatchNorm1d(h1), nn.ReLU(),
                                 nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.ReLU(),
                                 nn.Linear(h2, d), nn.BatchNorm1d(d))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='fmnist')
    ap.add_argument('--imb', type=float, default=100)
    ap.add_argument('--d', type=int, default=4)
    ap.add_argument('--kind', default='exp')
    ap.add_argument('--init', default='random')   # random | designed (low-coherence frame)
    ap.add_argument('--nmax', type=int, default=0)
    ap.add_argument('--nval', type=int, default=500)
    ap.add_argument('--pca', type=int, default=0)
    ap.add_argument('--h1', type=int, default=512)
    ap.add_argument('--h2', type=int, default=256)
    ap.add_argument('--wd', type=float, default=0.0)
    ap.add_argument('--head', default='untf')   # linear | cosine | parseval | fixed | untf
    ap.add_argument('--hopt', default='isotropyadam')
    ap.add_argument('--hlr', type=float, default=1e-3)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--eval_every', type=int, default=100)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    xtr, ytr, xte, yte = load(a.dataset)
    K = int(ytr.max() + 1)
    rng = np.random.default_rng(0)
    idx = long_tail(ytr, a.imb, K, rng, a.kind, a.nmax)
    # balanced validation set from training images that the long-tailed subset does not use
    rest = np.setdiff1d(np.arange(len(ytr)), idx)
    vidx = np.concatenate([rng.choice(rest[ytr[rest] == k], a.nval, replace=False) for k in range(K)])
    xva, yva = xtr[vidx], ytr[vidx]
    xtr, ytr = xtr[idx], ytr[idx]
    counts = torch.tensor(np.bincount(ytr, minlength=K))
    if a.pca:
        from run_erasure import pca_whiten
        xtr, xrest = pca_whiten(xtr, np.concatenate([xva, xte]), a.pca)   # statistics of the training set only
        xva, xte = xrest[:len(xva)], xrest[len(xva):]
        xtr = torch.tensor(xtr, dtype=torch.float32); xte = torch.tensor(xte, dtype=torch.float32); xva = torch.tensor(xva, dtype=torch.float32)
    else:
        mu = xtr.mean(0, keepdims=True); sd = xtr.std(0, keepdims=True) + 1e-3
        xtr = torch.tensor((xtr - mu) / sd, dtype=torch.float32); xte = torch.tensor((xte - mu) / sd, dtype=torch.float32)
        xva = torch.tensor((xva - mu) / sd, dtype=torch.float32)
    yva_t = torch.tensor(yva)
    ytr_t, yte_t = torch.tensor(ytr), torch.tensor(yte)
    d = a.d
    net = MLP(xtr.shape[1], d, a.h1, a.h2)
    gen = torch.Generator().manual_seed(0)
    logs = nn.Parameter(torch.tensor(math.log(10.0)))
    if a.head == 'linear':
        W = nn.Linear(d, K)
        frame = None
        logits_fn = lambda h: W(h)
        bb = list(net.parameters()) + list(W.parameters())
    else:
        if a.head == 'cosine':
            F0 = torch.randn(d, K, generator=gen, dtype=torch.float64); F0 = F0 / F0.norm(dim=0, keepdim=True)
        elif a.init == 'designed' or a.head == 'designed':
            fpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'designed_{d}x{K}.pt')
            F0 = torch.load(fpath) if os.path.exists(fpath) else design_frame(d, K, generator=gen)
        else:
            F0 = random_untf(d, K, generator=gen)
        frame = nn.Parameter(F0.float().clone(), requires_grad=(a.head not in ('fixed', 'designed')))
        def logits_fn(h):
            hn = h / (h.norm(dim=1, keepdim=True) + 1e-8)
            Fm = frame
            if a.head == 'cosine' and a.hopt == 'adam':
                Fm = frame / frame.norm(dim=0, keepdim=True)
            return logs.exp() * hn @ Fm
        bb = list(net.parameters()) + [logs]
    opts = [torch.optim.AdamW(bb, lr=a.lr, weight_decay=a.wd)]
    if frame is not None and a.head not in ('fixed', 'designed'):
        if a.hopt in ('adam', 'penalty'):
            opts.append(torch.optim.Adam([frame], lr=a.hlr))
        elif a.head == 'untf' and a.hopt in ('isotropyadam', 'radam', 'rsgd', 'projadam'):
            opts.append(LeanIsotropyAdam([frame], lr=a.hlr, method=a.hopt))
        else:
            method = {'cosine': 'oblique', 'parseval': 'parseval'}.get(a.head, a.hopt)
            opts.append(FrameOptimizer([frame], lr=a.hlr, method=method))
    n = len(ytr)
    steps = math.ceil(n / a.bs)
    log = []
    t0 = time.time()
    g = torch.Generator().manual_seed(1)
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(steps):
            j = perm[i * a.bs:(i + 1) * a.bs]
            if len(j) < 2:
                continue
            loss = Fnn.cross_entropy(logits_fn(net(xtr[j])), ytr_t[j])
            if a.hopt == 'penalty' and frame is not None:
                loss = loss + a.lam * penalty(frame)
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            net.eval()
            with torch.no_grad():
                pred = logits_fn(net(xte)).argmax(1)
                val_acc = (logits_fn(net(xva)).argmax(1) == yva_t).double().mean().item()
            acc = (pred == yte_t).double()
            per = torch.stack([acc[yte_t == k].mean() for k in range(K)])
            rec = dict(epoch=ep, val_acc=val_acc, acc=acc.mean().item(), per_class=per.tolist(), head3=per[:3].mean().item(), tail3=per[-3:].mean().item(), minority=per[K // 2:].mean().item(), majority=per[:K // 2].mean().item(),
                       loss=loss.item(), time=time.time() - t0)
            if frame is not None:
                F = frame.detach().double()
                rec['feas'] = feasibility(F); rec['coh'] = coherence(F)
                nr = F.norm(dim=0); rec['norm_ratio'] = (nr.max() / nr.min()).item()
            else:
                Wd = W.weight.detach().double().T
                rec['coh'] = coherence(Wd); nr = Wd.norm(dim=0); rec['norm_ratio'] = (nr.max() / nr.min()).item()
            log.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != 'per_class'}), flush=True)
            json.dump(dict(args=vars(a), counts=counts.tolist(), log=log), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
