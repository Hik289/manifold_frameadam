"""End-to-end long-tailed CIFAR training: ResNet-32 backbone (SGD) + classifier head with a geometric constraint.

Heads
  linear   : W h + b (trained with the backbone by SGD)
  cosine   : s <h/|h|, w_k/|w_k|>, class vectors on spheres (oblique), Riemannian Adam or normalized Adam
  untf     : s <h/|h|, f_k>, F unit-norm tight frame; optimizer given by --hopt
  parseval : s <h/|h|, f_k>, F F^T = (K/d) I only
  fixed    : s <h/|h|, f_k>, F a fixed random unit-norm tight frame (only s is learned)
"""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from cifar_lt import load_cifar, long_tail_indices, GPUData, ResNet32
from isotropyadam.core import FrameOptimizer, FastIsotropyAdam, LeanIsotropyAdam, random_untf, tyler_retract, feasibility, penalty, coherence, frame_gap


class Head(nn.Module):
    def __init__(self, kind, d, K, gen, init='random'):
        super().__init__()
        self.kind = kind
        self.bn = nn.BatchNorm1d(d)
        if kind == 'linear':
            self.lin = nn.Linear(d, K)
            self.frame = None
        else:
            if kind in ('designed',) or (kind == 'untf' and init == 'designed'):
                F0 = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'designed_{d}x{K}.pt'))
            elif kind in ('untf', 'fixed'):
                F0 = random_untf(d, K, generator=gen)
            elif kind == 'parseval':
                F0 = tyler_retract(torch.randn(d, K, generator=gen, dtype=torch.float64))[0]
            else:
                F0 = torch.randn(d, K, generator=gen, dtype=torch.float64)
                F0 = F0 / F0.norm(dim=0, keepdim=True)
            self.frame = nn.Parameter(F0.float(), requires_grad=(kind not in ('fixed', 'designed')))
            self.logs = nn.Parameter(torch.tensor(math.log(16.0)))

    def forward(self, h, normalize_cos=False):
        h = self.bn(h)
        if self.kind == 'linear':
            return self.lin(h)
        hn = h / (h.norm(dim=1, keepdim=True) + 1e-8)
        Fm = self.frame
        if normalize_cos:
            Fm = Fm / Fm.norm(dim=0, keepdim=True)
        return self.logs.exp() * hn @ Fm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cifar100')
    ap.add_argument('--imb', type=float, default=100)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--head', default='untf')
    ap.add_argument('--hopt', default='isotropyadam')      # isotropyadam | radam | rsgd | projadam | altadam | penalty | adam | oblique | parseval
    ap.add_argument('--hlr', type=float, default=1e-3)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--init', default='random')
    ap.add_argument('--out', required=True)
    ap.add_argument('--eval_every', type=int, default=50)
    ap.add_argument('--fast', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = 'cuda'
    xtr, ytr, xte, yte = load_cifar(a.dataset)
    K = int(ytr.max() + 1)
    idx = long_tail_indices(ytr, a.imb, K)
    xtr, ytr = xtr[idx], ytr[idx]
    counts = torch.tensor(np.bincount(ytr, minlength=K))
    tr = GPUData(xtr, ytr, a.dataset, dev)
    te = GPUData(xte, yte, a.dataset, dev)
    net = ResNet32().to(dev)
    gen = torch.Generator().manual_seed(0)
    head = Head(a.head, net.dim, K, gen, a.init).to(dev)
    normalize_cos = (a.head == 'cosine' and a.hopt == 'adam')
    bb_params = list(net.parameters()) + list(head.bn.parameters())
    if a.head == 'linear':
        bb_params += list(head.lin.parameters())
    opt = torch.optim.SGD(bb_params, lr=a.lr, momentum=0.9, weight_decay=a.wd)
    hopts = []
    if a.head != 'linear':
        hopts.append(torch.optim.Adam([head.logs], lr=1e-3))
        if a.head not in ('fixed', 'designed'):
            if a.hopt in ('adam', 'penalty'):
                hopts.append(torch.optim.Adam([head.frame], lr=a.hlr))
            elif a.head == 'untf' and a.hopt in ('isotropyadam', 'radam', 'rsgd', 'projadam'):
                if a.fast:   # GPU path (dense frame-Laplacian solves, fixed Newton steps), float64
                    hopts.append(FastIsotropyAdam([head.frame], lr=a.hlr, method=a.hopt, dtype=torch.float64))
                else:
                    hopts.append(LeanIsotropyAdam([head.frame], lr=a.hlr, method=a.hopt))
            else:
                method = {'cosine': 'oblique', 'parseval': 'parseval'}.get(a.head, a.hopt)
                hopts.append(FrameOptimizer([head.frame], lr=a.hlr, method=method))
    steps_per_epoch = math.ceil(tr.n / a.bs)
    total = a.epochs * steps_per_epoch
    warm = 5 * steps_per_epoch
    lr_mult = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    base_hlr = [g['lr'] for o in hopts for g in o.param_groups]
    gg = torch.Generator(device=dev); gg.manual_seed(0)
    log = []
    t0 = time.time()
    step = 0
    for ep in range(1, a.epochs + 1):
        net.train(); head.train()
        for xb, yb in tr.batches(a.bs, augment=True, gen=gg):
            m = lr_mult(step)
            for g in opt.param_groups:
                g['lr'] = a.lr * m
            j = 0
            for o in hopts:
                for g in o.param_groups:
                    g['lr'] = base_hlr[j] * m; j += 1
            with torch.autocast('cuda', dtype=torch.float16):
                feats = net(xb)
            logits = head(feats.float(), normalize_cos)
            loss = Fnn.cross_entropy(logits, yb)
            if a.hopt == 'penalty' and head.frame is not None:
                loss = loss + a.lam * penalty(head.frame)
            opt.zero_grad(set_to_none=True)
            for o in hopts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for o in hopts:
                o.step()
            step += 1
        if ep % a.eval_every == 0 or ep == a.epochs:
            rec = evaluate(net, head, te, counts, normalize_cos)
            rec.update(epoch=ep, loss=loss.item(), time=time.time() - t0)
            if head.frame is not None:
                F = head.frame.detach().double()
                rec['feas'] = feasibility(F)
                rec['coh'] = coherence(F)
                nr = F.norm(dim=0)
                rec['norm_ratio'] = (nr.max() / nr.min()).item()
                if a.head in ('untf', 'fixed', 'designed'):
                    rec['gap'] = frame_gap(F.cpu())
            log.append(rec)
            print(json.dumps(rec), flush=True)
            json.dump(dict(args=vars(a), log=log), open(a.out, 'w'), indent=1)


@torch.no_grad()
def evaluate(net, head, te, counts, normalize_cos):
    net.eval(); head.eval()
    preds = []
    for xb, yb in te.batches(1000, augment=False, shuffle=False):
        with torch.autocast('cuda', dtype=torch.float16):
            feats = net(xb)
        preds.append(head(feats.float(), normalize_cos).argmax(1))
    pred = torch.cat(preds)
    y = te.y
    acc = (pred == y).double()
    cnt = counts.to(y.device)[y]
    many, few = cnt > 100, cnt < 20
    med = ~many & ~few
    return dict(acc=acc.mean().item(), many=acc[many].mean().item(), med=acc[med].mean().item(), few=acc[few].mean().item())


if __name__ == '__main__':
    main()
