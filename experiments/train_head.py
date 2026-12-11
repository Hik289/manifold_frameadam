"""Train classifier heads on frozen long-tailed features (classifier-learning stage)."""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn.functional as Fnn
from isotropyadam.core import FrameOptimizer, random_untf, tyler_retract, feasibility, penalty, coherence, frame_gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True)
    ap.add_argument('--head', default='untf')            # linear | cosine | untf | parseval | fixed
    ap.add_argument('--opt', default='isotropyadam')        # isotropyadam ... | adam | penalty
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--sampling', default='instance')    # instance | class
    ap.add_argument('--lam', type=float, default=1.0)    # penalty weight
    ap.add_argument('--wd', type=float, default=0.0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--eval_every', type=int, default=100)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    D = torch.load(a.feats)
    ftr, ytr, fte, yte, counts = D['ftr'].double(), D['ytr'].long(), D['fte'].double(), D['yte'].long(), D['counts']
    K = int(counts.numel()); d = ftr.shape[1]
    mu = ftr.mean(0, keepdim=True)
    def prep(f):
        f = f - mu
        return f / f.norm(dim=1, keepdim=True)
    htr, hte = prep(ftr), prep(fte)
    g = torch.Generator().manual_seed(0)
    euc = []
    logs = torch.nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float64))
    if a.head == 'linear':
        W = torch.nn.Parameter(0.01 * torch.randn(K, d, generator=g, dtype=torch.float64))
        b = torch.nn.Parameter(torch.zeros(K, dtype=torch.float64))
        euc = [W, b]
        logits_fn = lambda h: h @ W.T * 16.0 + b
        frame = None
    else:
        F0 = random_untf(d, K, generator=g) if a.head in ('untf', 'fixed') else torch.randn(d, K, generator=g, dtype=torch.float64)
        if a.head == 'cosine':
            F0 = F0 / F0.norm(dim=0, keepdim=True)
        if a.head == 'parseval':
            F0 = tyler_retract(F0)[0]
        frame = torch.nn.Parameter(F0.clone())
        euc = [logs]
        if a.opt in ('adam', 'penalty'):
            if a.head == 'cosine':
                logits_fn = lambda h: torch.exp(logs) * h @ (frame / frame.norm(dim=0, keepdim=True))
            else:
                logits_fn = lambda h: torch.exp(logs) * h @ frame
        else:
            logits_fn = lambda h: torch.exp(logs) * h @ frame
    opts = []
    if a.head == 'linear':
        opts.append(torch.optim.Adam(euc, lr=a.lr, weight_decay=a.wd))
    else:
        opts.append(torch.optim.Adam(euc, lr=1e-2))
        if a.head != 'fixed':
            if a.opt in ('adam', 'penalty'):
                opts.append(torch.optim.Adam([frame], lr=a.lr))
            else:
                method = {'cosine': 'oblique', 'parseval': 'parseval'}.get(a.head, a.opt)
                opts.append(FrameOptimizer([frame], lr=a.lr, method=method))
    n = len(ytr)
    if a.sampling == 'class':
        wts = (1.0 / counts.double())[ytr]
    log = []
    t0 = time.time()
    steps = math.ceil(n / a.bs)
    for ep in range(1, a.epochs + 1):
        if a.sampling == 'class':
            perm = torch.multinomial(wts, n, replacement=True, generator=g)
        else:
            perm = torch.randperm(n, generator=g)
        for i in range(steps):
            j = perm[i * a.bs:(i + 1) * a.bs]
            loss = Fnn.cross_entropy(logits_fn(htr[j]), ytr[j])
            if a.opt == 'penalty' and frame is not None:
                loss = loss + a.lam * penalty(frame)
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            rec = evaluate(logits_fn, hte, yte, counts, frame, a)
            rec.update(epoch=ep, loss=loss.item(), time=time.time() - t0)
            log.append(rec)
            print(json.dumps(rec), flush=True)
    if a.out:
        json.dump(dict(args=vars(a), log=log), open(a.out, 'w'), indent=1)


@torch.no_grad()
def evaluate(logits_fn, hte, yte, counts, frame, a):
    if frame is not None and a.opt == 'penalty':
        # report the projected (feasible) head as well
        pass
    pred = logits_fn(hte).argmax(1)
    acc = (pred == yte).double()
    many = counts[yte] > 100
    few = counts[yte] < 20
    med = ~many & ~few
    rec = dict(acc=acc.mean().item(), many=acc[many].mean().item(), med=acc[med].mean().item(), few=acc[few].mean().item())
    if frame is not None:
        F = frame.data
        if a.head == 'untf' and a.opt == 'penalty':
            rec['feas'] = feasibility(F)
        elif a.head in ('untf', 'fixed'):
            rec['feas'] = feasibility(F)
            rec['gap'] = frame_gap(F)
        rec['coh'] = coherence(F)
        nr = F.norm(dim=0)
        rec['norm_ratio'] = (nr.max() / nr.min()).item()
    return rec


if __name__ == '__main__':
    main()
