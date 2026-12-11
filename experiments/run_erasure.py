"""Erasure robustness of an overcomplete frame layer.

Model: x -> whitened PCA coordinates p in R^d -> z = ReLU(F^T p + b), F in R^{d x N} (N > d) -> readout -> logits.
At test time a random fraction of the N hidden units is erased (set to zero). The frame F is trained under
different constraints/optimizers; everything else is identical.
"""
import os, sys, json, time, math, argparse, gzip, struct, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from isotropyadam.core import FrameOptimizer, random_untf, tyler_retract, feasibility, penalty, coherence, frame_gap, harmonic_untf

ROOTS = {
    'mnist': os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'MNIST', 'raw'),
    'fmnist': os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'FashionMNIST', 'raw'),
    'cifar10': os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'cifar-10-batches-py'),
}


def read_idx(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rb') as f:
        magic = struct.unpack('>I', f.read(4))[0]
        nd = magic & 0xff
        shape = struct.unpack('>' + 'I' * nd, f.read(4 * nd))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def load(name):
    r = os.environ.get('DATA_' + name.upper(), ROOTS[name])
    if name in ('mnist', 'fmnist'):
        def p(stem):
            for c in (stem, stem + '.gz'):
                if os.path.exists(os.path.join(r, c)):
                    return os.path.join(r, c)
            raise FileNotFoundError(stem)
        xtr = read_idx(p('train-images-idx3-ubyte')).reshape(60000, -1).astype(np.float32) / 255
        ytr = read_idx(p('train-labels-idx1-ubyte')).astype(np.int64)
        xte = read_idx(p('t10k-images-idx3-ubyte')).reshape(10000, -1).astype(np.float32) / 255
        yte = read_idx(p('t10k-labels-idx1-ubyte')).astype(np.int64)
    else:
        xs, ys = [], []
        for i in range(1, 6):
            b = pickle.load(open(os.path.join(r, f'data_batch_{i}'), 'rb'), encoding='latin1')
            xs.append(b['data']); ys += b['labels']
        xtr, ytr = np.concatenate(xs).astype(np.float32) / 255, np.array(ys, dtype=np.int64)
        b = pickle.load(open(os.path.join(r, 'test_batch'), 'rb'), encoding='latin1')
        xte, yte = b['data'].astype(np.float32) / 255, np.array(b['labels'], dtype=np.int64)
    return xtr, ytr, xte, yte


def pca_whiten(xtr, xte, d):
    mu = xtr.mean(0, keepdims=True)
    C = np.cov((xtr - mu).T)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1][:d]
    P = V[:, idx] / np.sqrt(w[idx])[None, :]
    return (xtr - mu) @ P, (xte - mu) @ P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='fmnist')
    ap.add_argument('--d', type=int, default=32)
    ap.add_argument('--N', type=int, default=128)
    ap.add_argument('--method', default='isotropyadam')   # isotropyadam radam rsgd projadam altadam penalty | free | oblique | parseval | fixed
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--rlr', type=float, default=1e-3)   # readout learning rate (Adam)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--ntrain', type=int, default=10000)
    ap.add_argument('--drop', type=float, default=0.0)  # training-time erasure rate on hidden units
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--eval_every', type=int, default=200)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    xtr, ytr, xte, yte = load(a.dataset)
    rng = np.random.default_rng(0)
    sel = rng.permutation(len(ytr))[:a.ntrain]
    xtr, ytr = xtr[sel], ytr[sel]
    ptr, pte = pca_whiten(xtr, xte, a.d)
    ptr, pte = torch.tensor(ptr, dtype=torch.float32), torch.tensor(pte, dtype=torch.float32)
    ytr_t, yte_t = torch.tensor(ytr), torch.tensor(yte)
    K = int(ytr.max() + 1)
    gen = torch.Generator().manual_seed(0)
    d, N = a.d, a.N
    if a.method in ('free', 'penalty'):
        F0 = random_untf(d, N, generator=gen)
    elif a.method == 'oblique':
        F0 = random_untf(d, N, generator=gen)
    elif a.method == 'fixed':
        F0 = harmonic_untf(d, N)
    else:
        F0 = random_untf(d, N, generator=gen)
    frame = nn.Parameter(F0.float().clone(), requires_grad=(a.method != 'fixed'))
    bias = nn.Parameter(torch.zeros(N))
    readout = nn.Linear(N, K)
    eparams = [bias] + list(readout.parameters())
    opts = [torch.optim.Adam(eparams, lr=a.rlr)]
    if a.method in ('free', 'penalty'):
        opts.append(torch.optim.Adam([frame], lr=a.lr))
    elif a.method != 'fixed':
        opts.append(FrameOptimizer([frame], lr=a.lr, method=a.method))
    def forward(p, mask=None, drop=0.0):
        z = Fnn.relu(p @ frame + bias)
        if mask is not None:
            z = z * mask
        if drop > 0:
            z = Fnn.dropout(z, drop, training=True)
        return readout(z)
    n = len(ytr)
    steps = math.ceil(n / a.bs)
    log = []
    t0 = time.time()
    g = torch.Generator().manual_seed(1)
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n, generator=g)
        for i in range(steps):
            j = perm[i * a.bs:(i + 1) * a.bs]
            loss = Fnn.cross_entropy(forward(ptr[j], drop=a.drop), ytr_t[j])
            if a.method == 'penalty':
                loss = loss + a.lam * penalty(frame)
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            rec = dict(epoch=ep, loss=loss.item(), time=time.time() - t0)
            with torch.no_grad():
                ge = torch.Generator().manual_seed(123)
                for prate in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
                    accs = []
                    reps = 1 if prate == 0 else 10
                    for r in range(reps):
                        mask = (torch.rand(N, generator=ge) >= prate).float()
                        accs.append((forward(pte, mask).argmax(1) == yte_t).float().mean().item())
                    rec[f'acc_{prate:.1f}'] = float(np.mean(accs))
                F = frame.detach().double()
                rec['feas'] = feasibility(F)
                rec['coh'] = coherence(F)
                nr = F.norm(dim=0)
                rec['norm_ratio'] = (nr.max() / nr.min()).item()
                sv = torch.linalg.svdvals(F)
                rec['cond'] = (sv.max() / sv.min()).item()
            log.append(rec)
            print(json.dumps(rec), flush=True)
            json.dump(dict(args=vars(a), log=log), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
