"""Vector-quantized autoencoders with balanced codebooks (MNIST, Fashion-MNIST, CIFAR-10).

The encoder maps an image to a grid of vectors z in R^d; each vector is replaced by one of K codes, the columns
of a codebook C in R^{d x K} (K > d), and the decoder reconstructs the image from the codes. Every method uses
the same encoder, decoder and losses and differs only in the geometry of the codebook and how it is trained:

  euclid     VQ-VAE: free codes, nearest code in Euclidean distance, codebook trained by Adam
  ema        VQ-VAE with exponential-moving-average k-means updates of the codebook
  ema_reset  ema, and codes unused for one epoch are restarted at random encoder outputs
  cosine     unit-norm codes as normalized free vectors (cosine VQ), unit encodings, Adam
  oblique    unit-norm codes, Riemannian Adam on the product of spheres, one second moment per code
  parseval   tight codebook C C^T = (K/d) I without unit norms, Riemannian Adam (scalar second moment)
  fixed      a fixed random unit-norm tight frame (only the autoencoder learns)
  penalty    free codes with the penalty ||C C^T - aI||^2 + sum(||c_k||^2-1)^2, Adam
  projadam   unit-norm tight frame; Adam step on the entries, then the radial isotropic retraction
  radam      unit-norm tight frame; Riemannian Adam with one scalar second moment
  rsgd       unit-norm tight frame; Riemannian SGD with heavy-ball momentum
  isotropyadam  unit-norm tight frame; POISE (ours), selected by its working name

For all methods except euclid/ema/ema_reset the encodings are normalized to unit length and the code with the
largest inner product is selected.
"""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from poise.core import FastPOISE, random_untf, penalty, coherence, frame_gap
from run_erasure import load

UNTF_OPT = ('isotropyadam', 'radam', 'rsgd', 'projadam')
NORMALIZED = ('cosine', 'oblique', 'parseval', 'fixed', 'penalty') + UNTF_OPT


# ---------------------------------------------------------------------------------------------- model
class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, 1, 1)
        self.b = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x + self.b(Fnn.relu(self.a(Fnn.relu(x))))


class Enc(nn.Module):
    def __init__(self, cin, d, ch, bn=True):
        super().__init__()
        layers = [nn.Conv2d(cin, ch, 4, 2, 1), nn.ReLU(), nn.Conv2d(ch, 2 * ch, 4, 2, 1),
                  Res(2 * ch), Res(2 * ch), nn.ReLU(), nn.Conv2d(2 * ch, d, 1)]
        if bn:   # centre every channel over the data, so that encodings point in many directions from the start
            layers.append(nn.BatchNorm2d(d, affine=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Dec(nn.Module):
    def __init__(self, cout, d, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(d, 2 * ch, 3, 1, 1), Res(2 * ch), Res(2 * ch), nn.ReLU(),
                                 nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(ch, cout, 4, 2, 1))

    def forward(self, z):
        return self.net(z)


# ---------------------------------------------------------------------------------------------- codebook optimizers (GPU)
class ObliqueAdam:
    """Riemannian Adam on the product of unit spheres with one second moment per column."""

    def __init__(self, C, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.C, self.lr, self.b1, self.b2, self.eps = C, lr, b1, b2, eps
        d, K = C.shape
        self.m = torch.zeros(d, K, device=C.device)
        self.v = torch.zeros(K, device=C.device)
        self.t = 0
        self.param_groups = [dict(lr=lr)]

    @torch.no_grad()
    def step(self):
        C, E = self.C.data, self.C.grad
        if E is None:
            return
        self.t += 1
        lr = self.param_groups[0]['lr']
        pr = lambda Z: Z - C * (C * Z).sum(0, keepdim=True)
        g = pr(E)
        self.m = self.b1 * pr(self.m) + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * (g * g).sum(0) / C.shape[0]
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        u = pr(mh / (vh.sqrt() + self.eps))
        Cn = C - lr * u
        self.C.data.copy_(Cn / Cn.norm(dim=0, keepdim=True))

    def zero_grad(self):
        self.C.grad = None


class ParsevalAdam:
    """Riemannian Adam on the scaled Stiefel set {C C^T = (K/d) I} (tightness only), scalar second moment."""

    def __init__(self, C, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.C, self.lr, self.b1, self.b2, self.eps = C, lr, b1, b2, eps
        d, K = C.shape
        self.alpha = K / d
        self.m = torch.zeros(d, K, device=C.device)
        self.v = torch.zeros((), device=C.device)
        self.t = 0
        self.param_groups = [dict(lr=lr)]

    @torch.no_grad()
    def step(self):
        C, E = self.C.data, self.C.grad
        if E is None:
            return
        self.t += 1
        lr = self.param_groups[0]['lr']
        pr = lambda Z: Z - 0.5 * (Z @ C.T + C @ Z.T) @ C / self.alpha
        g = pr(E)
        self.m = self.b1 * pr(self.m) + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * (g * g).mean()
        u = (self.m / (1 - self.b1 ** self.t)) / ((self.v / (1 - self.b2 ** self.t)).sqrt() + self.eps)
        G = (C - lr * u).double()
        w, V = torch.linalg.eigh(G @ G.T)
        self.C.data.copy_((math.sqrt(self.alpha) * ((V * w.rsqrt()) @ V.T) @ G).float())

    def zero_grad(self):
        self.C.grad = None


# ---------------------------------------------------------------------------------------------- quantizer
class Quantizer(nn.Module):
    def __init__(self, method, d, K, gen):
        super().__init__()
        self.method, self.d, self.K = method, d, K
        if method in ('euclid', 'ema', 'ema_reset'):
            C0 = torch.randn(d, K, generator=gen) * 0.1
        elif method == 'cosine' or method == 'penalty':
            C0 = random_untf(d, K, generator=gen).float()
        elif method == 'parseval':
            G = torch.randn(d, K, generator=gen, dtype=torch.float64)
            w, V = torch.linalg.eigh(G @ G.T)
            C0 = (math.sqrt(K / d) * ((V * w.rsqrt()) @ V.T) @ G).float()
        else:
            C0 = random_untf(d, K, generator=gen).float()
        self.C = nn.Parameter(C0, requires_grad=(method not in ('fixed', 'ema', 'ema_reset')))
        if method in ('ema', 'ema_reset'):
            self.register_buffer('ema_n', torch.ones(K))
            self.register_buffer('ema_w', C0.clone())
        self.register_buffer('use_epoch', torch.zeros(K))

    def codes(self):
        if self.method == 'cosine':
            return self.C / self.C.norm(dim=0, keepdim=True)
        return self.C

    def forward(self, z, beta=0.25, train=True):
        B, d, h, w = z.shape
        zf = z.permute(0, 2, 3, 1).reshape(-1, d)
        C = self.codes()
        if self.method in NORMALIZED:
            zf = zf / (zf.norm(dim=1, keepdim=True) + 1e-6)
            k = (zf @ C.detach()).argmax(1)
        else:
            dist = (zf * zf).sum(1, keepdim=True) - 2 * zf @ C.detach() + (C.detach() * C.detach()).sum(0, keepdim=True)
            k = dist.argmin(1)
        zq = C.t()[k]
        if self.method in ('ema', 'ema_reset'):
            loss = beta * ((zf - zq.detach()) ** 2).sum(1).mean()
            if train:
                with torch.no_grad():
                    onehot = Fnn.one_hot(k, self.K).float()
                    n = onehot.sum(0)
                    s = zf.detach().t() @ onehot
                    self.ema_n.mul_(0.99).add_(n, alpha=0.01)
                    self.ema_w.mul_(0.99).add_(s, alpha=0.01)
                    tot = self.ema_n.sum()
                    nn_ = (self.ema_n + 1e-5) / (tot + self.K * 1e-5) * tot
                    self.C.data.copy_(self.ema_w / nn_)
        else:
            loss = ((zf.detach() - zq) ** 2).sum(1).mean() + beta * ((zf - zq.detach()) ** 2).sum(1).mean()
        if train:
            with torch.no_grad():
                self.use_epoch.index_add_(0, k, torch.ones_like(k, dtype=torch.float))
        zst = zf + (zq - zf).detach()
        out = zst.reshape(B, h, w, d).permute(0, 3, 1, 2)
        return out, loss, k, zf.detach()


# ---------------------------------------------------------------------------------------------- data
def to_gpu(x, cin, side, dev):
    t = torch.tensor(x, dtype=torch.float32).reshape(-1, cin, side, side)
    return (t - 0.5).to(dev)


@torch.no_grad()
def evaluate(enc, dec, q, X, bs=1000):
    enc.eval(); dec.eval()
    se, n = 0.0, 0
    counts = torch.zeros(q.K, device=X.device)
    for i in range(0, X.shape[0], bs):
        xb = X[i:i + bs]
        zq, _, k, _ = q(enc(xb), train=False)
        xr = dec(zq)
        se += ((xr - xb) ** 2).sum().item()
        n += xb.numel()
        counts.index_add_(0, k, torch.ones_like(k, dtype=torch.float))
    enc.train(); dec.train()
    p = counts / counts.sum()
    ent = -(p[p > 0] * p[p > 0].log()).sum().item()
    mse = se / n
    return dict(mse=mse, psnr=10 * math.log10(1.0 / mse), usage=(counts > 0).float().mean().item(), perplexity=math.exp(ent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='fmnist')
    ap.add_argument('--method', default='isotropyadam')
    ap.add_argument('--d', type=int, default=16)
    ap.add_argument('--K', type=int, default=256)
    ap.add_argument('--ch', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)      # autoencoder (Adam)
    ap.add_argument('--clr', type=float, default=1e-3)     # codebook
    ap.add_argument('--beta', type=float, default=0.25)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--nval', type=int, default=5000)
    ap.add_argument('--eval_every', type=int, default=20)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--subset', type=int, default=0)
    ap.add_argument('--ntrain', type=int, default=0)       # use only the first ntrain training images (0: all)
    ap.add_argument('--bn', type=int, default=1)
    ap.add_argument('--fdtype', default='float32')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = a.device
    xtr, ytr, xte, yte = load(a.dataset)
    cin, side = (1, 28) if a.dataset in ('mnist', 'fmnist') else (3, 32)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(xtr))
    xva, xtr = xtr[perm[:a.nval]], xtr[perm[a.nval:]]
    if a.subset:
        xtr, xva, xte = xtr[:a.subset], xva[:a.subset // 5], xte[:a.subset // 5]
    if a.ntrain:
        xtr = xtr[:a.ntrain]
    Xtr, Xva, Xte = to_gpu(xtr, cin, side, dev), to_gpu(xva, cin, side, dev), to_gpu(xte, cin, side, dev)
    gen = torch.Generator().manual_seed(0)
    enc, dec = Enc(cin, a.d, a.ch, bool(a.bn)).to(dev), Dec(cin, a.d, a.ch).to(dev)
    q = Quantizer(a.method, a.d, a.K, gen).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=a.lr)
    copt = None
    if a.method in ('euclid', 'cosine', 'penalty'):
        copt = torch.optim.Adam([q.C], lr=a.clr)
    elif a.method == 'oblique':
        copt = ObliqueAdam(q.C, a.clr)
    elif a.method == 'parseval':
        copt = ParsevalAdam(q.C, a.clr)
    elif a.method in UNTF_OPT:
        copt = FastPOISE([q.C], lr=a.clr, method=a.method, dtype=getattr(torch, a.fdtype))
    groups = [(g, g['lr']) for g in opt.param_groups] + ([(g, g['lr']) for g in copt.param_groups] if copt else [])
    n = Xtr.shape[0]
    spe = math.ceil(n / a.bs)
    total = a.epochs * spe
    warm = spe
    mult = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    g2 = torch.Generator(device=dev); g2.manual_seed(0)
    log, step, t0 = [], 0, time.time()
    best = None
    for ep in range(1, a.epochs + 1):
        q.use_epoch.zero_()
        perm_t = torch.randperm(n, device=dev, generator=g2)
        for i in range(0, n, a.bs):
            xb = Xtr[perm_t[i:i + a.bs]]
            m = mult(step)
            for g, base in groups:
                g['lr'] = base * m
            zq, vq_loss, k, zf = q(enc(xb), a.beta, train=True)
            xr = dec(zq)
            rec = ((xr - xb) ** 2).mean()
            loss = rec + vq_loss
            if a.method == 'penalty':
                loss = loss + a.lam * penalty(q.C)
            opt.zero_grad(set_to_none=True)
            if copt is not None:
                copt.zero_grad()
            loss.backward()
            opt.step()
            if copt is not None:
                copt.step()
            step += 1
        if a.method == 'ema_reset':
            with torch.no_grad():
                dead = (q.use_epoch == 0).nonzero().flatten()
                if len(dead):
                    zs = zf[torch.randint(0, zf.shape[0], (len(dead),), device=dev, generator=g2)]
                    q.ema_w[:, dead] = zs.t()
                    q.ema_n[dead] = 1.0
                    q.C.data[:, dead] = zs.t()
        if ep % a.eval_every == 0 or ep == a.epochs or ep == 1:
            rv = evaluate(enc, dec, q, Xva)
            rt = evaluate(enc, dec, q, Xte)
            rec_ = dict(epoch=ep, time=time.time() - t0, loss=loss.item(), train_usage=(q.use_epoch > 0).float().mean().item(),
                        val_mse=rv['mse'], val_usage=rv['usage'], **rt)
            C = q.codes().detach().double().cpu()
            d_, K_ = C.shape
            rec_['tight'] = (C @ C.T - (K_ / d_) * torch.eye(d_, dtype=C.dtype)).norm().item()
            nr = C.norm(dim=0)
            rec_['norm_ratio'] = (nr.max() / nr.min()).item()
            rec_['coh'] = coherence(C)
            if best is None or rv['mse'] < best['val_mse']:
                best = dict(rec_)
            rec_['best'] = best
            log.append(rec_)
            print(json.dumps({k: v for k, v in rec_.items() if k != 'best'}), flush=True)
            json.dump(dict(args=vars(a), log=log), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
