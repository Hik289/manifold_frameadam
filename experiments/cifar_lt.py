"""Long-tailed CIFAR: data, ResNet-32 backbone, frame-constrained heads."""
import os, pickle, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

CIFAR_ROOT = os.environ.get('CIFAR_ROOT', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))


def load_cifar(name):
    if name == 'cifar100':
        d = os.path.join(CIFAR_ROOT, 'cifar-100-python')
        tr = pickle.load(open(os.path.join(d, 'train'), 'rb'), encoding='latin1')
        te = pickle.load(open(os.path.join(d, 'test'), 'rb'), encoding='latin1')
        xtr, ytr = tr['data'], np.array(tr['fine_labels'])
        xte, yte = te['data'], np.array(te['fine_labels'])
    else:
        d = os.path.join(CIFAR_ROOT, 'cifar-10-batches-py')
        xs, ys = [], []
        for i in range(1, 6):
            b = pickle.load(open(os.path.join(d, f'data_batch_{i}'), 'rb'), encoding='latin1')
            xs.append(b['data']); ys += b['labels']
        xtr, ytr = np.concatenate(xs), np.array(ys)
        b = pickle.load(open(os.path.join(d, 'test_batch'), 'rb'), encoding='latin1')
        xte, yte = b['data'], np.array(b['labels'])
    xtr = xtr.reshape(-1, 3, 32, 32)
    xte = xte.reshape(-1, 3, 32, 32)
    return xtr, ytr, xte, yte


def long_tail_indices(y, imb, K):
    """Standard exponential profile (Cao et al. 2019): n_k = n_max * imb^{-k/(K-1)}, first images of each class."""
    n_max = int((y == 0).sum())
    idx = []
    for k in range(K):
        n_k = int(n_max * (1.0 / imb) ** (k / (K - 1)))
        idx.append(np.where(y == k)[0][:n_k])
    return np.concatenate(idx)


MEAN = {'cifar100': (0.5071, 0.4865, 0.4409), 'cifar10': (0.4914, 0.4822, 0.4465)}
STD = {'cifar100': (0.2673, 0.2564, 0.2762), 'cifar10': (0.2470, 0.2435, 0.2616)}


class GPUData:
    """Whole dataset on the GPU, random crop (pad 4) and flip done on the GPU."""

    def __init__(self, x, y, name, device):
        self.x = torch.tensor(x, dtype=torch.float32, device=device).div_(255)
        m = torch.tensor(MEAN[name], device=device).view(1, 3, 1, 1)
        s = torch.tensor(STD[name], device=device).view(1, 3, 1, 1)
        self.x = (self.x - m) / s
        self.y = torch.tensor(y, dtype=torch.long, device=device)
        self.n = len(y)
        self.device = device

    def batches(self, bs, augment=True, shuffle=True, gen=None):
        perm = torch.randperm(self.n, device=self.device, generator=gen) if shuffle else torch.arange(self.n, device=self.device)
        for i in range(0, self.n, bs):
            j = perm[i:i + bs]
            xb, yb = self.x[j], self.y[j]
            if augment:
                B = xb.shape[0]
                xp = Fnn.pad(xb, (4, 4, 4, 4))
                ox = torch.randint(0, 9, (B,), device=self.device, generator=gen)
                oy = torch.randint(0, 9, (B,), device=self.device, generator=gen)
                ar = torch.arange(32, device=self.device)
                rows = (oy[:, None] + ar[None, :])
                cols = (ox[:, None] + ar[None, :])
                xb = xp[torch.arange(B, device=self.device)[:, None, None, None], torch.arange(3, device=self.device)[None, :, None, None],
                        rows[:, None, :, None], cols[:, None, None, :]]
                flip = torch.rand(B, device=self.device, generator=gen) < 0.5
                xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
            yield xb, yb


# ------------------------------------------------------------------ ResNet-32 for CIFAR (He et al. 2016)
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        o = Fnn.relu(self.b1(self.c1(x)))
        o = self.b2(self.c2(o))
        return Fnn.relu(o + (x if self.short is None else self.short(x)))


class ResNet32(nn.Module):
    def __init__(self, n=5, width=16):
        super().__init__()
        self.c = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.b = nn.BatchNorm2d(width)
        layers, cin = [], width
        for i, cout in enumerate([width, 2 * width, 4 * width]):
            for j in range(n):
                layers.append(BasicBlock(cin, cout, 2 if (j == 0 and i > 0) else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.dim = cin

    def forward(self, x):
        o = Fnn.relu(self.b(self.c(x)))
        o = self.layers(o)
        return Fnn.adaptive_avg_pool2d(o, 1).flatten(1)
