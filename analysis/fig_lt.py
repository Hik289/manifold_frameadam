"""Long-tailed classification (Figure 3).
(a) CIFAR-100-LT (rho=100, ResNet-32, d=64): test accuracy on many-, medium- and few-shot classes and on all
    classes after 2000 epochs, for every head.
(b) Fashion-MNIST, exponential profile (rho=100), d=4: accuracy on the five rarest classes against epochs for
    the linear head, the cosine head and heads on M (step size chosen by validation accuracy)."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from style import setup, FULL, COLOR, NAME, panel_label
setup()
S = json.load(open('results/lt_summary.json'))
fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.95), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axes[0]
heads = [('linear', 'r100_linear'), ('cosine', 'r100_cosine'), ('fixed', 'r100_fixed'), ('isotropyadam', 'r100_untf_isotropyadam_3e-3')]
avail = []


def smooth(y, k=3):
    out = np.empty_like(y)
    for i in range(len(y)):
        lo, hi = max(0, i - k // 2), min(len(y), i + k // 2 + 1)
        out[i] = y[lo:hi].mean()
    return out


for k, f in heads:
    p = f'results/raw/c100lt/{f}.json'
    if not os.path.exists(p):
        continue
    D = json.load(open(p)); L = D['log']
    if not L:
        continue
    avail.append(k)
    e = np.array([r['epoch'] for r in L]); y = smooth(100 * np.array([r['few'] for r in L]))
    lab = {'projadam': r'Projected Adam on $\mathcal{M}$', 'isotropyadam': r'IsotropyAdam on $\mathcal{M}$ (ours)'}.get(k, NAME[k])
    ax.plot(e, y, color=COLOR[k], lw=1.7 if k == 'isotropyadam' else 1.1, label=lab, zorder=3 if k == 'isotropyadam' else 2)
ax.set_xlim(0, 2000); ax.set_ylim(0, 15)
ax.set_xlabel('epoch'); ax.set_ylabel('few-shot accuracy (%)')
ax.legend(ncol=2, fontsize=5.8, loc='upper left', handlelength=1.4, columnspacing=1.0, labelspacing=0.2)
panel_label(ax, r'(a) CIFAR-100-LT, $\rho=100$, $d=64$')
ax = axes[1]
for k in ['linear', 'cosine', 'rsgd', 'isotropyadam']:
    m = S[k]['fmnist_exp100']
    if not m:
        continue
    D = json.load(open('results/raw/ltm5/' + m['file'])); L = D['log']
    lab = {'rsgd': r'Riemannian SGD on $\mathcal{M}$', 'isotropyadam': r'IsotropyAdam on $\mathcal{M}$ (ours)'}.get(k, NAME[k])
    ax.plot([r['epoch'] for r in L], [100 * r['minority'] for r in L], color=COLOR[k], lw=1.7 if k == 'isotropyadam' else 1.0,
            label=lab, zorder=3 if k == 'isotropyadam' else 2)
ax.set_xscale('log'); ax.set_xlim(40, 2000); ax.set_ylim(0, 62)
ax.set_xlabel('epoch'); ax.set_ylabel('rare-class accuracy (%)')
ax.legend(fontsize=5.9, loc='lower right', handlelength=1.4, labelspacing=0.25)
panel_label(ax, r'(b) Fashion-MNIST, exponential, $d=4$')
fig.tight_layout(w_pad=1.0)
fig.savefig('out/fig_lt.pdf'); fig.savefig('out/fig_lt.png', dpi=200)
print('heads with CIFAR results:', avail)
