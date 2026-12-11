"""Figure 2 (main text): rare columns learn fast and stay apart.
(a) planted head (N=48, rho=1000, step size 1e-2 for all): rare-class test accuracy against epochs;
(b) word embeddings on text8: distance moved by the word vectors in the first 20 epochs, averaged over bins of the
    frequency rank (reads results/speed_summary.json, written by fig_speed.py);
(c) CIFAR-100-LT (rho=100, ResNet-32, d=64): few-shot test accuracy of four heads against epochs, smoothed over
    three evaluations."""
import json, glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import setup, FULL, COLOR, NAME, panel_label
setup()
METHODS = ['poise', 'radam', 'rsgd', 'penalty', 'projadam']
OURS = 'poise'
S = json.load(open('results/speed_summary.json'))


def style_of(m):
    return dict(color=COLOR[m], lw=1.8 if m == OURS else 1.0, zorder=4 if m == OURS else 2)


runs = {}
for f in sorted(glob.glob('results/raw/teacher_sweep/t_*.json')):
    D = json.load(open(f)); a = D['args']
    if D['log'] and D['log'][-1]['epoch'] == a['epochs']:
        runs[(a['K'], int(a['imb']), a['method'], a['lr'])] = D

fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.98))
# ---------------------------------------------------------------- (a) planted head
ax = axes[0]
for m in METHODS:
    D = runs[(48, 1000, m, 0.01)]
    e = np.array([r['epoch'] for r in D['log']]); y = 100 * np.array([r['tail_acc'] for r in D['log']])
    ax.plot(e, y, **style_of(m))
ax.set_xscale('log'); ax.set_xlim(8, 2000); ax.set_ylim(0, 88)
ax.set_xlabel('epoch'); ax.set_ylabel('rare-class accuracy (%)')
panel_label(ax, '(a) planted head')
# ---------------------------------------------------------------- (b) word vectors
ax = axes[1]
EDGES = [0, 100, 1000, 5000, 20000, 47134]
centers = [np.sqrt(max(lo, 1) * hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
for m in METHODS:
    dd = S['glove'][m]['disp20']
    y = [dd['disp_%d_%d' % (lo, hi)] for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    ax.plot(centers, y, 'o-', ms=3.0, **style_of(m))
ax.axhline(np.sqrt(2), color='#bbbbbb', lw=0.6, ls=':')
ax.text(12, np.sqrt(2) + 0.035, 'orthogonal to the start', fontsize=5.8, color='#777777', va='bottom')
ax.set_xscale('log'); ax.set_xlim(6, 60000); ax.set_ylim(0, 1.62)
ax.set_xticks([10, 1e2, 1e3, 1e4]); ax.minorticks_off()
ax.set_xlabel('frequency rank of the word'); ax.set_ylabel('distance moved in 20 epochs')
panel_label(ax, '(b) word vectors')
# ---------------------------------------------------------------- (c) CIFAR-100-LT heads


def smooth(y, k=3):
    out = np.empty_like(y)
    for i in range(len(y)):
        lo, hi = max(0, i - k // 2), min(len(y), i + k // 2 + 1)
        out[i] = y[lo:hi].mean()
    return out


ax = axes[2]
HEADS = [('linear', 'r100_linear', 'Linear head'), ('cosine', 'r100_cosine', 'Cosine head'),
         ('fixed', 'r100_fixed', 'Fixed random frame'), ('poise', 'r100_untf_poise_3e-3', r'POISE on $\mathcal{M}$')]
for k, f, lab in HEADS:
    L = json.load(open('results/raw/c100lt/%s.json' % f))['log']
    e = np.array([r['epoch'] for r in L]); y = smooth(100 * np.array([r['few'] for r in L]))
    ax.plot(e, y, color=COLOR[k], lw=1.8 if k == OURS else 1.1, label=lab, zorder=4 if k == OURS else 2)
ax.set_xlim(0, 2000); ax.set_ylim(0, 17.5); ax.set_yticks([0, 5, 10, 15])
ax.set_xlabel('epoch'); ax.set_ylabel('few-shot accuracy (%)')
ax.legend(fontsize=6.2, loc='upper left', handlelength=1.4, labelspacing=0.2, ncol=2, columnspacing=0.9, borderaxespad=0.2)
panel_label(ax, '(c) CIFAR-100-LT, few-shot')

handles = [Line2D([], [], color=COLOR[m], lw=1.8 if m == OURS else 1.1) for m in METHODS]
fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.9))
# optimizer legend over panels (a) and (b), which compare the five optimizers on M
x0 = axes[0].get_position().x0; x1 = axes[1].get_position().x1
fig.legend(handles, [NAME[m] for m in METHODS], loc='lower center', ncol=5, bbox_to_anchor=((x0 + x1) / 2, 0.905),
           handlelength=1.5, columnspacing=1.1, fontsize=6.6)
fig.savefig('out/fig_exp.pdf', bbox_inches='tight'); fig.savefig('out/fig_exp.png', dpi=220, bbox_inches='tight')
print('written figures/fig_exp.pdf')
