"""Imbalanced teacher (data/raw/teacher_sweep): a planted unit-norm tight frame with d=16 and K classes, class
sizes decaying exponentially with ratio rho; five optimizers train the same head on M with the same step size.
(a) rare-class test accuracy against epochs for N=48, rho=1000;
(b) rare-class accuracy after 50 epochs against rho (N=48);
(c) final rare-class accuracy (epoch 2000) against rho (N=48).
Also writes data/teacher_summary.json (all K, rho, step sizes) for the appendix table and the text."""
import json, glob, os
import numpy as np
import matplotlib.pyplot as plt
from style import setup, FULL, COLOR, NAME, panel_label
setup()
METHODS = ['isotropyadam', 'radam', 'rsgd', 'penalty', 'projadam']
LR = 0.01


def load():
    runs = {}
    for f in sorted(glob.glob('results/raw/teacher_sweep/t_*.json')):
        D = json.load(open(f)); a = D['args']
        if not D['log'] or D['log'][-1]['epoch'] != a['epochs']:
            continue
        runs[(a['K'], int(a['imb']), a['method'], a['lr'])] = D
    return runs


def at(D, e):
    for r in D['log']:
        if r['epoch'] == e:
            return r['tail_acc']
    return None


runs = load()
summary = {}
for (K, rho, m, lr), D in runs.items():
    summary['%d_%d_%s_%g' % (K, rho, m, lr)] = dict(K=K, rho=rho, method=m, lr=lr, final=D['log'][-1]['tail_acc'],
                                                     e20=at(D, 20), e50=at(D, 50), e100=at(D, 100),
                                                     acc=D['log'][-1]['acc'], align=D['log'][-1].get('tail_align'))
json.dump(summary, open('results/teacher_summary.json', 'w'), indent=1)

fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.8), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axes[0]
for m in METHODS:
    D = runs.get((48, 1000, m, LR))
    if D is None:
        continue
    e = np.array([r['epoch'] for r in D['log']]); y = 100 * np.array([r['tail_acc'] for r in D['log']])
    ax.plot(e, y, color=COLOR[m], lw=1.7 if m == 'isotropyadam' else 1.0, label=NAME[m], zorder=3 if m == 'isotropyadam' else 2)
ax.set_xscale('log'); ax.set_xlim(8, 2000); ax.set_ylim(0, 85)
ax.set_xlabel('epoch'); ax.set_ylabel('rare-class accuracy (%)')
ax.legend(loc='lower right', fontsize=5.9, handlelength=1.4, labelspacing=0.25)
panel_label(ax, r'(a) $N=48$, $\rho=1000$')
def t_reach(D, level):
    for r in D['log']:
        if r['tail_acc'] >= level:
            return r['epoch']
    return None


KS = [24, 48, 96]
ALPHA = {24: 1.5, 48: 3, 96: 6}
ax = axes[1]
TOP = 3000
for m in METHODS:
    xs, ys, never = [], [], []
    for K in KS:
        best = max(runs[k][1]['log'][-1]['tail_acc'] if False else D2['log'][-1]['tail_acc']
                   for k2, D2 in runs.items() if k2[0] == K and k2[1] == 1000 and k2[3] == LR for k in [0])
        D = runs.get((K, 1000, m, LR))
        if D is None:
            continue
        t = t_reach(D, 0.9 * best)
        xs.append(ALPHA[K]); ys.append(t if t is not None else TOP)
        if t is None:
            never.append((ALPHA[K], TOP))
    ax.plot(xs, ys, 'o-', color=COLOR[m], ms=3.2, lw=1.7 if m == 'isotropyadam' else 1.0, zorder=3 if m == 'isotropyadam' else 2)
    for x, y in never:
        ax.plot([x], [y], marker='x', color=COLOR[m], ms=5, mew=1.2, zorder=4)
ax.set_yscale('log'); ax.set_ylim(5, 5000); ax.set_xscale('log', base=2)
ax.set_xticks([1.5, 3, 6]); ax.set_xticklabels(['1.5', '3', '6']); ax.minorticks_off()
ax.axhline(TOP, color='#bbbbbb', lw=0.6, ls=':')
ax.text(1.5, TOP * 1.12, 'not reached', fontsize=5.8, color='#777777', va='bottom')
ax.set_xlabel(r'redundancy $\alpha=N/d$'); ax.set_ylabel('epochs to 90% of best')
panel_label(ax, r'(b) speed, $\rho=1000$')
ax = axes[2]
for m in METHODS:
    xs, ys = [], []
    for K in KS:
        D = runs.get((K, 1000, m, LR))
        if D is not None:
            xs.append(ALPHA[K]); ys.append(100 * D['log'][-1]['tail_acc'])
    ax.plot(xs, ys, 'o-', color=COLOR[m], ms=3.2, lw=1.7 if m == 'isotropyadam' else 1.0, zorder=3 if m == 'isotropyadam' else 2)
ax.set_xscale('log', base=2); ax.set_xticks([1.5, 3, 6]); ax.set_xticklabels(['1.5', '3', '6']); ax.minorticks_off()
ax.set_ylim(40, 102); ax.set_xlabel(r'redundancy $\alpha=N/d$'); ax.set_ylabel('rare-class accuracy (%)')
panel_label(ax, r'(c) after 2000 epochs, $\rho=1000$')
fig.tight_layout(w_pad=0.9)
fig.savefig('out/fig_teacher.pdf'); fig.savefig('out/fig_teacher.png', dpi=200)
print('runs', len(runs))
