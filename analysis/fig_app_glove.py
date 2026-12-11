"""Appendix figure: word embeddings on text8 (GloVe objective, N = 47,134 words, d = 64).
(a) mean Spearman correlation on the six test sets against epochs; (b) the same on the rare-word set RW;
(c) distance moved by every word vector after 2000 epochs, averaged over bins of the frequency rank.
For every method the step size is the one with the best final development score."""
import json, glob, collections
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import setup, FULL, COLOR, NAME, panel_label
setup()
METHODS = ['isotropyadam', 'radam', 'rsgd', 'penalty', 'projadam']
G = collections.defaultdict(list)
for f in glob.glob('results/raw/glove/*.json'):
    D = json.load(open(f)); a = D['args']
    if D['log'][-1]['epoch'] == a['epochs']:
        G[a['method']].append(D)
SEL = {m: max(Ds, key=lambda D: D['log'][-1]['dev']) for m, Ds in G.items()}


def st(m):
    return dict(color=COLOR[m], lw=1.8 if m == 'isotropyadam' else 1.0, zorder=4 if m == 'isotropyadam' else 2)


fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.85))
for ax, key, lab, title in [(axes[0], 'test', 'similarity, six test sets', '(a) word similarity'),
                            (axes[1], 'EN-RW-STANFORD', 'similarity, rare words (RW)', '(b) rare words')]:
    for m in METHODS + ['adam']:
        if m not in SEL:
            continue
        L = SEL[m]['log']
        e = [r['epoch'] for r in L]; y = [r[key] for r in L]
        if m == 'adam':
            ax.plot(e, y, color='#9a9a9a', lw=0.9, ls='--', zorder=1)
        else:
            ax.plot(e, y, **st(m))
    ax.set_xscale('log'); ax.set_xlim(1, 2000)
    ax.set_xlabel('epoch'); ax.set_ylabel(lab)
    panel_label(ax, title)
axes[0].set_ylim(0, 36); axes[1].set_ylim(-10, 32)
ax = axes[2]
EDGES = [0, 100, 1000, 5000, 20000, 47134]
centers = [np.sqrt(max(lo, 1) * hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
for m in METHODS:
    if m not in SEL:
        continue
    pick = {r['epoch']: r for r in SEL[m]['log']}
    for ep, ls, mk in [(20, ':', 'o'), (2000, '-', 'o')]:
        y = [pick[ep]['disp_%d_%d' % (lo, hi)] for lo, hi in zip(EDGES[:-1], EDGES[1:])]
        ax.plot(centers, y, ls=ls, marker=mk, ms=2.6 if ep == 20 else 3.0, mfc='white' if ep == 20 else COLOR[m], **st(m))
ax.axhline(np.sqrt(2), color='#bbbbbb', lw=0.6, ls=':')
ax.set_xscale('log'); ax.set_xlim(6, 60000); ax.set_ylim(0, 1.62)
ax.set_xticks([10, 1e2, 1e3, 1e4]); ax.minorticks_off()
ax.set_xlabel('frequency rank of the word'); ax.set_ylabel('distance from the start')
ax.legend([Line2D([], [], color='#555555', ls=':', marker='o', mfc='white', ms=2.6, lw=1.0),
           Line2D([], [], color='#555555', ls='-', marker='o', ms=3.0, lw=1.0)], ['epoch 20', 'epoch 2000'],
          loc='lower left', fontsize=6.0, handlelength=1.8)
panel_label(ax, '(c) distance moved by frequency')
handles = [Line2D([], [], color=COLOR[m], lw=1.8 if m == 'isotropyadam' else 1.1) for m in METHODS] + \
          [Line2D([], [], color='#9a9a9a', lw=0.9, ls='--')]
fig.legend(handles, [NAME[m] for m in METHODS] + ['Adam, free tables'], loc='upper center', ncol=6,
           bbox_to_anchor=(0.5, 1.08), handlelength=1.8, columnspacing=1.2, fontsize=7)
fig.tight_layout(w_pad=0.8)
fig.savefig('out/fig_app_glove.pdf', bbox_inches='tight')
fig.savefig('out/fig_app_glove.png', dpi=200, bbox_inches='tight')
for m in METHODS:
    pick = {r['epoch']: r for r in SEL[m]['log']}
    print(m, 'disp2000', [round(pick[2000]['disp_%d_%d' % (lo, hi)], 3) for lo, hi in zip(EDGES[:-1], EDGES[1:])])
