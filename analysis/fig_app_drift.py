"""Appendix figure: step-size sensitivity of the drifting heads.
(a) planted head whose input space rotates (omega = 0.1): rare-class accuracy over the last 100 epochs against the
    step size, for the five optimizers on M;
(b) planted head whose rare classes rotate (omega = 0.1): the same;
(c) planted head whose rare classes rotate: best rare-class accuracy over the step sizes against omega."""
import json, glob, collections
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import setup, FULL, COLOR, NAME, panel_label
setup()
METHODS = ['isotropyadam', 'radam', 'rsgd', 'penalty', 'projadam']


def runs(path):
    R = collections.defaultdict(dict)
    for f in glob.glob(path):
        D = json.load(open(f)); a = D['args']
        if not D['log'] or D['log'][-1]['epoch'] != a['epochs']:
            continue
        last = [r for r in D['log'] if r['epoch'] >= a['epochs'] - 100]
        R[(a['drift'], a['method'])][a['lr']] = 100 * np.mean([r['tail_acc'] for r in last])
    return R


def st(m):
    return dict(color=COLOR[m], lw=1.8 if m == 'isotropyadam' else 1.0, zorder=4 if m == 'isotropyadam' else 2, ms=3.0)


RG = runs('results/raw/teacher_drift/*.json')
RT = runs('results/raw/teacher_tail/*.json')
fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.85))
for ax, R, title in [(axes[0], RG, r'(a) input space rotates, $\omega=0.1$'),
                     (axes[1], RT, r'(b) rare classes rotate, $\omega=0.1$')]:
    for m in METHODS:
        g = R.get((0.1, m), {})
        if g:
            x = sorted(g)
            ax.plot(x, [g[v] for v in x], 'o-', **st(m))
    ax.set_xscale('log'); ax.set_ylim(0, 82)
    ax.set_xlabel('step size'); ax.set_ylabel('rare-class accuracy (%)')
    panel_label(ax, title)
ax = axes[2]
rates = sorted(set(w for w, _ in RT))
for m in METHODS:
    pts = [(w, max(RT[(w, m)].values())) for w in rates if (w, m) in RT]
    if pts:
        ax.plot(*zip(*pts), 'o-', **st(m))
ax.set_xscale('log'); ax.set_xticks(rates); ax.set_xticklabels(['%g' % w for w in rates]); ax.minorticks_off()
ax.set_ylim(0, 82)
ax.set_xlabel(r'drift rate $\omega$ of the rare classes'); ax.set_ylabel('best rare-class accuracy (%)')
panel_label(ax, r'(c) rare classes rotate, best step size')
handles = [Line2D([], [], color=COLOR[m], lw=1.8 if m == 'isotropyadam' else 1.1, marker='o', ms=3) for m in METHODS]
fig.legend(handles, [NAME[m] for m in METHODS], loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.08),
           handlelength=1.8, columnspacing=1.4, fontsize=7)
fig.tight_layout(w_pad=0.8)
fig.savefig('out/fig_app_drift.pdf', bbox_inches='tight')
fig.savefig('out/fig_app_drift.png', dpi=200, bbox_inches='tight')
print('rates', rates)
