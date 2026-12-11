"""Figure 2: numerical checks of the geometry (data from code/theory_checks.py).
(a) measured contraction rates against the prediction 1 - gamma/alpha; (b) iterations of the retraction
to tolerance 1e-12 against alpha/gamma; (c) conjugate-gradient iterations of the projection."""
import json
import numpy as np
import matplotlib.pyplot as plt
from style import setup, FULL, panel_label, COLOR
setup()
import os
rows = json.load(open('results/raw/theory/theory_checks.json' if os.path.exists('results/raw/theory/theory_checks.json') else 'results/theory_checks.json'))
kind = np.array(['near' if r['kind'].startswith('near') else r['kind'] for r in rows])
mk = {'random': 'o', 'harmonic': 's', 'near': '^'}
lab = {'random': 'random', 'harmonic': 'harmonic', 'near': 'nearly singular'}
fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.75))
ax = axes[0]
x = np.array([r['pred_rate'] for r in rows])
ax.plot([0.45, 1.0], [0.45, 1.0], '-', color='#999999', lw=0.8, zorder=0)
for k in ['random', 'harmonic', 'near']:
    m = kind == k
    ax.plot(x[m], np.array([r['cos2_friedrichs'] if r['cos2_friedrichs'] is not None else np.nan for r in rows])[m],
            ls='none', marker=mk[k], ms=4.2, mfc='none', mec=COLOR['radam'], mew=0.9)
    ax.plot(x[m], np.array([r['alt_rate'] for r in rows])[m], ls='none', marker=mk[k], ms=2.4, color=COLOR['projadam'])
ax.plot([], [], ls='none', marker='o', ms=4.2, mfc='none', mec=COLOR['radam'], label=r'$\cos^2\theta_F$')
ax.plot([], [], ls='none', marker='o', ms=2.4, color=COLOR['projadam'], label='alternating projections')
ax.set_xlabel(r'$1-\gamma(F)/\alpha$'); ax.set_ylabel('measured rate')
ax.set_xlim(0.45, 1.0); ax.set_ylim(0.45, 1.0)
leg1 = ax.legend(loc='upper left', fontsize=6.2, handletextpad=0.3)
ax.add_artist(leg1)
hs_ = [ax.plot([], [], ls='none', marker=mk[k], ms=3.4, mfc='none', mec='#555555', mew=0.8)[0] for k in ['random', 'harmonic', 'near']]
ax.legend(hs_, [lab[k] for k in ['random', 'harmonic', 'near']], loc='lower right', fontsize=6.0, handletextpad=0.2, borderpad=0.3, labelspacing=0.25)
panel_label(ax, '(a) Friedrichs angle')
ax = axes[1]
ag = np.array([r['alpha'] / r['gamma'] for r in rows])
for k in ['random', 'harmonic', 'near']:
    m = kind == k
    ax.plot(ag[m], np.array([r['fixed_iters'] for r in rows])[m], ls='none', marker=mk[k], ms=3.4, color=COLOR['projadam'])
    ax.plot(ag[m], np.array([r['newton_iters'] for r in rows])[m], ls='none', marker=mk[k], ms=3.4, color=COLOR['isotropyadam'])
gg = np.logspace(0, 3.2, 50)
ax.plot(gg, 27.6 * gg, '--', color=COLOR['projadam'], lw=0.7)
ax.plot([], [], ls='none', marker='o', ms=3.4, color=COLOR['projadam'], label='fixed point (Tyler)')
ax.plot([], [], ls='none', marker='o', ms=3.4, color=COLOR['isotropyadam'], label='Newton (ours)')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\alpha/\gamma(F)$'); ax.set_ylabel(r'iterations to $10^{-12}$')
ax.set_ylim(1.5, 2e4)
ax.legend(loc='upper left', fontsize=6.2, handletextpad=0.3)
panel_label(ax, '(b) Retraction cost')
ax = axes[2]
hs = None
tang, norm = [], []
for r in rows:
    so = np.array(r['second_order'])
    hs = so[:, 0]
    tang.append(so[:, 1]); norm.append(so[:, 2])
tang, norm = np.array(tang), np.array(norm)
for k in range(len(rows)):
    ax.plot(hs, norm[k], '-', color=COLOR['radam'], lw=0.5, alpha=0.35)
    ax.plot(hs, tang[k], '-', color=COLOR['isotropyadam'], lw=0.5, alpha=0.35)
ax.plot(hs, np.median(norm, 0), 'o-', color=COLOR['radam'], ms=3, lw=1.1, label=r'normal part of $\ddot c$')
ax.plot(hs, np.median(tang, 0), 'o-', color=COLOR['isotropyadam'], ms=3, lw=1.1, label=r'tangential part of $\ddot c$')
i0 = int(np.argmin(hs)); hh = np.logspace(np.log10(hs[i0]), np.log10(hs[i0]) + 0.55, 10)
ax.plot(hh, 0.05 * (hh / hs[i0]) ** 2 * np.median(tang, 0)[i0], ':', color='#444444', lw=1.1, label=r'slope $h^2$')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'step length $h$'); ax.set_ylabel('norm')
ax.set_ylim(1e-12, 30); ax.set_yticks([1e-9, 1e-6, 1e-3, 1e0])
ax.legend(loc='lower right', fontsize=6.0, handletextpad=0.3, borderpad=0.2, labelspacing=0.2, borderaxespad=0.2)
panel_label(ax, '(c) Second-order retraction')
fig.tight_layout(w_pad=0.8)
fig.savefig('out/fig_theory.pdf'); fig.savefig('out/fig_theory.png', dpi=200)
print('saved')
