"""Figure 2: speed and robustness of the five optimizers that keep the head on the set.
(a) planted head (N=48, rho=1000, step size 1e-2 for all): rare-class test accuracy against epochs;
(b) planted head: epochs until the rare-class accuracy reaches 90% of the best final value, against alpha = K/d;
(c) drifting planted head (N=48, rho=1000): rare-class accuracy over the last 100 of 2000 epochs against the
    drift rate, best step size of a three-point grid for every method;
(d) word embeddings on text8 (Zipfian word counts): mean Spearman correlation on the six test benchmarks
    against epochs, step size chosen by the final dev score.
Also writes data/speed_summary.json with every number quoted in the text and in Table 2."""
import json, glob, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import setup, FULL, COLOR, NAME, panel_label
setup()
METHODS = ['isotropyadam', 'radam', 'rsgd', 'penalty', 'projadam']
OURS = 'isotropyadam'


def style_of(m):
    return dict(color=COLOR[m], lw=1.8 if m == OURS else 1.0, zorder=4 if m == OURS else 2)


# ---------------------------------------------------------------- planted head (stationary)
runs = {}
for f in sorted(glob.glob('results/raw/teacher_sweep/t_*.json')):
    D = json.load(open(f)); a = D['args']
    if D['log'] and D['log'][-1]['epoch'] == a['epochs']:
        runs[(a['K'], int(a['imb']), a['method'], a['lr'])] = D
LR = 0.01


def t_reach(D, level):
    for r in D['log']:
        if r['tail_acc'] >= level:
            return r['epoch']
    return None


def at(D, e, key='tail_acc'):
    for r in D['log']:
        if r['epoch'] == e:
            return r[key]
    return None


summary = {'planted': {}, 'drift': {}, 'glove': {}}
for m in METHODS:
    D = runs.get((48, 1000, m, LR))
    if D is None:
        continue
    best = max(runs[(48, 1000, mm, LR)]['log'][-1]['tail_acc'] for mm in METHODS if (48, 1000, mm, LR) in runs)
    summary['planted'][m] = dict(e20=100 * at(D, 20), e50=100 * at(D, 50), final=100 * D['log'][-1]['tail_acc'],
                                 t90=t_reach(D, 0.9 * best), feas=max(D['log'][-1]['feas']))

# ---------------------------------------------------------------- drifting planted head
drift = {}
for f in sorted(glob.glob('results/raw/teacher_drift/*.json')):
    D = json.load(open(f)); a = D['args']
    last = [r for r in D['log'] if r['epoch'] >= 1900]
    if not last or D['log'][-1]['epoch'] != a['epochs']:
        continue
    drift.setdefault((a['drift'], a['method']), []).append((100 * np.mean([r['tail_acc'] for r in last]), a['lr'],
                                                            100 * np.mean([r['acc'] for r in last])))
RATES = sorted(set(w for w, _ in drift))
for (w, m), v in drift.items():
    best = max(v)
    summary['drift'].setdefault(str(w), {})[m] = dict(best=best[0], lr=best[1], acc=best[2], worst=min(v)[0],
                                                       grid={str(lr): acc for acc, lr, _ in v})

# ---------------------------------------------------------------- word embeddings
glove = {}
for f in sorted(glob.glob('results/raw/glove/*.json')):
    D = json.load(open(f)); a = D['args']
    if D['log'][-1]['epoch'] != a['epochs']:
        continue
    glove.setdefault(a['method'], []).append(D)
GSEL = {}
for m, Ds in glove.items():
    D = max(Ds, key=lambda D: D['log'][-1]['dev'])
    GSEL[m] = D
    L = D['log']; pick = {r['epoch']: r for r in L}
    summary['glove'][m] = dict(lr=D['args']['lr'], lam=D['args'].get('lam'), dev=L[-1]['dev'], test=L[-1]['test'],
                               rw=L[-1]['EN-RW-STANFORD'], analogy=L[-1]['analogy'], test20=pick[20]['test'],
                               rw20=pick[20]['EN-RW-STANFORD'], test100=pick[100]['test'], tight=L[-1]['tight'],
                               norm_ratio=L[-1]['norm_ratio'], abtt_test=L[-1]['abtt_test'],
                               disp20={k: pick[20][k] for k in pick[20] if k.startswith('disp_')},
                               disp2000={k: L[-1][k] for k in L[-1] if k.startswith('disp_')})
json.dump(summary, open('results/speed_summary.json', 'w'), indent=1)

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.72), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1.15]))
ax = axes[0]
for m in METHODS:
    D = runs.get((48, 1000, m, LR))
    if D is None:
        continue
    e = np.array([r['epoch'] for r in D['log']]); y = 100 * np.array([r['tail_acc'] for r in D['log']])
    ax.plot(e, y, **style_of(m))
ax.set_xscale('log'); ax.set_xlim(8, 2000); ax.set_ylim(0, 88)
ax.set_xlabel('epoch'); ax.set_ylabel('rare-class accuracy (%)')
panel_label(ax, r'(a) planted head, rare classes')

ax = axes[1]
KS, ALPHA, TOP = [24, 48, 96], {24: 1.5, 48: 3, 96: 6}, 3000
for m in METHODS:
    xs, ys, never = [], [], []
    for K in KS:
        if (K, 1000, m, LR) not in runs:
            continue
        best = max(runs[(K, 1000, mm, LR)]['log'][-1]['tail_acc'] for mm in METHODS if (K, 1000, mm, LR) in runs)
        t = t_reach(runs[(K, 1000, m, LR)], 0.9 * best)
        xs.append(ALPHA[K]); ys.append(t if t is not None else TOP)
        if t is None:
            never.append((ALPHA[K], TOP))
    ax.plot(xs, ys, 'o-', ms=3.0, **style_of(m))
    for x, y in never:
        ax.plot([x], [y], marker='x', color=COLOR[m], ms=4.5, mew=1.1, zorder=5)
ax.set_yscale('log'); ax.set_ylim(8, 6000); ax.set_xscale('log', base=2)
ax.set_xticks([1.5, 3, 6]); ax.set_xticklabels(['1.5', '3', '6']); ax.minorticks_off()
ax.axhline(TOP, color='#bbbbbb', lw=0.6, ls=':')
ax.text(1.45, TOP * 1.15, 'not reached', fontsize=5.6, color='#777777', va='bottom')
ax.set_xlabel(r'redundancy $\alpha=N/d$'); ax.set_ylabel('epochs to 90% of best')
panel_label(ax, r'(b) speed, planted head')

ax = axes[2]
xpos = {w: (0.001 if w == 0 else w) for w in RATES}
for m in METHODS:
    pts = [(xpos[w], summary['drift'][str(w)][m]['best']) for w in RATES if m in summary['drift'].get(str(w), {})]
    if pts:
        ax.plot(*zip(*pts), 'o-', ms=3.0, **style_of(m))
ax.set_xscale('log')
ticks = [xpos[w] for w in RATES]
ax.set_xticks(ticks); ax.set_xticklabels(['0' if w == 0 else ('%g' % w) for w in RATES]); ax.minorticks_off()
ax.set_ylim(35, 82)
ax.set_xlabel(r'drift rate $\omega$ (rad / epoch)'); ax.set_ylabel('rare-class accuracy (%)')
panel_label(ax, r'(c) input space rotates')

ax = axes[3]
# distance moved by every word vector in the first 20 epochs, averaged over bins of the frequency rank
EDGES = [0, 100, 1000, 5000, 20000, 47134]
centers = [np.sqrt(max(lo, 1) * hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
for m in METHODS:
    if m not in summary['glove']:
        continue
    dd = summary['glove'][m]['disp20']
    y = [dd['disp_%d_%d' % (lo, hi)] for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    ax.plot(centers, y, 'o-', ms=3.0, **style_of(m))
ax.axhline(np.sqrt(2), color='#bbbbbb', lw=0.6, ls=':')
ax.text(12, np.sqrt(2) + 0.035, 'orthogonal to the start', fontsize=5.6, color='#777777', va='bottom')
ax.set_xscale('log'); ax.set_xlim(6, 60000); ax.set_ylim(0, 1.62)
ax.set_xticks([10, 1e2, 1e3, 1e4]); ax.minorticks_off()
ax.set_xlabel('frequency rank of the word'); ax.set_ylabel('distance moved, epoch 20')
panel_label(ax, r'(d) word vectors')

handles = [Line2D([], [], color=COLOR[m], lw=1.8 if m == OURS else 1.1) for m in METHODS]
fig.legend(handles, [NAME[m] for m in METHODS], loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.07),
           handlelength=1.6, columnspacing=1.4, fontsize=7)
fig.tight_layout(w_pad=0.6)
fig.savefig('out/fig_speed.pdf', bbox_inches='tight'); fig.savefig('out/fig_speed.png', dpi=220, bbox_inches='tight')
print(json.dumps({k: {m: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ('grid', 'disp20', 'disp2000')}
                      for m, v in (summary[k].items() if k != 'drift' else [])} for k in ('planted', 'glove')}, indent=0)[:3000])
for w in RATES:
    print('drift', w, {m: (round(v['best'], 1), v['lr'], round(v['worst'], 1)) for m, v in summary['drift'][str(w)].items()})
