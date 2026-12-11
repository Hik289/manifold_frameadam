"""Tables of the results appendix, written to out/gen_*.tex:
gen_checks.tex      tab:checks       numerical checks of the geometry on 32 frames (code/theory_checks.py)
gen_drift.tex       tab:drift-full   drifting planted head, every rate and step size (results/raw/teacher_drift)
gen_tail.tex        tab:tail-drift   planted head whose rare classes drift (results/raw/teacher_tail)
gen_glove.tex       tab:glove        word embeddings on text8, every method (results/raw/glove)
gen_c100.tex        tab:c100-full    CIFAR-100-LT, every run (results/raw/c100lt)
Also prints the numbers quoted in the text."""
import json, glob, os, math, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
os.chdir(HERE)
MAIN = ['poise', 'radam', 'rsgd', 'penalty', 'projadam']
NAME = {'poise': r'\our{}', 'radam': 'Riemannian Adam', 'rsgd': 'Riemannian SGD', 'penalty': 'Adam with a penalty',
        'projadam': 'Projected Adam'}


def write(name, lines):
    open(os.path.join(OUT, name), 'w').write('\n'.join(lines) + '\n')
    print('wrote', name)


def ours_row(m):
    return r'\rowcolor{oursbg} ' if m == 'poise' else ''


def sci(x):
    """3e-3 -> $3\\cdot10^{-3}$, 0.1 -> $0.1$, 1000 -> $10^{3}$."""
    if x >= 0.1 and x < 100:
        return '$%g$' % x
    e = int(math.floor(math.log10(x) + 1e-9)); c = x / 10 ** e
    return ('$10^{%d}$' % e) if abs(c - 1) < 1e-6 else ('$%g\\cdot10^{%d}$' % (round(c, 3), e))


# ------------------------------------------------------------------ numerical checks of the geometry
rows = json.load(open('results/theory_checks.json'))
FAM = {'random': 'random', 'harmonic': 'harmonic'}
L = []
prev = None
for r in rows:
    fam = 'nearly singular' if r['kind'].startswith('near') else FAM[r['kind']]
    if fam != prev:
        L.append(r'\rowcolor{groupbg}\multicolumn{13}{l}{\textit{%s frames}}\\' % fam)
        prev = fam
    eps = r['kind'].split()[-1] if r['kind'].startswith('near') else ''
    tr = '---' if not (r['tyler_rate'] == r['tyler_rate']) else '%.3f' % r['tyler_rate']
    fi = '---' if r['fixed_iters'] >= 5000 else '%d' % r['fixed_iters']
    L.append('%s & %d & %d & %.2f & %.3f & %.3f & %.3f & %.3f & %s & %d & %s & %d & %.2f \\\\' % (
        eps, r['d'], r['N'], r['alpha'], r['gamma'], r['pred_rate'], r['cos2_friedrichs'], r['alt_rate'], tr,
        r['newton_iters'], fi, r['cg_iters'], r['coh']))
dev = max(abs(r['cos2_friedrichs'] - r['pred_rate']) for r in rows)
print('checks: max |cos2 - (1-gamma/alpha)| = %.2e' % dev,
      ' alternating-projection rate within %.1f%%' % (100 * max(abs(r['alt_rate'] - r['pred_rate']) / r['pred_rate'] for r in rows)))
write('gen_checks.tex', [
    r'\begin{table}[!htbp]', r'\centering', r'\colortables',
    r'\caption{\textbf{Numerical checks of the geometry on 32 frames.} $\varepsilon$: size of the perturbation of an '
    r'orthodecomposable frame; $d$, $N$, $\alpha$, $\gamma(F)$, $\mu(F)$: size, redundancy, frame gap and coherence. '
    r'Rates: the prediction $1-\gamma/\alpha$, the measured $\cos^2\theta_F$, and the measured contraction of alternating '
    r'projections and of the fixed-point iteration (---: too few steps to fit). Iterations: Newton and fixed-point steps of '
    r'the retraction to the residual $10^{-12}$ (---: not reached in 5000 steps), and conjugate-gradient iterations of one '
    r'projection.}',
    r'\label{tab:checks}', r'\footnotesize', r'\setlength{\tabcolsep}{3.4pt}',
    r'\begin{tabular}{ccccccccccccc}', r'\toprule',
    r'\rowcolor{headbg} & & & & & \multicolumn{4}{c}{rates} & \multicolumn{3}{c}{iterations} & \\',
    r'\cmidrule(lr){6-9}\cmidrule(lr){10-12}',
    r'\rowcolor{headbg} $\varepsilon$ & $d$ & $N$ & $\alpha$ & $\gamma(F)$ & $1-\gamma/\alpha$ & $\cos^2\theta_F$ & alt.\ proj. & fixed point & Newton & fixed point & CG & $\mu(F)$ \\',
    r'\midrule'] + L + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
# second-order retraction: tangential part of the second difference
so = np.array([r['second_order'] for r in rows if r.get('second_order')])
if len(so):
    hs = so[0, :, 0]
    slopes = [np.polyfit(np.log(hs), np.log(np.maximum(s[:, 1], 1e-300)), 1)[0] for s in so]
    print('second order: slope of the tangential part of the second difference: min %.2f max %.2f' % (min(slopes), max(slopes)))


# ------------------------------------------------------------------ drifting planted head (global rotation)
def drift_runs(path):
    R = collections.defaultdict(dict)
    for f in glob.glob(path):
        D = json.load(open(f)); a = D['args']
        if not D['log'] or D['log'][-1]['epoch'] != a['epochs']:
            continue
        last = [r for r in D['log'] if r['epoch'] >= a['epochs'] - 100]
        R[(a['drift'], a['method'])][a['lr']] = (100 * np.mean([r['tail_acc'] for r in last]),
                                                 100 * np.mean([r['acc'] for r in last]))
    return R


def attempted(jobfiles):
    """(omega, method, step size) of every run in the job files, to tell failed runs from runs never started."""
    A = set()
    for jf in jobfiles:
        for line in open(jf):
            t = line.split()
            if '--drift' in t:
                A.add((float(t[t.index('--drift') + 1]), t[t.index('--method') + 1], float(t[t.index('--lr') + 1])))
    return A


def grid_table(R, rates, grid_adam, grid_sgd, label, caption, head='step size', rate_fmt='%g', tried=()):
    # keep only the step sizes at which at least one run completed
    def has(j):
        return any(abs(lr / (grid_sgd if m == 'rsgd' else grid_adam)[j] - 1) < 1e-6
                   for (w, m), g in R.items() for lr in g)
    keep = [j for j in range(len(grid_adam)) if has(j)]
    grid_adam = [grid_adam[j] for j in keep]
    grid_sgd = [grid_sgd[j] for j in keep]
    ncol = 2 + len(grid_adam) + 1
    hdr = ' & '.join(sci(x) for x in grid_adam)
    caption = caption.replace('SGDGRID', ', '.join(sci(x) for x in grid_sgd[:-1]) + ' and ' + sci(grid_sgd[-1]))
    L = [r'\begin{table}[!htbp]', r'\centering', r'\colortables', caption, r'\label{%s}' % label, r'\small',
         r'\setlength{\tabcolsep}{4.2pt}',
         r'\begin{tabular}{ll%sc}' % ('c' * len(grid_adam)), r'\toprule',
         r'\rowcolor{headbg} & & \multicolumn{%d}{c}{%s} & \\' % (len(grid_adam), head),
         r'\cmidrule(lr){3-%d}' % (2 + len(grid_adam)),
         r'\rowcolor{headbg} $\omega$ & Optimizer on $\M$ & %s & best \\' % hdr, r'\midrule']
    for w in rates:
        first = True
        bestw = max(max(v[0] for v in R[(w, m)].values()) for m in MAIN if (w, m) in R)
        for m in MAIN:
            g = R.get((w, m), {})
            if not g:
                continue
            grid = grid_sgd if m == 'rsgd' else grid_adam
            cells = []
            for x in grid:
                hit = [v for lr, v in g.items() if abs(lr / x - 1) < 1e-6]
                cells.append('%.1f' % hit[0][0] if hit else '')
            b = max(v[0] for v in g.values())
            bcell = (r'\textbf{%.1f}' if b >= bestw - 0.05 else '%.1f') % b
            nm = NAME[m] + (r'$^\dagger$' if m == 'rsgd' else '')
            L.append('%s%s & %s & %s & %s \\\\' % (ours_row(m), (rate_fmt % w) if first else '', nm, ' & '.join(cells), bcell))
            first = False
        if w != rates[-1]:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return L


RD = drift_runs('results/raw/teacher_drift/*.json')
rates = sorted(set(w for w, _ in RD))
write('gen_drift.tex', grid_table(
    RD, rates, [3e-3, 1e-2, 3e-2], [1e-2, 3e-2, 1e-1], 'tab:drift-full',
    r'\caption{\textbf{Drifting planted head, every rate and step size.} Rare-class test accuracy (\%) over the last 100 '
    r'of 2000 epochs when the input space rotates by $\omega$ radians per epoch, at each step size and at the best one. '
    r'Bold: best at each rate. $^\dagger$Riemannian SGD: step sizes SGDGRID.}', head='step size'))
for w in rates:
    print('global drift', w, {m: round(max(v[0] for v in RD[(w, m)].values()), 1) for m in MAIN if (w, m) in RD})

# ------------------------------------------------------------------ planted head with drifting rare classes
RT = drift_runs('results/raw/teacher_tail/*.json')
trates = sorted(set(w for w, _ in RT))
GA = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
GS = [x * 10 for x in GA]
write('gen_tail.tex', grid_table(
    RT, trates, GA, GS, 'tab:tail-drift',
    r'\caption{\textbf{Planted head whose rare classes drift.} Rare-class test accuracy (\%) over the last 100 of 2000 '
    r'epochs when the inputs of the twelve rarest classes rotate by $\omega$ radians per epoch, at each step size and at '
    r'the best one; empty: the retraction broke down (\Cref{app:limitations}). Bold: best at each rate. '
    r'$^\dagger$Riemannian SGD: step sizes SGDGRID.}', head='step size',
    ))
for w in trates:
    best = {m: max(RT[(w, m)].items(), key=lambda kv: kv[1][0]) for m in MAIN if (w, m) in RT}
    print('rare drift', w, {m: (round(v[1][0], 1), v[0]) for m, v in best.items()})
    if (w, 'poise') in RT and (w, 'radam') in RT:
        common = sorted(set(RT[(w, 'poise')]) & set(RT[(w, 'radam')]))
        print('   matched step sizes, POISE - RAdam:', ['%g:%+.1f' % (lr, RT[(w, 'poise')][lr][0] - RT[(w, 'radam')][lr][0]) for lr in common])

# ------------------------------------------------------------------ word embeddings
G = collections.defaultdict(list)
for f in glob.glob('results/raw/glove/*.json'):
    D = json.load(open(f)); a = D['args']
    if D['log'][-1]['epoch'] != a['epochs']:
        continue
    G[a['method']].append(D)
GN = [('adam', 'Adam, free tables'), ('adagrad', 'AdaGrad, free tables (GloVe)'), ('oblique', 'Unit norms only'),
      ('parseval', 'Tightness only'), ('penalty', 'Adam with a penalty'), ('rsgd', 'Riemannian SGD on $\\M$'),
      ('projadam', 'Projected Adam on $\\M$'), ('radam', 'Riemannian Adam on $\\M$'), ('poise', '\\our{} on $\\M$ (ours)')]
L = []
sel = {}
for m, lab in GN:
    if m not in G:
        continue
    D = max(G[m], key=lambda D: D['log'][-1]['dev'])
    sel[m] = D
    lg = D['log']; pick = {r['epoch']: r for r in lg}
    a = D['args']
    step = sci(a['lr']) + ((r', $\lambda=' + sci(a['lam'])[1:]) if m == 'penalty' else '')
    vals = [pick[20]['test'], pick[100]['test'], pick[500]['test'] if 500 in pick else float('nan'), lg[-1]['test'],
            lg[-1]['EN-RW-STANFORD'], lg[-1]['analogy']]
    tight = lg[-1]['tight']; nr = lg[-1]['norm_ratio']
    L.append((m, lab, step, vals, nr, tight))
cols = list(zip(*[v[3] for v in L]))
best = [max(c) for c in cols]
body = []
GROUP = {'adam': 'free tables', 'oblique': 'one of the two constraints, or a penalty', 'rsgd': r'both tables in $\M$'}
for m, lab, step, vals, nr, tight in L:
    cells = [(r'\textbf{%.1f}' if abs(v - b) < 0.05 else '%.1f') % v for v, b in zip(vals, best)]
    if m in GROUP:
        body.append(r'\rowcolor{groupbg}\multicolumn{9}{l}{\textit{%s}}\\' % GROUP[m])
    if m in ('rsgd', 'projadam', 'radam', 'poise'):
        assert tight < 1e-3 and nr < 1 + 1e-3, m
    body.append('%s%s & %s & %s & %.1f \\\\' % (ours_row(m), lab, step, ' & '.join(cells), nr))
write('gen_glove.tex', [
    r'\begin{table}[!htbp]', r'\centering', r'\colortables',
    r'\caption{\textbf{Word embeddings on text8, every method} ($d=64$, 2000 epochs). Similarity: mean Spearman '
    r'correlation (\%) on six word-similarity sets after 20, 100, 500 and 2000 epochs. RW: the same on the rare-word set, '
    r'and analogy: analogy accuracy (\%), both after 2000 epochs. Norm ratio: largest over smallest column norm. '
    r'Bold: best in each column.}',
    r'\label{tab:glove}', r'\small', r'\setlength{\tabcolsep}{4pt}',
    r'\begin{tabular}{lcccccccc}', r'\toprule',
    r'\rowcolor{headbg} & & \multicolumn{4}{c}{similarity} & & & \\',
    r'\cmidrule(lr){3-6}',
    r'\rowcolor{headbg} Tables and optimizer & step size & ep.\ 20 & ep.\ 100 & ep.\ 500 & ep.\ 2000 & RW & analogy & norm ratio \\',
    r'\midrule'] + body + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
for m in sel:
    lg = sel[m]['log']; pick = {r['epoch']: r for r in lg}
    print('glove %-10s lr %g  test20 %.2f test100 %.2f final %.2f  rw %.2f  disp20 tail %.3f head %.3f' % (
        m, sel[m]['args']['lr'], pick[20]['test'], pick[100]['test'], lg[-1]['test'], lg[-1]['EN-RW-STANFORD'],
        pick[20]['disp_20000_47134'], pick[20]['disp_0_100']))

# ------------------------------------------------------------------ CIFAR-100-LT
C = [('r100_linear', 'Linear head', '', 'SGD with the backbone'),
     ('r100_cosine', 'Cosine head (unit norms)', '3e-3', 'Riemannian Adam'),
     ('r100_parseval', 'Tight head (no unit norms)', '1e-3', 'Riemannian Adam'),
     ('r100_fixed', 'Fixed random frame', '', 'none'),
     ('r100_designed', 'Fixed designed frame', '', 'none'),
     ('r100_untf_penalty_3e-3', 'Adam with a penalty', '3e-3', ''),
     ('r100_untf_rsgd_0.1', 'Riemannian SGD on $\\M$', '0.1', ''),
     ('r100_untf_projadam', 'Projected Adam on $\\M$', '1e-3', ''),
     ('r100_untf_radam_3e-3', 'Riemannian Adam on $\\M$', '3e-3', ''),
     ('r100_untf_poise', '\\our{} on $\\M$ (smaller step)', '3e-4', ''),
     ('r100_untf_poise_3e-3', '\\our{} on $\\M$ (ours)', '3e-3', '')]
res = {}
for f, lab, lr, _ in C:
    D = json.load(open('results/raw/c100lt/%s.json' % f)); r = D['log'][-1]
    assert r['epoch'] == D['args']['epochs'] == 2000, f
    res[f] = r
best = {k: max(100 * res[f][k] for f, *_ in C) for k in ('many', 'med', 'few', 'acc')}
body = []
for f, lab, lr, _ in C:
    r = res[f]
    cells = [(r'\textbf{%.1f}' if '%.1f' % (100 * r[k]) == '%.1f' % best[k] else '%.1f') % (100 * r[k]) for k in ('many', 'med', 'few', 'acc')]
    peak = max(100 * x['few'] for x in json.load(open('results/raw/c100lt/%s.json' % f))['log'])
    if f == 'r100_untf_penalty_3e-3':
        body.append(r'\midrule')
    pre = r'\rowcolor{oursbg} ' if f.startswith('r100_untf_poise') else ''
    body.append('%s%s & %s & %s & %.1f \\\\' % (pre, lab, sci(float(lr)) if lr else '---', ' & '.join(cells), peak))
body10 = []
for f, lab in [('r10_linear', 'Linear head'), ('r10_cosine', 'Cosine head (unit norms)'),
               ('r10_untf_poise', '\\our{} on $\\M$, step size $3\\cdot10^{-4}$'),
               ('r10_untf_poise_3e-3', '\\our{} on $\\M$, step size $3\\cdot10^{-3}$')]:
    D = json.load(open('results/raw/c100lt/%s.json' % f)); r = D['log'][-1]
    assert r['epoch'] == 2000
    body10.append('%s & & %.1f & %.1f & & %.1f & \\\\' % (lab, 100 * r['many'], 100 * r['med'], 100 * r['acc']))
    print('c100 rho=10', f, round(100 * r['acc'], 2))
write('gen_c100.tex', [
    r'\begin{table}[!htbp]', r'\centering', r'\colortables',
    r'\caption{\textbf{CIFAR-100-LT, every run} (ResNet-32, $d=64$, 2000 epochs). Head step size: step size of the '
    r'optimizer of the head (---: trained with the backbone, or not trained). Test accuracy (\%) on the many-, medium- '
    r'and few-shot classes and on all classes; best few: highest few-shot accuracy during training. Top: imbalance '
    r'ratio 100. Bottom: ratio 10, which has no few-shot classes. Bold: best in each column of the top block.}',
    r'\label{tab:c100-full}', r'\small', r'\setlength{\tabcolsep}{5pt}',
    r'\begin{tabular}{lcccccc}', r'\toprule',
    r'\rowcolor{headbg} Head and optimizer & head step size & many & medium & few & all & best few \\', r'\midrule'] + body +
    [r'\midrule', r'\rowcolor{groupbg}\multicolumn{7}{l}{\textit{imbalance ratio 10}}\\'] + body10 +
    [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
for f, *_ in C:
    print('c100 %-28s all %.2f few %.2f' % (f, 100 * res[f]['acc'], 100 * res[f]['few']))
