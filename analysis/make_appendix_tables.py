"""Tables of the results appendix, written to out/gen_*.tex:
gen_checks.tex      tab:checks       numerical checks of the geometry on 32 frames (code/theory_checks.py)
gen_drift.tex       tab:drift-full   drifting planted head, every rate and step size (data/raw/teacher_drift)
gen_tail.tex        tab:tail-drift   planted head whose rare classes drift (data/raw/teacher_tail)
gen_glove.tex       tab:glove        word embeddings on text8, every method (data/raw/glove)
gen_c100.tex        tab:c100-full    CIFAR-100-LT, every run (data/raw/c100lt)
Also prints the numbers quoted in the text."""
import json, glob, os, math, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
os.chdir(HERE)
MAIN = ['scatteradam', 'radam', 'rsgd', 'penalty', 'projadam']
NAME = {'scatteradam': r'\ours{}', 'radam': 'Riemannian Adam', 'rsgd': 'Riemannian SGD', 'penalty': 'Adam with a penalty',
        'projadam': 'Projected Adam'}


def write(name, lines):
    open(os.path.join(OUT, name), 'w').write('\n'.join(lines) + '\n')
    print('wrote', name)


def ours_row(m):
    return r'\rowcolor{oursbg} ' if m == 'scatteradam' else ''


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
    tr = '---' if not (r['tyler_rate'] == r['tyler_rate']) else '%.4f' % r['tyler_rate']
    fi = r'$>5000$' if r['fixed_iters'] >= 5000 else '%d' % r['fixed_iters']
    L.append('%s & %d & %d & %.3f & %.4f & %.6f & %.6f & %.4f & %s & %d & %s & %d & %.3f \\\\' % (
        eps, r['d'], r['N'], r['alpha'], r['gamma'], r['pred_rate'], r['cos2_friedrichs'], r['alt_rate'], tr,
        r['newton_iters'], fi, r['cg_iters'], r['coh']))
dev = max(abs(r['cos2_friedrichs'] - r['pred_rate']) for r in rows)
print('checks: max |cos2 - (1-gamma/alpha)| = %.2e' % dev,
      ' alternating-projection rate within %.1f%%' % (100 * max(abs(r['alt_rate'] - r['pred_rate']) / r['pred_rate'] for r in rows)))
write('gen_checks.tex', [
    r'\begin{table}[!htbp]', r'\centering', r'\colortables',
    r'\caption{\textbf{Numerical checks of the geometry on 32 frames} (double precision). For each frame: the frame gap '
    r'$\gamma(F)$; the predicted rate $1-\gamma(F)/\alpha$ of \Cref{thm:main-angle}; the squared cosine of the Friedrichs '
    r'angle between the tangent spaces of the two constraint sets, computed from singular values without the frame '
    r'Laplacian; the measured contraction rates of alternating projections and of the fixed-point iteration for the radial '
    r'isotropic position (---: too few iterations in the linear regime to fit a rate); the number of Newton steps of the '
    r'retraction and of fixed-point steps to reach $\fnorm{\alpha(F_kF_k^\top)^{-1}-I_d}<10^{-12}$ from a perturbation of '
    r'size $10^{-1}$; the conjugate-gradient iterations of one tangent projection to relative residual $10^{-10}$; and the '
    r'coherence $\mu(F)$. Nearly singular frames are orthodecomposable frames perturbed by $\varepsilon$ and retracted. '
    r'The predicted and computed angles agree to within $%.0e$ on every frame.}' % (math.ceil(dev * 1e8) * 1e-8),
    r'\label{tab:checks}', r'\footnotesize', r'\setlength{\tabcolsep}{3.4pt}',
    r'\begin{tabular}{ccccccccccccc}', r'\toprule',
    r'\rowcolor{headbg} & & & & & \multicolumn{4}{c}{rates} & \multicolumn{3}{c}{iterations} & \\',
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
    ncol = 2 + len(grid_adam) + 1
    hdr = ' & '.join(sci(x) for x in grid_adam)
    L = [r'\begin{table}[!htbp]', r'\centering', r'\colortables', caption, r'\label{%s}' % label, r'\small',
         r'\setlength{\tabcolsep}{4.2pt}',
         r'\begin{tabular}{ll%s|c}' % ('c' * len(grid_adam)), r'\toprule',
         r'\rowcolor{headbg} & & \multicolumn{%d}{c|}{%s} & \\' % (len(grid_adam), head),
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
                failed = any(w == ww and m == mm and abs(lr / x - 1) < 1e-6 for ww, mm, lr in tried)
                cells.append('%.1f' % hit[0][0] if hit else (r'\textit{fail}' if failed else ''))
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
    r'\caption{\textbf{Drifting planted head, every rate and step size} ($d=16$, $K=48$, $\rho=1000$, 2000 epochs). The '
    r'input space rotates by $\omega$ radians per epoch. Rare-class test accuracy (\%) averaged over the last 100 epochs. '
    r'$^\dagger$Riemannian SGD uses the step sizes $10^{-2}$, $3\cdot10^{-2}$ and $10^{-1}$ in the three columns. Bold marks '
    r'the best value of each rate.}', head='step size'))
for w in rates:
    print('global drift', w, {m: round(max(v[0] for v in RD[(w, m)].values()), 1) for m in MAIN if (w, m) in RD})

# ------------------------------------------------------------------ planted head with drifting rare classes
RT = drift_runs('results/raw/teacher_tail/*.json')
trates = sorted(set(w for w, _ in RT))
GA = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
GS = [x * 10 for x in GA]
write('gen_tail.tex', grid_table(
    RT, trates, GA, GS, 'tab:tail-drift',
    r'\caption{\textbf{Planted head whose rare classes drift} ($d=16$, $K=48$, $\rho=1000$, 2000 epochs). The inputs of '
    r'the twelve rarest classes rotate by $\omega$ radians per epoch, the frequent classes stay fixed. Rare-class test '
    r'accuracy (\%) averaged over the last 100 epochs, for every step size (empty: not run; \textit{fail}: the Newton '
    r'iteration of the retraction broke down in the first epochs). Bold marks the best value of each rate. '
    r'$^\dagger$Riemannian SGD uses step sizes ten times larger, from $10^{-2}$ to $10$.}', head='step size',
    tried=attempted(['../experiments/jobs/drifting_rare_classes.txt', '../experiments/jobs/pilots/drifting_rare_classes_no_record.txt'])))
for w in trates:
    best = {m: max(RT[(w, m)].items(), key=lambda kv: kv[1][0]) for m in MAIN if (w, m) in RT}
    print('rare drift', w, {m: (round(v[1][0], 1), v[0]) for m, v in best.items()})
    if (w, 'scatteradam') in RT and (w, 'radam') in RT:
        common = sorted(set(RT[(w, 'scatteradam')]) & set(RT[(w, 'radam')]))
        print('   matched step sizes, ScatterAdam - RAdam:', ['%g:%+.1f' % (lr, RT[(w, 'scatteradam')][lr][0] - RT[(w, 'radam')][lr][0]) for lr in common])

# ------------------------------------------------------------------ word embeddings
G = collections.defaultdict(list)
for f in glob.glob('results/raw/glove/*.json'):
    D = json.load(open(f)); a = D['args']
    if D['log'][-1]['epoch'] != a['epochs']:
        continue
    G[a['method']].append(D)
GN = [('adam', 'Adam, free tables'), ('adagrad', 'AdaGrad, free tables (GloVe)'), ('oblique', 'Unit norms only'),
      ('parseval', 'Tightness only'), ('penalty', 'Adam with a penalty'), ('rsgd', 'Riemannian SGD on $\\M$'),
      ('projadam', 'Projected Adam on $\\M$'), ('radam', 'Riemannian Adam on $\\M$'), ('scatteradam', '\\ours{} on $\\M$ (ours)')]
L = []
sel = {}
for m, lab in GN:
    if m not in G:
        continue
    D = max(G[m], key=lambda D: D['log'][-1]['dev'])
    sel[m] = D
    lg = D['log']; pick = {r['epoch']: r for r in lg}
    a = D['args']
    step = sci(a['lr']) + ((r', $\lambda=$' + sci(a['lam'])) if m == 'penalty' else '')
    vals = [pick[20]['test'], pick[100]['test'], pick[500]['test'] if 500 in pick else float('nan'), lg[-1]['test'],
            lg[-1]['EN-RW-STANFORD'], lg[-1]['analogy']]
    tight = lg[-1]['tight']; nr = lg[-1]['norm_ratio']
    feas = r'\cmark' if (tight < 1e-3 and nr < 1 + 1e-3) else r'\xmark'
    L.append((m, lab, step, vals, nr, tight, feas))
cols = list(zip(*[v[3] for v in L]))
best = [max(c) for c in cols]
body = []
for m, lab, step, vals, nr, tight, feas in L:
    cells = [(r'\textbf{%.1f}' if abs(v - b) < 0.05 else '%.1f') % v for v, b in zip(vals, best)]
    if m == 'oblique':
        body.append(r'\midrule')
    body.append('%s%s & %s & %s & %.2f & %s \\\\' % (ours_row(m), lab, step, ' & '.join(cells), nr, feas))
write('gen_glove.tex', [
    r'\begin{table}[!htbp]', r'\centering', r'\colortables',
    r'\caption{\textbf{Word embeddings on text8, every method} ($N=47{,}134$ words, $d=64$, 2000 epochs). Mean Spearman '
    r'correlation ($\times100$) between cosine similarities and human scores on six word-similarity test sets after 20, '
    r'100, 500 and 2000 epochs; the rare-word set RW alone; and the accuracy (\%) of the analogies. Step size chosen from '
    r'two values by the final score on five separate development sets. Norm ratio: largest over smallest column norm of '
    r'the word table. Feasible: both tables are unit-norm tight frames. Bold marks the best value in each column.}',
    r'\label{tab:glove}', r'\small', r'\setlength{\tabcolsep}{4pt}',
    r'\begin{tabular}{lccccccccc}', r'\toprule',
    r'\rowcolor{headbg} & & \multicolumn{4}{c}{similarity, test sets} & & & & \\',
    r'\rowcolor{headbg} Tables and optimizer & step size & ep.\ 20 & ep.\ 100 & ep.\ 500 & ep.\ 2000 & RW & analogy & norm ratio & Feasible \\',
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
     ('r100_untf_scatteradam', '\\ours{} on $\\M$ (first round)', '3e-4', ''),
     ('r100_untf_scatteradam_3e-3', '\\ours{} on $\\M$ (ours)', '3e-3', '')]
res = {}
for f, lab, lr, _ in C:
    D = json.load(open('results/raw/c100lt/%s.json' % f)); r = D['log'][-1]
    assert r['epoch'] == D['args']['epochs'] == 2000, f
    res[f] = r
best = {k: max(100 * res[f][k] for f, *_ in C) for k in ('many', 'med', 'few', 'acc')}
body = []
for f, lab, lr, _ in C:
    r = res[f]
    cells = [(r'\textbf{%.2f}' if abs(100 * r[k] - best[k]) < 0.005 else '%.2f') % (100 * r[k]) for k in ('many', 'med', 'few', 'acc')]
    peak = max(100 * x['few'] for x in json.load(open('results/raw/c100lt/%s.json' % f))['log'])
    if f == 'r100_untf_penalty_3e-3':
        body.append(r'\midrule')
    pre = r'\rowcolor{oursbg} ' if f.startswith('r100_untf_scatteradam') else ''
    body.append('%s%s & %s & %s & %.2f \\\\' % (pre, lab, sci(float(lr)) if lr else '---', ' & '.join(cells), peak))
body10 = []
for f, lab in [('r10_linear', 'Linear head'), ('r10_cosine', 'Cosine head (unit norms)'),
               ('r10_untf_scatteradam', '\\ours{} on $\\M$, step size $3\\cdot10^{-4}$'),
               ('r10_untf_scatteradam_3e-3', '\\ours{} on $\\M$, step size $3\\cdot10^{-3}$')]:
    D = json.load(open('results/raw/c100lt/%s.json' % f)); r = D['log'][-1]
    assert r['epoch'] == 2000
    body10.append('%s & & %.2f & %.2f & & %.2f & \\\\' % (lab, 100 * r['many'], 100 * r['med'], 100 * r['acc']))
    print('c100 rho=10', f, round(100 * r['acc'], 2))
write('gen_c100.tex', [
    r'\begin{table}[!htbp]', r'\centering', r'\colortables',
    r'\caption{\textbf{CIFAR-100-LT, every run} (ResNet-32, $d=64$, 2000 epochs). Top: imbalance ratio 100; test accuracy '
    r'(\%) on many-shot ($>100$ training images), medium-shot and few-shot ($<20$) classes and on all classes, and the '
    r'highest few-shot accuracy reached during training. Bottom: imbalance ratio 10, which has no few-shot class. Bold marks '
    r'the best value in each column of the top block.}',
    r'\label{tab:c100-full}', r'\small', r'\setlength{\tabcolsep}{5pt}',
    r'\begin{tabular}{lcccccc}', r'\toprule',
    r'\rowcolor{headbg} Head and optimizer & head step size & many & medium & few & all & best few \\', r'\midrule'] + body +
    [r'\midrule', r'\rowcolor{groupbg}\multicolumn{7}{l}{\textit{imbalance ratio 10}}\\'] + body10 +
    [r'\bottomrule', r'\end{tabular}', r'\end{table}'])
for f, *_ in C:
    print('c100 %-28s all %.2f few %.2f' % (f, 100 * res[f]['acc'], 100 * res[f]['few']))
