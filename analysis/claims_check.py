"""Recompute every data-dependent number quoted in the main text (Sections 1 and 5, abstract) from the raw
results in data/raw and check it against the value written in the paper. Prints one line per claim and
exits with status 1 if any claim fails."""
import json, glob, os, re, math, sys

R = 'results/raw'
fails = []


def check(name, value, expected, tol=0.005):
    ok = abs(value - expected) <= tol
    print('%-4s %-70s computed %.4f  paper %.4f' % ('ok' if ok else 'FAIL', name, value, expected))
    if not ok:
        fails.append(name)


def check_range(name, lo, hi, exp_lo, exp_hi, tol=0.005):
    check(name + ' (low)', lo, exp_lo, tol)
    check(name + ' (high)', hi, exp_hi, tol)


# ---------------------------------------------------------------- imbalanced teacher (Section 5.1)
runs = {}
for f in glob.glob(f'{R}/teacher_sweep/t_*.json'):
    D = json.load(open(f)); a = D['args']
    if D['log'] and D['log'][-1]['epoch'] == a['epochs']:
        runs[(a['K'], int(a['imb']), a['method'], a['lr'])] = D['log']
MAIN = ['isotropyadam', 'radam', 'rsgd', 'penalty', 'projadam']
LR = 0.01


def at(L, e):
    return next(r['tail_acc'] for r in L if r['epoch'] == e)


def t90(L, b):
    return next((r['epoch'] for r in L if r['tail_acc'] >= 0.9 * b), None)


check('teacher K=48 rho=1000 IsotropyAdam rare acc at epoch 20 (%)', 100 * at(runs[(48, 1000, 'isotropyadam', LR)], 20), 47.6, 0.05)
check('teacher K=48 rho=1000 scalar R-Adam at epoch 20 (%)', 100 * at(runs[(48, 1000, 'radam', LR)], 20), 11.0, 0.05)
check('teacher K=48 rho=1000 R-SGD at epoch 20 (%)', 100 * at(runs[(48, 1000, 'rsgd', LR)], 20), 1.1, 0.05)
first, ratios_ra, ratios_sgd, spread, proj_loss = 0, [], [], [], []
for K in [24, 48, 96]:
    for rho in [100, 1000]:
        b = max(runs[(K, rho, m, LR)][-1]['tail_acc'] for m in MAIN)
        t = {m: t90(runs[(K, rho, m, LR)], b) for m in MAIN}
        tf = t['isotropyadam']
        first += all(tf <= t[m] for m in MAIN if t[m] is not None)
        ratios_ra.append(t['radam'] / tf); ratios_sgd.append(t['rsgd'] / tf)
        fin = [100 * runs[(K, rho, m, LR)][-1]['tail_acc'] for m in ['isotropyadam', 'radam', 'rsgd', 'penalty']]
        spread.append(max(fin) - min(fin))
        if rho == 1000:
            best = max(100 * runs[(K, rho, m, LR)][-1]['tail_acc'] for m in MAIN)
            proj_loss.append(best - 100 * runs[(K, rho, 'projadam', LR)][-1]['tail_acc'])
check('teacher: IsotropyAdam first or tied in all six imbalanced settings', first, 6, 0)
check_range('teacher: epochs ratio scalar R-Adam / IsotropyAdam', min(ratios_ra), max(ratios_ra), 1.43, 2.0, 0.01)
check_range('teacher: epochs ratio R-SGD / IsotropyAdam', min(ratios_sgd), max(ratios_sgd), 4.5, 21.5, 0.01)
check('teacher: final spread of the four non-entrywise methods below 2 points', float(max(spread) < 2.0), 1.0, 0)
check_range('teacher: projected Adam loss at rho=1000 (points)', min(proj_loss), max(proj_loss), 8.08, 23.93, 0.01)
# ablation (Table 2)
b = max(runs[(48, 1000, m, LR)][-1]['tail_acc'] for m in MAIN)
tf = t90(runs[(48, 1000, 'isotropyadam', LR)], b)
check('ablation: scalar R-Adam needs 50% more epochs', t90(runs[(48, 1000, 'radam', LR)], b) / tf, 1.5, 0.001)
check('ablation: scalar without transport needs 25% more epochs', t90(runs[(48, 1000, 'radam_notransport', LR)], b) / tf, 1.25, 0.001)
check('ablation: metric-consistent direction equally fast', t90(runs[(48, 1000, 'isotropyadam_w', LR)], b) / tf, 1.0, 0.001)
fa = 100 * runs[(48, 1000, 'isotropyadam', LR)][-1]['tail_acc']
for m in ['altadam', 'projadam']:
    check('ablation: %s loses about 20 points' % m, fa - 100 * runs[(48, 1000, m, LR)][-1]['tail_acc'], 20.0, 0.5)

# ---------------------------------------------------------------- curvature check (Section 4.1)
TC = json.load(open('results/theory_checks.json'))
rk = [min(r['second_order'], key=lambda z: z[0])[2] / math.sqrt(1 + 2 / r['gamma']) for r in TC]
check('curvature: frames checked', len(rk), 32, 0)
check('curvature: normal part of the second difference below 0.41 kappa_F', math.ceil(100 * max(rk)) / 100, 0.41, 0.001)

# ---------------------------------------------------------------- drifting heads (Section 5.1, Appendix L.3)
DS = json.load(open('results/speed_summary.json'))['drift']
r1 = lambda x: round(x, 1)
g = [r1(DS[w][m]['best']) for w in DS for m in ['isotropyadam', 'radam']]
check_range('global drift: IsotropyAdam and R-Adam keep between', min(g), max(g), 74.6, 76.7, 0.001)
check('global drift: R-SGD at omega 0.1', r1(DS['0.1']['rsgd']['best']), 40.2, 0.001)
check('global drift: penalty at omega 0.1', r1(DS['0.1']['penalty']['best']), 47.6, 0.001)
gp = [DS[w]['isotropyadam']['best'] - DS[w]['projadam']['best'] for w in DS]
check_range('global drift: projected Adam below IsotropyAdam ("7 to 15")', round(min(gp)), round(max(gp)), 7, 15, 0)
TL = {}
for f in glob.glob(f'{R}/teacher_tail/*.json'):
    D = json.load(open(f)); a = D['args']
    if not D['log'] or D['log'][-1]['epoch'] != a['epochs']:
        continue
    ev = [r['tail_acc'] for r in D['log'] if r['epoch'] >= a['epochs'] - 100]
    TL[(a['drift'], a['method'], a['lr'])] = r1(100 * sum(ev) / len(ev))
bst = lambda w, m: max(v for (ww, mm, lr), v in TL.items() if ww == w and mm == m)
for w in [0.03, 0.1]:
    check('rare drift %g: IsotropyAdam the most accurate' % w,
          float(all(bst(w, 'isotropyadam') > bst(w, m) for m in ['radam', 'rsgd', 'penalty', 'projadam'])), 1.0, 0)
for m, exp in [('radam', (1.2, 0.9)), ('rsgd', (4.0, 5.1)), ('projadam', (12.5, 15.3)), ('penalty', (8.3, 38.7))]:
    for w, e in zip([0.03, 0.1], exp):
        check('rare drift %g: lead over %s' % (w, m), bst(w, 'isotropyadam') - bst(w, m), e, 0.001)
v01 = [bst(0.01, m) for m in ['isotropyadam', 'radam', 'rsgd', 'penalty']]
check('rare drift 0.01: four methods within 0.8 points', max(v01) - min(v01), 0.8, 0.001)
check('rare drift 0.01: R-Adam ahead of IsotropyAdam by 0.4', bst(0.01, 'radam') - bst(0.01, 'isotropyadam'), 0.4, 0.001)
md = [v - TL[(w, 'radam', lr)] for (w, m, lr), v in TL.items() if m == 'isotropyadam' and (w, 'radam', lr) in TL]
check('rare drift: matched step sizes compared', len(md), 15, 0)
check('rare drift: IsotropyAdam ahead at matched step sizes', sum(x > 0 for x in md), 11, 0)
check('rare drift: largest lead at a matched step size', max(md), 3.3, 0.001)

# ---------------------------------------------------------------- long-tailed classification (Section 5.2)
S = json.load(open('results/lt_summary.json'))


def c100(name):
    L = json.load(open(f'{R}/c100lt/{name}.json'))['log']
    assert L[-1]['epoch'] == 2000, name
    return L


CF = {'linear': 'r100_linear', 'cosine': 'r100_cosine', 'parseval': 'r100_parseval', 'fixed': 'r100_fixed',
      'designed': 'r100_designed', 'penalty': 'r100_untf_penalty_3e-3', 'rsgd': 'r100_untf_rsgd_0.1',
      'projadam': 'r100_untf_projadam', 'radam': 'r100_untf_radam_3e-3', 'isotropyadam': 'r100_untf_isotropyadam_3e-3',
      'isotropyadam_first': 'r100_untf_isotropyadam'}


def cf(k, g):
    return 100 * c100(CF[k])[-1][g]


check('CIFAR: IsotropyAdam minus linear, all classes (points)', cf('isotropyadam', 'acc') - cf('linear', 'acc'), 3.09)
check('CIFAR: relative gain over linear (%)', 100 * (cf('isotropyadam', 'acc') / cf('linear', 'acc') - 1), 8.2, 0.05)
check('CIFAR: linear few-shot (%)', cf('linear', 'few'), 4.77)
check('CIFAR: IsotropyAdam few-shot (%)', cf('isotropyadam', 'few'), 10.07)
check('CIFAR: IsotropyAdam minus fixed random frame', cf('isotropyadam', 'acc') - cf('fixed', 'acc'), 1.33)
check('CIFAR: IsotropyAdam minus fixed designed frame', cf('isotropyadam', 'acc') - cf('designed', 'acc'), 2.00)
check('CIFAR: cosine minus IsotropyAdam', cf('cosine', 'acc') - cf('isotropyadam', 'acc'), 0.46)
five = [cf(k, 'acc') for k in ['isotropyadam', 'radam', 'rsgd', 'penalty', 'projadam']]
check('CIFAR: five optimizers on M within 0.84 points', max(five) - min(five), 0.84)
check('CIFAR: two runs of IsotropyAdam differ by 0.18 points', cf('isotropyadam', 'acc') - cf('isotropyadam_first', 'acc'), 0.18)
bal = ['cosine', 'parseval', 'fixed', 'designed', 'penalty', 'rsgd', 'projadam', 'radam', 'isotropyadam', 'isotropyadam_first']
g_all = [cf(k, 'acc') - cf('linear', 'acc') for k in bal]
g_few = [cf(k, 'few') - cf('linear', 'few') for k in bal]
check_range('CIFAR appendix: balanced heads minus linear, all', min(g_all), max(g_all), 1.09, 3.55)
check_range('CIFAR appendix: balanced heads minus linear, few', min(g_few), max(g_few), 3.30, 6.26, 0.01)
keep = [c100(CF[k])[-1]['few'] / max(r['few'] for r in c100(CF[k])) for k in bal]
check('CIFAR appendix: balanced heads end within 14% of their best few-shot accuracy', float(min(keep) >= 0.86), 1.0, 0)
r10 = {k: 100 * c100(k)[-1]['acc'] for k in ['r10_linear', 'r10_cosine', 'r10_untf_isotropyadam', 'r10_untf_isotropyadam_3e-3']}
v = [r10['r10_linear'], r10['r10_cosine'], r10['r10_untf_isotropyadam_3e-3']]
check('CIFAR rho=10: three heads within 0.18 points', max(v) - min(v), 0.18)
check('CIFAR rho=10: IsotropyAdam 3e-4 below linear by 0.85', r10['r10_linear'] - r10['r10_untf_isotropyadam'], 0.85)
lin = c100('r100_linear')
best_ep = max(lin, key=lambda r: r['few'])['epoch']
check('CIFAR: linear few-shot peaks at epoch 1150', best_ep, 1150, 0)
peak = 100 * max(r['few'] for r in lin)
check('CIFAR: linear peak few-shot accuracy 10.03%', peak, 10.03)
check('CIFAR: linear loses more than half of its peak few-shot accuracy', float(cf('linear', 'few') < peak / 2), 1.0, 0)
fm = {k: S[k]['fmnist_exp100'] for k in S}
bal = [k for k in fm if k != 'linear']
gains = [100 * (fm[k]['acc'] - fm['linear']['acc']) for k in bal]
rare = [100 * (fm[k]['minority'] - fm['linear']['minority']) for k in bal]
check_range('F-MNIST: gain of balanced heads, all classes', min(gains), max(gains), 3.66, 5.88)
check_range('F-MNIST: gain of balanced heads, rare classes', min(rare), max(rare), 3.88, 7.72)
check('F-MNIST: IsotropyAdam gain, all', 100 * (fm['isotropyadam']['acc'] - fm['linear']['acc']), 4.15)
check('F-MNIST: IsotropyAdam gain, rare', 100 * (fm['isotropyadam']['minority'] - fm['linear']['minority']), 5.96)
check('F-MNIST: IsotropyAdam below Riemannian SGD by 1.73', 100 * (fm['rsgd']['acc'] - fm['isotropyadam']['acc']), 1.73)
ok50 = 1.0
for k in bal:
    L = json.load(open(f'{R}/ltm5/' + fm[k]['file']))['log']
    if any(k2 == k for k2 in ['fixed', 'designed']) or True:
        if next(r['minority'] for r in L if r['epoch'] == 50) <= 0.40:
            ok50 = 0.0
check('F-MNIST: all balanced heads above 40% rare after 50 epochs', ok50, 1.0, 0)
L = json.load(open(f'{R}/ltm5/' + fm['linear']['file']))['log']
t40 = next(r['epoch'] for r in L if r['minority'] >= 0.40)
check('F-MNIST: linear reaches 40% rare at about 400 epochs', float(300 <= t40 <= 450), 1.0, 0)
mn = [100 * S[k]['mnist_exp100']['acc'] for k in S]
check('MNIST exp: all heads within 1.63 points', max(mn) - min(mn), 1.63)
for s in ['fmnist_step200', 'mnist_step200']:
    v = {k: S[k][s]['acc'] for k in S}
    check('%s: linear head most accurate' % s, float(max(v, key=v.get) == 'linear'), 1.0, 0)

# ---------------------------------------------------------------- frame design (Section 5.3)
st = json.load(open('results/design_stats.json'))
check('design: Riemannian methods and penalty within 2.1%', max(st[k]['mx'] for k in ['isotropyadam_naive', 'rsgd', 'radam', 'penalty']), 2.09, 0.01)
check('design: IsotropyAdam attains Welch bound on 5/5 ETF pairs', st['isotropyadam_naive']['etf'], 5, 0)
check('design: entrywise methods up to 4.5% short', max(st['projadam']['mx'], st['altadam']['mx']), 4.52, 0.01)
check('design: entrywise methods miss every ETF', st['projadam']['etf'] + st['altadam']['etf'], 0, 0)
check('design: alternating projection up to 8.5% worse', st['apm']['mx'], 8.48, 0.01)
check('design: norms only up to 55% worse', st['oblique']['mx'], 54.68, 0.01)

print('\n%d claims failed' % len(fails) if fails else '\nall claims verified')
sys.exit(1 if fails else 0)
