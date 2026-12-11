"""Recompute every data-dependent number quoted in the text of the paper (abstract, Sections 1 and 5,
Appendices L and M) from the raw results in results/ and check it against the value written in the paper.
A number written with k decimals passes when the recomputed value rounds to it; differences quoted next to a
table are taken between the rounded table entries. Prints one line per claim and exits with status 1 if any
claim fails. The tables themselves are generated from the same data by the make_*.py scripts."""
import json, glob, math, sys, collections
import numpy as np

R = 'results/raw'
fails = []


def chk(name, value, text):
    """value must round to the number `text` as written in the paper."""
    dec = len(text.split('.')[1]) if '.' in text else 0
    ok = abs(round(value, dec) - float(text)) < 1e-9
    print('%-4s %-72s computed %-10.4f paper %s' % ('ok' if ok else 'FAIL', name, value, text))
    if not ok:
        fails.append(name)


def true(name, cond):
    print('%-4s %s' % ('ok' if cond else 'FAIL', name))
    if not cond:
        fails.append(name)


r1 = lambda x: round(x, 1)

# ---------------------------------------------------------------- planted head (abstract, Section 1, Section 5.1)
runs = {}
for f in glob.glob(f'{R}/teacher_sweep/t_*.json'):
    D = json.load(open(f)); a = D['args']
    if D['log'] and D['log'][-1]['epoch'] == a['epochs']:
        runs[(a['K'], int(a['imb']), a['method'], a['lr'])] = D['log']
T = lambda m: runs[(48, 1000, m, 0.01)]
at = lambda L, e: 100 * next(r['tail_acc'] for r in L if r['epoch'] == e)
fin = lambda L: 100 * L[-1]['tail_acc']
chk('planted: POISE rare-class accuracy after 20 epochs', at(T('poise'), 20), '47.6')
chk('planted: Riemannian Adam after 20 epochs', at(T('radam'), 20), '11.0')
chk('planted: POISE after 2000 epochs', fin(T('poise')), '76.2')
chk('planted: Riemannian Adam after 2000 epochs', fin(T('radam')), '76.1')
PL5 = ['poise', 'radam', 'rsgd', 'penalty', 'projadam']
true('planted: Riemannian SGD is the slowest at the start', min(PL5, key=lambda m: at(T(m), 20)) == 'rsgd')
true('planted: Riemannian SGD is the most accurate at the end', max(PL5, key=lambda m: fin(T(m))) == 'rsgd')
chk('ablation: second moment per entry, retraction, after 2000 epochs', fin(T('projadam')), '56.2')
true('ablation: one projection round also ends far below POISE', fin(T('altadam')) < fin(T('poise')) - 15)
chk('ablation: scalar second moment without transport after 20 epochs', at(T('radam_notransport'), 20), '11.0')
chk('ablation: weighted projection after 20 epochs', at(T('poise_w'), 20), '38.3')

# ---------------------------------------------------------------- word embeddings (Section 5.1, Appendix L.4)
G = collections.defaultdict(list)
for f in glob.glob(f'{R}/glove/*.json'):
    D = json.load(open(f)); a = D['args']
    if D['log'][-1]['epoch'] == a['epochs']:
        G[a['method']].append(D)
SEL = {m: max(v, key=lambda D: D['log'][-1]['dev']) for m, v in G.items()}
ep = lambda m, e: next(r for r in SEL[m]['log'] if r['epoch'] == e)
last = lambda m: SEL[m]['log'][-1]
chk('words: POISE distance beyond rank 20,000 after 20 epochs', ep('poise', 20)['disp_20000_47134'], '1.12')
chk('words: Riemannian Adam distance beyond rank 20,000', ep('radam', 20)['disp_20000_47134'], '0.34')
chk('words: POISE distance of the 100 most frequent words', ep('poise', 20)['disp_0_100'], '1.26')
chk('words: Riemannian Adam distance of the 100 most frequent words', ep('radam', 20)['disp_0_100'], '1.32')
BINS = sorted([k for k in ep('radam', 20) if k.startswith('disp_')], key=lambda k: int(k.split('_')[1]))
true('words: under Riemannian Adam the distance falls with the frequency rank',
     all(ep('radam', 20)[a] > ep('radam', 20)[b] for a, b in zip(BINS, BINS[1:])))
true('words: under POISE every frequency range moves at least 85% as far as the most frequent words',
     min(ep('poise', 20)[k] for k in BINS) >= 0.85 * ep('poise', 20)['disp_0_100'])
for m, v in [('poise', '20.4'), ('radam', '17.1'), ('rsgd', '18.7'), ('penalty', '18.0'), ('projadam', '14.9'),
             ('oblique', '26.6'), ('adam', '27.6')]:
    chk('words: similarity after 20 epochs, %s' % m, ep(m, 20)['test'], v)
FIVE = ['poise', 'radam', 'rsgd', 'penalty', 'projadam']
s100 = [r1(ep(m, 100)['test']) for m in FIVE]; s2000 = [r1(last(m)['test']) for m in FIVE]
chk('words: span of the five optimizers at epoch 100', max(s100) - min(s100), '1.8')
chk('words: span of the five optimizers after 2000 epochs', max(s2000) - min(s2000), '1.3')
disp = [last(m)[k] for m in FIVE for k in last(m) if k.startswith('disp_')]
chk('words: smallest mean distance moved after 2000 epochs', min(disp), '1.35')
chk('words: largest mean distance moved after 2000 epochs', max(disp), '1.46')
true('words: Adam on free tables most accurate after 2000 epochs (similarity, RW, analogy)',
     all(max(G, key=lambda m: last(m)[k]) == 'adam' for k in ['test', 'EN-RW-STANFORD', 'analogy']))

# ---------------------------------------------------------------- CIFAR-100-LT (Sections 1 and 5.2, Appendix L.5)
CF = {'linear': 'r100_linear', 'cosine': 'r100_cosine', 'parseval': 'r100_parseval', 'fixed': 'r100_fixed',
      'designed': 'r100_designed', 'penalty': 'r100_untf_penalty_3e-3', 'rsgd': 'r100_untf_rsgd_0.1',
      'projadam': 'r100_untf_projadam', 'radam': 'r100_untf_radam_3e-3', 'poise': 'r100_untf_poise_3e-3',
      'poise_small': 'r100_untf_poise'}


def c100(name):
    L = json.load(open(f'{R}/c100lt/{name}.json'))['log']
    assert L[-1]['epoch'] == 2000, name
    return L


cf = lambda k, g: r1(100 * c100(CF[k])[-1][g])
chk('CIFAR: linear head few-shot', cf('linear', 'few'), '4.8')
chk('CIFAR: POISE few-shot', cf('poise', 'few'), '10.1')
chk('CIFAR: linear head, all classes', cf('linear', 'acc'), '37.8')
chk('CIFAR: POISE, all classes', cf('poise', 'acc'), '40.9')
BAL = ['cosine', 'parseval', 'fixed', 'designed', 'penalty', 'rsgd', 'projadam', 'radam', 'poise', 'poise_small']
true('CIFAR: every balanced head beats the linear head', all(cf(k, 'acc') > cf('linear', 'acc') for k in BAL))
true('CIFAR: every balanced head loses a little on the many-shot classes and gains more on the others',
     all(0 < cf('linear', 'many') - cf(k, 'many') < min(cf(k, g) - cf('linear', g) for g in ['med', 'few']) for k in BAL))
true('CIFAR: the learned frame beats both fixed frames', cf('poise', 'acc') > max(cf('fixed', 'acc'), cf('designed', 'acc')))
true('CIFAR: the cosine head is slightly more accurate than POISE', 0 < cf('cosine', 'acc') - cf('poise', 'acc') < 1)
g_all = {k: cf(k, 'acc') - cf('linear', 'acc') for k in BAL}
g_few = {k: cf(k, 'few') - cf('linear', 'few') for k in BAL}
chk('CIFAR appendix: smallest gain, all classes', min(g_all.values()), '1.1')
true('CIFAR appendix: smallest gain is the fixed designed frame', min(g_all, key=g_all.get) == 'designed')
chk('CIFAR appendix: largest gain, all classes', max(g_all.values()), '3.5')
true('CIFAR appendix: largest gain is the cosine head', max(g_all, key=g_all.get) == 'cosine')
chk('CIFAR appendix: smallest gain, few-shot', min(g_few.values()), '3.3')
chk('CIFAR appendix: largest gain, few-shot', max(g_few.values()), '6.2')
chk('CIFAR appendix: POISE at the smaller step, all classes', cf('poise_small', 'acc'), '40.7')
five = [cf(k, 'acc') for k in ['poise', 'radam', 'rsgd', 'penalty', 'projadam']]
chk('CIFAR appendix: five optimizers, lowest', min(five), '40.4')
chk('CIFAR appendix: five optimizers, highest', max(five), '41.3')
lin = c100(CF['linear'])
chk('CIFAR appendix: linear head peak few-shot accuracy', 100 * max(r['few'] for r in lin), '10.0')
chk('CIFAR appendix: epoch of the peak', max(lin, key=lambda r: r['few'])['epoch'], '1150')
keep = [c100(CF[k])[-1]['few'] / max(r['few'] for r in c100(CF[k])) for k in BAL]
chk('CIFAR appendix: smallest share of the best few-shot accuracy kept (%)', 100 * min(keep), '86')
chk('CIFAR appendix: largest share kept (%)', 100 * max(keep), '99')
r10 = {k: 100 * c100(k)[-1]['acc'] for k in ['r10_linear', 'r10_cosine', 'r10_untf_poise', 'r10_untf_poise_3e-3']}
chk('CIFAR ratio 10: linear head', r10['r10_linear'], '57.7')
chk('CIFAR ratio 10: cosine head', r10['r10_cosine'], '57.8')
chk('CIFAR ratio 10: POISE, step 3e-3', r10['r10_untf_poise_3e-3'], '57.9')
true('CIFAR ratio 10: balance no longer helps (no gain of half a point)', max(r10.values()) - r10['r10_linear'] < 0.5)
chk('CIFAR ratio 10: POISE, step 3e-4', r10['r10_untf_poise'], '56.9')

# ---------------------------------------------------------------- low-dimensional heads (Appendix L.5)
S = json.load(open('results/lt_summary.json'))
v = lambda k, s, g: r1(100 * S[k][s][g])
fm = [k for k in S if k != 'linear']
ga = [v(k, 'fmnist_exp100', 'acc') - v('linear', 'fmnist_exp100', 'acc') for k in fm]
gr = [v(k, 'fmnist_exp100', 'minority') - v('linear', 'fmnist_exp100', 'minority') for k in fm]
chk('F-MNIST exp.: smallest gain, all classes', min(ga), '3.7')
chk('F-MNIST exp.: largest gain, all classes', max(ga), '5.9')
chk('F-MNIST exp.: smallest gain, rare classes', min(gr), '3.9')
chk('F-MNIST exp.: largest gain, rare classes', max(gr), '7.7')
true('F-MNIST exp.: Riemannian SGD is the best balanced head', max(fm, key=lambda k: S[k]['fmnist_exp100']['acc']) == 'rsgd')
chk('F-MNIST exp.: POISE below Riemannian SGD', v('rsgd', 'fmnist_exp100', 'acc') - v('poise', 'fmnist_exp100', 'acc'), '1.7')
OTH = ['mnist_exp100', 'fmnist_step200', 'mnist_step200']
gap = [max(v(k, s, 'minority') for k in S) - v('linear', s, 'minority') for s in OTH]
true('low-dim: linear head best on the rare classes in two settings', sorted(gap)[:2] == [0, 0])
chk('low-dim: linear head below the best in the third', max(gap), '0.1')
chk('low-dim: largest gain of a balanced head, all classes', max(v(k, s, 'acc') - v('linear', s, 'acc') for k in fm for s in OTH), '1.1')
true('limitations: with five images per rare class the linear head is the most accurate on all classes',
     all(max(S, key=lambda k: S[k][s]['acc']) == 'linear' for s in ['fmnist_step200', 'mnist_step200']))

# ---------------------------------------------------------------- numerical checks of the geometry (Appendix L.1)
TC = json.load(open('results/theory_checks.json'))
true('checks: 32 frames', len(TC) == 32)
dev = max(abs(r['cos2_friedrichs'] - r['pred_rate']) for r in TC)
chk('checks: largest |cos^2 - (1 - gamma/alpha)| (units of 1e-8)', dev * 1e8, '2.3')
alt = sorted((r['pred_rate'] - r['alt_rate']) / r['pred_rate'] for r in TC)
chk('checks: alternating projections, largest relative difference on 30 frames (%)', 100 * max(abs(x) for x in alt[:-2]), '0.95')
true('checks: alternating projections faster on exactly two frames', sum(x > 0.02 for x in alt) == 2)
chk('checks: alternating projections, second fastest (%)', 100 * alt[-2], '2.7')
chk('checks: alternating projections, fastest (%)', 100 * alt[-1], '5.3')
ty = sorted((r['pred_rate'] - r['tyler_rate']) / r['pred_rate'] for r in TC if r['tyler_rate'] == r['tyler_rate'])
true('checks: fixed-point rate fitted on 26 frames', len(ty) == 26)
chk('checks: fixed-point rate, largest relative difference on 25 frames (%)', 100 * max(abs(x) for x in ty[:-1]), '0.25')
chk('checks: fixed-point rate, remaining frame (%)', 100 * ty[-1], '7.1')
conv = sorted(r['fixed_iters'] / (r['alpha'] / r['gamma']) for r in TC if r['fixed_iters'] < 5000)
true('checks: fixed point converges on 29 frames', len(conv) == 29)
chk('checks: fixed-point steps over alpha/gamma, smallest of 27', conv[2], '14.8')
chk('checks: fixed-point steps over alpha/gamma, largest', conv[-1], '19.7')
chk('checks: the other two (low)', conv[0], '6.2')
chk('checks: the other two (high)', conv[1], '7.1')
true('checks: Newton takes three to five steps', sorted(set(r['newton_iters'] for r in TC)) == [3, 4, 5])
true('checks: conjugate gradients take 1 to 15 iterations', (min(r['cg_iters'] for r in TC), max(r['cg_iters'] for r in TC)) == (1, 15))
so = [r['second_order'] for r in TC if r.get('second_order')]
sl = [np.polyfit(np.log([z[0] for z in s]), np.log([max(z[1], 1e-300) for z in s]), 1)[0] for s in so]
chk('checks: fitted order of the tangential part, lowest', min(sl), '1.75')
chk('checks: fitted order of the tangential part, highest', max(sl), '2.00')

# ---------------------------------------------------------------- drifting heads (Appendices L.3 and M)
def drift(path):
    out = {}
    for f in glob.glob(path):
        D = json.load(open(f)); a = D['args']
        if not D['log'] or D['log'][-1]['epoch'] != a['epochs']:
            continue
        ev = [r['tail_acc'] for r in D['log'] if r['epoch'] >= a['epochs'] - 100]
        out[(a['drift'], a['method'], a['lr'])] = 100 * sum(ev) / len(ev)
    return out


def best(Dd, w, m):
    return r1(max(x for (ww, mm, lr), x in Dd.items() if ww == w and mm == m))


GD = drift(f'{R}/teacher_drift/*.json')
w0 = [best(GD, 0.0, m) for m in ['poise', 'radam', 'rsgd', 'penalty']]
chk('global drift: no drift, lowest of four', min(w0), '76.5')
chk('global drift: no drift, highest of four', max(w0), '77.8')
for m, x in [('poise', '75.6'), ('radam', '75.6'), ('rsgd', '40.2'), ('penalty', '47.6'), ('projadam', '68.5')]:
    chk('global drift: omega 0.1, %s' % m, best(GD, 0.1, m), x)
md = [x - GD[(w, 'radam', lr)] for (w, m, lr), x in GD.items() if m == 'poise' and (w, 'radam', lr) in GD]
true('global drift: 15 matched step sizes, POISE ahead in 9', (len(md), sum(d > 0 for d in md)) == (15, 9))
chk('global drift: smallest difference', min(md), '-7.8')
chk('global drift: largest difference', max(md), '7.4')
TD = drift(f'{R}/teacher_tail/*.json')
for w in [0.03, 0.1]:
    true('rare drift %g: POISE the most accurate' % w,
         all(best(TD, w, 'poise') > best(TD, w, m) for m in ['radam', 'rsgd', 'penalty', 'projadam']))
for m, exp in [('radam', ('1.2', '0.9')), ('rsgd', ('4.0', '5.1')), ('projadam', ('12.5', '15.3')), ('penalty', ('8.3', '38.7'))]:
    for w, e in zip([0.03, 0.1], exp):
        chk('rare drift %g: lead over %s' % (w, m), best(TD, w, 'poise') - best(TD, w, m), e)
v01 = [best(TD, 0.01, m) for m in ['poise', 'radam', 'rsgd', 'penalty']]
chk('rare drift 0.01: lowest of four', min(v01), '58.5')
chk('rare drift 0.01: highest of four', max(v01), '59.3')
chk('rare drift 0.01: Riemannian Adam ahead of POISE', best(TD, 0.01, 'radam') - best(TD, 0.01, 'poise'), '0.4')
mt = [r1(x) - r1(TD[(w, 'radam', lr)]) for (w, m, lr), x in TD.items() if m == 'poise' and (w, 'radam', lr) in TD]
true('rare drift: 15 matched step sizes, POISE ahead in 11', (len(mt), sum(d > 0 for d in mt)) == (15, 11))
chk('rare drift: smallest difference', min(mt), '-2.5')
chk('rare drift: largest difference', max(mt), '3.3')
true('rare drift: no run of POISE, Riemannian Adam or Riemannian SGD completes at step size 0.3 (3 for SGD)',
     not any((m in ('poise', 'radam') and lr == 0.3) or (m == 'rsgd' and lr == 3.0) for (_, m, lr) in TD))

# ---------------------------------------------------------------- frame design and cost (Appendices L.6, L.7)
st = json.load(open('results/design_stats.json'))
for k, x in [('radam', '2.1'), ('poise_naive', '1.5'), ('penalty', '0.27'), ('rsgd', '0.12')]:
    chk('design: largest excess over the lowest coherence, %s (%%)' % k, st[k]['mx'], x)
CB = {(r['d'], r['N'], r['method']): r for r in json.load(open(f'{R}/theory/cost_bench.json'))}
ratio = [CB[(d, N, 'poise')]['ms'] / CB[(d, N, 'radam')]['ms'] for d, N in [(4, 10), (16, 48), (64, 100), (64, 400)]]
chk('cost: POISE over Riemannian Adam, smallest ratio', min(ratio), '1.1')
chk('cost: POISE over Riemannian Adam, largest ratio', max(ratio), '1.7')
true('cost: methods ending with the retraction stay on M to rounding error',
     all(r['tight'] + r['norm'] < 1e-11 for (d, N, m), r in CB.items() if m in ('poise', 'radam', 'rsgd', 'projadam')))
true('cost: the other methods leave M', all(r['tight'] + r['norm'] > 1e-4 for (d, N, m), r in CB.items()
                                           if m not in ('poise', 'radam', 'rsgd', 'projadam')))

print('\n%d claims failed' % len(fails) if fails else '\nall claims verified')
sys.exit(1 if fails else 0)
