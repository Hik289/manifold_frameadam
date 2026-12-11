"""Turn the long-tailed result JSONs (data/raw) into the main-text table (tab:lt), the appendix table
(tab:lt-full) and the summary JSON used for the numbers quoted in the text. Final-epoch values only;
for every head and setting the step size is the one with the best final validation accuracy."""
import json, glob, os
R = 'results/raw'


def final(path):
    if not os.path.exists(path):
        return None
    D = json.load(open(path))
    if not D['log']:
        return None
    r = dict(D['log'][-1])
    r['complete'] = (r['epoch'] == D['args']['epochs'])
    return r


def select(setting, tag):
    """Final-epoch result of the step size with the best final validation accuracy (complete runs only)."""
    cands = sorted(glob.glob(f'{R}/ltm5/{setting}_{tag}.json') + glob.glob(f'{R}/ltm5/{setting}_{tag}_[0-9]*.json'))
    best = None
    for c in cands:
        r = final(c)
        if r is None or not r['complete']:
            continue
        if best is None or r['val_acc'] > best['val_acc']:
            best = dict(r, file=os.path.basename(c))
    return best


# key, label, CIFAR-100-LT file (second-round runs of the optimizers on M, Appendix K.7), MLP tag
HEADS = [
    ('linear', 'Linear head', 'r100_linear', 'linear'),
    ('cosine', 'Cosine head (unit norms)', 'r100_cosine', 'cosine'),
    ('parseval', 'Tight head (no unit norms)', 'r100_parseval', 'parseval'),
    ('fixed', 'Fixed random frame', 'r100_fixed', 'fixed'),
    ('designed', 'Fixed designed frame', 'r100_designed', 'designed'),
    ('penalty', 'Penalty for $\\M$', 'r100_untf_penalty_3e-3', 'untf_penalty'),
    ('rsgd', 'Riemannian SGD on $\\M$', 'r100_untf_rsgd_0.1', 'untf_rsgd'),
    ('radam', 'Riemannian Adam on $\\M$', 'r100_untf_radam_3e-3', 'untf_radam'),
    ('projadam', 'Projected Adam on $\\M$', 'r100_untf_projadam', 'untf_projadam'),
    ('isotropyadam', '\\our{} on $\\M$ (ours)', 'r100_untf_isotropyadam_3e-3', 'untf_isotropyadam'),
]
MAIN = ['linear', 'cosine', 'parseval', 'fixed', 'designed', 'projadam', 'isotropyadam']
MLP = [('fmnist_exp100', 'F-MNIST, exp.', 'rare'), ('mnist_exp100', 'MNIST, exp.', 'rare'),
       ('fmnist_step200', 'F-MNIST, step', 'rare'), ('mnist_step200', 'MNIST, step', 'rare')]
MAIN_MLP = MLP[:1]


def pct(x):
    return None if x is None else 100 * x


data = {}
for key, lab, cf, mt in HEADS:
    c = final(f'{R}/c100lt/{cf}.json') if cf else None
    d = {'label': lab, 'cifar': c if (c and c['complete']) else None, 'cifar_partial': c}
    for s, _, _ in MLP:
        d[s] = select(s, mt)
    data[key] = d


def cells_for(key, cols):
    out = []
    for kind, s in cols:
        d = data[key]
        if kind == 'cifar4':
            c = d['cifar']
            out += [pct(c[g]) if c else None for g in ('many', 'med', 'few', 'acc')]
        elif kind == 'cifar':
            c = d['cifar']
            out += [pct(c['acc']) if c else None, pct(c['few']) if c else None]
        else:
            m = d[s]
            out += [pct(m['acc']) if m else None, pct(m['minority']) if m else None]
    return out


def table(rows, cols, header1, header2, caption, label, env='table*', width=r'\textwidth', first='4.3cm', place='t',
          fmt='%.1f', size=r'\small', sep=None, names=None):
    vals = {k: cells_for(k, cols) for k in rows}
    ncol = sum(4 if k == 'cifar4' else 2 for k, _ in cols)
    vals = {k: [None if v is None else float(fmt % v) for v in vv] for k, vv in vals.items()}
    best = [max([vals[k][j] for k in rows if vals[k][j] is not None], default=None) for j in range(ncol)]
    out = [r'\begin{%s}[%s]' % (env, place), r'\centering', r'\colortables', r'\caption{%s}' % caption, r'\label{%s}' % label,
           r'\vspace{-0.6em}', size] + ([r'\setlength{\tabcolsep}{%s}' % sep] if sep else []) + [
           r'\begin{tabularx}{%s}{>{\raggedright\arraybackslash}p{%s}*{%d}{>{\centering\arraybackslash}X}}' % (width, first, ncol),
           r'\toprule', r'\rowcolor{headbg} ' + header1 + r' \\', r'\rowcolor{headbg} ' + header2 + r' \\', r'\midrule']
    for k in rows:
        cc = []
        for j, v in enumerate(vals[k]):
            if v is None:
                cc.append(r'\textit{pending}')
            elif best[j] is not None and abs(v - best[j]) < 1e-9:
                cc.append(r'\textbf{%s}' % (fmt % v))
            else:
                cc.append(fmt % v)
        pre = r'\rowcolor{oursbg} ' if k == 'isotropyadam' else ''
        out.append(pre + (names or {}).get(k, data[k]['label']) + ' & ' + ' & '.join(cc) + r' \\')
    out += [r'\bottomrule', r'\end{tabularx}', r'\vspace{-0.8em}', r'\end{%s}' % env]
    return '\n'.join(out) + '\n'


main_cols = [('cifar4', None)] + [('mlp', s) for s, _, _ in MAIN_MLP]
h1 = ' & \\multicolumn{4}{c}{CIFAR-100-LT} & \\multicolumn{2}{c}{F-MNIST}'
h2 = 'Head & many & med. & few & all & all & rare'
SHORT = {'linear': 'Linear', 'cosine': 'Cosine (unit norms)', 'parseval': 'Tight (no unit norms)',
         'fixed': 'Fixed random frame', 'designed': 'Fixed designed frame', 'projadam': 'On $\\M$: proj.\\ Adam',
         'isotropyadam': 'On $\\M$: \\our{} (ours)'}
cap = (r'\textbf{Long-tailed classification.} Test accuracy (\%) after 2000 epochs. CIFAR-100-LT ($d=64$): many-shot '
       r'($>100$ images), medium-shot, few-shot ($<20$) and all classes. Fashion-MNIST ($d=4$): all and the five rarest classes.')
open('out/lt_table.tex', 'w').write(table(MAIN, main_cols, h1, h2, cap, 'tab:lt', env='table',
                                                        width=r'\columnwidth', first='3.6cm', size=r'\footnotesize',
                                                        sep='1.3pt', names=SHORT))

full_cols = [('mlp', s) for s, _, _ in MLP]
h1f = ' & ' + ' & '.join('\\multicolumn{2}{c}{%s}' % n for _, n, _ in MLP)
h2f = 'Head and optimizer & ' + ' & '.join('all & %s' % r for _, _, r in MLP)
capf = (r'\textbf{Low-dimensional heads on long-tailed Fashion-MNIST and MNIST} ($d=4$, 2000 epochs). Test accuracy '
        r'(\%) on all classes and on the five rare classes of the exponential (ratio 100) and step (ratio 200) profiles. '
        r'Bold: best in each column.')
# the paragraph above the table is kept in sync with the table by hand (numbers checked by claims_check.py)
LT_PAR = ''
open('out/appRes_lt.tex', 'w').write(
    LT_PAR + table([k for k, *_ in HEADS], full_cols, h1f, h2f, capf, 'tab:lt-full', first='4.6cm', env='table', place='!htbp'))

json.dump({k: {s: v for s, v in d.items()} for k, d in data.items()}, open('results/lt_summary.json', 'w'), indent=1, default=str)
for k, *_ in HEADS:
    print('%-10s' % k, ' '.join('%6s' % ('--' if v is None else '%.2f' % v) for v in cells_for(k, [('cifar', None)] + full_cols)))
