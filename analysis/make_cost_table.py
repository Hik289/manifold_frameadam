"""Appendix table of the cost of one update (data/raw/theory/cost_bench.json, produced by code/cost_bench.py)."""
import json


def tex_sci(x):
    """x in LaTeX scientific notation, one significant digit: 3e-01 -> $3\\cdot10^{-1}$."""
    m, e = ('%.0e' % x).split('e')
    e = int(e)
    return r'$10^{%d}$' % e if m == '1' else r'$%s\cdot10^{%d}$' % (m, e)


rows = json.load(open('results/raw/theory/cost_bench.json'))
SIZES = [(4, 10), (16, 48), (64, 100), (64, 400)]
M = [('isotropyadam', r'\our{}'), ('radam', 'Riemannian Adam'), ('rsgd', 'Riemannian SGD'), ('projadam', 'Projected Adam'),
     ('altadam', 'Adam with one projection round'), ('parseval', 'Tight only (Parseval)'), ('oblique', 'Unit norms only'), ('adam', 'Adam on the entries')]
get = {(r['d'], r['N'], r['method']): r for r in rows}
out = [r'\begin{table}[!ht]', r'\centering', r'\colortables',
       r'\caption{\textbf{Cost of one update.} Wall-clock time (ms) of one step for a $d\times N$ frame on one CPU core '
       r'and, in parentheses, the distance $\fnorm{FF^\top-\alpha I_d}+\max_i\lvert\norm{f_i}-1\rvert$ of the new iterate '
       r'from $\M$ (0: below $10^{-12}$).}',
       r'\label{tab:cost}', r'\small', r'\setlength{\tabcolsep}{4pt}',
       r'\begin{tabular}{l' + 'r' * len(SIZES) + '}', r'\toprule',
       r'\rowcolor{headbg} Method & ' + ' & '.join(r'$%d\times%d$' % s for s in SIZES) + r' \\', r'\midrule']
for k, name in M:
    cells = []
    for d, N in SIZES:
        r = get.get((d, N, k))
        if r is None:
            cells.append('n/a'); continue
        dev = r['tight'] + r['norm']
        cells.append('%.1f (%s)' % (r['ms'], '0' if dev < 1e-12 else tex_sci(dev)))
    pre = r'\rowcolor{oursbg} ' if k == 'isotropyadam' else ''
    out.append(pre + name + ' & ' + ' & '.join(cells) + r' \\')
out += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('out/appRes_cost.tex', 'w').write('\\subsection{Cost of One Update}\n\\label{app:res-cost}\n\n'
    'Table~\\ref{tab:cost} compares the time of one update. \\our{} costs one factorization of the frame Laplacian and a few Newton steps, '
    'more than an update of the entries, but it is the only adaptive method whose iterates stay exactly on $\\M$.\n\n' + '\n'.join(out) + '\n')
print('\n'.join(out[10:]))
