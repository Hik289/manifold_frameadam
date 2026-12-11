"""Appendix table of the cost of one update (results/raw/theory/cost_bench.json, produced by experiments/cost_bench.py)."""
import json


def tex_sci(x):
    """x in LaTeX scientific notation, one significant digit: 3e-01 -> $3\\cdot10^{-1}$."""
    m, e = ('%.0e' % x).split('e')
    e = int(e)
    if e == 0:
        return r'$%s$' % m
    return r'$10^{%d}$' % e if m == '1' else r'$%s\cdot10^{%d}$' % (m, e)


rows = json.load(open('results/raw/theory/cost_bench.json'))
SIZES = [(4, 10), (16, 48), (64, 100), (64, 400)]
M = [('poise', r'\our{}'), ('radam', 'Riemannian Adam'), ('rsgd', 'Riemannian SGD'), ('projadam', 'Projected Adam'),
     ('altadam', 'Adam with one projection round'), ('parseval', 'Tightness only'), ('oblique', 'Unit norms only'), ('adam', 'Adam on the entries')]
get = {(r['d'], r['N'], r['method']): r for r in rows}
out = [r'\begin{table}[!ht]', r'\centering', r'\colortables',
       r'\caption{\textbf{Cost of one update.} Wall-clock time (ms) of one step on one CPU core for frames of size '
       r'$(d,N)$ and, in parentheses, the distance $\fnorm{FF^\top-\alpha I_d}+\max_i\lvert\norm{f_i}-1\rvert$ of the new '
       r'iterate from $\M$.}',
       r'\label{tab:cost}', r'\small', r'\setlength{\tabcolsep}{4pt}',
       r'\begin{tabular}{l' + 'c' * len(SIZES) + '}', r'\toprule',
       r'\rowcolor{headbg} & \multicolumn{%d}{c}{frame size $(d,N)$} \\' % len(SIZES), r'\cmidrule(l){2-%d}' % (1 + len(SIZES)),
       r'\rowcolor{headbg} Method & ' + ' & '.join(r'$(%d,%d)$' % s for s in SIZES) + r' \\', r'\midrule']
for k, name in M:
    cells = []
    for d, N in SIZES:
        r = get.get((d, N, k))
        if r is None:
            cells.append('n/a'); continue
        dev = r['tight'] + r['norm']
        cells.append('%.1f (%s)' % (r['ms'], tex_sci(dev)))
    pre = r'\rowcolor{oursbg} ' if k == 'poise' else ''
    out.append(pre + name + ' & ' + ' & '.join(cells) + r' \\')
out += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('out/appRes_cost.tex', 'w').write('\\subsection{Cost of One Update}\n\\label{app:res-cost}\n\n'
    'Table~\\ref{tab:cost} compares the time of one update. \\our{} costs one factorization of the frame Laplacian and a few Newton steps, '
    'between 1.1 and 1.7 times the time of Riemannian Adam. The methods that end every step with the retraction keep the '
    'iterates on $\\M$ to rounding error; the others are faster but leave $\\M$.\n\n' + '\n'.join(out) + '\n')
print('\n'.join(out[10:]))
