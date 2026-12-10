"""Appendix table of the cost of one update (data/raw/theory/cost_bench.json, produced by code/cost_bench.py)."""
import json
rows = json.load(open('results/raw/theory/cost_bench.json'))
SIZES = [(4, 10), (16, 48), (64, 100), (64, 400)]
M = [('scatteradam', r'\ours{}'), ('radam', 'Riemannian Adam'), ('rsgd', 'Riemannian SGD'), ('projadam', 'Projected Adam'),
     ('altadam', 'Adam with one projection round'), ('parseval', 'Tight only (Parseval)'), ('oblique', 'Unit norms only'), ('adam', 'Adam on the entries')]
get = {(r['d'], r['N'], r['method']): r for r in rows}
out = [r'\begin{table}[!ht]', r'\centering', r'\colortables',
       r'\caption{\textbf{Cost of one update.} Wall-clock time (ms) of one optimizer step for a frame of size $d\times N$ on one CPU core in double precision, and, in parentheses, the distance $\fnorm{FF^\top-\alpha I_d}+\max_i\lvert\norm{f_i}-1\rvert$ of the new iterate from $\M$ (0 means below $10^{-12}$). Only the methods on $\M$ stay exactly feasible.}',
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
        cells.append('%.1f (%s)' % (r['ms'], '0' if dev < 1e-12 else '%.0e' % dev))
    pre = r'\rowcolor{oursbg} ' if k == 'scatteradam' else ''
    out.append(pre + name + ' & ' + ' & '.join(cells) + r' \\')
out += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('out/appRes_cost.tex', 'w').write('\\subsection{Cost of One Update}\n\\label{app:res-cost}\n\n'
    'Table~\\ref{tab:cost} compares the time of one update. \\ours{} costs one factorization of the frame Laplacian and a few Newton steps, '
    'more than an update of the entries, but it is the only adaptive method whose iterates stay exactly on $\\M$.\n\n' + '\n'.join(out) + '\n')
print('\n'.join(out[10:]))
