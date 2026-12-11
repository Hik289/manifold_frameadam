"""Frame-design results (data/raw/packing) -> main-text summary table and appendix table."""
import json, glob, math, re
rows = []
for f in sorted(glob.glob('results/raw/packing/*.json')):
    rows += json.load(open(f))
rows.sort(key=lambda r: (r['d'], r['N']))
best_known = {}
for line in open('results/best_known_packings.txt'):
    m = re.match(r'^(\d+) 1 (\d+)\s+([0-9.]+)', line)
    if m and (int(m.group(1)), int(m.group(2))) not in best_known:
        best_known[(int(m.group(1)), int(m.group(2)))] = math.sqrt(1 - float(m.group(3)))
METH = [('isotropyadam_naive', r'\our{} (ours)'), ('rsgd', 'Riemannian SGD'), ('radam', 'Riemannian Adam'),
        ('penalty', 'Penalty'), ('projadam', 'Projected Adam'), ('altadam', 'Adam, one round'),
        ('apm', r'Alternating proj.'), ('oblique', 'Unit norms, then $\\Tyl$')]
TOL = 1e-3  # relative tolerance for "reaches the best"
etf = [r for r in rows if abs(r['welch'] - best_known.get((r['d'], r['N']), -1)) < 1e-6]
stats = {}
for k, _ in METH:
    nb = ne = 0; ex = []
    for r in rows:
        best = min(r[m]['coh'] for m, _ in METH if r.get(m))
        v = r[k]['coh']
        ex.append(100 * (v - best) / best)
        nb += v <= best * (1 + TOL)
        if r in etf:
            ne += abs(v - r['welch']) < 1e-4
    stats[k] = dict(best=nb, etf=ne, mean=sum(ex) / len(ex), mx=max(ex))
out = [r'\begin{table}[t]', r'\centering', r'\colortables',
       r'\caption{\textbf{Frame design on 28 pairs $(d,N)$ with $3\le d\le8$.} Best: pairs on which a method is within $0.1\%%$ of the lowest coherence. ETFs: pairs among the %d with an equiangular tight frame on which it attains the Welch bound. Mean and Max: relative excess of its coherence over the lowest one (lower is better). Riemannian Adam has one scalar second moment; Adam, one round: Adam on the entries and one round of alternating projections; Unit norms, then $\Tyl$: optimization on the oblique manifold, mapped to $\M$ at the end.}' % len(etf),
       r'\label{tab:design}', r'\vspace{-0.6em}', r'\small', r'\setlength{\tabcolsep}{3.5pt}',
       r'\begin{tabular}{l*{4}{c}}', r'\toprule', r'\rowcolor{headbg} Method & Best & ETFs & Mean (\%) & Max (\%) \\', r'\midrule']
for k, name in METH:
    s = stats[k]
    pre = r'\rowcolor{oursbg} ' if k == 'isotropyadam_naive' else ''
    out.append(r'%s%s & %d & %d/%d & %.2f & %.2f \\' % (pre, name, s['best'], s['etf'], len(etf), s['mean'], s['mx']))
out += [r'\bottomrule', r'\end{tabular}', r'\vspace{-1em}', r'\end{table}']
open('out/design_table.tex', 'w').write('\n'.join(out) + '\n')
json.dump(stats, open('results/design_stats.json', 'w'), indent=1)
# appendix: full table
H = ['isotropyadam_naive', 'rsgd', 'radam', 'penalty', 'projadam', 'altadam', 'apm', 'oblique']
lines = []
for r in rows:
    best = min(r[m]['coh'] for m in H if r.get(m))
    cells = []
    for m in H:
        ex = 100 * (r[m]['coh'] - best) / best
        c = '%.1f' % ex if ex >= 0.05 else '0.0'
        if r[m]['coh'] <= best * (1 + TOL):
            c = r'\textbf{' + c + '}'
        cells.append(c)
    bk = best_known.get((r['d'], r['N']))
    lines.append(r'%d & %d & %.3f & %s & %.3f & %s \\' % (r['d'], r['N'], r['welch'], '%.3f' % bk if bk else '--', best,
                                                       ' & '.join(cells)))
open('out/design_rows.tex', 'w').write('\n'.join(lines) + '\n')
print(json.dumps(stats, indent=0))
