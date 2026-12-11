"""Table 2 (main text): the five optimizers that keep a head on the set, on the planted head and on word embeddings.
Reads results/speed_summary.json (written by fig_speed.py). Writes out/main_table.tex."""
import json
S = json.load(open('results/speed_summary.json'))
ROWS = [('poise', r'\our{} (ours)'), ('radam', 'Riemannian Adam'), ('rsgd', 'Riemannian SGD'),
        ('penalty', r'Adam with a penalty'), ('projadam', 'Projected Adam')]
val = {}
for m, _ in ROWS:
    p, g = S['planted'][m], S['glove'][m]
    val[m] = dict(e20=p['e20'], fin=p['final'], g20=g['test20'], gfin=g['test'])
COLS = ['e20', 'fin', 'g20', 'gfin']


def cell(m, k):
    best = max(float('%.1f' % val[mm][k]) for mm, _ in ROWS)
    s = '%.1f' % val[m][k]
    return r'\textbf{%s}' % s if abs(float(s) - best) < 1e-9 else s


lines = []
for m, name in ROWS:
    row = (r'\rowcolor{oursbg} \textbf{%s}' % name if m == 'poise' else name) + ' & ' + ' & '.join(cell(m, k) for k in COLS) + r' \\'
    lines.append(row)
tex = r"""\begin{table}[t]
\centering
\colortables
\caption{\textbf{Five optimizers.} Planted head ($d=16$, $N=48$, $\rho=1000$): rare-class test accuracy (\%). Word
embeddings: mean Spearman correlation (\%) on six word-similarity sets. Both after 20 and 2000 epochs. All
methods but the penalty keep $F$ on $\M$.}
\label{tab:main}
\vspace{-0.6em}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabularx}{\columnwidth}{@{}>{\raggedright\arraybackslash}Xcccc@{}}
\toprule
\rowcolor{headbg} & \multicolumn{2}{c}{Planted head} & \multicolumn{2}{c}{Word embeddings} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
\rowcolor{headbg} Optimizer & ep.\,20 & ep.\,2000 & ep.\,20 & ep.\,2000 \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabularx}
\vspace{-1.2em}
\end{table}
"""
open('out/main_table.tex', 'w').write(tex)
print(tex)
