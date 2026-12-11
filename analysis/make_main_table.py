"""Table 2 (main text): the five optimizers that keep a head on the set, on four tasks.
Reads data/speed_summary.json (written by fig_speed.py) and the CIFAR-100-LT runs in data/raw/c100lt.
Writes ../sections_draft/main_table.tex."""
import json, glob
import numpy as np
S = json.load(open('results/speed_summary.json'))
# planted head whose rare classes drift: rare-class accuracy over the last 100 epochs, best step size
TAIL = {}
for f in glob.glob('results/raw/teacher_tail/*.json'):
    D = json.load(open(f)); a = D['args']
    if not D['log'] or D['log'][-1]['epoch'] != a['epochs']:
        continue
    v = 100 * np.mean([r['tail_acc'] for r in D['log'] if r['epoch'] >= a['epochs'] - 100])
    k = (a['drift'], a['method'])
    TAIL[k] = max(TAIL.get(k, -1), v)
LT = {'isotropyadam': 'r100_untf_isotropyadam_3e-3', 'radam': 'r100_untf_radam_3e-3', 'rsgd': 'r100_untf_rsgd_0.1',
      'penalty': 'r100_untf_penalty_3e-3', 'projadam': 'r100_untf_projadam'}
ROWS = [('isotropyadam', r'\our{} (ours)'), ('radam', 'Riemannian Adam'), ('rsgd', 'Riemannian SGD'),
        ('penalty', r'Adam with a penalty'), ('projadam', 'Projected Adam')]
val = {}
for m, _ in ROWS:
    p = S['planted'][m]
    lt = json.load(open('results/raw/c100lt/%s.json' % LT[m]))['log'][-1]
    g = S['glove'][m]
    val[m] = dict(e20=p['e20'], t90=p['t90'] if p['t90'] is not None else 10 ** 9, fin=p['final'],
                  d03=TAIL[(0.03, m)], d10=TAIL[(0.1, m)],
                  g20=g['test20'], gfin=g['test'], lta=100 * lt['acc'], ltf=100 * lt['few'],
                  feas=max(p['feas'], g['tight'], max(lt.get('feas', [0]))))
COLS = [('e20', 1, '%.1f'), ('t90', -1, '%d'), ('fin', 1, '%.1f'), ('d03', 1, '%.1f'), ('d10', 1, '%.1f'),
        ('g20', 1, '%.1f'), ('gfin', 1, '%.1f'), ('lta', 1, '%.1f'), ('ltf', 1, '%.1f')]


def shown(m, k, fmt):
    v = val[m][k]
    return 10 ** 9 if (k == 't90' and v >= 10 ** 9) else float(fmt % v)


def cell(m, k, sgn, fmt):
    v = val[m][k]
    best = max(sgn * shown(mm, k, fmt) for mm, _ in ROWS)
    s = r'$>$2000' if (k == 't90' and v >= 10 ** 9) else fmt % v
    return r'\textbf{%s}' % s if abs(sgn * shown(m, k, fmt) - best) < 1e-9 else s


lines = []
for m, name in ROWS:
    cells = [cell(m, k, sg, f) for k, sg, f in COLS]
    feas = r'\cmark' if val[m]['feas'] < 1e-5 else r'\xmark'
    row = (r'\rowcolor{oursbg} \textbf{%s}' % name if m == 'isotropyadam' else name) + ' & ' + ' & '.join(cells) + ' & ' + feas + r' \\'
    lines.append(row)


def gain(k, fmt):
    """change of IsotropyAdam against Riemannian Adam: a factor for the speed columns, a relative change otherwise;
    green when it is a gain of more than 3%, grey when the two are within 3%."""
    a, b = shown('isotropyadam', k, fmt), shown('radam', k, fmt)
    if k == 't90':
        f = b / a
        return r'\textcolor{checkgreen}{%.1f$\times$}' % f if f > 1.03 else r'\textcolor{gray}{%.1f$\times$}' % f
    r = 100 * (a - b) / b
    if r > 100:
        return r'\textcolor{checkgreen}{%.1f$\times$}' % (a / b)
    txt = ('%+.1f\\%%' % r).replace('-', '$-$') if abs(r) >= 0.05 else '0.0\\%'
    if r > 3:
        return r'\textcolor{checkgreen}{%s}' % txt
    if r < -3:
        return r'\textcolor{crossred}{%s}' % txt
    return r'\textcolor{gray}{%s}' % txt


gains = ' & '.join(gain(k, f) for k, _, f in COLS)
tex = r"""\begin{table*}[t]
\centering
\colortables
\caption{\textbf{Five optimizers on $\M$.} Planted head ($d=16$, $K=48$, $\rho=1000$): rare-class test accuracy (\%)
at epochs 20 and 2000, and epochs until it reaches 90\% of the best. Drifting rare classes: rare-class accuracy (\%) when
their inputs rotate by $\omega$ radians per epoch. Word embeddings: mean Spearman correlation ($\times100$) at epochs 20 and
2000. CIFAR-100-LT: test accuracy (\%) on all and few-shot classes. Last row: gain over Riemannian Adam (green: above 3\%).}
\label{tab:main}
\vspace{-0.6em}
\small
\setlength{\tabcolsep}{3.3pt}
\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{2.9cm}*{10}{>{\centering\arraybackslash}X}}
\toprule
\rowcolor{headbg} & \multicolumn{3}{c}{Planted head} & \multicolumn{2}{c}{Drifting rare classes} & \multicolumn{2}{c}{Word embeddings} & \multicolumn{2}{c}{CIFAR-100-LT} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
\rowcolor{headbg} Optimizer on $\M$ & ep.\,20 & to 90\%\,$\downarrow$ & ep.\,2000 & $\omega{=}0.03$ & $\omega{=}0.1$ & ep.\,20 & ep.\,2000 & all & few & on $\M$ \\
\midrule
""" + '\n'.join(lines) + r"""
\midrule
\rowcolor{oursbg} \textit{gain over R-Adam} & """ + gains + r""" & \\
\bottomrule
\end{tabularx}
\vspace{-0.9em}
\end{table*}
"""
open('out/main_table.tex', 'w').write(tex)
print(tex)
