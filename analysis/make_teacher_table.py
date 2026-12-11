"""Appendix tables of the imbalanced teacher (data/raw/teacher_sweep):
tab:teacher-full  final rare-class accuracy and epochs to 90% of the best final rare-class accuracy, for every
                  K, imbalance ratio and both step sizes;
tab:teacher-ablation  variants of IsotropyAdam at K=48 (step size 1e-2)."""
import json, glob


def tex_sci(x):
    """x in LaTeX scientific notation, one significant digit: 3e-01 -> $3\\cdot10^{-1}$."""
    m, e = ('%.0e' % x).split('e')
    e = int(e)
    return r'$10^{%d}$' % e if m == '1' else r'$%s\cdot10^{%d}$' % (m, e)


runs = {}
for f in glob.glob('results/raw/teacher_sweep/t_*.json'):
    D = json.load(open(f)); a = D['args']
    if not D['log'] or D['log'][-1]['epoch'] != a['epochs']:
        continue
    runs[(a['K'], int(a['imb']), a['method'], a['lr'])] = D['log']
MAIN = ['isotropyadam', 'radam', 'rsgd', 'penalty', 'projadam']
NAMES = {'isotropyadam': r'\our{}', 'radam': 'R-Adam', 'rsgd': 'R-SGD', 'penalty': 'Penalty', 'projadam': 'Proj.\\ Adam',
         'isotropyadam_w': r'\our{}, metric-consistent direction', 'radam_notransport': 'R-Adam without transport',
         'altadam': 'Adam with one projection round'}


def best_final(K, rho, lr):
    v = [L[-1]['tail_acc'] for (k, r, m, l), L in runs.items() if k == K and r == rho and l == lr and m in MAIN]
    return max(v) if v else None


def t90(L, b):
    return next((x['epoch'] for x in L if x['tail_acc'] >= 0.9 * b), None)


rows = []
for lr in [0.01, 0.001]:
    rows.append(r'\rowcolor{groupbg}\multicolumn{12}{l}{\textit{step size %s}}\\' % ('$10^{-2}$' if lr == 0.01 else '$10^{-3}$'))
    for K in [24, 48, 96]:
        for rho in [10, 100, 1000]:
            b = best_final(K, rho, lr)
            if b is None or any((K, rho, m, lr) not in runs for m in MAIN):
                continue
            fin = [100 * runs[(K, rho, m, lr)][-1]['tail_acc'] for m in MAIN]
            ts = [t90(runs[(K, rho, m, lr)], b) for m in MAIN]
            fin = [float('%.1f' % v) for v in fin]
            bf = max(fin); bt = min(t for t in ts if t is not None)
            cf = [r'\textbf{%.1f}' % v if abs(v - bf) < 1e-9 else '%.1f' % v for v in fin]
            ct = [(r'\textbf{%d}' % t if t == bt else '%d' % t) if t is not None else r'$>2000$' for t in ts]
            rows.append('%d & %d & %s & %s \\\\' % (K, rho, ' & '.join(cf), ' & '.join(ct)))
tab = [r'\begin{table}[!htbp]', r'\centering', r'\colortables',
       r'\caption{\textbf{Planted head, all settings} ($d=16$, 2000 epochs, same step size for all). Left: final '
       r'rare-class test accuracy (\%). Right: epochs to 90\% of the best final value ($>2000$: never). Bold: best in each '
       r'block.}',
       r'\label{tab:teacher-full}', r'\small', r'\setlength{\tabcolsep}{3.6pt}',
       r'\begin{tabular}{cc>{\columncolor{oursbg}}c*{4}{c}>{\columncolor{oursbg}}c*{4}{c}}', r'\toprule',
       r'\rowcolor{headbg} & & \multicolumn{5}{c}{final rare-class accuracy (\%)} & \multicolumn{5}{c}{epochs to 90\% of the best} \\',
       r'\rowcolor{headbg} $K$ & $\rho$ & ' + ' & '.join(NAMES[m] for m in MAIN) + ' & ' + ' & '.join(NAMES[m] for m in MAIN) + r' \\',
       r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
# ablation
ab = []
for rho in [100, 1000]:
    b = best_final(48, rho, 0.01)
    for m in ['isotropyadam', 'isotropyadam_w', 'radam', 'radam_notransport', 'altadam', 'projadam']:
        L = runs.get((48, rho, m, 0.01))
        if L is None or b is None:
            continue
        t = t90(L, b)
        feas = L[-1].get('feas')
        tight = feas[0] if isinstance(feas, list) else None
        pre = r'\rowcolor{oursbg} ' if m == 'isotropyadam' else ''
        ab.append(pre + '%d & %s & %.1f & %s & %s \\\\' % (rho, NAMES[m], 100 * L[-1]['tail_acc'], '%d' % t if t else r'$>2000$',
                                                             tex_sci(tight) if tight is not None and tight > 1e-5 else r'$<10^{-5}$'))
tab2 = [r'\begin{table}[!htbp]', r'\centering', r'\colortables',
        r'\caption{\textbf{Variants of \our{} on the planted head} ($K=48$, step size $10^{-2}$): final rare-class '
        r'accuracy (\%), epochs to 90\% of the best, and distance $\fnorm{FF^\top-\alpha I_d}$ from tightness.}',
        r'\label{tab:teacher-ablation}', r'\small', r'\setlength{\tabcolsep}{3.5pt}',
        r'\begin{tabular}{clccc}', r'\toprule',
        r'\rowcolor{headbg} $\rho$ & Method & rare acc. & epochs & tightness \\', r'\midrule'] + ab + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('out/appRes_teacher.tex', 'w').write(
    '\\subsection{Planted Head}\n\\label{app:res-teacher}\n\n'
    'Table~\\ref{tab:teacher-full} lists every setting of the planted head at both step sizes, and '
    'Table~\\ref{tab:teacher-ablation} compares variants of \\our{} at both imbalance ratios (\\Cref{tab:ablation} shows $\\rho=1000$ with the accuracy after 20 epochs).\n\n' + '\n'.join(tab) + '\n\n' + '\n'.join(tab2) + '\n')
print(len(rows), 'rows;', len(ab), 'ablation rows')

# main-text ablation (K = 48, rho = 1000, step size 1e-2): each row changes one part of IsotropyAdam
MAINAB = [('isotropyadam', r'\textbf{\our{} (ours)}'),
          None, ('radam', r'one scalar (R-Adam)'), ('projadam', r'per entry, retraction'),
          ('altadam', r'per entry, one round'),
          None, ('radam_notransport', r'scalar, no transport'),
          ('isotropyadam_w', r'weighted projection')]
GROUPS = [r'Second moment', r'Transport and projection']
b = best_final(48, 1000, 0.01)
vals = {}
for item in MAINAB:
    if item is None:
        continue
    m = item[0]
    L = runs[(48, 1000, m, 0.01)]
    e20 = next(x for x in L if x['epoch'] == 20)
    feas = L[-1].get('feas'); tight = feas[0] if isinstance(feas, list) else 0.0
    vals[m] = dict(e20=float('%.1f' % (100 * e20['tail_acc'])), t=t90(L, b), fin=float('%.1f' % (100 * L[-1]['tail_acc'])),
                   on=tight < 1e-5)
be20 = max(v['e20'] for v in vals.values()); bfin = max(v['fin'] for v in vals.values())
bt = min(v['t'] for v in vals.values() if v['t'] is not None)
lines, g = [], 0
for item in MAINAB:
    if item is None:
        lines.append(r'\rowcolor{groupbg}\multicolumn{5}{@{}l}{\textit{%s}} \\' % GROUPS[g]); g += 1
        continue
    m, name = item; v = vals[m]
    bold = lambda s, c: r'\textbf{%s}' % s if c else s
    cells = [bold('%.1f' % v['e20'], v['e20'] == be20),
             bold('%d' % v['t'], v['t'] == bt) if v['t'] is not None else r'$>$2000',
             bold('%.1f' % v['fin'], v['fin'] == bfin), r'\cmark' if v['on'] else r'\xmark']
    pre = r'\rowcolor{oursbg} ' if m == 'isotropyadam' else r'\quad '
    lines.append(pre + name + ' & ' + ' & '.join(cells) + r' \\')
tab3 = [r'\begin{table}[t]', r'\centering', r'\colortables',
        r'\caption{\textbf{Ablation.} Planted head of \Cref{tab:main}; each row below the first changes one part of \our{}. '
        r'One round: one round of alternating projections instead of the retraction. Weighted: projection in the metric of $\hat v_t$.}',
        r'\label{tab:ablation}', r'\vspace{-0.6em}', r'\small', r'\setlength{\tabcolsep}{2.6pt}',
        r'\begin{tabularx}{\columnwidth}{@{}>{\raggedright\arraybackslash}Xcccc@{}}', r'\toprule',
        r'\rowcolor{headbg} Variant & ep.\,20 & to 90\%\,$\downarrow$ & ep.\,2000 & on $\M$ \\',
        r'\midrule'] + lines + [r'\bottomrule', r'\end{tabularx}', r'\vspace{-1.2em}', r'\end{table}']
open('out/ablation_table.tex', 'w').write('\n'.join(tab3) + '\n')
print('\n'.join(lines))
