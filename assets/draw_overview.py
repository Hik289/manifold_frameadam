#!/usr/bin/env python3
"""Figure 1 of the README: overview of POISE (TikZ, in the fonts of the paper).

Writes assets/_build/poise_overview.tex and compiles it to assets/poise_overview.pdf and assets/poise_overview.png
(needs pdflatex with TikZ and pdftoppm).
Panels (c) and (d) use computed data: the frame graph and Laplacian spectrum of a random unit-norm tight
frame (d=3, N=7), and the per-class step lengths of POISE and of Riemannian Adam (beta1 = beta2 = 0) for a
tangent gradient with an exponential column profile on a random frame (d=8, N=16).
"""
import os
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(3)


def tyler(Z, iters=3000):
    """Radial isotropic position of Z by the fixed-point iteration (a point of M)."""
    d, N = Z.shape
    a = N / d
    Q = np.eye(d)
    for _ in range(iters):
        q = np.einsum('ij,ik,kj->j', Z, Q, Z)
        Q = a * np.linalg.inv((Z / q) @ Z.T)
        Q *= d / np.trace(Q)
    w, V = np.linalg.eigh(Q)
    H = V @ np.diag(np.sqrt(w)) @ V.T @ Z
    return H / np.linalg.norm(H, axis=0)


def proj(F, Z):
    """Orthogonal projection onto T_F M (least squares on the normal space {F Diag(nu) + S F})."""
    d, N = F.shape
    B = []
    for i in range(N):
        X = np.zeros((d, N)); X[:, i] = F[:, i]; B.append(X.ravel())
    for i in range(d):
        for j in range(i, d):
            S = np.zeros((d, d)); S[i, j] = S[j, i] = 1; B.append((S @ F).ravel())
    B = np.array(B).T
    c, *_ = np.linalg.lstsq(B, Z.ravel(), rcond=None)
    return (Z.ravel() - B @ c).reshape(d, N)


# ---- panel (c): frame graph and spectrum of a random frame in M (d = 3, N = 7)
d, N = 3, 7
F = tyler(rng.standard_normal((d, N)))
G = F.T @ F
Wg = G ** 2
np.fill_diagonal(Wg, 0.0)
ev = np.linalg.eigvalsh((N / d) * np.eye(N) - G * G)
alpha_c = N / d

# ---- panel (d): step lengths per class, POISE vs. one scalar second moment (d = 8, N = 16)
d2, N2 = 8, 16
F2 = tyler(rng.standard_normal((d2, N2)))
r0 = np.exp(-np.linspace(0, np.log(6), N2))
Y = rng.standard_normal((d2, N2)); Y /= np.linalg.norm(Y, axis=0)
g = proj(F2, Y * r0)
r = np.linalg.norm(g, axis=0)
order = np.argsort(-r)
g, F2, r = g[:, order], F2[:, order], r[order]
v = r ** 2 / d2                                  # one second moment per column (beta2 = 0)
u_poise = np.linalg.norm(proj(F2, g / np.sqrt(v)), axis=0)
u_scalar = np.linalg.norm(g / np.sqrt(v.mean()), axis=0)

# ------------------------------------------------------------------------------------------------- TikZ
def f(x):
    return f'{x:.3f}'


tex = []
P = tex.append
P(r"""\documentclass[border=0.5pt]{standalone}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc,decorations.pathreplacing,positioning}
\definecolor{ink}{HTML}{1F2937}
\definecolor{muted}{HTML}{6B7280}
\definecolor{faint}{HTML}{A9B4C2}
\definecolor{panel}{HTML}{F7F8FA}
\definecolor{rule}{HTML}{DADEE4}
\definecolor{ours}{HTML}{0B8A3C}
\definecolor{radam}{HTML}{2F6FD0}
\definecolor{grad}{HTML}{E0862A}
\definecolor{tang}{HTML}{2F6FD0}
\definecolor{retr}{HTML}{7B4FC9}
\definecolor{gap}{HTML}{7B4FC9}
\newcommand{\lbl}{\fontsize{6.9}{7.8}\selectfont}
\newcommand{\sml}{\fontsize{6.3}{7.1}\selectfont}
\newcommand{\ttl}{\fontsize{8.4}{9.6}\selectfont\bfseries}
\newcommand{\step}[2]{\tikz[baseline=-0.6ex]\node[circle,fill=#1,text=white,inner sep=0.2pt,minimum size=7.4pt,font=\fontsize{5.6}{5.6}\selectfont\bfseries]{#2};}
\tikzset{
  pnl/.style={rounded corners=3.2pt,fill=panel,draw=rule,line width=0.45pt},
  arr/.style={-{Stealth[length=4.2pt,width=3.3pt]},line width=0.95pt},
  thinarr/.style={-{Stealth[length=3.4pt,width=2.6pt]},line width=0.6pt},
  dot/.style={circle,inner sep=0pt,minimum size=3.6pt},
}
\thickmuskip=3.2mu plus 2mu\relax
\medmuskip=2.4mu plus 1mu minus 1mu\relax
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,line join=round]
""")

H = 4.70
boxes = {'a': (0.00, 3.62), 'b': (3.76, 8.98), 'c': (9.12, 13.30), 'd': (13.44, 17.14)}
titles = {'a': r'Balanced weights', 'b': r'One step of POISE on $\mathcal M$',
          'c': r'The frame gap $\gamma(F)$', 'd': r'Rare classes keep pace'}
for k, (x0, x1) in boxes.items():
    P(rf"\draw[pnl] ({f(x0)},0) rectangle ({f(x1)},{f(H)});")
    P(rf"\node[anchor=base west,inner sep=0,text=ink] at ({f(x0 + 0.17)},{f(H - 0.36)}) {{\ttl ({k})\hspace{{0.32em}}{titles[k]}}};")

# ---------------------------------------------------------------- (a) balanced weights
x0 = boxes['a'][0]
P(r"\begin{scope}[shift={(%s,0)}]" % f(x0))
R = 0.56
A, B = (0.92, 2.80), (2.70, 2.80)
for c in (A, B):
    P(rf"\draw[faint,line width=0.4pt,dash pattern=on 1.2pt off 1.2pt] ({f(c[0])},{f(c[1])}) circle ({f(R)});")
    P(rf"\fill[ink] ({f(c[0])},{f(c[1])}) circle (0.9pt);")
# long-tailed head: frequent classes long and spread, rare classes short and collapsed
left = [(18, 1.42, 'ink'), (148, 1.22, 'ink'), (252, 1.12, 'ink'),
        (318, 0.62, 'faint'), (331, 0.55, 'faint'), (343, 0.50, 'faint')]
for ang, ln, col in left:
    t = np.deg2rad(ang)
    P(rf"\draw[thinarr,{col},line width=0.75pt] ({f(A[0])},{f(A[1])}) -- ++({f(R * ln * np.cos(t))},{f(R * ln * np.sin(t))});")
# a unit-norm tight frame: two Mercedes-Benz frames, unit length, evenly spread
for kk in range(6):
    t = np.deg2rad(90 + 60 * kk)
    col = 'ink' if kk % 2 == 0 else 'faint'
    P(rf"\draw[thinarr,{col},line width=0.75pt] ({f(B[0])},{f(B[1])}) -- ++({f(R * np.cos(t))},{f(R * np.sin(t))});")
P(rf"\draw[thinarr,muted,line width=0.55pt] ({f(1.69)},{f(A[1])}) -- ({f(2.03)},{f(B[1])});")
P(rf"\node[text=muted,align=center,inner sep=0,font=\sml] at ({f(A[0])},{f(1.86)}) {{long-tailed\\[-0.8pt]head}};")
P(rf"\node[text=muted,align=center,inner sep=0,font=\sml] at ({f(B[0])},{f(1.86)}) {{unit-norm\\[-0.8pt]tight frame}};")
P(rf"\node[inner sep=0] at ({f(1.81)},{f(1.33)}) {{\sml\textcolor{{ink}}{{$\bullet$}}\,\textcolor{{muted}}{{frequent}}\quad\textcolor{{faint}}{{$\bullet$}}\,\textcolor{{muted}}{{rare classes}}}};")
P(r"""\node[draw=rule,fill=white,rounded corners=2.4pt,line width=0.45pt,inner sep=2.4pt,text width=3.24cm,align=center,font=\lbl] at (1.81,0.60)
 {$\lVert f_i\rVert=1,\ \ FF^{\top}=\alpha I_d$\\[0.8pt]
  {\sml\textcolor{muted}{unit norms $+$ isotropic position}}};""")
P(r"\end{scope}")

# ---------------------------------------------------------------- (b) one step on M
x0 = boxes['b'][0]
P(r"\begin{scope}[shift={(%s,0)}]" % f(x0))
xc, y0, kq = 2.30, 2.72, 0.200
yy = lambda x: y0 - kq * (x - xc) ** 2
xs = np.linspace(0.22, 5.02, 60)
curve = ' -- '.join(f'({f(x)},{f(yy(x))})' for x in xs)
band = ' -- '.join(f'({f(x)},{f(yy(x) - 0.34)})' for x in xs[::-1])
P(rf"\fill[top color=ours!13,bottom color=panel] {curve} -- {band} -- cycle;")
P(rf"\draw[ours!70!black,line width=1.25pt] {curve};")
P(rf"\node[text=ours!70!black,anchor=east,inner sep=0] at ({f(4.93)},{f(0.98)}) {{\lbl $\mathcal M=\mathcal O\cap\mathcal P$}};")
xF = 3.05
F0 = np.array([xF, yy(xF)])
sl = -2 * kq * (xF - xc)
tv = np.array([1.0, sl]); tv /= np.linalg.norm(tv)
nv = np.array([-tv[1], tv[0]])
L0, L1 = F0 - 2.15 * tv, F0 + 1.55 * tv
P(rf"\draw[tang!55,line width=0.6pt] ({f(L0[0])},{f(L0[1])}) -- ({f(L1[0])},{f(L1[1])});")
P(rf"\node[text=tang!80!black,anchor=south,inner sep=1pt] at ({f(L0[0] + 0.30)},{f(L0[1] + 0.02)}) {{\sml $T_{{F_t}}\mathcal M$}};")
gv = np.array([1.22, 1.08])
tip = F0 + gv
gt = (gv @ tv) * tv
foot = F0 + gt
P(rf"\draw[grad,densely dashed,line width=0.5pt] ({f(tip[0])},{f(tip[1])}) -- ({f(foot[0])},{f(foot[1])});")
q = 0.11
c1 = foot + q * nv; c2 = c1 - q * tv; c3 = foot - q * tv
P(rf"\draw[grad,line width=0.4pt] ({f(c1[0])},{f(c1[1])}) -- ({f(c2[0])},{f(c2[1])}) -- ({f(c3[0])},{f(c3[1])});")
P(rf"\draw[arr,grad] ({f(F0[0])},{f(F0[1])}) -- ({f(tip[0])},{f(tip[1])});")
P(rf"\node[text=grad!85!black,anchor=south] at ({f(tip[0])},{f(tip[1] + 0.02)}) {{\lbl $\nabla\ell(F_t;\zeta_t)$}};")
P(rf"\draw[arr,tang] ({f(F0[0])},{f(F0[1])}) -- ({f(foot[0])},{f(foot[1])});")
gl = foot - 0.36 * tv + 0.10 * nv
P(rf"\node[text=tang!85!black,anchor=south,inner sep=0.5pt] at ({f(gl[0])},{f(gl[1])}) {{\lbl $g_t$}};")
step = F0 - 1.62 * tv
P(rf"\draw[arr,ours] ({f(F0[0])},{f(F0[1])}) -- ({f(step[0])},{f(step[1])});")
P(rf"\node[text=ours!85!black,anchor=south] at ({f((F0[0] + step[0]) / 2 + 0.22)},{f((F0[1] + step[1]) / 2 + 0.06)}) {{\lbl $-\eta_tu_t$}};")
xN = step[0] - 0.02
FN = np.array([xN, yy(xN)])
P(rf"\draw[arr,retr,line width=0.85pt] ({f(step[0] - 0.06)},{f(step[1] - 0.04)}) to[out=200,in=125,looseness=1.25] ({f(FN[0] - 0.03)},{f(FN[1] + 0.06)});")
P(rf"\draw[white,fill=ink,line width=0.5pt] ({f(F0[0])},{f(F0[1])}) circle (1.6pt);")
P(rf"\draw[ours!85!black,fill=white,line width=0.7pt] ({f(step[0])},{f(step[1])}) circle (1.45pt);")
P(rf"\draw[white,fill=retr,line width=0.5pt] ({f(FN[0])},{f(FN[1])}) circle (1.6pt);")
P(rf"\node[text=ink,anchor=north] at ({f(F0[0] + 0.03)},{f(F0[1] - 0.10)}) {{\lbl $F_t$}};")
P(rf"\node[text=ink,anchor=north] at ({f(FN[0] + 0.05)},{f(FN[1] - 0.10)}) {{\lbl $F_{{t+1}}$}};")
# step markers on the drawing
m1 = foot + 0.30 * nv - 0.25 * tv
P(rf"\node at ({f((F0[0] + foot[0]) / 2 + 0.06)},{f((F0[1] + foot[1]) / 2 - 0.36)}) {{\step{{tang}}{{1}}}};")
P(rf"\node at ({f((F0[0] + step[0]) / 2 - 0.40)},{f((F0[1] + step[1]) / 2 + 0.20)}) {{\step{{ours}}{{2}}}};")
P(rf"\node at ({f(step[0] - 0.56)},{f((step[1] + FN[1]) / 2 + 0.02)}) {{\step{{retr}}{{3}}}};")
# legend of the three operations
leg = [('tang', '1', r'project:\ one solve with $L_{F_t}$'),
       ('ours', '2', r'rescale:\ one $v_{t,i}$ per column'),
       ('retr', '3', r"retract:\ Tyler, 3--5 Newton steps")]
for i, (col, n, s) in enumerate(leg):
    P(rf"\node[anchor=west,inner sep=0] at (0.22,{f(0.98 - 0.34 * i)}) {{\step{{{col}}}{{{n}}}\hspace{{0.35em}}\sml\textcolor{{ink}}{{{s}}}}};")
P(r"\end{scope}")

# ---------------------------------------------------------------- (c) the frame gap
x0 = boxes['c'][0]
P(r"\begin{scope}[shift={(%s,0)}]" % f(x0))
gc, gr = (0.82, 3.08), 0.58
pos = [(gc[0] + gr * np.cos(np.deg2rad(90 + 360 * i / N)), gc[1] + gr * np.sin(np.deg2rad(90 + 360 * i / N)))
       for i in range(N)]
wmax = Wg.max()
for i in range(N):
    for j in range(i + 1, N):
        w = Wg[i, j] / wmax
        if w < 0.03:
            continue
        P(rf"\draw[gap,line width={0.25 + 1.75 * w:.2f}pt,opacity={0.22 + 0.7 * w:.2f}] ({f(pos[i][0])},{f(pos[i][1])}) -- ({f(pos[j][0])},{f(pos[j][1])});")
for (x, y) in pos:
    P(rf"\draw[gap!80!black,fill=white,line width=0.6pt] ({f(x)},{f(y)}) circle (2.0pt);")
P(rf"\node[text=gap!80!black,anchor=south west,inner sep=1pt] at ({f(pos[0][0] + 0.06)},{f(pos[0][1] - 0.02)}) {{\sml $f_i$}};")
P(r"""\node[anchor=north west,inner sep=0,align=left,font=\sml,text=muted] at (1.56,3.79)
 {vertices: the columns $f_i$\\[1.4pt] weights: {\lbl\color{ink}$\langle f_i,f_j\rangle^2$}\\[4.2pt]
  Laplacian:\\[1.4pt] {\lbl\color{ink}$L_F=\alpha I_N-G_F\circ G_F$}};""")
# spectrum of L_F on [0, alpha]
sx0, sx1, sy = 0.38, 3.84, 1.86
mapx = lambda lam: sx0 + (sx1 - sx0) * lam / alpha_c
P(rf"\draw[muted!70,line width=0.5pt] ({f(sx0)},{f(sy)}) -- ({f(sx1)},{f(sy)});")
for i, lam in enumerate(ev):
    col = 'ink' if i == 0 else ('gap' if i == 1 else 'muted!80')
    P(rf"\fill[{col}] ({f(mapx(max(lam, 0)))},{f(sy)}) circle (1.55pt);")
P(rf"\draw[gap,line width=0.6pt,decorate,decoration={{brace,amplitude=2.6pt,raise=2.6pt}}] ({f(mapx(0))},{f(sy)}) -- ({f(mapx(ev[1]))},{f(sy)});")
P(rf"\node[text=gap!85!black,anchor=south] at ({f(mapx(ev[1] / 2))},{f(sy + 0.18)}) {{\lbl $\gamma(F)$}};")
P(rf"\node[text=muted,anchor=north] at ({f(mapx(0))},{f(sy - 0.07)}) {{\sml $0$}};")
P(rf"\node[text=muted,anchor=north] at ({f(mapx(alpha_c))},{f(sy - 0.07)}) {{\sml $\alpha$}};")
P(rf"\node[text=muted,anchor=north] at ({f((sx0 + sx1) / 2 + 0.30)},{f(sy - 0.07)}) {{\sml eigenvalues of $L_F$}};")
facts = [r'smooth point of $\mathcal M$ $\iff\gamma(F)>0$',
         r'projection:\ condition number $\le\alpha/\gamma(F)$',
         r'angle of $\mathcal O$ and $\mathcal P$:\ $\sin^2\theta_F=\gamma(F)/\alpha$']
for i, s in enumerate(facts):
    P(rf"\node[anchor=west,inner sep=0] at (0.20,{f(1.10 - 0.30 * i)}) {{\textcolor{{gap}}{{\small$\bullet$}}\hspace{{0.15em}}\fontsize{{6.1}}{{7}}\selectfont\textcolor{{ink}}{{{s}}}}};")
P(r"\end{scope}")

# ---------------------------------------------------------------- (d) rare classes keep pace
x0 = boxes['d'][0]
P(r"\begin{scope}[shift={(%s,0)}]" % f(x0))
bx0, bx1 = 0.34, 3.42
pitch = (bx1 - bx0) / N2
bw = 0.62 * pitch
hmax = max(u_scalar.max(), u_poise.max())
charts = [(2.70, u_scalar, 'radam', r'Riemannian Adam: one scalar $\bar v$'),
          (1.42, u_poise, 'ours', r'POISE: one $v_k$ per column')]
for base, vals, col, lab in charts:
    for i, val in enumerate(vals):
        x = bx0 + pitch * (i + 0.5)
        hgt = 0.70 * val / hmax
        shade = f'{col}!{int(100 - 45 * i / (N2 - 1))}'
        P(rf"\fill[{shade},rounded corners=0.35pt] ({f(x - bw / 2)},{f(base)}) rectangle ({f(x + bw / 2)},{f(base + hgt)});")
    P(rf"\draw[muted!80,line width=0.45pt] ({f(bx0 - 0.04)},{f(base)}) -- ({f(bx1 + 0.04)},{f(base)});")
    P(rf"\node[anchor=south west,inner sep=0] at ({f(bx0 - 0.02)},{f(base + 0.76)}) {{\sml\textcolor{{{col}!85!black}}{{{lab}}}}};")
P(rf"\node[anchor=north,text=muted] at ({f((bx0 + bx1) / 2)},{f(1.36)}) {{\sml classes:\ frequent $\longrightarrow$ rare}};")
P(rf"\node[anchor=base west,text=muted,inner sep=0] at ({f(bx0 - 0.02)},{f(3.98)}) {{\sml step length $\lVert u_k\rVert$ of each class}};")
P(r"""\node[draw=ours!45,fill=ours!7,rounded corners=2.4pt,line width=0.45pt,inner sep=2.4pt,text width=3.18cm,align=center,font=\sml,text=ours!80!black] at (1.88,0.52)
 {\textbf{4.3$\times$} the rare-class accuracy of\\[-0.3pt] Riemannian Adam after 20 epochs};""")
P(r"\end{scope}")

P(r"""\end{tikzpicture}
\end{document}
""")

build = os.path.join(HERE, '_build')
os.makedirs(build, exist_ok=True)
out_tex = os.path.join(build, 'poise_overview.tex')
open(out_tex, 'w').write('\n'.join(tex))
subprocess.run(['pdflatex', '-interaction=nonstopmode', '-output-directory', build, out_tex],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
pdf = os.path.join(build, 'poise_overview.pdf')
assert os.path.exists(pdf), 'TikZ build failed; see ' + build
os.replace(pdf, os.path.join(HERE, 'poise_overview.pdf'))
subprocess.run(['pdftoppm', '-r', '360', '-png', '-singlefile', os.path.join(HERE, 'poise_overview.pdf'),
                os.path.join(HERE, 'poise_overview')], check=False)
print('wrote assets/poise_overview.pdf and assets/poise_overview.png')
