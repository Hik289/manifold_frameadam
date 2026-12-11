#!/usr/bin/env python3
"""Figure 1: one iteration of POISE (TikZ, matched to the fonts of the paper).

Top row: the four stages of one step of Algorithm 1 on a frame with d = 3, N = 7. Every grid shows the
magnitudes of the entries of the computed matrix; the step is the first one (t = 1), so the bias-corrected
moments are m_hat = g and v_hat_i = ||g_i||^2 / d.
Bottom row: the frame graph and the spectrum of L_F of the same frame; the step length of every class for
POISE and for Riemannian Adam (beta1 = beta2 = 0) on a random frame with d = 8, N = 16 and an exponential
column profile; residuals of the Newton and the fixed-point iterations for Tyler's M-estimator at Z = F + X
(d = 16, N = 48, X tangent).
Writes assets/_build/poise_overview.tex and compiles it to assets/poise_overview.pdf and .png
(needs pdflatex with TikZ, and PyMuPDF for the PNG).
"""
import os
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------- geometry
def tyler(Z, iters=4000):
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


def sym_basis(d):
    out = []
    for i in range(d):
        for j in range(i, d):
            S = np.zeros((d, d))
            S[i, j] = S[j, i] = 1.0
            out.append(S)
    return out


def proj(F, Z):
    """Orthogonal projection onto T_F M (least squares on the normal space F Diag(R^N) + Sym_d F)."""
    d, N = F.shape
    B = []
    for i in range(N):
        X = np.zeros((d, N))
        X[:, i] = F[:, i]
        B.append(X.ravel())
    for S in sym_basis(d):
        B.append((S @ F).ravel())
    B = np.array(B).T
    c, *_ = np.linalg.lstsq(B, Z.ravel(), rcond=None)
    return (Z.ravel() - B @ c).reshape(d, N)


def tracefree(X):
    return X - np.trace(X) / X.shape[0] * np.eye(X.shape[0])


def solve_frame_op(H, R):
    """A_H(S) = R on trace-free symmetric matrices, through the frame Laplacian (as in the released code)."""
    d, N = H.shape
    a = N / d
    G = H.T @ H
    L = a * np.eye(N) - G * G
    lam = np.linalg.solve(L + np.ones((N, N)) / N, np.einsum('ij,ik,kj->j', H, R, H))
    return tracefree((R + (H * lam) @ H.T) / a)


def frames_of(Z, Q):
    w, V = np.linalg.eigh(Q)
    H = V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T @ Z
    return H / np.linalg.norm(H, axis=0), V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T


def residual(H):
    d, N = H.shape
    R = (N / d) * np.linalg.inv(H @ H.T) - np.eye(d)
    return np.linalg.norm((R + R.T) / 2)


def newton_residuals(Z, iters=6):
    d, N = Z.shape
    a, I, Q, out = N / d, np.eye(d), np.eye(d), []
    for _ in range(iters):
        H, P = frames_of(Z, Q)
        out.append(residual(H))
        R = a * np.linalg.inv(H @ H.T) - I
        E = solve_frame_op(H, a * tracefree((R + R.T) / 2))
        Q = P @ (I + E) @ P
        Q = (Q + Q.T) / 2
        Q *= d / np.trace(Q)
    return out


def fixed_point_residuals(Z, iters=13):
    d, N = Z.shape
    a, Q, out = N / d, np.eye(d), []
    for _ in range(iters):
        out.append(residual(frames_of(Z, Q)[0]))
        q = np.einsum('ij,ik,kj->j', Z, Q, Z)
        Q = a * np.linalg.inv((Z / q) @ Z.T)
        Q *= d / np.trace(Q)
    return out


# ---- top row and frame graph: one step at a frame with d = 3, N = 7 (t = 1: m_hat = g, v_hat_i = |g_i|^2/d)
rng = np.random.default_rng(3)
d, N = 3, 7
alpha = N / d
F = tyler(rng.standard_normal((d, N)))
E = rng.standard_normal((d, N))                  # stochastic Euclidean gradient
g = proj(F, E)                                   # tangent part
nrm = E - g                                      # normal part F Diag(nu) + S F
v = (g ** 2).sum(0) / d                          # one second moment per column
u = proj(F, g / np.sqrt(v))                      # epsilon = 0
Z = F - 0.35 * u
F1 = tyler(Z)                                    # Tyler retraction
Gm = F.T @ F
W = Gm ** 2
np.fill_diagonal(W, 0.0)
Lap = alpha * np.eye(N) - Gm * Gm
ev = np.linalg.eigvalsh(Lap)

# ---- step length of every class (d = 8, N = 16), one scalar second moment against one per column
d2, N2 = 8, 16
F2 = tyler(rng.standard_normal((d2, N2)))
r0 = np.exp(-np.linspace(0, np.log(6), N2))
Y = rng.standard_normal((d2, N2))
Y /= np.linalg.norm(Y, axis=0)
g2 = proj(F2, Y * r0)
r = np.linalg.norm(g2, axis=0)
order = np.argsort(-r)
g2, F2, r = g2[:, order], F2[:, order], r[order]
v2 = r ** 2 / d2
u_poise = np.linalg.norm(proj(F2, g2 / np.sqrt(v2)), axis=0)
u_scalar = np.linalg.norm(g2 / np.sqrt(v2.mean()), axis=0)

# ---- Newton and fixed-point residuals of Tyler's M-estimator at F + X (d = 16, N = 48)
rng3 = np.random.default_rng(1)
for _ in range(3):                               # the third frame of this stream, as in the probe runs
    F3 = tyler(rng3.standard_normal((16, 48)))
    X3 = proj(F3, rng3.standard_normal((16, 48)))
X3 *= 0.3 * np.sqrt(48) / np.linalg.norm(X3)
res_newton = newton_residuals(F3 + X3)
res_fixed = fixed_point_residuals(F3 + X3)
k_newton = next(k for k, s in enumerate(res_newton) if s < 1e-12)

# --------------------------------------------------------------------------------------------- TikZ
tex = []
P = tex.append


def f(x):
    return f'{x:.3f}'


P(r"""\documentclass[border=0.8pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc,decorations.pathreplacing}
\definecolor{ink}{HTML}{1F2937}
\definecolor{muted}{HTML}{5F6876}
\definecolor{cB}{HTML}{2F6FD0}
\definecolor{cO}{HTML}{E2832B}
\definecolor{cG}{HTML}{1F9A55}
\definecolor{cP}{HTML}{8150D6}
\definecolor{cN}{HTML}{8E98A9}
\definecolor{cours}{HTML}{0B8A3C}
\definecolor{cradam}{HTML}{2F6FD0}
\newcommand{\ttl}{\fontseries{bc}\fontsize{8.2}{9.4}\selectfont}
\newcommand{\sub}{\fontseries{c}\fontsize{6.7}{7.8}\selectfont}
\newcommand{\nte}{\fontseries{c}\fontsize{6.4}{7.4}\selectfont}
\newcommand{\tny}{\fontseries{c}\fontsize{5.6}{6.4}\selectfont}
\newcommand{\eqf}{\fontsize{6.8}{8.4}\selectfont}
\newcommand{\lbf}{\fontsize{6.9}{8.2}\selectfont}
\newcommand{\dmf}{\fontsize{5.6}{6.4}\selectfont}
\newcommand{\Diag}{\mathrm{Diag}}
\tikzset{
  flow/.style={-{Stealth[length=4.4pt,width=4.6pt]},line width=1.7pt,cB},
  inner/.style={-{Stealth[length=3.3pt,width=3.2pt]},line width=0.75pt},
  state/.style={-{Stealth[length=4pt,width=4pt]},line width=1.25pt,cG},
}
\thickmuskip=3mu plus 2mu\relax
\medmuskip=2.2mu plus 1mu minus 1mu\relax
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,line join=round]
""")


def panel(x0, y0, x1, y1, col, title, sub, inner, eq):
    """Colored panel with a title, a white area for the matrices and a tinted box for the equations."""
    P(rf"\draw[rounded corners=3.2pt,line width=0.8pt,draw={col},fill={col}!3] ({f(x0)},{f(y0)}) rectangle ({f(x1)},{f(y1)});")
    lab = rf"{{\ttl {title}}}" + (rf"\hspace{{0.32em}}{{\sub ({sub})}}" if sub else "")
    P(rf"\node[anchor=base west,inner sep=0,text={col}!78!black] at ({f(x0 + 0.15)},{f(y1 - 0.30)}) {{{lab}}};")
    ix0, iy0, ix1, iy1 = inner
    P(rf"\draw[rounded corners=2.2pt,line width=0.45pt,draw={col}!24,fill=white] ({f(ix0)},{f(iy0)}) rectangle ({f(ix1)},{f(iy1)});")
    ex0, ey0, ex1, ey1, body = eq
    P(rf"\draw[rounded corners=2.2pt,line width=0.45pt,draw={col}!30,fill={col}!7] ({f(ex0)},{f(ey0)}) rectangle ({f(ex1)},{f(ey1)});")
    P(rf"\node[align=center,inner sep=0,text=ink] at ({f((ex0 + ex1) / 2)},{f((ey0 + ey1) / 2)}) {{{body}}};")


def grid(cx, ytop, M, col, cell=0.14, lo=14, hi=86, vmax=None, top=None, ylab=None, bottom=None, ybot=None):
    """Heat grid of |M| (rows x columns), centered at cx with its top edge at ytop."""
    rows, cols = M.shape
    w, h = cols * cell, rows * cell
    x0, y1 = cx - w / 2, ytop
    y0 = y1 - h
    A = np.abs(M)
    vmax = A.max() if vmax is None else vmax
    P(rf"\begin{{scope}}\clip[rounded corners=0.7pt] ({f(x0)},{f(y0)}) rectangle ({f(x0 + w)},{f(y1)});")
    for i in range(rows):
        for j in range(cols):
            p = lo + (hi - lo) * min(A[i, j] / vmax, 1.0)
            P(rf"\fill[{col}!{p:.0f}] ({f(x0 + j * cell)},{f(y1 - (i + 1) * cell)}) rectangle ++({f(cell)},{f(cell)});")
    for j in range(1, cols):
        P(rf"\draw[white,line width=0.5pt] ({f(x0 + j * cell)},{f(y0)}) -- ++(0,{f(h)});")
    for i in range(1, rows):
        P(rf"\draw[white,line width=0.5pt] ({f(x0)},{f(y0 + i * cell)}) -- ++({f(w)},0);")
    P(r"\end{scope}")
    P(rf"\draw[{col}!72!black,line width=0.42pt,rounded corners=0.7pt] ({f(x0)},{f(y0)}) rectangle ({f(x0 + w)},{f(y1)});")
    if top is not None:
        P(rf"\node[anchor=base,inner sep=0,text=ink] at ({f(cx)},{f(ylab)}) {{{top}}};")
    if bottom is not None:
        P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f(cx)},{f(ybot)}) {{{bottom}}};")
    return x0, y0, x0 + w, y1


def mathlbl(s):
    return rf"\lbf ${s}$"


def dims(s=r'd\times N'):
    return rf"\dmf ${s}$"


# ------------------------------------------------------------------------------------- layout (cm)
TY0, TY1 = 3.52, 6.36           # top row
BY0, BY1 = 0.74, 3.12           # bottom row
TOP = {1: (0.20, 3.22), 2: (3.54, 7.64), 3: (7.96, 12.52), 4: (12.84, 16.90)}
BOT = {1: (0.20, 5.85), 2: (6.19, 11.05), 3: (11.39, 16.90)}
GT, YL, YD = 5.50, 5.62, 4.83   # grid top, label baseline, dimension baseline (top row)
YMID = GT - 0.21                # vertical middle of a 3 x 7 grid


def top_inner(k):
    x0, x1 = TOP[k]
    return (x0 + 0.10, 4.54, x1 - 0.10, 5.98)


def top_eq(k, body):
    x0, x1 = TOP[k]
    return (x0 + 0.10, 3.62, x1 - 0.10, 4.44, body)


def bot_inner(k):
    x0, x1 = BOT[k]
    return (x0 + 0.10, 1.30, x1 - 0.10, 2.74)


def bot_eq(k, body):
    x0, x1 = BOT[k]
    return (x0 + 0.10, 0.84, x1 - 0.10, 1.22, body)


# ------------------------------------------------------------------------- (1) frame and gradient
panel(*TOP[1][:1], TY0, TOP[1][1], TY1, 'cB', 'Frame \\& gradient', 'at $F_t$', top_inner(1),
      top_eq(1, r"\eqf $\lVert f_i\rVert=1,\ \ F_tF_t^{\top}=\alpha I_d$\\[2.2pt]"
                r"{\nte\color{muted}one column $f_i\in\mathbb R^d$ per class}"))
grid(1.02, GT, F, 'cB', top=mathlbl('F_t'), ylab=YL, bottom=dims(), ybot=YD)
grid(2.40, GT, E, 'cO', top=mathlbl(r'\nabla\ell(F_t;\zeta_t)'), ylab=YL, bottom=dims(), ybot=YD)

# ------------------------------------------------------------------------- (2) tangent projection
panel(TOP[2][0], TY0, TOP[2][1], TY1, 'cO', 'Tangent projection', 'one solve', top_inner(2),
      top_eq(2, r"\eqf $g_t=\Pi_{F_t}\bigl(\nabla\ell(F_t;\zeta_t)\bigr)$\\[2.2pt]"
                r"\eqf $m_t=\beta_1\Pi_{F_t}(m_{t-1})+(1-\beta_1)\,g_t$"))
vm = np.abs(E).max()
c1, c2, c3 = 4.27, 5.59, 6.91
grid(c1, GT, E, 'cO', vmax=vm, top=mathlbl(r'\nabla\ell'), ylab=YL, bottom=dims(), ybot=YD)
grid(c2, GT, nrm, 'cN', vmax=vm, top=mathlbl(r'F_t\Diag(\nu)+SF_t'), ylab=YL,
     bottom=r"\tny normal part", ybot=YD)
grid(c3, GT, g, 'cB', vmax=vm, top=mathlbl('g_t'), ylab=YL, bottom=dims(), ybot=YD)
P(rf"\node[text=ink,inner sep=0] at ({f((c1 + c2) / 2)},{f(YMID)}) {{\lbf $-$}};")
P(rf"\node[text=ink,inner sep=0] at ({f((c2 + c3) / 2)},{f(YMID)}) {{\lbf $=$}};")

# ------------------------------------------------------------------------- (3) per-column second moment
panel(TOP[3][0], TY0, TOP[3][1], TY1, 'cB', 'Column-wise Adam', r'one $v_{t,i}$ per column', top_inner(3),
      top_eq(3, r"\eqf $v_{t,i}=\beta_2v_{t-1,i}+(1-\beta_2)\lVert g_{t,i}\rVert^2/d$\\[2.2pt]"
                r"\eqf $u_t=\Pi_{F_t}\bigl(\hat m_t\Diag(\sqrt{\hat v_t}+\epsilon)^{-1}\bigr)$"))
cm_, cu = 9.15, 11.79
grid(cm_, GT + 0.04, g, 'cB', top=mathlbl(r'\hat m_t'), ylab=YL + 0.04)
vx0, vy0, vx1, vy1 = grid(cm_, GT + 0.04 - 0.42 - 0.08, v[None, :], 'cG', lo=18, hi=80)
P(rf"\node[anchor=east,inner sep=0,text=ink] at ({f(vx0 - 0.07)},{f((vy0 + vy1) / 2 - 0.01)}) {{\lbf $\hat v_t$}};")
grid(cu, GT, u, 'cB', top=mathlbl('u_t'), ylab=YL, bottom=dims(), ybot=YD)
ax0, ax1 = cm_ + 0.49 + 0.16, cu - 0.49 - 0.16
P(rf"\draw[inner,cB] ({f(ax0)},{f(YMID)}) -- ({f(ax1)},{f(YMID)});")
P(rf"\node[anchor=base,inner sep=0,text=ink] at ({f((ax0 + ax1) / 2)},{f(YMID + 0.10)}) {{\lbf $\Pi_{{F_t}}$}};")
P(rf"\node[anchor=base,inner sep=0,text=muted,align=center] at ({f((ax0 + ax1) / 2)},{f(YMID - 0.25)}) {{\tny divide, project}};")

# ------------------------------------------------------------------------- (4) Tyler retraction
panel(TOP[4][0], TY0, TOP[4][1], TY1, 'cP', 'Tyler retraction', r'back to $\mathcal M$', top_inner(4),
      top_eq(4, r"\eqf $F_{t+1}=\mathcal T(F_t-\eta_tu_t)\in\mathcal M$\\[2.2pt]"
                r"\eqf $\mathcal T(Z)=Q^{1/2}Z$ {\nte with unit columns}"))
cz, cf = 13.62, 16.19
grid(cz, GT, Z, 'cB', lo=10, hi=70, top=mathlbl(r'F_t-\eta_tu_t'), ylab=YL, bottom=dims(), ybot=YD)
grid(cf, GT, F1, 'cP', top=mathlbl('F_{t+1}'), ylab=YL, bottom=dims(), ybot=YD)
ax0, ax1 = cz + 0.49 + 0.18, cf - 0.49 - 0.18
P(rf"\draw[inner,cP] ({f(ax0)},{f(YMID)}) -- ({f(ax1)},{f(YMID)});")
P(rf"\node[anchor=base,inner sep=0,text=ink] at ({f((ax0 + ax1) / 2)},{f(YMID + 0.10)}) {{\lbf $\mathcal T$}};")
P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f((ax0 + ax1) / 2)},{f(YMID - 0.25)}) {{\tny Newton steps}};")

# flow arrows between the stages
for k in (1, 2, 3):
    P(rf"\draw[flow] ({f(TOP[k][1] + 0.04)},{f(YMID)}) -- ({f(TOP[k + 1][0] - 0.03)},{f(YMID)});")

# ------------------------------------------------------------------------- (5) frame graph and gap
panel(BOT[1][0], BY0, BOT[1][1], BY1, 'cG', 'Frame graph \\& frame gap', 'geometry', bot_inner(1),
      bot_eq(1, r"\eqf $L_F=\alpha I_N-G_F\circ G_F,\qquad\gamma(F)=\lambda_2(L_F)$"))
gc, gr = (1.10, 2.06), 0.45
pos = [(gc[0] + gr * np.cos(np.deg2rad(90 + 360 * i / N)), gc[1] + gr * np.sin(np.deg2rad(90 + 360 * i / N)))
       for i in range(N)]
wmax = W.max()
for i in range(N):
    for j in range(i + 1, N):
        w = W[i, j] / wmax
        if w < 0.03:
            continue
        P(rf"\draw[cG,line width={0.25 + 1.6 * w:.2f}pt,opacity={0.25 + 0.7 * w:.2f}] ({f(pos[i][0])},{f(pos[i][1])}) -- ({f(pos[j][0])},{f(pos[j][1])});")
for (x, y) in pos:
    P(rf"\draw[cG!75!black,fill=white,line width=0.6pt] ({f(x)},{f(y)}) circle (1.9pt);")
P(rf"\node[anchor=west,inner sep=0,text=ink] at ({f(pos[0][0] + 0.09)},{f(pos[0][1])}) {{\lbf $f_i$}};")
P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f(gc[0])},{f(1.40)}) {{\tny weights $\langle f_i,f_j\rangle^2$}};")
grid(2.36, 2.47, Lap, 'cG', cell=0.12, lo=6, hi=82, top=mathlbl('L_F'), ylab=2.54, bottom=dims(r'N\times N'),
     ybot=1.42)
sx0, sx1, sy = 3.05, 5.55, 2.02
mapx = lambda lam: sx0 + (sx1 - sx0) * lam / alpha
P(rf"\draw[muted!60,line width=0.55pt] ({f(sx0)},{f(sy)}) -- ({f(sx1)},{f(sy)});")
for x in (sx0, sx1):
    P(rf"\draw[muted!60,line width=0.55pt] ({f(x)},{f(sy - 0.05)}) -- ({f(x)},{f(sy + 0.05)});")
for i, lam in enumerate(ev):
    col = 'ink' if i == 0 else ('cG' if i == 1 else 'cG!45')
    P(rf"\fill[{col}] ({f(mapx(max(lam, 0.0)))},{f(sy)}) circle (1.7pt);")
P(rf"\draw[cG!80!black,line width=0.6pt,decorate,decoration={{brace,amplitude=2.6pt,raise=3.2pt}}] ({f(mapx(0))},{f(sy)}) -- ({f(mapx(ev[1]))},{f(sy)});")
P(rf"\node[anchor=base,inner sep=0,text=cG!80!black] at ({f(mapx(ev[1] / 2))},{f(sy + 0.24)}) {{\lbf $\gamma(F)$}};")
P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f(sx0)},{f(sy - 0.25)}) {{\dmf $0$}};")
P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f(sx1)},{f(sy - 0.25)}) {{\dmf $\alpha$}};")
P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f((sx0 + sx1) / 2)},{f(1.40)}) {{\tny eigenvalues of $L_F$}};")

# ------------------------------------------------------------------------- (6) rare classes keep pace
panel(BOT[2][0], BY0, BOT[2][1], BY1, 'cG', 'Rare classes keep pace', 'step of each class', bot_inner(2),
      bot_eq(2, r"{\nte\color{cours!85!black}\textbf{4.3$\times$} the rare-class accuracy of R-Adam at epoch 20}"))
bx0, bx1, by, bh = 6.52, 10.76, 1.62, 0.70
pitch = (bx1 - bx0) / N2
bw = 0.36 * pitch
hmax = max(u_scalar.max(), u_poise.max())
for i in range(N2):
    xc = bx0 + pitch * (i + 0.5)
    for val, col, off in ((u_scalar[i], 'cradam', -0.5), (u_poise[i], 'cours', 0.5)):
        x = xc + off * (bw + 0.012)
        P(rf"\fill[{col}!80,rounded corners=0.3pt] ({f(x - bw / 2)},{f(by)}) rectangle ({f(x + bw / 2)},{f(by + bh * val / hmax)});")
P(rf"\draw[muted!70,line width=0.45pt] ({f(bx0 - 0.04)},{f(by)}) -- ({f(bx1 + 0.04)},{f(by)});")
P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f((bx0 + bx1) / 2)},{f(1.40)}) {{\tny classes:\ frequent $\longrightarrow$ rare}};")
P(rf"\node[anchor=base west,inner sep=0] at ({f(bx0 + 0.70)},{f(2.56)}) {{\tny\textcolor{{cradam}}{{\rule{{4.4pt}}{{4.4pt}}}}\,\textcolor{{ink}}{{Riemannian Adam (one $\bar v_t$)}}\hspace{{0.9em}}\textcolor{{cours}}{{\rule{{4.4pt}}{{4.4pt}}}}\,\textcolor{{ink}}{{POISE}}}};")

# ------------------------------------------------------------------------- (7) Newton steps
panel(BOT[3][0], BY0, BOT[3][1], BY1, 'cG', 'Newton steps for $\\mathcal T$', "Tyler's M-estimator", bot_inner(3),
      bot_eq(3, r"\eqf $Q=\alpha\bigl(\textstyle\sum_{i}z_iz_i^{\top}/z_i^{\top}Qz_i\bigr)^{-1}$\hspace{0.7em}{\nte columns $z_i$ of $Z$}"))
px0, px1, py0, py1 = 12.17, 14.62, 1.52, 2.58
kmax, lmin = 12, -16
mx = lambda k: px0 + (px1 - px0) * k / kmax
my = lambda s: py0 + (py1 - py0) * (np.log10(max(s, 1e-16)) - lmin) / (0 - lmin)
P(rf"\draw[muted!60,line width=0.45pt] ({f(px0)},{f(py1)}) -- ({f(px0)},{f(py0)}) -- ({f(px1)},{f(py0)});")
for e in (0, -6, -12):
    P(rf"\draw[muted!60,line width=0.45pt] ({f(px0 - 0.04)},{f(my(10.0 ** e))}) -- ({f(px0)},{f(my(10.0 ** e))});")
    P(rf"\node[anchor=east,inner sep=0,text=muted] at ({f(px0 - 0.06)},{f(my(10.0 ** e))}) {{\dmf $10^{{{e}}}$}};")
for k in (0, 4, 8):
    P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f(mx(k))},{f(1.36)}) {{\dmf ${k}$}};")
P(rf"\node[anchor=base,inner sep=0,text=muted] at ({f(mx(12))},{f(1.36)}) {{\dmf $k$}};")
P(rf"\draw[cN!80,densely dashed,line width=0.4pt] ({f(px0)},{f(my(1e-12))}) -- ({f(px1)},{f(my(1e-12))});")
fixed_pts = ' -- '.join(f'({f(mx(k))},{f(my(s))})' for k, s in enumerate(res_fixed[:kmax + 1]))
P(rf"\draw[cN,line width=0.9pt] {fixed_pts};")
newton = [s for s in res_newton[:k_newton + 1]]
newton_pts = ' -- '.join(f'({f(mx(k))},{f(my(s))})' for k, s in enumerate(newton))
P(rf"\draw[cP,line width=1.0pt] {newton_pts};")
for k, s in enumerate(newton):
    P(rf"\fill[cP] ({f(mx(k))},{f(my(s))}) circle (1.3pt);")
lx = 14.86
P(rf"\draw[cP,line width=1.0pt] ({f(lx)},2.50) -- ++(0.26,0);")
P(rf"\fill[cP] ({f(lx + 0.13)},2.50) circle (1.3pt);")
P(rf"\node[anchor=west,inner sep=0,text=ink] at ({f(lx + 0.33)},2.50) {{\nte Newton}};")
P(rf"\draw[cN,line width=0.9pt] ({f(lx)},2.24) -- ++(0.26,0);")
P(rf"\node[anchor=west,inner sep=0,text=ink] at ({f(lx + 0.33)},2.24) {{\nte fixed point}};")
P(rf"\node[anchor=west,inner sep=0,text=cP!85!black] at ({f(lx - 0.02)},1.78) {{\eqf $\varsigma_{{k+1}}\le\frac{{15\alpha}}{{\gamma}}\,\varsigma_k^2$}};")

# ------------------------------------------------------------------------- links between the rows
links = [(5.20, BY1, TY0, r"one solve with $L_{F_t}$"), (14.30, BY1, TY0, r"3--5 Newton steps")]
for x, y0, y1, lab in links:
    P(rf"\draw[state] ({f(x)},{f(y0 + 0.02)}) -- ({f(x)},{f(y1 - 0.03)});")
    P(rf"\node[anchor=west,inner sep=0,text=cG!80!black] at ({f(x + 0.10)},{f((y0 + y1) / 2)}) {{\nte {lab}}};")
x = 9.55
P(rf"\draw[state] ({f(x)},{f(TY0 - 0.02)}) -- ({f(x)},{f(BY1 + 0.03)});")
P(rf"\node[anchor=west,inner sep=0,text=cG!80!black] at ({f(x + 0.10)},{f((BY1 + TY0) / 2)}) {{\nte steps do not shrink with $\lVert g_{{t,i}}\rVert$}};")

# ------------------------------------------------------------------------- next iteration and legend
yl, xl, xr = 0.50, 0.06, 17.04
P(rf"\draw[cP,line width=1.1pt,-{{Stealth[length=4.4pt,width=4.4pt]}}] ({f(TOP[4][1] + 0.02)},{f(YMID)}) -- ({f(xr)},{f(YMID)}) -- ({f(xr)},{f(yl)}) -- ({f(xl)},{f(yl)}) -- ({f(xl)},{f(YMID)}) -- ({f(TOP[1][0] - 0.03)},{f(YMID)});")
P(rf"\node[fill=white,inner xsep=3pt,inner ysep=1pt,text=cP!85!black] at (8.55,{f(yl)}) {{\sub next iteration:\ \ \eqf $F_t\leftarrow F_{{t+1}}$}};")
legend = [('cB', 'frame and tangent directions'), ('cO', 'Euclidean gradient'), ('cN', 'normal part'),
          ('cG', 'second moments and frame graph'), ('cP', 'retracted frame')]
x = 1.10
items = []
for col, s in legend:
    items.append(rf"\textcolor{{{col}!70}}{{\rule{{6pt}}{{5pt}}}}\,{s}")
P(rf"\node[anchor=base,inner sep=0,text=ink] at (8.55,0.08) {{\nte " + r"\hspace{1.4em}".join(items) +
  r"\hspace{1.4em}\textcolor{cB}{$\boldsymbol\longrightarrow$}\,update\hspace{1.4em}\textcolor{cP}{$\boldsymbol\longrightarrow$}\,next iteration};")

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
import fitz  # PyMuPDF
fitz.open(os.path.join(HERE, 'poise_overview.pdf'))[0].get_pixmap(matrix=fitz.Matrix(4.5, 4.5)).save(
    os.path.join(HERE, 'poise_overview.png'))
print('wrote assets/poise_overview.pdf and assets/poise_overview.png')
