"""Figure 1 (main figure): one ScatterAdam update, drawn in the style of the method figures of the companion papers.

Top row: the update of one weight matrix F (balanced frame -> gradient -> tangent projection -> moments -> retraction).
Bottom row: the three mechanisms that the theory analyses (frame graph, per-column speed, angle between the two
constraints); each one feeds the step above it. Colour encodes the type of object: weights on the set (purple),
gradients (orange), tangent directions and updates (blue), optimizer state and geometry (green).

Writes assets/scatteradam_overview.png (2400 px wide).
"""
import os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, PathPatch
from matplotlib.path import Path

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.pad_inches': 0.0,
})

W, H = 1950, 786                      # canvas units, y grows downward (aspect of the old Figure 1)
FIGW = 6.75                           # inches: full ICML text width
# font sizes in points (the figure is printed at its own size)
TITLE, SUB, NAME, DIMS, EQ, NOTE, LABEL, OPS = 6.5, 4.8, 6.1, 4.6, 6.1, 4.9, 4.9, 8.2

FAM = {
    'frame': dict(edge='#7d4cc6', title='#5f2ca8', tint='#faf7fe', box='#f1e9fc', boxedge='#dccbf4',
                  cells=['#efe5fb', '#cdb3f1', '#9b6bdc']),
    'grad': dict(edge='#e5862b', title='#a94a0a', tint='#fffbf6', box='#fff1e1', boxedge='#f4d4ab',
                 cells=['#fde8cc', '#f8c27f', '#ef9a3c']),
    'tan': dict(edge='#2f76d2', title='#1a58ad', tint='#f6faff', box='#e8f1fd', boxedge='#c0d8f5',
                cells=['#d8e9fc', '#92bff1', '#3f8be2']),
    'state': dict(edge='#2f9a58', title='#1b733e', tint='#f5fbf7', box='#e7f5ec', boxedge='#bde2ca',
                  cells=['#dbf1e2', '#97d2aa', '#41a866']),
}
INK, MUTE, RED = '#16181c', '#5c636d', '#b3262f'
rng = np.random.default_rng(11)

fig = plt.figure(figsize=(FIGW, FIGW * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis('off')
fig.canvas.draw()
REND = fig.canvas.get_renderer()


def width(t):
    return t.get_window_extent(REND).transformed(ax.transData.inverted()).width


def rbox(x, y, w, h, fc, ec, lw=0.8, r=10, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw,
                                zorder=z))


def text(x, y, s, size=LABEL, color=INK, ha='center', va='center', weight='normal', z=6, maxw=None, **kw):
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)
    if maxw is not None:
        while width(t) > maxw and t.get_fontsize() > 3.5:
            t.set_fontsize(t.get_fontsize() - 0.1)
    return t


def panel(x, y, w, h, fam, title, sub=None):
    f = FAM[fam]
    rbox(x, y, w, h, 'white', f['edge'], lw=1.3, r=12, z=1)
    t = text(x + 13, y + 20, title, size=TITLE, color=f['title'], ha='left', weight='bold')
    if sub:
        x1 = x + 13 + width(t) + 7
        text(x1, y + 21, sub, size=SUB, color=f['title'], ha='left', maxw=x + w - 10 - x1)


def inner(x, y, w, h, fam):
    rbox(x, y, w, h, FAM[fam]['tint'], FAM[fam]['boxedge'], lw=0.6, r=8, z=2)


def eqbox(x, y, w, h, fam, lines, size=EQ):
    f = FAM[fam]
    rbox(x, y, w, h, f['box'], f['boxedge'], lw=0.7, r=8, z=2)
    n = len(lines)
    gap = h / (n + 0.25)
    y0 = y + h / 2 - gap * (n - 1) / 2
    for i, s in enumerate(lines):
        if isinstance(s, tuple):
            s, sz, col = s
        else:
            sz, col = size, INK
        text(x + w / 2, y0 + i * gap, s, size=sz, color=col, maxw=w - 14)


def tile(x, y, rows, cols, cell, fam, name=None, dims=None, colfade=None, diag=False, name_size=NAME):
    """matrix icon with top-left corner (x, y)"""
    pal = FAM[fam]['cells']
    for r in range(rows):
        for c in range(cols):
            k = (2 if r == c else 0) if diag else int(rng.integers(0, 3))
            col = pal[k]
            if colfade is not None:                       # fade columns toward white: rare classes
                rgb = np.array(mpl.colors.to_rgb(col))
                col = tuple(1 - colfade[c] * (1 - rgb))
            ax.add_patch(Rectangle((x + c * cell, y + r * cell), cell, cell, fc=col, ec='white', lw=0.5, zorder=3))
    ax.add_patch(Rectangle((x, y), cols * cell, rows * cell, fc='none', ec=FAM[fam]['edge'], lw=0.75, zorder=4))
    cx = x + cols * cell / 2
    if name:
        text(cx, y - 13, name, size=name_size)
    if dims:
        text(cx, y + rows * cell + 11, dims, size=DIMS, color=MUTE)
    return cols * cell, rows * cell


def arrow(pts, color, lw=1.6, head=(14, 12), z=5):
    pts = np.asarray(pts, dtype=float)
    tip = pts[-1].copy()
    d = tip - pts[-2]
    d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    L, B = head
    base = tip - L * d
    pts[-1] = tip - 0.6 * L * d
    ax.add_patch(Polygon([tip, base + B * nrm / 2, base - B * nrm / 2], closed=True, fc=color, ec='none', zorder=z + 1))
    ax.add_patch(PathPatch(Path(pts, [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1)), fill=False, ec=color, lw=lw,
                           zorder=z, capstyle='butt', joinstyle='round'))


def op(x, y, s, size=OPS):
    text(x, y, s, size=size)


def row(x0, x1, yc, items, gap=24):
    """lay out tiles and operators centred in [x0, x1] at vertical centre yc.
    items: ('tile', rows, cols, cell, fam, name, dims, kwargs) or ('op', symbol) or ('arrow', length, label)"""
    widths = []
    for it in items:
        if it[0] == 'tile':
            widths.append(it[2] * it[3])
        elif it[0] == 'op':
            widths.append(gap)
        else:
            widths.append(it[1])
    x = x0 + (x1 - x0 - sum(widths)) / 2
    for it, wd in zip(items, widths):
        if it[0] == 'tile':
            _, rows, cols, cell, fam, name, dims, kw = it
            tile(x, yc - rows * cell / 2, rows, cols, cell, fam, name=name, dims=dims, **kw)
        elif it[0] == 'op':
            op(x + wd / 2, yc, it[1])
        else:
            arrow([(x + 4, yc), (x + wd - 4, yc)], it[3], lw=1.0, head=(9, 8))
            if it[2]:
                text(x + wd / 2, yc + 13, it[2], size=4.4, color=MUTE)
        x += wd


# ------------------------------------------------------------------ layout
TOP, TH = 8, 404
BOT, BH = 462, 258
P = [(14, 330, 'frame'), (372, 286, 'grad'), (686, 452, 'tan'), (1166, 392, 'state'), (1586, 350, 'frame')]
IN_Y, IN_H = TOP + 36, 200
EQ_Y, EQ_H = TOP + 248, 142

# ---------------------------------------------------------------- 1: balanced frame
x, w, fam = P[0]
panel(x, TOP, w, TH, fam, 'Balanced frame', '(weights)')
inner(x + 10, IN_Y, w - 20, IN_H, fam)
row(x + 10, x + w - 10, TOP + 128, [
    ('tile', 4, 7, 14, 'frame', r'$F_t$', r'$d\times N$', {}), ('op', r'$\times$'),
    ('tile', 7, 4, 11, 'frame', r'$F_t^{\top}$', r'$N\times d$', {}), ('op', r'$=$'),
    ('tile', 4, 4, 14, 'frame', r'$\alpha I_d$', r'$d\times d$', dict(diag=True))])
text(x + w / 2, TOP + 214, r'column $f_i$: the vector of class $i$', size=LABEL, color=MUTE, maxw=w - 40)
eqbox(x + 18, EQ_Y, w - 36, EQ_H, fam,
      [r'$\|f_i\|=1,\quad i=1,\dots,N$', r'$F_tF_t^{\top}=\alpha I_d,\quad \alpha=N/d$',
       ('equal norms and isotropic scatter', NOTE, FAM[fam]['title'])])

# ---------------------------------------------------------------- 2: gradient
x, w, fam = P[1]
panel(x, TOP, w, TH, fam, 'Gradient', '(Euclidean)')
inner(x + 10, IN_Y, w - 20, IN_H, fam)
tile(x + w / 2 - 63, TOP + 92, 4, 7, 18, 'grad', name=r'$G_t$', dims=r'$d\times N$', colfade=np.linspace(1, 0.2, 7))
arrow([(x + w / 2 - 63, TOP + 196), (x + w / 2 + 63, TOP + 196)], MUTE, lw=0.8, head=(9, 8))
text(x + w / 2, TOP + 214, 'frequent  to  rare classes', size=LABEL, color=MUTE)
eqbox(x + 18, EQ_Y, w - 36, EQ_H, fam,
      [r'$G_t=\nabla\ell(F_t;\zeta_t)$', r'$\|G_te_i\|$ small for rare $i$',
       ('rare classes have small columns', NOTE, FAM[fam]['title'])])

# ---------------------------------------------------------------- 3: tangent projection
x, w, fam = P[2]
panel(x, TOP, w, TH, fam, 'Tangent projection', '(one linear solve)')
inner(x + 10, IN_Y, w - 20, IN_H, fam)
yc = TOP + 106
row(x + 10, x + w - 10, yc, [
    ('tile', 4, 7, 10, 'grad', r'$G_t$', r'$d\times N$', dict(colfade=np.linspace(1, 0.25, 7))), ('op', r'$-$'),
    ('tile', 4, 7, 10, 'frame', r'$F_t\,\mathrm{Diag}(\nu)$', r'$d\times N$', dict(name_size=5.6)), ('op', r'$-$'),
    ('tile', 4, 7, 10, 'frame', r'$S\,F_t$', r'$d\times N$', {}), ('op', r'$=$'),
    ('tile', 4, 7, 10, 'tan', r'$g_t$', r'$d\times N$', {})], gap=26)
# solver box under the two normal components
bx0, bx1 = x + 120, x + 300
rbox(bx0, TOP + 168, bx1 - bx0, 50, 'white', FAM['tan']['edge'], lw=0.9, r=8, z=3)
text((bx0 + bx1) / 2, TOP + 184, r'$L_F\,y=b$', size=6.3, color=FAM['tan']['title'])
text((bx0 + bx1) / 2, TOP + 205, r'one solve gives $(\nu,S)$', size=4.7, color=FAM['tan']['title'])
for xa in (x + 168, x + 264):
    arrow([(xa, TOP + 168), (xa, TOP + 142)], FAM['tan']['edge'], lw=0.9, head=(8, 7))
eqbox(x + 18, EQ_Y, w - 36, EQ_H, fam,
      [r'$g_t=\Pi_{F_t}(G_t)=G_t-F_t\,\mathrm{Diag}(\nu)-SF_t$', r'$L_F=\alpha I_N-G_F\circ G_F$',
       (r'condition number at most $\alpha/\gamma(F)$', NOTE, FAM[fam]['title'])])

# ---------------------------------------------------------------- 4: moments
x, w, fam = P[3]
panel(x, TOP, w, TH, fam, 'Moment per column', '(adaptive step)')
inner(x + 10, IN_Y, w - 20, IN_H, fam)
base = TOP + 186
vals = np.array([1.0, 0.78, 0.6, 0.46, 0.35, 0.27])
bw, bg = 11, 4
gw = 6 * bw + 5 * bg
gap = (w - 40 - 3 * gw) / 2
groups = [(vals, FAM['state']['cells'][2], r'$\|\hat m_te_i\|$'),
          (vals * 0.92, FAM['state']['cells'][1], r'$\sqrt{\hat v_{t,i}}$'),
          (np.full(6, 0.55), FAM['tan']['cells'][2], 'equal steps')]
for k, (hs, col, lab_) in enumerate(groups):
    xs = x + 20 + k * (gw + gap)
    for i, v in enumerate(hs):
        ax.add_patch(Rectangle((xs + i * (bw + bg), base - 100 * v), bw, 100 * v, fc=col, ec='none', zorder=3))
    ax.plot([xs - 3, xs + gw + 3], [base, base], color=MUTE, lw=0.5, zorder=3)
    text(xs + gw / 2, base + 13, lab_, size=LABEL, color=MUTE)
    if k < 2:
        op(xs + gw + gap / 2, base - 40, [r'$\div$', r'$=$'][k], size=8.5)
text(x + w / 2, TOP + 54, r'scale column $i$ of $\hat m_t$ by $1/(\sqrt{\hat v_{t,i}}+\epsilon)$', size=LABEL,
     color=MUTE)
eqbox(x + 18, EQ_Y, w - 36, EQ_H, fam,
      [r'$m_t=\beta_1\Pi_{F_t}(m_{t-1})+(1-\beta_1)\,g_t$',
       r'$v_{t,i}=\beta_2v_{t-1,i}+(1-\beta_2)\|g_{t,i}\|^2/d$',
       r'$u_t=\Pi_{F_t}\left(\hat m_t\,\mathrm{Diag}(\sqrt{\hat v_t}+\epsilon)^{-1}\right)$'], size=5.9)

# ---------------------------------------------------------------- 5: retraction
x, w, fam = P[4]
panel(x, TOP, w, TH, fam, 'Retraction', '(Tyler whitening)')
inner(x + 10, IN_Y, w - 20, IN_H, fam)
row(x + 10, x + w - 10, TOP + 112, [
    ('tile', 4, 4, 10, 'state', r'$Q^{1/2}$', r'$d\times d$', {}), ('op', r'$\times$'),
    ('tile', 4, 7, 10, 'tan', r'$F_t-\eta_tu_t$', r'$d\times N$', dict(name_size=5.6)),
    ('arrow', 104, 'normalize', FAM['frame']['edge']),
    ('tile', 4, 7, 10, 'frame', r'$F_{t+1}$', r'$d\times N$', {})], gap=24)
text(x + w / 2, TOP + 196, '3 to 5 Newton steps', size=5.6, color=FAM[fam]['title'], weight='bold')
text(x + w / 2, TOP + 216, r'$x_i$: columns of $F_t-\eta_tu_t$', size=LABEL, color=MUTE)
eqbox(x + 18, EQ_Y, w - 36, EQ_H, fam,
      [r'$F_{t+1}=\mathcal{T}(F_t-\eta_tu_t)\in\mathcal{M}$',
       r'$Q=\alpha\,\left(\sum_i x_ix_i^{\top}/x_i^{\top}Qx_i\right)^{-1}$',
       ("Tyler's M-estimator of scatter", NOTE, FAM[fam]['title'])])

# ---------------------------------------------------------------- arrows between top panels
for (x0, w0, _), (x1, _, _) in zip(P[:-1], P[1:]):
    arrow([(x0 + w0 + 2, TOP + 136), (x1 - 2, TOP + 136)], FAM['tan']['edge'], lw=2.0, head=(15, 13))

# ---------------------------------------------------------------- bottom row
B = [(14, 610), (652, 640), (1320, 616)]
GT = FAM['state']['title']

# B1: frame graph and frame gap
x, w = B[0]
panel(x, BOT, w, BH, 'state', 'Frame graph and frame gap', '(geometry of the set)')
inner(x + 10, BOT + 36, w - 20, BH - 46, 'state')


def graph(cx, cy, R, split=False):
    if split:
        pts = np.array([[cx - 0.95 * R, cy - 0.75 * R], [cx - 1.35 * R, cy + 0.55 * R], [cx - 0.45 * R, cy + 0.55 * R],
                        [cx + 0.95 * R, cy - 0.75 * R], [cx + 1.35 * R, cy + 0.55 * R], [cx + 0.45 * R, cy + 0.55 * R]])
        edges = [(i, j, 1.0) for g in ([0, 1, 2], [3, 4, 5]) for i in g for j in g if i < j]
    else:
        ang = np.pi / 2 + 2 * np.pi * np.arange(6) / 6
        pts = np.c_[cx + R * np.cos(ang), cy - R * np.sin(ang)]
        edges = [(i, j, 0.2 + 0.8 * rng.random()) for i in range(6) for j in range(i + 1, 6)]
    for i, j, wgt in edges:
        ax.plot(*zip(pts[i], pts[j]), color=FAM['frame']['cells'][2], lw=0.4 + 2.0 * wgt, alpha=0.8,
                solid_capstyle='round', zorder=3)
    for p in pts:
        ax.add_patch(Circle(p, 8.5, fc=FAM['frame']['edge'], ec='white', lw=0.8, zorder=4))


graph(x + 120, BOT + 116, 44)
text(x + 120, BOT + 186, r'connected: $\gamma(F)>0$', size=5.0, color=GT, weight='bold')
text(x + 120, BOT + 206, r'smooth point of $\mathcal{M}$', size=LABEL, color=MUTE)
graph(x + 290, BOT + 116, 40, split=True)
text(x + 290, BOT + 186, r'split: $\gamma(F)=0$', size=5.0, color=RED, weight='bold')
text(x + 290, BOT + 206, 'singular point', size=LABEL, color=MUTE)
eqbox(x + 370, BOT + 50, 222, 192, 'state',
      [r'$w_{ij}=\langle f_i,f_j\rangle^2$', r'$L_F=\alpha I_N-G_F\circ G_F$', r'$\gamma(F)=\lambda_2(L_F)$',
       ('sets every constant of the theory', NOTE, GT)])

# B2: rare classes keep their speed
x, w = B[1]
panel(x, BOT, w, BH, 'state', 'Rare classes keep their speed', '(one moment per column)')
inner(x + 10, BOT + 36, w - 20, BH - 46, 'state')
base = BOT + 186
heights = np.array([1.0, 0.8, 0.62, 0.48, 0.37, 0.29, 0.22, 0.17, 0.13])
for k, (x0, hs, title_, col) in enumerate([(x + 50, heights, 'one scalar moment', '#a9c8ee'),
                                           (x + 262, np.full(9, 0.6), 'one per column',
                                            FAM['tan']['cells'][2])]):
    for i, hgt in enumerate(hs):
        ax.add_patch(Rectangle((x0 + i * 17, base - 108 * hgt), 12, 108 * hgt, fc=col, ec='none', zorder=3))
    ax.plot([x0 - 4, x0 + 9 * 17], [base, base], color=MUTE, lw=0.5, zorder=3)
    text(x0 + 74, BOT + 58, title_, size=5.2, color=INK if k == 0 else FAM['tan']['title'],
         weight='bold' if k else 'normal')
    text(x0 + 74, base + 14, r'frequent $\rightarrow$ rare', size=LABEL, color=MUTE)
text(x + 30, base - 54, 'step length', size=4.6, color=MUTE, rotation=90)
eqbox(x + 446, BOT + 50, 182, 192, 'state',
      [r'$\sum_{k\in J}\|u_k\|^2$', r'$\geq d\,\|\Pi_F^{(J)}(AE_J)\|_F^2$',
       ('a group of rare classes', NOTE, GT), ('keeps its speed', NOTE, GT)])

# B3: angle between the two constraints
x, w = B[2]
panel(x, BOT, w, BH, 'state', 'Angle between the two constraints', '(why Newton steps)')
inner(x + 10, BOT + 36, w - 20, BH - 46, 'state')
O = np.array([x + 372, BOT + 196])                               # F_{t+1}
th = np.deg2rad(16)
u = np.array([-np.cos(th), -np.sin(th)])
ax.plot([O[0], O[0] - 336], [O[1], O[1]], color=FAM['tan']['edge'], lw=1.6, zorder=3)
ax.plot(*zip(O, O + 336 * u), color=FAM['grad']['edge'], lw=1.6, zorder=3)
text(O[0] - 330, O[1] + 15, r'tight: $FF^{\top}=\alpha I_d$', size=LABEL, color=FAM['tan']['title'], ha='left')
lu = O + 336 * u
pl = O + 296 * u + 12 * np.array([-u[1], u[0]])
text(pl[0], pl[1], 'unit norms', size=LABEL, color=FAM['grad']['title'], rotation=-np.rad2deg(th),
     rotation_mode='anchor')
p = O + 228 * u
zz = [p]
for k in range(8):
    q = np.array([p[0], O[1]]) if k % 2 == 0 else O + np.dot(p - O, u) * u
    zz.append(q)
    p = q
zz = np.array(zz)
ax.plot(zz[:, 0], zz[:, 1], color=MUTE, lw=0.55, ls=(0, (2.2, 1.6)), zorder=3)
a = np.linspace(np.pi, np.pi + th, 24)
ax.plot(O[0] + 96 * np.cos(a), O[1] + 96 * np.sin(a), color=INK, lw=0.6, zorder=4)
text(O[0] - 116, O[1] - 13, r'$\theta_F$', size=5.8)
S = np.array([x + 70, BOT + 66])
verts = [S + np.array([4, 6]), S + np.array([170, 40]), O + np.array([-60, -90]), O + np.array([-2, -10])]
ax.add_patch(PathPatch(Path(verts, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]), fill=False,
                       ec=FAM['frame']['edge'], lw=1.5, zorder=4))
arrow([O + np.array([-7, -26]), O + np.array([-1, -9])], FAM['frame']['edge'], lw=1.5, head=(12, 10))
ax.add_patch(Circle(S, 6.5, fc='white', ec=INK, lw=0.8, zorder=5))
text(S[0] - 8, S[1] - 16, r'$F_t-\eta_tu_t$', size=5.4, ha='left')
ax.add_patch(Circle(O, 7.5, fc=FAM['frame']['edge'], ec='white', lw=0.8, zorder=6))
text(O[0] - 6, O[1] + 17, r'$F_{t+1}$', size=5.6, color=FAM['frame']['title'], ha='left')
text(O[0] - 20, BOT + 70, 'Newton steps', size=5.0, color=FAM['frame']['title'], weight='bold', ha='right')
eqbox(x + 418, BOT + 50, 184, 192, 'state',
      [r'$\sin^2\theta_F=\gamma(F)/\alpha$', ('alternating projections', NOTE, MUTE),
       (r'need about $\alpha/\gamma(F)$ rounds', NOTE, MUTE), ('Newton: 3 to 5 steps', NOTE, GT)])

# ---------------------------------------------------------------- branch arrows (bottom row feeds top row)
G = FAM['state']['edge']
ys = (TOP + TH + BOT) / 2 + 6
xa0, xa1 = B[0][0] + 540, P[2][0] + 64
arrow([(xa0, BOT), (xa0, ys), (xa1, ys), (xa1, TOP + TH + 2)], G, lw=1.5, head=(12, 11))
text((xa0 + xa1) / 2, ys - 12, r'conditions the solve', size=4.7, color=GT)
xb = P[3][0] + 196
arrow([(xb, BOT), (xb, TOP + TH + 2)], G, lw=1.5, head=(12, 11))
text(xb + 10, (TOP + TH + BOT) / 2, 'equal speeds', size=4.7, color=GT, ha='left')
xc = P[4][0] + 175
arrow([(xc, BOT), (xc, TOP + TH + 2)], G, lw=1.5, head=(12, 11))
text(xc - 10, (TOP + TH + BOT) / 2, 'fast return to $\\mathcal{M}$', size=4.7, color=GT, ha='right')

# ---------------------------------------------------------------- next-iteration loop and legend
pc = FAM['frame']['edge']
yl = BOT + BH + 22
xr, xl = P[4][0] + P[4][1] + 7, 6
yin = TOP + 300
arrow([(P[4][0] + P[4][1], yin), (xr, yin), (xr, yl), (xl, yl), (xl, yin), (P[0][0] - 1, yin)], pc, lw=1.3,
      head=(11, 10))
lab = text(W / 2, yl, r'Next iteration:  $(F_t,\ m_{t-1},\ v_{t-1})\ \leftarrow\ (F_{t+1},\ m_t,\ v_t)$', size=5.8,
           color=FAM['frame']['title'])
lab.set_bbox(dict(fc='white', ec='none', pad=1.2))
ly = H - 11
items = [('frame', r'Weights on $\mathcal{M}$'), ('grad', 'Gradient'), ('tan', 'Tangent direction and update'),
         ('state', 'Optimizer state and geometry')]
parts, total = [], 0
for fam, s in items:
    t_ = text(0, ly, s, size=5.2, ha='left')
    parts.append((fam, t_, width(t_)))
    total += 26 + width(t_) + 44
total += 50 + 8 + 80
lx = W / 2 - total / 2
for fam, t_, wd in parts:
    ax.add_patch(Rectangle((lx, ly - 8), 17, 17, fc=FAM[fam]['cells'][1], ec=FAM[fam]['edge'], lw=0.7, zorder=3))
    t_.set_x(lx + 25)
    lx += 26 + wd + 44
arrow([(lx, ly), (lx + 42, ly)], FAM['tan']['edge'], lw=1.6, head=(11, 10))
text(lx + 50, ly, 'Update flow', size=5.2, ha='left')

fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scatteradam_overview.png'), dpi=2400 / FIGW)
print('saved')
