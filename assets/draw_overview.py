"""Figure 1 (main figure): one IsotropyAdam update and the three facts of the theory that shape it.

Top row, the five steps of Algorithm 1: weights on the manifold, Euclidean gradient, tangent projection by one
linear solve (Theorem 3.2), one second moment per column, Tyler retraction by Newton steps (Theorem 3.4).
Bottom row, the theory behind three of the steps: the frame graph and its gap (Theorems 3.1, 3.2), the speed of
rare classes (Theorem 4.5), and the angle between the two constraint sets (Theorems 3.4, 4.1). Each green arrow
points to the step that the fact governs.
Colour encodes the type of object: weights on the set (purple), gradients (orange), tangent directions and
updates (blue), optimizer state and geometry (green).

All coordinates are in points (1/72 inch) with y pointing down, so every font size is the printed size.
Writes assets/isotropyadam_overview.png (2400 px wide).
Options: --preview writes a 300 dpi PNG to the path in FIG1_PREVIEW; --check lists overlapping labels.
"""
import os
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, PathPatch, Arc
from matplotlib.path import Path

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.pad_inches': 0.0,
    'axes.unicode_minus': False,
})

W, H = 486.0, 195.9                        # points: full ICML text width, height of the previous figure
SZ = dict(title=7.3, sub=5.5, badge=5.7, name=6.5, dims=5.1, op=8.4, eq=6.4, label=5.6, small=5.3, tag=5.4)

FAM = {   # edge: border and arrows; title: dark text; tint: card fill; strip: formula strip; cells: light->dark
    'frame': dict(edge='#7b4fc4', title='#4f2596', tint='#fbf9fe', strip='#f2ecfb', stripedge='#dccff2',
                  cells=['#ece3fa', '#c4a9ee', '#9065d6']),
    'grad': dict(edge='#df7f27', title='#9c470b', tint='#fffbf7', strip='#fff1e1', stripedge='#f2d4ad',
                 cells=['#fde8cf', '#f6bf80', '#eb9237']),
    'tan': dict(edge='#2d74cf', title='#174f99', tint='#f7fbff', strip='#e9f1fc', stripedge='#c5daf3',
                cells=['#dae9fb', '#92bef0', '#3b84dc']),
    'state': dict(edge='#2c9555', title='#17663a', tint='#f7fcf9', strip='#e7f5ec', stripedge='#c1e2cd',
                  cells=['#dbf0e2', '#96d0a9', '#3da362']),
}
INK, MUTE, FAINT = '#1b1d21', '#5c636d', '#99a0aa'

fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis('off')
fig.canvas.draw()
REND = fig.canvas.get_renderer()
MATS, CARDS, MINFONT = [], [], [99.0]


# ------------------------------------------------------------------------------------------------ helpers
def bbox(t):
    return t.get_window_extent(REND).transformed(ax.transData.inverted())


def width(t):
    return bbox(t).width


def text(x, y, s, size=SZ['label'], color=INK, ha='center', va='center', weight='normal', z=8, maxw=None, **kw):
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)
    if maxw is not None:
        while width(t) > maxw and t.get_fontsize() > 4.6:
            t.set_fontsize(t.get_fontsize() - 0.1)
    MINFONT[0] = min(MINFONT[0], t.get_fontsize())
    return t


def rbox(x, y, w, h, fc, ec, lw=0.6, r=3.0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw,
                                zorder=z))


def card(x, y, w, h, fam, title, sub=None, num=None, tag=None):
    f = FAM[fam]
    rbox(x, y, w, h, f['tint'], f['edge'], lw=0.75, r=3.4, z=1)
    CARDS.append((x, y, x + w, y + h))
    tx = x + 5.2
    if num is not None:
        ax.add_patch(Circle((x + 8.9, y + 9.0), 3.75, fc=f['edge'], ec='none', zorder=9))
        text(x + 8.9, y + 9.1, str(num), size=SZ['badge'], color='white', weight='bold', z=10)
        tx = x + 15.0
    text(tx, y + 9.0, title, size=SZ['title'], color=f['title'], ha='left', weight='bold')
    if sub:
        text(x + 5.2, y + 19.2, sub, size=SZ['sub'], color=MUTE, ha='left', maxw=w - 9)
    if tag:
        text(x + w - 5.2, y + 9.2, tag, size=SZ['tag'], color=MUTE, ha='right')


def strip(x, y, w, h, fam, lines, size=SZ['eq']):
    f = FAM[fam]
    rbox(x, y, w, h, f['strip'], f['stripedge'], lw=0.5, r=2.4, z=2)
    n = len(lines)
    gap = h / (n + 0.4)
    y0 = y + h / 2 - gap * (n - 1) / 2
    for i, s in enumerate(lines):
        text(x + w / 2, y0 + i * gap, s, size=size, maxw=w - 5)


def mat(x, y, P, cell, fam, fade=None, lw=0.5):
    """Matrix glyph with top-left corner (x, y); P holds shade indices 0, 1, 2 (light to dark) and
    fade[c] in (0, 1] lightens column c toward white (the columns of rare classes)."""
    pal = FAM[fam]['cells']
    rows, cols = P.shape
    for r in range(rows):
        for c in range(cols):
            col = np.array(mpl.colors.to_rgb(pal[int(P[r, c])]))
            if fade is not None:
                col = 1 - fade[c] * (1 - col)
            ax.add_patch(Rectangle((x + c * cell, y + r * cell), cell, cell, fc=col, ec='white', lw=0.3, zorder=4))
    ax.add_patch(Rectangle((x, y), cols * cell, rows * cell, fc='none', ec=FAM[fam]['edge'], lw=lw, zorder=5))
    MATS.append((x, y, x + cols * cell, y + rows * cell))
    return cols * cell, rows * cell


def path_arrow(pts, color, lw=1.0, head=(3.6, 3.0), r=3.0, z=6, headed=True, ls='-'):
    """Polyline through pts with rounded corners and an arrowhead at the last point."""
    pts = [np.asarray(p, float) for p in pts]
    tip = pts[-1]
    d = tip - pts[-2]
    d = d / np.linalg.norm(d)
    L, B = head
    verts, codes = [tuple(pts[0])], [Path.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        a = (p0 - p1) / np.linalg.norm(p0 - p1)
        b = (p2 - p1) / np.linalg.norm(p2 - p1)
        rr = min(r, np.linalg.norm(p0 - p1) / 2, np.linalg.norm(p2 - p1) / 2)
        verts += [tuple(p1 + rr * a), tuple(p1), tuple(p1 + rr * b)]
        codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    verts.append(tuple(tip - 0.55 * L * d if headed else tip))
    codes.append(Path.LINETO)
    ax.add_patch(PathPatch(Path(verts, codes), fill=False, ec=color, lw=lw, zorder=z, capstyle='butt',
                           joinstyle='round', ls=ls))
    if headed:
        nrm = np.array([-d[1], d[0]])
        base = tip - L * d
        ax.add_patch(Polygon([tip, base + B * nrm / 2, base - B * nrm / 2], closed=True, fc=color, ec='none',
                             zorder=z + 1))


def bezier_arrow(p0, c1, c2, p1, color, lw=1.0, head=(3.6, 3.0), z=6):
    p0, c1, c2, p1 = (np.asarray(p, float) for p in (p0, c1, c2, p1))
    d = (p1 - c2) / np.linalg.norm(p1 - c2)
    L, B = head
    end = p1 - 0.55 * L * d
    ax.add_patch(PathPatch(Path([p0, c1, c2, end], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                           fill=False, ec=color, lw=lw, zorder=z, capstyle='butt'))
    nrm = np.array([-d[1], d[0]])
    base = p1 - L * d
    ax.add_patch(Polygon([p1, base + B * nrm / 2, base - B * nrm / 2], closed=True, fc=color, ec='none', zorder=z + 1))


def lay(x0, x1, yc, items, gap=8.0, name_dy=2.6, dims_dy=4.2):
    """Centre a row of matrices, operators and arrows in [x0, x1] at height yc; names and sizes share one line.
    items: ('m', P, cell, fam, name, dims, kwargs) | ('o', symbol) | ('a', length, colour)."""
    wds = [it[1].shape[1] * it[2] if it[0] == 'm' else gap if it[0] == 'o' else it[1] for it in items]
    hmax = max(it[1].shape[0] * it[2] for it in items if it[0] == 'm')
    x = x0 + (x1 - x0 - sum(wds)) / 2
    out = []
    for it, w_ in zip(items, wds):
        if it[0] == 'm':
            _, P, cell, fam, name, dims, kw = it
            kw = dict(kw)
            nsize = kw.pop('name_size', SZ['name'])
            mat(x, yc - P.shape[0] * cell / 2, P, cell, fam, **kw)
            if name:
                text(x + w_ / 2, yc - hmax / 2 - name_dy, name, size=nsize, va='baseline')
            if dims:
                text(x + w_ / 2, yc + hmax / 2 + dims_dy, dims, size=SZ['dims'], color=MUTE)
        elif it[0] == 'o':
            text(x + w_ / 2, yc, it[1], size=SZ['op'])
        else:
            path_arrow([(x + 1.0, yc), (x + w_ - 1.0, yc)], it[2], lw=0.9, head=(3.4, 2.9))
        out.append((x, w_))
        x += w_
    return out, hmax


def frame_pattern(rows, cols, shift=0):
    base = np.array([[0, 1, 2, 1, 0, 2, 1], [2, 0, 1, 2, 1, 0, 2], [1, 2, 0, 1, 2, 1, 0], [0, 1, 2, 0, 1, 2, 1]])
    return np.roll(np.tile(base, (2, 2)), shift, axis=1)[:rows, :cols]


def diag_pattern(n):
    P = np.zeros((n, n), int)
    np.fill_diagonal(P, 2)
    return P


def spd_pattern(n):
    P = np.ones((n, n), int)
    np.fill_diagonal(P, 2)
    P[0, n - 1] = P[n - 1, 0] = 0
    return P


# ------------------------------------------------------------------------------------------------ layout
M, GAP = 5.5, 9.0                           # outer margin, gap between the top cards
TOP, TH = 2.2, 98.8                         # top cards
BOT, BH = 113.6, 62.8                       # bottom cards
YLOOP, YLEG = 182.7, H - 4.2                # next-iteration loop, legend
widths = [81.0, 64.0, 114.0, 94.0, 86.0]
P = []
x = M
for k, fam in enumerate(['frame', 'grad', 'tan', 'state', 'frame']):
    P.append((x, widths[k], fam))
    x += widths[k] + GAP
assert abs(x - GAP - (W - M)) < 1e-6
ILL = TOP + 47.0                            # vertical centre of the illustrations in the top cards
SY, SH = TOP + 72.3, 22.5                   # formula strips of the top cards
BG = 8.0
bw = [156.0, 147.0, 156.0]
B = [(M, bw[0]), (M + bw[0] + BG, bw[1]), (M + bw[0] + bw[1] + 2 * BG, bw[2])]
assert abs(B[2][0] + bw[2] - (W - M)) < 1e-6

# ------------------------------------------------------------------------ 1 weights on the manifold
x, w, fam = P[0]
card(x, TOP, w, TH, fam, r'Weights on $\mathcal{M}$', sub='unit columns, tight frame', num=1)
Fp = frame_pattern(4, 7)
lay(x + 2, x + w - 2, ILL, [
    ('m', Fp, 4.0, 'frame', r'$F_t$', r'$d\times N$', {}), ('o', r'$\times$'),
    ('m', Fp.T, 3.0, 'frame', r'$F_t^{\top}$', r'$N\times d$', {}), ('o', r'$=$'),
    ('m', diag_pattern(4), 4.0, 'frame', r'$\alpha I_d$', r'$d\times d$', {})], gap=7.6)
strip(x + 4, SY, w - 8, SH, fam, [r'$\Vert f_i\Vert =1,\ \ i=1,\dots,N$', r'$F_tF_t^{\top}=\alpha I_d,\ \ \alpha=N/d$'])

# ------------------------------------------------------------------------ 2 gradient
x, w, fam = P[1]
card(x, TOP, w, TH, fam, 'Gradient', sub='stochastic, Euclidean', num=2)
cw = 4.8
gx, gy = x + w / 2 - 3.5 * cw, ILL - 2 * cw - 3.0
mat(gx, gy, frame_pattern(4, 7, 2), cw, 'grad', fade=np.linspace(1.0, 0.2, 7))
text(x + w / 2, gy - 2.6, r'$Z_t$', size=SZ['name'], va='baseline')
ya = gy + 4 * cw + 3.4
path_arrow([(gx, ya), (gx + 7 * cw, ya)], FAINT, lw=0.6, head=(2.8, 2.4))
text(x + w / 2, ya + 4.7, r'classes: frequent $\rightarrow$ rare', size=SZ['small'], color=MUTE)
strip(x + 4, SY, w - 8, SH, fam, [r'$Z_t=\nabla\ell(F_t;\zeta_t)$', r'$\Vert z_{t,i}\Vert $ small for rare $i$'])

# ------------------------------------------------------------------------ 3 tangent projection
x, w, fam = P[2]
card(x, TOP, w, TH, fam, 'Tangent projection', sub='remove the normal part, one linear solve', num=3)
c3, yc3 = 2.8, ILL - 4.5
pos, h3 = lay(x + 2, x + w - 2, yc3, [
    ('m', frame_pattern(4, 7, 2), c3, 'grad', r'$Z_t$', None, dict(fade=np.linspace(1, 0.3, 7))), ('o', r'$-$'),
    ('m', frame_pattern(4, 7), c3, 'frame', r'$F_t\mathrm{Diag}(\nu)$', None, {}), ('o', r'$-$'),
    ('m', frame_pattern(4, 7, 1), c3, 'frame', r'$SF_t$', None, {}), ('o', r'$=$'),
    ('m', frame_pattern(4, 7, 3), c3, 'tan', r'$g_t$', None, {})], gap=8.4)
t = text(0, 0, r'one solve with $L_{F_t}$ gives $\nu$ and $S$', size=SZ['label'], color=FAM['tan']['title'], z=9)
sw = width(t) + 8.0
SOLVE_X = (pos[2][0] + pos[4][0] + pos[4][1]) / 2
sy = yc3 + h3 / 2 + 5.6
rbox(SOLVE_X - sw / 2, sy, sw, 11.0, 'white', FAM['tan']['edge'], lw=0.6, r=2.4, z=3)
t.set_position((SOLVE_X, sy + 5.6))
MATS.append((SOLVE_X - sw / 2, sy, SOLVE_X + sw / 2, sy + 11.0))
for k in (2, 4):
    xa = pos[k][0] + pos[k][1] / 2
    path_arrow([(xa, sy), (xa, yc3 + h3 / 2 + 0.9)], FAM['tan']['edge'], lw=0.6, head=(2.5, 2.2))
strip(x + 4, SY, w - 8, SH, fam, [r'$g_t=\Pi_{F_t}(Z_t)\in T_{F_t}\mathcal{M}$',
                                  r'condition number $\leq\alpha/\gamma(F_t)$'])

# ------------------------------------------------------------------------ 4 moment per column
x, w, fam = P[3]
card(x, TOP, w, TH, fam, 'Moment per column', sub='each column over its own RMS', num=4)
hs = np.array([1.0, 0.74, 0.56, 0.43, 0.33, 0.26])
bwid, bgap = 2.6, 1.0
gw = 6 * bwid + 5 * bgap
sep = (w - 14 - 3 * gw) / 2
base = ILL + 8.8
for k, (h_, col, lab) in enumerate([(hs, FAM['state']['cells'][2], r'$\Vert \hat m_{t,i}\Vert $'),
                                   (hs * 0.96, FAM['state']['cells'][1], r'$\sqrt{\hat v_{t,i}}$'),
                                   (np.full(6, 0.6), FAM['tan']['cells'][2], r'$\approx\!\sqrt{d}$')]):
    xs = x + 7 + k * (gw + sep)
    for i, v in enumerate(h_):
        ax.add_patch(Rectangle((xs + i * (bwid + bgap), base - 21.5 * v), bwid, 21.5 * v, fc=col, ec='none',
                               zorder=4))
    ax.plot([xs - 0.6, xs + gw + 0.6], [base, base], color=MUTE, lw=0.45, zorder=4)
    MATS.append((xs - 0.6, base - 21.5, xs + gw + 0.6, base))
    text(xs + gw / 2, base + 5.0, lab, size=SZ['label'])
    if k < 2:
        text(xs + gw + sep / 2, base - 9.0, [r'$\div$', r'$=$'][k], size=SZ['op'])
strip(x + 4, SY, w - 8, SH, fam, [r'$v_{t,i}=\beta_2v_{t-1,i}+(1-\beta_2)\Vert g_{t,i}\Vert ^2/d$',
                                  r'$u_t=\Pi_{F_t}(\hat m_t\,\mathrm{Diag}(\sqrt{\hat v_t}+\epsilon)^{-1})$'],
      size=6.2)

# ------------------------------------------------------------------------ 5 retraction
x, w, fam = P[4]
card(x, TOP, w, TH, fam, 'Retraction', sub="Tyler's map, 3–5 Newton steps", num=5)
c5 = 3.0
pos5, h5 = lay(x + 2, x + w - 2, ILL - 3.0, [
    ('m', spd_pattern(4), c5, 'state', r'$Q^{1/2}$', None, {}), ('o', r'$\times$'),
    ('m', frame_pattern(4, 7, 3), c5, 'tan', r'$F_t-\eta_tu_t$', None, dict(name_size=6.1)),
    ('a', 13.0, FAM['frame']['edge']),
    ('m', frame_pattern(4, 7, 5), c5, 'frame', r'$F_{t+1}$', None, {})], gap=7.6)
text(x + w / 2, ILL - 3.0 + h5 / 2 + 6.0, 'whiten, then unit columns', size=SZ['small'], color=MUTE)
strip(x + 4, SY, w - 8, SH, fam, [r'$F_{t+1}=\mathcal{T}(F_t-\eta_tu_t)\in\mathcal{M}$',
                                  r'$Q=\alpha\,(\Sigma_i\,x_ix_i^{\top}/x_i^{\top}Qx_i)^{-1}$'])

# flow arrows between the top cards
for (x0, w0, _), (x1, _, _) in zip(P[:-1], P[1:]):
    path_arrow([(x0 + w0 + 0.9, ILL), (x1 - 0.9, ILL)], FAM['tan']['edge'], lw=1.5, head=(4.4, 3.8))

# ------------------------------------------------------------------------------------------------ bottom row
GT = FAM['state']['title']

# ---------------------------------------------------------------- B1 frame graph and gap
x, w = B[0]
card(x, BOT, w, BH, 'state', 'Frame graph and its gap', tag='Thms. 3.1, 3.2')
rs = np.random.default_rng(4)               # 7 unit vectors in R^3 made tight by alternating projections
F = rs.standard_normal((3, 7))
for _ in range(500):
    U, s, Vt = np.linalg.svd(F, full_matrices=False)
    F = np.sqrt(7 / 3) * U @ Vt
    F /= np.linalg.norm(F, axis=0)
Wg = (F.T @ F) ** 2
np.fill_diagonal(Wg, 0)
ev = np.sort(np.linalg.eigvalsh(np.diag(Wg.sum(1)) - Wg))
cx, cy, R = x + 29.0, BOT + 35.5, 14.5
ang = np.pi / 2 + 2 * np.pi * np.arange(7) / 7
pts = np.c_[cx + R * np.cos(ang), cy - R * np.sin(ang)]
for i in range(7):
    for j in range(i + 1, 7):
        a = Wg[i, j] / Wg.max()
        ax.plot(*zip(pts[i], pts[j]), color=FAM['frame']['edge'], lw=0.25 + 1.8 * a, alpha=0.22 + 0.58 * a,
                solid_capstyle='round', zorder=3)
for p in pts:
    ax.add_patch(Circle(p, 2.4, fc=FAM['frame']['edge'], ec='white', lw=0.6, zorder=5))
MATS.append((cx - R - 2.4, cy - R - 2.4, cx + R + 2.4, cy + R + 2.4))
text(cx, BOT + 56.6, r'edge weights $\langle f_i,f_j\rangle^2$', size=SZ['small'], color=MUTE)
x0s, x1s, ys = x + 64.0, x + w - 9.0, BOT + 27.5
lam_max = 7 / 3
sx = lambda v: x0s + (x1s - x0s) * v / lam_max
ax.plot([x0s, x1s], [ys, ys], color=MUTE, lw=0.5, zorder=3)
for v, lab in [(0, r'$0$'), (lam_max, r'$\alpha$')]:
    ax.plot([sx(v), sx(v)], [ys - 1.5, ys + 1.5], color=MUTE, lw=0.5, zorder=3)
    text(sx(v), ys + 5.4, lab, size=SZ['label'], color=MUTE)
text((x0s + x1s) / 2, ys + 5.4, r'spectrum of $L_F$', size=SZ['small'], color=MUTE)
for k, v in enumerate(ev):
    col = FAM['state']['edge'] if k == 1 else (FAM['frame']['edge'] if k > 1 else INK)
    ax.add_patch(Circle((sx(max(v, 0)), ys), 1.7, fc=col, ec='white', lw=0.4, zorder=5))
yb_ = ys - 4.4
ax.plot([sx(0), sx(ev[1])], [yb_, yb_], color=FAM['state']['edge'], lw=1.0, zorder=4, solid_capstyle='butt')
for v in (0, ev[1]):
    ax.plot([sx(v), sx(v)], [yb_ - 1.2, yb_ + 1.2], color=FAM['state']['edge'], lw=0.8, zorder=4)
text((sx(0) + sx(ev[1])) / 2, yb_ - 4.4, r'gap $\gamma(F)$', size=SZ['label'], color=GT, weight='bold')
strip(x0s - 2, BOT + 38.6, x1s - x0s + 4, 19.6, 'state',
      [r'$\gamma(F)=\lambda_2(L_F),\ \ L_F=\alpha I_N-G_F\circ G_F$', r'$\gamma(F)>0\ \Leftrightarrow\ F$ is a smooth point'],
      size=5.9)

# ---------------------------------------------------------------- B2 rare classes keep their speed
x, w = B[1]
card(x, BOT, w, BH, 'state', 'Rare classes keep their speed', tag='Thm. 4.5')
heights = np.array([1.0, 0.78, 0.6, 0.46, 0.36, 0.28, 0.21, 0.16])
pitch, bwid2, Hb = 6.8, 4.6, 20.5
cwid = 7 * pitch + bwid2
sepc = 18.0
x0L = x + (w - 2 * cwid - sepc) / 2
basey = BOT + 46.0
for k, (x0, hv, ttl, col, tcol, lab, wgt) in enumerate([
        (x0L, heights, 'one scalar moment', '#b9c3d0', MUTE, r'step $\propto r_k$', 'normal'),
        (x0L + cwid + sepc, np.full(8, 0.62), 'one moment per column', FAM['tan']['cells'][2], FAM['tan']['title'],
         r'step free of $r_k$', 'bold')]):
    for i, hh in enumerate(hv):
        ax.add_patch(Rectangle((x0 + i * pitch, basey - Hb * hh), bwid2, Hb * hh, fc=col, ec='none', zorder=4))
    ax.plot([x0 - 1.5, x0 + cwid + 1.5], [basey, basey], color=MUTE, lw=0.45, zorder=4)
    MATS.append((x0 - 1.5, basey - Hb, x0 + cwid + 1.5, basey))
    text(x0 + cwid / 2, BOT + 19.6, ttl, size=SZ['label'], color=tcol, weight=wgt)
    text(x0 + cwid / 2, basey + 5.3, lab, size=SZ['small'], color=tcol)
text(x + w / 2, basey + 12.0, r'classes from frequent to rare, $r_k=\Vert g_{t,k}\Vert $', size=SZ['small'], color=FAINT)

# ---------------------------------------------------------------- B3 angle between the two constraints
x, w = B[2]
card(x, BOT, w, BH, 'state', 'Angle between the constraints', tag='Thms. 3.4, 4.1')
th = np.deg2rad(22.0)
O = np.array([x + 82.0, BOT + 49.0])        # the meeting point of the two sets: F_{t+1}
u = np.array([-np.cos(th), -np.sin(th)])    # direction of the unit-column set, up and to the left
nup = np.array([np.sin(th), -np.cos(th)])   # normal to it, away from the tight-frame line
GEO = '#3f8a5c'
LO = 70.0
ax.plot([O[0] - LO, O[0] + 6.0], [O[1], O[1]], color=GEO, lw=1.15, zorder=3, solid_capstyle='round')
ax.plot(*zip(O - 6.0 * u, O + LO * u), color=GEO, lw=1.15, zorder=3, solid_capstyle='round')
text(O[0] - LO + 0.5, O[1] + 5.6, r'tight: $FF^{\top}=\alpha I_d$', size=SZ['small'], color=GT, ha='left')
pO = O + 31.0 * u + 1.6 * nup
text(pO[0], pO[1], r'unit: $\Vert f_i\Vert=1$', size=SZ['small'], color=GT, ha='center', va='bottom',
     rotation=-np.rad2deg(th), rotation_mode='anchor')
S = O + 56.0 * u + 7.0 * nup                # F_t - eta_t u_t: off both sets
q, zz = S.copy(), [S.copy()]
for k in range(9):                          # alternating projections, onto O first
    q = O + np.dot(q - O, u) * u if k % 2 == 0 else np.array([q[0], O[1]])
    zz.append(q)
zz = np.array(zz)
ax.plot(zz[:, 0], zz[:, 1], color=FAINT, lw=0.6, ls=(0, (1.4, 1.1)), zorder=4)
for qq in zz[1:]:
    ax.add_patch(Circle(qq, 0.7, fc=FAINT, ec='none', zorder=4))
bezier_arrow(S, S + np.array([21.0, 0.0]), O + np.array([-5.0, -21.0]), O + np.array([-0.4, -2.6]),
             FAM['frame']['edge'], lw=1.15, head=(3.8, 3.1))
ax.add_patch(Circle(S, 1.9, fc='white', ec=FAM['tan']['edge'], lw=0.8, zorder=8))
text(S[0], S[1] - 5.4, r'$F_t-\eta_tu_t$', size=6.0)
ax.add_patch(Arc(O, 38, 38, theta1=180, theta2=180 + np.rad2deg(th), color=INK, lw=0.55, zorder=4))
pa = O + 25.0 * np.array([-np.cos(th / 2), -np.sin(th / 2)])
text(pa[0], pa[1] + 0.3, r'$\theta_F$', size=5.8)
ax.add_patch(Circle(O, 2.2, fc=FAM['frame']['edge'], ec='white', lw=0.6, zorder=9))
text(O[0], O[1] + 6.4, r'$F_{t+1}$', size=6.0, color=FAM['frame']['title'])
xr0, xr1 = x + 99.0, x + w - 5.0
strip(xr0, BOT + 17.0, xr1 - xr0, 13.5, 'state', [r'$\sin^2\theta_F=\gamma(F)/\alpha$'], size=6.4)
text(xr0, BOT + 36.4, r'steps back to $\mathcal{M}$', size=SZ['small'], color=MUTE, ha='left')
for k, (lab, val, kind) in enumerate([('Newton', r'3$-$5', 'newton'), ('alternating', r'$\sim\!\alpha/\gamma$', 'alt')]):
    yy = BOT + 43.6 + 7.0 * k
    if kind == 'newton':
        path_arrow([(xr0, yy), (xr0 + 8.0, yy)], FAM['frame']['edge'], lw=1.1, head=(3.0, 2.6))
    else:
        ax.plot([xr0, xr0 + 8.0], [yy, yy], color=FAINT, lw=0.8, ls=(0, (1.4, 1.1)), zorder=4)
    text(xr0 + 10.5, yy, lab, size=SZ['small'], ha='left',
         color=FAM['frame']['title'] if kind == 'newton' else MUTE, weight='bold' if kind == 'newton' else 'normal')
    text(xr1, yy, val, size=SZ['small'] + 0.3, ha='right',
         color=FAM['frame']['title'] if kind == 'newton' else MUTE)

# ------------------------------------------------------------------------ bottom row feeds the top row
G = FAM['state']['edge']
ym = (TOP + TH + BOT) / 2
links = [(B[0][0] + 118.0, SOLVE_X, 'conditions the solve'),
         (B[1][0] + 80.0, P[3][0] + P[3][1] / 2, 'rare classes not slowed'),
         (B[2][0] + 34.0, P[4][0] + P[4][1] / 2, 'Newton, not alternation')]
for xa, xb, lab in links:
    path_arrow([(xa, BOT), (xa, ym), (xb, ym), (xb, TOP + TH)], G, lw=1.0, head=(3.6, 3.0), r=3.0)
    t = text((xa + xb) / 2, ym, lab, size=SZ['small'], color=GT, z=9)
    t.set_bbox(dict(fc='white', ec='none', pad=0.7))

# ------------------------------------------------------------------------ next-iteration loop and legend
pc = FAM['frame']['edge']
xr, xl = W - 1.9, 1.9
path_arrow([(P[4][0] + P[4][1], ILL + 12.0), (xr, ILL + 12.0), (xr, YLOOP), (xl, YLOOP), (xl, ILL + 12.0),
            (P[0][0], ILL + 12.0)], pc, lw=0.8, head=(3.4, 2.8), r=3.0)
t = text(W / 2, YLOOP, r'next iteration: $(F_t,m_{t-1},v_{t-1})\leftarrow(F_{t+1},m_t,v_t)$', size=SZ['label'],
         color=FAM['frame']['title'])
t.set_bbox(dict(fc='white', ec='none', pad=1.0))
items = [('frame', r'weights on $\mathcal{M}$'), ('grad', 'gradient'), ('tan', 'tangent direction and update'),
         ('state', 'optimizer state and geometry')]
parts, tot = [], 0.0
for fam, s in items:
    t_ = text(0, YLEG, s, size=SZ['label'], ha='left')
    parts.append((fam, t_, width(t_)))
    tot += 6.6 + width(t_) + 11.0
tot += 10.0 + 2.6 + 30.0
lx = W / 2 - tot / 2
for fam, t_, w_ in parts:
    ax.add_patch(Rectangle((lx, YLEG - 2.3), 4.6, 4.6, fc=FAM[fam]['cells'][1], ec=FAM[fam]['edge'], lw=0.5,
                           zorder=3))
    t_.set_x(lx + 6.6)
    lx += 6.6 + w_ + 11.0
path_arrow([(lx, YLEG), (lx + 10.0, YLEG)], FAM['tan']['edge'], lw=1.3, head=(3.4, 2.9))
text(lx + 12.6, YLEG, 'update flow', size=SZ['label'], ha='left')


# ------------------------------------------------------------------------------------------------ checks
def overlaps(a, b, tol=0.25):
    return a.x0 < b.x1 - tol and b.x0 < a.x1 - tol and a.y0 < b.y1 - tol and b.y0 < a.y1 - tol


if '--check' in sys.argv:
    fig.canvas.draw()
    T = [(t.get_text(), bbox(t)) for t in ax.texts if t.get_text().strip()]
    bad = 0
    for i in range(len(T)):
        bi = T[i][1]
        if bi.x0 < 0.5 or bi.x1 > W - 0.5 or bi.y0 < 0.3 or bi.y1 > H - 0.3:
            print('OUTSIDE CANVAS:', T[i][0]); bad += 1
        for j in range(i + 1, len(T)):
            if overlaps(bi, T[j][1]):
                print('TEXT/TEXT:', T[i][0], '|', T[j][0]); bad += 1
        for (a0, b0, a1, b1) in MATS:
            if bi.x0 < a1 - 0.25 and a0 < bi.x1 - 0.25 and bi.y0 < b1 - 0.25 and b0 < bi.y1 - 0.25:
                inside = a0 - 0.1 <= bi.x0 and bi.x1 <= a1 + 0.1 and b0 - 0.1 <= bi.y0 and bi.y1 <= b1 + 0.1
                if not inside:
                    print('TEXT/GLYPH:', T[i][0], [round(v, 1) for v in (a0, b0, a1, b1)]); bad += 1
        for (a0, b0, a1, b1) in CARDS:
            hit = bi.x0 < a1 and a0 < bi.x1 and bi.y0 < b1 and b0 < bi.y1
            inside = a0 + 1.2 <= bi.x0 and bi.x1 <= a1 - 1.2 and b0 + 1.2 <= bi.y0 and bi.y1 <= b1 - 1.2
            if hit and not inside:
                print('TEXT/CARD EDGE:', T[i][0]); bad += 1
    print('issues', bad, '| smallest font', round(MINFONT[0], 2))

out = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(out, 'isotropyadam_overview.png'), dpi=2400 / (W / 72))
if '--preview' in sys.argv and os.environ.get('FIG1_PREVIEW'):
    fig.savefig(os.environ['FIG1_PREVIEW'], dpi=300)
print('saved; frame gap of the drawn frame', round(ev[1], 3))
