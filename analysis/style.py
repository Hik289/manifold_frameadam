"""Shared plotting style for all data figures (Times/STIX, exact print widths)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

COL = 3.25      # ICML column width (in)
FULL = 6.75     # ICML text width (in)

NAME = {
    'isotropyadam': 'POISE (ours)',
    'radam': 'Riemannian Adam',
    'rsgd': 'Riemannian SGD',
    'projadam': 'Projected Adam',
    'altadam': 'Adam + one projection round',
    'penalty': 'Penalty',
    'apm': 'Alternating projection',
    'oblique': 'Unit-norm (oblique)',
    'linear': 'Linear head',
    'cosine': 'Cosine head',
    'parseval': 'Tight only (Parseval)',
    'fixed': 'Fixed random frame',
    'designed': 'Fixed designed frame',
}
COLOR = {
    'isotropyadam': '#0b8a3c', 'radam': '#2f6fd0', 'rsgd': '#8e5ab5', 'projadam': '#e09f3e',
    'altadam': '#c0392b', 'penalty': '#7a7a7a', 'apm': '#9c6b4e', 'oblique': '#5aa9c9',
    'linear': '#555555', 'cosine': '#5aa9c9', 'parseval': '#b07aa1', 'fixed': '#bdbdbd', 'designed': '#7fc99a',
}


def setup():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.2, 'legend.frameon': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01, 'pdf.fonttype': 42,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
    })


def panel_label(ax, s):
    # sentence case for every panel title: '(a) word vectors' -> '(a) Word vectors'
    if len(s) > 4 and s[0] == '(' and s[2:4] == ') ' and s[4].islower():
        s = s[:4] + s[4].upper() + s[5:]
    ax.set_title(s, loc='left', fontweight='bold', pad=3)
