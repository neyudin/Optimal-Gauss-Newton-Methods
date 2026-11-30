"""Use the same color and marker for each method across the figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Plot methods in a fixed order and keep their assigned colors across figures.
STYLE = {
    "three_squares": dict(color="#2a78d6", marker="o", label="Three squares (Alg. 1)"),
    "norm":          dict(color="#eb6834", marker="s", label="Norm GN (Alg. 2)"),
    "lm":            dict(color="#1baf7a", marker="^", label="Levenberg\u2013Marquardt"),
    "dgn":           dict(color="#eda100", marker="D", label="Damped Gauss\u2013Newton"),
    "gd":            dict(color="#e87ba4", marker="v", label="Gradient method"),
    "agn":           dict(color="#6250d6", marker="P", label="Accelerated GN (Alg. 3)"),
    "agn_restart":   dict(color="#008300", marker="X", label="Level-restarted AGN (Alg. 4)"),
    "adam":          dict(color="#e34948", marker="*", label="Adam"),
}

def setup():
    """Fonts: Computer Modern as shipped with matplotlib (TrueType, embeds cleanly in PDF);
    glyphs that it lacks (for example the en dash) are taken from DejaVu Serif."""
    plt.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif"], "legend.handlelength": 2.4,
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "axes.axisbelow": True,
    })

def line(ax, x, y, key, every=None, **kw):
    st = STYLE[key]
    n = len(x)
    me = every if every is not None else max(1, n // 8)
    return ax.plot(x, y, color=st["color"], marker=st["marker"], markevery=me, label=kw.pop("label", st["label"]),
                   markeredgecolor="white", markeredgewidth=0.6, **kw)
