"""Shared figure style: the tueplots ICLR bundle (Times text, Computer Modern math, 9 pt, 5.5 in wide) and one palette."""
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from tueplots import bundles  # noqa: E402

BLUE, RED, AQUA, INK, MUTED, GRID = "#246b9e", "#bd4e36", "#1b9e70", "#1f2328", "#6b7076", "#e6e7e8"


for f in Path("/usr/share/texmf/fonts/opentype/public/tex-gyre").glob("texgyretermes-*.otf"):
    font_manager.fontManager.addfont(str(f))


def figure(nrows=1, ncols=1, rel_width=1.0, height=None, **kwargs):
    style = bundles.iclr2024(usetex=False, rel_width=rel_width, nrows=nrows, ncols=ncols)
    style["font.serif"] = ["TeX Gyre Termes"]
    if height is not None:
        style["figure.figsize"] = (style["figure.figsize"][0], height)
    style.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                  "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                  "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False})
    plt.rcParams.update(style)
    return plt.subplots(nrows, ncols, **kwargs)


def grid(ax):
    ax.grid(axis="y", color=GRID, lw=.5)
    ax.set_axisbelow(True)


def save(fig, path):
    path = Path(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", str(path.with_suffix(".pdf")),
                    str(path.with_suffix(""))], check=True)
