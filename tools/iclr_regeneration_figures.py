"""Regeneration figures from the result JSON: accuracy against length, and the certificate on every codebook."""
import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
from paper_style import AQUA, BLUE, INK, MUTED, RED, figure, grid, save

ORDER = {"a5": 60, "s5": 120, "a6": 360, "a7": 2520}
NAMES = {"a5": "A_5", "s5": "S_5", "a6": "A_6", "a7": "A_7"}


def horizon(results, out):
    cells = [json.loads(p.read_text()) for p in sorted((results / "regenerative").glob("REGEN-*.json"))]
    fig, axes = figure(1, 4, height=1.75, sharey=True)
    for ax, task in zip(axes, ORDER):
        rows = [c for c in cells if c["task"] == task]
        for mode, color, style, marker, label in (("regen", BLUE, "-", "o", "snapped (certified)"),
                                                  ("plain", RED, "--", "s", "unaltered"),
                                                  ("project", AQUA, ":", "^", "projected only")):
            Ls = sorted({int(L) for c in rows for L, v in c["lengths"].items() if mode in v})
            vals = [[c["lengths"][str(L)][mode]["tail64"] for c in rows] for L in Ls]
            ax.plot(Ls, [st.median(v) for v in vals], linestyle=style, marker=marker, color=color, lw=1.4, ms=3.2,
                    label=label, zorder=3 if mode == "regen" else 2)
            ax.fill_between(Ls, [min(v) for v in vals], [max(v) for v in vals], color=color, alpha=.12, lw=0)
        ax.axhline(1 / ORDER[task], color=MUTED, lw=.5, linestyle=(0, (1, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xticks([128, 8192, 131072, 1048576], ["128", "8K", "131K", "1M"])
        ax.set_title(rf"${NAMES[task]}$ ($|G| = {ORDER[task]:,}$)".replace(",", "{,}"), color=INK)
        ax.set_ylim(-.03, 1.05)
        grid(ax)
    axes[0].set_ylabel("last-64 accuracy")
    fig.supxlabel("sequence length (trained at 128); median of 5 seeds, band = range", color=INK,
                  fontsize=plt.rcParams["axes.labelsize"])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    save(fig, out / "regeneration-horizon")


def certificate(results, out):
    conf = [json.loads(p.read_text())["fields"][0] for p in sorted((results / "regenerative").glob("REGEN-*.json"))]
    sens = [json.loads(p.read_text()) for p in sorted((results / "regeneration-sensitivity").glob("SENS-*.json"))]
    ctrl = [(p.name, json.loads(p.read_text())) for p in sorted((results / "regeneration-controls").glob("REGEN-*.json"))]

    def ratio(f):
        c, m = f.get("closure_residual"), f.get("margin_half_min_distance")
        return None if not isinstance(c, float) or not isinstance(m, float) or m == 0 else c / m
    groups = [("confirmation\n($|G|$ codebooks)", [ratio(f) for f in conf]),
              ("sensitivity,\nsize $|G|$", [ratio(d["fields"][0]) for d in sens
                                            if d["fields"][0].get("codebook_size") == ORDER[d["task"]]]),
              ("sensitivity,\nwrong size", [ratio(d["fields"][0]) for d in sens
                                            if d["fields"][0].get("codebook_size") != ORDER[d["task"]]]),
              (r"$\beta = 1.99$" + "\ntransport", [ratio(d["fields"][0]) for n, d in ctrl if "b1p99" in n])]
    fig, ax = figure(1, 1, rel_width=.6, height=2.0)
    for i, (label, vals) in enumerate(groups):
        vals = [v for v in vals if v is not None]
        accepted, refused = [v for v in vals if v < .5], [v for v in vals if v >= .5]
        spread = lambda n: [i + (k - (n - 1) / 2) * min(.5 / max(n, 1), .035) for k in range(n)]
        ax.scatter(spread(len(accepted)), accepted, s=7, color=BLUE, marker="o", zorder=3,
                   label="certified" if i == 0 else None)
        ax.scatter(spread(len(refused)), refused, s=9, color=RED, marker="x", lw=.8, zorder=3,
                   label="refused" if i == 2 else None)
        ax.text(i, 2500, f"$n = {len(vals)}$", ha="center", color=MUTED)
    ax.axhline(.5, color=INK, lw=.7, linestyle="--")
    ax.text(3.45, .6, "threshold 0.5", color=INK, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(.004, 6000)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("closure residual / margin")
    grid(ax)
    ax.legend(loc="lower right")
    save(fig, out / "regeneration-certificate")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    horizon(a.results, a.out)
    certificate(a.results, a.out)


if __name__ == "__main__":
    main()
