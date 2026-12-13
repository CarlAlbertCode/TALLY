"""State-collapse figure for the paper: what the loss changes in the transport."""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
R = None
FIG = ROOT / "results" / "iclr_figures"
DATA = FIG / "state-collapse-data.json"

A5D = {"standard": [("distract", f"DIST-a5d200-orbit-gdp-nh4-s{s}") for s in (12311, 12312, 12313)]
                   + [("qs", f"DIST-a5d200-orbit-gdp-nh4-s{s}") for s in (12314, 12315)],
       "quiet start": [("qs", f"DIST-a5d200-orbit-gdp-nh4-qs-s{s}") for s in range(12311, 12316)],
       "state collapse": [("sc", f"DIST-a5d200-orbit-gdp-nh4-sc-s{s}") for s in range(12311, 12316)]
                         + [("scc", f"DIST-a5d200-orbit-gdp-nh4-sc-s{s}") for s in range(12316, 12321)]
                         + [("lm", f"DIST-a5d200-orbit-gdp-nh4-sc-s{s}") for s in range(12321, 12326)]}
A5XA5 = {"standard, width 8": [("generality", f"PROD-a5xa5-orbit-gdp-nh4-s{s}") for s in (12311, 12312, 12313)],
         "standard, width 16": [("generality", f"PROD-a5xa5-orbit-gdp-nh4-d16-s{s}") for s in (12311, 12312, 12313)],
         "state collapse": [("sc", f"PROD-a5xa5-orbit-gdp-nh4-sc-s{s}") for s in (12311, 12312, 12313)]
                           + [("scc", f"PROD-a5xa5-orbit-gdp-nh4-sc-s{s}") for s in (12314, 12315, 12316)]
                           + [("lm", f"PROD-a5xa5-orbit-gdp-nh4-sc-s{s}") for s in range(12317, 12321)]}


def distractor_distances(d, name):
    import torch
    from permframe_certify import layer0_token_operators, token_count
    from regenerative_eval import load_model, make_problem, task_vocab
    from zoology.mixers.tally_orbit import prefix_operator_scan
    seed = int(name[-5:])
    ck = R / d / f"{name}.pt"
    model = load_model(ck, "", "a5d200", "cpu")
    _, ops, start = layer0_token_operators(model, token_count("a5d200"))
    words = make_problem("a5d200", task_vocab("a5d200"), 256, 128, seed).inputs
    states = (prefix_operator_scan(ops[words]) @ start).reshape(-1, ops.shape[-1])
    ev, vecs = torch.linalg.eigh(states.T @ states / len(states))
    V = vecs[:, ev >= .05 * ev.max()]
    acts = V.T @ ops @ V
    dist = (acts[3:] - torch.eye(V.shape[1], dtype=acts.dtype)).flatten(1).norm(dim=1)
    cert = R / d / f"CERT-{name}.json"
    carried = False
    if cert.exists():
        c = json.loads(cert.read_text())
        if c.get("certified") and c.get("certified_states") == 60:
            P, S = c["token_permutations"], c["token_signs"]
            ident = list(range(len(P[0])))
            carried = all(P[k] == ident and all(x > 0 for x in S[k]) for k in range(3, len(P)))
    return {"checkpoint": name, "rank": int(V.shape[1]), "median": float(dist.median()), "max": float(dist.max()),
            "carried": carried}


def product_states(d, name):
    import torch
    from permframe import certified_state_count
    cert = R / d / f"CERT-{name}.json"
    log = R / d / f"{name}.log"
    import re
    m = re.search(r"^  L128\b.*?last-64 ([\d.]+)", log.read_text(), re.M) if log.exists() else None
    fitted = m is not None and float(m.group(1)) >= .99
    states = None
    if cert.exists():
        c = json.loads(cert.read_text())
        if c.get("certified"):
            states = c.get("certified_states")
            if states is None:
                signs = torch.tensor(c["token_signs"]) if "token_signs" in c else None
                states = certified_state_count(torch.tensor(c["token_permutations"]), signs)
    return {"checkpoint": name, "fitted": fitted, "certified_states": states}


def data():
    out = {"a5d200": {k: [distractor_distances(d, n) for d, n in v] for k, v in A5D.items()},
           "a5xa5": {k: [product_states(d, n) for d, n in v] for k, v in A5XA5.items()}}
    DATA.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["a5d200"].items():
        print(f"  a5d200 {k:15s}", [f"{r['median']:.2g}{'*' if r['carried'] else ''}" for r in v])
    for k, v in out["a5xa5"].items():
        print(f"  a5xa5  {k:19s}", [r["certified_states"] for r in v], "fitted", sum(r["fitted"] for r in v))


def plot():
    import numpy as np
    from paper_style import AQUA, BLUE, INK, MUTED, RED, figure, grid, save
    d = json.loads(DATA.read_text())
    fig, (ax1, ax2) = figure(1, 2, height=2.1, gridspec_kw={"width_ratios": [1.15, 1]})
    small = {"fontsize": "small"}
    floor = 1e-5

    def spread(n, width=.44):
        return [0.0] if n == 1 else list(np.linspace(-width / 2, width / 2, n))

    style = {"standard": (RED, "s"), "quiet start": (AQUA, "D"), "state collapse": (BLUE, "o")}
    for i, (k, rows) in enumerate(d["a5d200"].items()):
        color, marker = style[k]
        for r, dx in zip(rows, spread(len(rows))):
            y = max(r["max"], floor)
            ax1.scatter(i + dx, y, s=16, marker=marker, zorder=3, linewidths=.9,
                        facecolors=color if r["carried"] else "white", edgecolors=color)
            if r["rank"] == 1:
                ax1.annotate("transport carries\n1 state", (i + dx, y), xytext=(i + dx + .35, y * 15), color=MUTED,
                             arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .5}, **small)
        ax1.text(i, 1.03, f"{sum(r['carried'] for r in rows)}/{len(rows)} certified", ha="center", color=INK,
                 transform=ax1.get_xaxis_transform(), **small)
    ax1.axhline(2 * 2 ** .5, color=MUTED, lw=.6, linestyle=(0, (4, 3)))
    ax1.text(-.5, 2 * 2 ** .5 * .5, r"rotation by $\pi$", color=MUTED, ha="left", va="top", **small)
    ax1.set_yscale("log")
    ax1.set_ylim(floor * .6, 8)
    ax1.set_xlim(-.55, 2.55)
    ax1.set_xticks(range(3), list(d["a5d200"]))
    ax1.set_ylabel("worst distractor's distance\nfrom the identity")
    ax1.set_title(r"(a) $A_5$ among 200 distractors", loc="left", pad=12)
    grid(ax1)

    style2 = {"standard, width 8": (RED, "s"), "standard, width 16": (RED, "^"), "state collapse": (BLUE, "o")}
    not_certified = 8
    for i, (k, rows) in enumerate(d["a5xa5"].items()):
        color, marker = style2[k]
        by_y = {}
        for r in (r for r in rows if r["fitted"]):
            by_y.setdefault(r["certified_states"], []).append(r)
        for group in by_y.values():
            for r, dx in zip(group, spread(len(group), .5)):
                certified = r["certified_states"] is not None
                ax2.scatter(i + dx, r["certified_states"] if certified else not_certified, s=16, marker=marker,
                            zorder=3, linewidths=.9, facecolors=color if certified else "white", edgecolors=color)
        whole = sum(r["certified_states"] == 3600 for r in rows)
        ax2.text(i, 1.03, f"{whole}/{sum(r['fitted'] for r in rows)} carry all", ha="center", color=INK,
                 transform=ax2.get_xaxis_transform(), **small)
    ax2.axhline(3600, color=INK, lw=.6, linestyle="--")
    ax2.text(-.5, 3600 * 1.2, r"$|G| = 3{,}600$", color=INK, ha="left", va="bottom", **small)
    ax2.axhline(60, color=MUTED, lw=.6, linestyle=(0, (4, 3)))
    ax2.text(2.55, 60 * 1.2, "one factor: 60", color=MUTED, ha="right", va="bottom", **small)
    ax2.set_yscale("log")
    ax2.set_ylim(5, 1.2e4)
    ax2.set_xlim(-.55, 2.55)
    ax2.set_yticks([not_certified, 60, 3600], ["none", "60", "3,600"])
    ax2.set_xticks(range(3), ["standard\nwidth 8", "standard\nwidth 16", "state\ncollapse"])
    ax2.set_ylabel("states certified")
    ax2.set_title(r"(b) $A_5\times A_5$", loc="left", pad=12)
    grid(ax2)
    save(fig, FIG / "state-collapse")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints", type=pathlib.Path, help="directory with the run folders (data step)")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    R = a.checkpoints
    if not a.plot_only:
        if R is None:
            raise SystemExit("--checkpoints is required for the data step")
        data()
    if not a.data_only:
        plot()
