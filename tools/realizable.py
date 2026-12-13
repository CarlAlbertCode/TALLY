"""Test whether an input conditioned affine transport can realise an automaton exactly."""
import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from prove_all_lengths import task_transitions  # noqa: E402
from zoology.mixers.tally_orbit import householder_pair  # noqa: E402


def realise(table, dim, steps, separation, seed, axiswise=True, anchors=True):
    """Fit points and per-token affine maps to the table; return (worst realisation error, smallest point gap)."""
    torch.manual_seed(seed)
    n_tokens, n_states = table.shape
    points = torch.nn.Parameter(torch.randn(n_states, dim) * 0.5)
    u = torch.nn.Parameter(torch.randn(n_tokens, dim))
    v = torch.nn.Parameter(torch.randn(n_tokens, dim))
    gate = torch.nn.Parameter(torch.zeros(n_tokens, dim if axiswise else 1))
    c = torch.nn.Parameter(torch.randn(n_tokens, dim) * 0.5)
    opt = torch.optim.Adam([points, u, v, gate, c], lr=0.02)
    for step in range(steps):
        Q = householder_pair(u, v, beta=2.0)
        g = torch.sigmoid(gate)
        target = c if anchors else c.detach() * 0 + c[:1]
        images = (g.unsqueeze(-1) * Q) @ points.T.unsqueeze(0)
        images = images.transpose(1, 2) + ((1 - g) * target).unsqueeze(1)
        want = points[table]
        fit = ((images - want) ** 2).sum(-1)
        gaps = torch.cdist(points, points) + torch.eye(n_states) * 1e3
        apart = torch.relu(separation - gaps) ** 2
        loss = fit.mean() + apart.mean() + 0.01 * (points.norm(dim=-1) - 1).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        Q = householder_pair(u, v, beta=2.0)
        g = torch.sigmoid(gate)
        images = ((g.unsqueeze(-1) * Q) @ points.T.unsqueeze(0)).transpose(1, 2) + ((1 - g) * c).unsqueeze(1)
        worst = float(((images - points[table]) ** 2).sum(-1).sqrt().max())
        gap = float((torch.cdist(points, points) + torch.eye(n_states) * 1e3).min())
    return worst, gap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True)
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--separation", type=float, default=0.5)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    table = task_transitions(a.task)[0]
    report = {"task": a.task, "dim": a.dim, "states": table.shape[1], "tokens": table.shape[0],
              "images_per_token": [len(set(table[t].tolist())) for t in range(table.shape[0])],
              "separation": a.separation, "steps": a.steps, "restarts": {}}
    for kind, axiswise in (("axis gates", True), ("one gate", False)):
        runs = [realise(table, a.dim, a.steps, a.separation, seed, axiswise=axiswise) for seed in range(a.restarts)]
        best = min(runs, key=lambda r: r[0])
        report["restarts"][kind] = {"worst_error_best_restart": best[0], "point_gap": best[1],
                                    "all_errors": [round(w, 4) for w, _ in runs]}
        print(f"  {kind:10s}: best realisation error {best[0]:.4f} with point gap {best[1]:.3f}"
              f"  (errors {[round(w, 3) for w, _ in runs]})", flush=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
