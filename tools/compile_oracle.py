"""Supplied symbolic control for the compiled executor diagnostic (arm S).

This control was run on every model regardless of arm C's outcome. It is not a learned model.

It is identical to arm C except that the recovered automaton is replaced by the true automaton of the
benchmark generator. The rendering is still the model's own: each class is shown to the host as
Phi(c_g), where c_g is the model's own layer-0 state after a canonical shortest word for g.
So S removes recovery from the question and changes nothing else.

Usage:  python tools/compile_oracle.py <checkpoint.pt> <seed> [L1,L2,...]
"""
import json, pathlib, sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compile_control import (GROUP, SHORT, Compiled, build_model, evaluate,
                                   token_operators)


def symbolic_control(group: str):
    """The benchmark's own automaton: (delta[token, label] -> label, canonical words, j0).

    Mirrors build_word_problem exactly: token 0 leaves the state alone, token a >= 1 acts as
    `state = _compose(gens[a-1], state)`, and the label is `index[state]`.
    """
    from zoology.data.word_problems import _compose, build_group
    identity, gens, index = build_group(group)
    acts = [identity] + list(gens)
    elems = sorted(index, key=index.get)

    def step(t, g):
        return g if t is identity else _compose(t, g)

    delta = torch.empty(len(acts), len(elems), dtype=torch.long)
    for a, t in enumerate(acts):
        for g in elems:
            delta[a, index[g]] = index[step(t, g)]
    words, frontier = {index[identity]: ()}, [identity]
    while frontier:
        nxt = []
        for g in frontier:
            for a, t in enumerate(acts):
                h = step(t, g)
                if index[h] not in words:
                    words[index[h]] = words[index[g]] + (a,)
                    nxt.append(h)
        frontier = nxt
    return delta, words, index[identity]


def main():
    from zoology.mixers.tally_orbit import OrbitField
    ckpt, seed = sys.argv[1], int(sys.argv[2])
    lens = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "128,2048,32768,131072").split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = build_model(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    name0, orbit = [(n, m) for n, m in model.named_modules() if isinstance(m, OrbitField)][0]
    delta, words, j0 = symbolic_control(GROUP)
    Q, spread, _ = token_operators(model, orbit, delta.shape[0], dev)
    start = orbit.start.detach().double().to(Q.device)
    start = start / start.norm()
    reps = []
    for k in range(delta.shape[1]):
        s = start.clone()
        for a in words[k]:
            s = Q[a] @ s
        reps.append(s)
    with torch.no_grad():
        V = orbit.read(orbit.state_norm(torch.stack(reps).float().to(dev)))
    print(f"\n### oracle (SUPPLIED symbolic control -- not a model)  {ckpt}  seed {seed}  "
          f"K={delta.shape[1]}  longest canonical word {max(len(w) for w in words.values())}")
    rows = {("O", L): evaluate(model, L, seed, vocab, dev) for L in lens}
    comp = Compiled(orbit, delta.to(dev), V, j0)
    comp.install()
    for L in lens:
        rows[("S", L)] = evaluate(model, L, seed, vocab, dev, comp=comp)
    comp.remove()
    print(f"\n  {'L':>8} {'x':>5}   {'O acc':>7} {'O tail':>7}   {'S acc':>7} {'S tail':>7}")
    for L in lens:
        o, s = rows[("O", L)], rows[("S", L)]
        print(f"  L{L:<7d} {L // SHORT:>4}x   {o[0]:>7.4f} {o[1]:>7.4f}   {s[0]:>7.4f} {s[1]:>7.4f}")
    out = ROOT / "results" / f"ORACLE-{GROUP}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps({"checkpoint": ckpt, "seed": seed, "layer": name0, "supplied": True,
                               "rows": {f"{a}{L}": list(v) for (a, L), v in rows.items()}},
                              indent=2))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
