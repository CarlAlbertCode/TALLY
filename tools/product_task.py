"""Product word problems: the state is a tuple of independent factors."""
import itertools

import numpy as np
import torch

from zoology.config import DataSegmentConfig
from zoology.data.utils import DataSegment
from zoology.data.word_problems import _compose, build_group


SPECS = {
    "a5xz7": (("a5",), 7),
    "a5xa5": (("a5", "a5"), 1),
    "a5xa5xz7": (("a5", "a5"), 7),
    "a5xz5": (("a5",), 5),
}


def product_automaton(spec):
    """Transition table over the full product, with the order verified by closure."""
    if spec not in SPECS:
        raise ValueError(f"unknown product spec {spec!r}; expected one of {sorted(SPECS)}")
    names, mod = SPECS[spec]
    factors = []
    for nm in names:
        identity, gens, index = build_group(nm)
        factors.append({"identity": identity, "gens": gens, "index": index,
                        "elems": sorted(index, key=index.get), "size": len(index)})
    counted = mod > 1
    sizes = [f["size"] for f in factors] + ([mod] if counted else [])
    order = int(np.prod(sizes))


    acts = [("noop", None, None)]
    for fi, f in enumerate(factors):
        for gi in range(len(f["gens"])):
            acts.append(("group", fi, gi))
    if counted:
        acts.append(("count", None, None))

    def flat(state):
        out = 0
        for s, n in zip(state, sizes):
            out = out * n + s
        return out

    states = list(itertools.product(*[range(n) for n in sizes]))
    T = np.zeros((len(acts), order), dtype=np.int64)
    for st in states:
        i = flat(st)
        for a, (kind, fi, gi) in enumerate(acts):
            nxt = list(st)
            if kind == "group":
                f = factors[fi]
                nxt[fi] = f["index"][_compose(f["gens"][gi], f["elems"][st[fi]])]
            elif kind == "count":
                nxt[-1] = (st[-1] + 1) % mod
            T[a, i] = flat(tuple(nxt))
    s0 = flat(tuple([f["index"][f["identity"]] for f in factors] + ([0] if counted else [])))

    seen, frontier = {s0}, [s0]
    while frontier:
        nxt = []
        for s in frontier:
            for a in range(len(acts)):
                t = int(T[a, s])
                if t not in seen:
                    seen.add(t)
                    nxt.append(t)
        frontier = nxt
    if len(seen) != order:
        raise ValueError(f"{spec}: the tokens reach {len(seen)} states, expected {order}")
    return T, s0, {"names": list(names), "mod": mod if counted else 1, "sizes": sizes, "order": order,
                   "tokens": len(acts)}


def build_product_problem(*, spec: str, vocab_size: int, num_examples: int, input_seq_len: int, seed: int, **kw):
    T, s0, info = product_automaton(spec)
    if vocab_size < max(info["order"], info["tokens"]):
        raise ValueError(f"vocab_size={vocab_size} too small for {spec}: needs {max(info['order'], info['tokens'])}")
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, info["tokens"], size=(num_examples, input_seq_len)).astype(np.int64)
    labels = np.empty_like(inputs)
    s = np.full(num_examples, s0, dtype=np.int64)
    for t in range(input_seq_len):
        s = T[inputs[:, t], s]
        labels[:, t] = s
    return DataSegment(inputs=torch.from_numpy(inputs), labels=torch.from_numpy(labels),
                       slices={"spec": spec, "order": info["order"], "input_seq_len": input_seq_len})


class ProductConfig(DataSegmentConfig):
    name: str = "product_problem"
    spec: str = "a5xz7"
    vocab_size: int = 512

    def build(self, seed: int) -> DataSegment:
        return build_product_problem(spec=self.spec, vocab_size=self.vocab_size, num_examples=self.num_examples,
                                     input_seq_len=self.input_seq_len, seed=seed)
