"""Synthetic teachers for validating noise tolerant extraction.

The exact group automaton, with persistent, deterministic errors of the kinds Ye et al. (2024, "Analyzing Robustness of
Angluin's L* Algorithm in Presence of Noise") contrast -- random corruption against structured noise:

  exact     no errors
  flip      each prefix's output is wrong with probability `rate`, fixed by a hash of the whole prefix: persistent, and
            independent across prefixes (random corruption)
  input     each input letter is misread with probability `rate`, fixed by a hash of the prefix; the teacher's state follows
            the misread letter, so every continuation inherits the error (structured: Ye et al.'s input modification)
  state     a fixed `rate` fraction of states always reports a fixed wrong label (structured by state)
  context   the output is wrong when a hash of (state, current letter, previous letter) falls below `rate` (structured by
            local context, like a local decoder's error)

Every error is fully confident (one-hot probabilities), and querying the same word twice returns the same answer.
"""
import numpy as np

KINDS = ("exact", "flip", "input", "state", "context")
_FNV = np.uint64(0x100000001B3)
_OFFSET = np.uint64(0xCBF29CE484222325)
_GOLD = np.uint64(0x9E3779B97F4A7C15)


def _unit(h):
    """uint64 hash -> float in [0, 1)."""
    return ((h * _GOLD) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def group_automaton(group):
    """(T, s0): T[a, i] is the element index reached from element i by token a, labels = element indices, exactly as
    zoology.data.word_problems.build_word_problem assigns them."""
    from zoology.data.word_problems import _compose, build_group
    identity, gens, index = build_group(group)
    elems = sorted(index, key=index.get)
    T = np.array([[index[_compose(g, e)] for e in elems] for g in [identity] + gens], dtype=np.int64)
    return T, index[identity]


def true_states(T, s0, X):
    """Element index after every position of every row of X."""
    X = np.asarray(X, dtype=np.int64)
    s = np.full(X.shape[0], s0, dtype=np.int64)
    out = np.empty(X.shape, dtype=np.int64)
    for t in range(X.shape[1]):
        s = T[X[:, t], s]
        out[:, t] = s
    return out


class SyntheticTeacher:
    def __init__(self, group, kind="exact", rate=0.0, seed=0):
        if kind not in KINDS:
            raise ValueError(f"unknown error kind {kind!r}")
        self.T, self.s0 = group_automaton(group)
        self.nt, self.K = self.T.shape
        self.kind, self.rate = kind, float(rate)
        rng = np.random.default_rng(seed)
        self.out_map = np.arange(self.K)
        if kind == "state":
            bad = rng.random(self.K) < self.rate
            wrong = (np.arange(self.K) + 1 + rng.integers(0, self.K - 1, self.K)) % self.K
            self.out_map = np.where(bad, wrong, self.out_map)
        self.salt = np.uint64(int(rng.integers(1, 2 ** 62)))

    def run(self, X):
        """The teacher's label at every position."""
        X = np.asarray(X, dtype=np.int64)
        n, L = X.shape
        K, nt = self.K, self.nt
        s = np.full(n, self.s0, dtype=np.int64)
        h = np.full(n, _OFFSET ^ self.salt, dtype=np.uint64)
        prev = np.zeros(n, dtype=np.int64)
        out = np.empty((n, L), dtype=np.int64)
        with np.errstate(over="ignore"):
            for t in range(L):
                tok = X[:, t]
                h = (h ^ (tok + 1).astype(np.uint64)) * _FNV
                u = _unit(h)
                read = tok
                if self.kind == "input":
                    bad = u < self.rate
                    read = np.where(bad, (tok + 1 + (h >> np.uint64(20)).astype(np.int64) % (nt - 1)) % nt, tok)
                s = self.T[read, s]
                lab = self.out_map[s]
                if self.kind == "flip":
                    bad = u < self.rate
                    lab = np.where(bad, (lab + 1 + (h >> np.uint64(24)).astype(np.int64) % (K - 1)) % K, lab)
                elif self.kind == "context":
                    key = (s.astype(np.uint64) * np.uint64(1000003) + tok.astype(np.uint64) * np.uint64(131)
                           + prev.astype(np.uint64) + self.salt) * _FNV
                    bad = _unit(key) < self.rate
                    lab = np.where(bad, (lab + 1 + (key >> np.uint64(24)).astype(np.int64) % (K - 1)) % K, lab)
                out[:, t] = lab
                prev = tok
        return out

    def observe(self, X, pos):
        """Top-1 label and probability at the requested positions (-1 = none)."""
        out = self.run(X)
        lab = np.take_along_axis(out, np.clip(pos, 0, None), axis=1)
        lab[pos < 0] = -1
        return lab, (pos >= 0).astype(np.float32)

    def predict(self, X):
        return self.run(X)
