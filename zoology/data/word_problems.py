"""Group word problems: read a sequence of generators, name the element they compose to."""
from __future__ import annotations

import itertools
import numpy as np
import torch

from zoology.config import DataSegmentConfig
from zoology.data.utils import DataSegment


def _compose(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    """``left o right``, permutations given by their images."""
    return tuple(left[right[i]] for i in range(len(left)))


def _cycle(n: int, cyc: tuple[int, ...]) -> tuple[int, ...]:
    p = list(range(n))
    for i, a in enumerate(cyc):
        p[a] = cyc[(i + 1) % len(cyc)]
    return tuple(p)


SPECS: dict[str, tuple[int, tuple[tuple[int, ...], ...], int]] = {
    "s3":  (3, (((0, 1, 2),),), 6),
    "a4":  (4, (((0, 1, 2),), ((1, 2, 3),)), 12),
    "s4":  (4, (((0, 1, 2),), ((1, 2, 3),), ((0, 1),)), 24),
    "a5":  (5, (((0, 1, 2),), ((2, 3, 4),)), 60),
    "s5":  (5, (((0, 1, 2),), ((2, 3, 4),), ((0, 1),)), 120),
    "a6":  (6, (((0, 1, 2),), ((2, 3, 4),), ((3, 4, 5),)), 360),
    "s6":  (6, (((0, 1, 2),), ((2, 3, 4),), ((3, 4, 5),), ((0, 1),)), 720),

    "a7":  (7, (((0, 1, 2),), ((2, 3, 4),), ((3, 4, 5),), ((4, 5, 6),)), 2520),
    "s7":  (7, (((0, 1, 2),), ((2, 3, 4),), ((3, 4, 5),), ((4, 5, 6),), ((0, 1),)), 5040),
    "a8":  (8, (((0, 1, 2),), ((2, 3, 4),), ((3, 4, 5),), ((4, 5, 6),), ((5, 6, 7),)), 20160),
    "s8":  (8, (((0, 1, 2),), ((2, 3, 4),), ((3, 4, 5),), ((4, 5, 6),), ((5, 6, 7),), ((0, 1),)), 40320),

    "a5dbl": (5, (((1, 2), (3, 4)), ((1, 3), (2, 4)), ((0, 1), (3, 4))), 60),

    "a5cyc5": (5, (((0, 1, 2, 3, 4),), ((0, 1, 2, 4, 3),)), 60),
}


def reflection_length(p: tuple[int, ...]) -> int:
    """n minus the number of cycles, fixed points included."""
    seen, cycles = set(), 0
    for i in range(len(p)):
        if i in seen:
            continue
        cycles += 1
        j = i
        while j not in seen:
            seen.add(j)
            j = p[j]
    return len(p) - cycles


def _perm(n: int, cycles) -> tuple[int, ...]:
    """Permutation of `n` points built from a sequence of disjoint cycles."""
    p = list(range(n))
    for cyc in cycles:
        for i, a in enumerate(cyc):
            p[a] = cyc[(i + 1) % len(cyc)]
    return tuple(p)


def build_group(name: str):
    """Return (identity, generators, element->index) with the order verified by closure."""
    if name not in SPECS:
        raise ValueError(f"unknown group {name!r}; expected one of {sorted(SPECS)}")
    n, gen_cycles, expected_order = SPECS[name]
    gens = [_perm(n, cycles) for cycles in gen_cycles]
    if name == "s3":
        gens.append(_cycle(3, (0, 1)))
    identity = tuple(range(n))
    seen = {identity}
    frontier = [identity]
    while frontier:
        nxt = []
        for p in frontier:
            for g in gens:
                q = _compose(g, p)
                if q not in seen:
                    seen.add(q); nxt.append(q)
        frontier = nxt
    if len(seen) != expected_order:
        raise ValueError(
            f"{name}: generators produce a group of order {len(seen)}, expected "
            f"{expected_order} -- the generating set is wrong, not the task"
        )
    index = {p: i for i, p in enumerate(sorted(seen))}
    return identity, gens, index


class WordProblemConfig(DataSegmentConfig):
    name: str = "word_problem"
    group: str = "a5"
    vocab_size: int = 128

    def build(self, seed: int) -> DataSegment:
        return build_word_problem(group=self.group, vocab_size=self.vocab_size,
                                  num_examples=self.num_examples,
                                  input_seq_len=self.input_seq_len, seed=seed)


def build_word_problem(*, group: str, vocab_size: int, num_examples: int,
                       input_seq_len: int, seed: int, **kwargs) -> DataSegment:
    identity, gens, index = build_group(group)
    order = len(index)
    if vocab_size < max(order, len(gens) + 1):
        raise ValueError(
            f"vocab_size={vocab_size} too small for {group}: needs at least "
            f"{max(order, len(gens) + 1)} to hold {order} labels and {len(gens)+1} tokens"
        )
    rng = np.random.default_rng(seed)

    inputs = rng.integers(0, len(gens) + 1, size=(num_examples, input_seq_len)).astype(np.int64)
    labels = np.zeros_like(inputs)
    table = [identity] + gens
    for e in range(num_examples):
        state = identity
        row = inputs[e]
        out = labels[e]
        for t in range(input_seq_len):
            g = table[row[t]]
            if g is not identity:
                state = _compose(g, state)
            out[t] = index[state]
    return DataSegment(
        inputs=torch.from_numpy(inputs), labels=torch.from_numpy(labels),
        slices={"group": group, "order": order, "input_seq_len": input_seq_len},
    )


import re as _re

RELEVANT_P = 0.25


def parse_distractor_task(task: str):
    """(group, K) for a distractor task name, or None: 'a5d200' draws 200 symbols uniformly, 'a5t256' reads bytes of"""
    m = _re.fullmatch(r"([as]\d+)[dt](\d+)", task)
    return (m.group(1), int(m.group(2))) if m else None


_TEXT = {}


def _text_bytes() -> np.ndarray:
    import os
    path = os.environ.get("TALLY_TEXT_BYTES")
    if not path:
        raise RuntimeError("text distractor tasks need TALLY_TEXT_BYTES, a file of raw text bytes")
    if path not in _TEXT:
        _TEXT[path] = np.frombuffer(open(path, "rb").read(), dtype=np.uint8).astype(np.int64)
    return _TEXT[path]


def distractor_tokens(task: str) -> int:
    group, k = parse_distractor_task(task)
    return len(build_group(group)[1]) + 1 + k


RESET_P = 0.05


def parse_partial_task(task: str):
    """Return the counter size in a counter and bit task name such as ``z6b``."""
    m = _re.fullmatch(r"z(\d+)b(\d*)", task)
    return int(m.group(1)) if m else None


def partial_rate(task: str) -> float:
    """How often the clearing token appears: uniform over the three tokens, unless the name gives a percentage."""
    m = _re.fullmatch(r"z\d+b(\d*)", task)
    return int(m.group(1)) / 100 if m and m.group(1) else 1 / 3


def partial_table(task: str):
    """(tokens x states) table over states (a, b), a < m, b in {0, 1}: advance a, flip b, clear b."""
    m = parse_partial_task(task)
    index = {(a, b): a * 2 + b for a in range(m) for b in range(2)}
    rows = []
    for act in ("advance", "flip", "clear"):
        row = [0] * (2 * m)
        for (a, b), i in index.items():
            if act == "advance":
                row[i] = index[((a + 1) % m, b)]
            elif act == "flip":
                row[i] = index[(a, 1 - b)]
            else:
                row[i] = index[(a, 0)]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def parse_automaton_task(task: str):
    """'dfa12' -> 12: an arbitrary deterministic automaton on that many states, fixed by its own seed."""
    m = _re.fullmatch(r"dfa(\d+)", task)
    return int(m.group(1)) if m else None


def automaton_table(task: str, tokens: int = 3):
    """(tokens x states) transition table, every state reachable from state 0, and not a permutation automaton."""
    n = parse_automaton_task(task)
    rng = np.random.default_rng(20260920 + n)
    while True:
        table = rng.integers(0, n, size=(tokens, n))
        for t in range(tokens):
            if t == 0:
                table[t] = rng.permutation(n)
        seen, frontier = {0}, [0]
        while frontier:
            s0 = frontier.pop()
            for t in range(tokens):
                if int(table[t, s0]) not in seen:
                    seen.add(int(table[t, s0]))
                    frontier.append(int(table[t, s0]))
        collapsing = any(len(set(table[t].tolist())) not in (1, n) for t in range(tokens))
        if len(seen) == n and collapsing:
            return torch.from_numpy(table.astype(np.int64))


def build_automaton_problem(*, task: str, vocab_size: int, num_examples: int, input_seq_len: int, seed: int):
    n = 2 * parse_partial_task(task) if parse_partial_task(task) else parse_automaton_task(task)
    table = (partial_table(task) if parse_partial_task(task) else automaton_table(task)).numpy()
    tokens = table.shape[0]
    if vocab_size < max(n, tokens):
        raise ValueError(f"vocab_size={vocab_size} too small for {task}")
    rng = np.random.default_rng(seed)
    if parse_partial_task(task):
        inputs = np.where(rng.random((num_examples, input_seq_len)) < partial_rate(task), tokens - 1,
                          rng.integers(0, tokens - 1, size=(num_examples, input_seq_len))).astype(np.int64)
    else:
        inputs = rng.integers(0, tokens, size=(num_examples, input_seq_len)).astype(np.int64)
    labels = np.zeros_like(inputs)
    for e in range(num_examples):
        state, row, out = 0, inputs[e], labels[e]
        for t in range(input_seq_len):
            state = int(table[row[t], state])
            out[t] = state
    return DataSegment(inputs=torch.from_numpy(inputs), labels=torch.from_numpy(labels),
                       slices={"task": task, "order": n, "input_seq_len": input_seq_len})


class AutomatonTaskConfig(DataSegmentConfig):
    name: str = "automaton_task"
    task: str = "dfa12"
    vocab_size: int = 64

    def build(self, seed: int) -> DataSegment:
        return build_automaton_problem(task=self.task, vocab_size=self.vocab_size, num_examples=self.num_examples,
                                       input_seq_len=self.input_seq_len, seed=seed)


def parse_reset_task(task: str):
    """'a5r' -> 'a5': the group's generators, plus tokens that SET the state to a fixed element."""
    m = _re.fullmatch(r"([as]\d+)(r\d*|ff\d*)", task)
    return m.group(1) if m else None


def reset_spec(task: str):
    """(number of set tokens, probability of a set token at a position, the element each one sets)."""
    group = parse_reset_task(task)
    identity, gens, index = build_group(group)
    m = _re.fullmatch(r"[as]\d+(r|ff)(\d*)", task)
    rate = (int(m.group(2)) / 100) if m.group(2) else RESET_P
    if m.group(1) == "ff":
        return 2, rate, [identity, _compose(gens[0], identity)]
    return 1, rate, [identity]


def reset_tokens(task: str) -> int:
    n_set = reset_spec(task)[0]
    return len(build_group(parse_reset_task(task))[1]) + 1 + n_set


def build_reset_problem(*, task: str, vocab_size: int, num_examples: int, input_seq_len: int, seed: int):
    group = parse_reset_task(task)
    identity, gens, index = build_group(group)
    n_set, rate, targets = reset_spec(task)
    n_rel = len(gens) + 1
    if vocab_size < max(len(index), n_rel + n_set):
        raise ValueError(f"vocab_size={vocab_size} too small for {task}")
    rng = np.random.default_rng(seed)
    which = rng.random((num_examples, input_seq_len))
    sets = which < rate
    inputs = np.where(sets, n_rel + (rng.integers(0, n_set, size=(num_examples, input_seq_len)) if n_set > 1 else 0),
                      rng.integers(0, n_rel, size=(num_examples, input_seq_len))).astype(np.int64)
    labels = np.zeros_like(inputs)
    table = [identity] + list(gens)
    for e in range(num_examples):
        state, row, out = identity, inputs[e], labels[e]
        for t in range(input_seq_len):
            a = row[t]
            if a >= n_rel:
                state = targets[a - n_rel]
            elif a:
                state = _compose(table[a], state)
            out[t] = index[state]
    return DataSegment(inputs=torch.from_numpy(inputs), labels=torch.from_numpy(labels),
                       slices={"task": task, "order": len(index), "input_seq_len": input_seq_len})


class ResetConfig(DataSegmentConfig):
    name: str = "reset_problem"
    task: str = "a5r"
    vocab_size: int = 256

    def build(self, seed: int) -> DataSegment:
        return build_reset_problem(task=self.task, vocab_size=self.vocab_size, num_examples=self.num_examples,
                                   input_seq_len=self.input_seq_len, seed=seed)


def task_alphabet(task: str, n_tokens: int) -> list[int]:
    """Token ids that can occur in the task's inputs: all of them, except bytes absent from a text task's source."""
    if _re.fullmatch(r"[as]\d+t\d+", task):
        group, _ = parse_distractor_task(task)
        n_rel = len(build_group(group)[1]) + 1
        return list(range(n_rel)) + (n_rel + np.unique(_text_bytes())).tolist()
    return list(range(n_tokens))


def build_distractor_problem(*, task: str, vocab_size: int, num_examples: int, input_seq_len: int, seed: int):
    group, k = parse_distractor_task(task)
    identity, gens, index = build_group(group)
    n_rel = len(gens) + 1
    if vocab_size < max(len(index), n_rel + k):
        raise ValueError(f"vocab_size={vocab_size} too small for {task}")
    rng = np.random.default_rng(seed)
    relevant = rng.random((num_examples, input_seq_len)) < RELEVANT_P
    rel_tok = rng.integers(0, n_rel, size=(num_examples, input_seq_len))
    if _re.fullmatch(r"[as]\d+t\d+", task):
        if k != 256:
            raise ValueError("text distractors are bytes: K must be 256")
        text = _text_bytes()
        dis_tok = np.zeros((num_examples, input_seq_len), dtype=np.int64)
        for e in range(num_examples):
            n = int((~relevant[e]).sum())
            start = int(rng.integers(0, len(text) - n))
            dis_tok[e, ~relevant[e]] = n_rel + text[start:start + n]
    else:
        dis_tok = n_rel + rng.integers(0, k, size=(num_examples, input_seq_len))
    inputs = np.where(relevant, rel_tok, dis_tok).astype(np.int64)
    labels = np.zeros_like(inputs)
    table = [identity] + gens
    for e in range(num_examples):
        state = identity
        row, out = inputs[e], labels[e]
        for t in range(input_seq_len):
            a = row[t]
            if 0 < a < n_rel:
                state = _compose(table[a], state)
            out[t] = index[state]
    return DataSegment(inputs=torch.from_numpy(inputs), labels=torch.from_numpy(labels),
                       slices={"task": task, "order": len(index), "input_seq_len": input_seq_len})


class DistractorConfig(DataSegmentConfig):
    name: str = "distractor_problem"
    task: str = "a5d200"
    vocab_size: int = 256

    def build(self, seed: int) -> DataSegment:
        return build_distractor_problem(task=self.task, vocab_size=self.vocab_size, num_examples=self.num_examples,
                                        input_seq_len=self.input_seq_len, seed=seed)


def parse_modifier_task(task: str):
    """'a5m' -> 'a5'; None for any other task."""
    m = _re.fullmatch(r"([as]\d+)m", task)
    return m.group(1) if m else None


def modifier_tokens(task: str) -> int:
    return len(build_group(parse_modifier_task(task))[1]) + 3


def modifier_roles(task: str) -> dict:
    """Use symbol 0 for no operation, followed by generators, inverse and skip."""
    k = len(build_group(parse_modifier_task(task))[1])
    return {"noop": 0, "generators": list(range(1, k + 1)), "inv": k + 1, "skip": k + 2}


def _inverse(p: tuple[int, ...]) -> tuple[int, ...]:
    out = [0] * len(p)
    for i, j in enumerate(p):
        out[j] = i
    return tuple(out)


def build_modifier_problem(*, task: str, vocab_size: int, num_examples: int, input_seq_len: int, seed: int):
    group = parse_modifier_task(task)
    identity, gens, index = build_group(group)
    roles = modifier_roles(task)
    n_tok = roles["skip"] + 1
    if vocab_size < max(len(index), n_tok):
        raise ValueError(f"vocab_size={vocab_size} too small for {task}")
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, n_tok, size=(num_examples, input_seq_len)).astype(np.int64)
    labels = np.zeros_like(inputs)
    forward, backward = [identity] + gens, [identity] + [_inverse(g) for g in gens]
    inv, skip = roles["inv"], roles["skip"]
    for e in range(num_examples):
        state, prev = identity, -1
        row, out = inputs[e], labels[e]
        for t in range(input_seq_len):
            a = int(row[t])
            if 0 < a < inv and prev != skip:
                state = _compose((backward if prev == inv else forward)[a], state)
            out[t] = index[state]
            prev = a
    return DataSegment(inputs=torch.from_numpy(inputs), labels=torch.from_numpy(labels),
                       slices={"task": task, "order": len(index), "input_seq_len": input_seq_len})


class ModifierConfig(DataSegmentConfig):
    name: str = "modifier_problem"
    task: str = "a5m"
    vocab_size: int = 256

    def build(self, seed: int) -> DataSegment:
        return build_modifier_problem(task=self.task, vocab_size=self.vocab_size, num_examples=self.num_examples,
                                      input_seq_len=self.input_seq_len, seed=seed)
