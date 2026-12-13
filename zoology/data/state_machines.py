"""Small, auditable state-machine families for the TALLY ICLR protocol."""
from __future__ import annotations

from typing import Literal

import numpy as np
import torch

from zoology.config import DataSegmentConfig
from zoology.data.utils import DataSegment


Family = Literal["parity", "modulo", "flip_flop", "overwrite_stale", "permutation_s3"]
FAMILIES: tuple[str, ...] = (
    "parity",
    "modulo",
    "flip_flop",
    "overwrite_stale",
    "permutation_s3",
)
VOCAB_SIZE = 16


class StateMachineConfig(DataSegmentConfig):
    name: str = "iclr_state_machine"
    family: Family = "parity"
    modulus: int = 3
    vocab_size: int = VOCAB_SIZE

    def build(self, seed: int) -> DataSegment:
        return build_state_machine(
            family=self.family,
            modulus=self.modulus,
            vocab_size=self.vocab_size,
            num_examples=self.num_examples,
            input_seq_len=self.input_seq_len,
            seed=seed,
        )


def _cumulative_modulo(inputs: np.ndarray, modulus: int) -> np.ndarray:
    return np.mod(np.cumsum(inputs, axis=1), modulus)


def _flip_flop(rng: np.random.Generator, examples: int, length: int) -> tuple[np.ndarray, np.ndarray]:


    inputs = rng.choice(3, size=(examples, length), p=(0.84, 0.08, 0.08)).astype(np.int64)
    inputs[:, 0] = rng.integers(1, 3, size=examples)
    labels = np.zeros_like(inputs)
    state = np.zeros(examples, dtype=np.int64)
    for step in range(length):
        state = np.where(inputs[:, step] == 1, 0, state)
        state = np.where(inputs[:, step] == 2, 1, state)
        labels[:, step] = state
    return inputs, labels


def _overwrite_stale(
    rng: np.random.Generator, examples: int, length: int
) -> tuple[np.ndarray, np.ndarray]:


    inputs = rng.choice(
        5, size=(examples, length), p=(0.52, 0.09, 0.09, 0.15, 0.15)
    ).astype(np.int64)
    inputs[:, 0] = rng.integers(1, 3, size=examples)
    labels = np.zeros_like(inputs)
    state = np.zeros(examples, dtype=np.int64)
    for step in range(length):
        state = np.where(inputs[:, step] == 1, 0, state)
        state = np.where(inputs[:, step] == 2, 1, state)
        labels[:, step] = state
    return inputs, labels


_S3_ELEMENTS = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)
_S3_TO_ID = {element: index for index, element in enumerate(_S3_ELEMENTS)}
_S3_ACTIONS = (
    (0, 1, 2),
    (1, 0, 2),
    (1, 2, 0),
)


def _compose(left: tuple[int, int, int], right: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return ``left o right`` for permutations represented by their images."""
    return tuple(left[right[index]] for index in range(3))


def _permutation_s3(
    rng: np.random.Generator, examples: int, length: int
) -> tuple[np.ndarray, np.ndarray]:
    inputs = rng.choice(3, size=(examples, length), p=(0.35, 0.35, 0.30)).astype(np.int64)
    labels = np.zeros_like(inputs)
    for example in range(examples):
        state = _S3_ACTIONS[0]
        for step in range(length):
            state = _compose(_S3_ACTIONS[int(inputs[example, step])], state)
            labels[example, step] = _S3_TO_ID[state]
    return inputs, labels


def build_state_machine(
    *,
    family: str,
    modulus: int,
    vocab_size: int,
    num_examples: int,
    input_seq_len: int,
    seed: int,
) -> DataSegment:
    if family not in FAMILIES:
        raise ValueError(f"unknown state-machine family {family!r}; expected one of {FAMILIES}")
    if num_examples <= 0 or input_seq_len <= 0:
        raise ValueError("num_examples and input_seq_len must be positive")
    if not 2 <= modulus <= vocab_size:
        raise ValueError("modulus must lie between 2 and vocab_size")
    if vocab_size < VOCAB_SIZE:
        raise ValueError(f"vocab_size must be at least {VOCAB_SIZE}")

    rng = np.random.default_rng(seed)
    if family == "parity":
        inputs = rng.integers(0, 2, size=(num_examples, input_seq_len), dtype=np.int64)
        labels = _cumulative_modulo(inputs, 2)
    elif family == "modulo":


        inputs = rng.integers(0, 2, size=(num_examples, input_seq_len), dtype=np.int64)
        labels = _cumulative_modulo(inputs, modulus)
    elif family == "flip_flop":
        inputs, labels = _flip_flop(rng, num_examples, input_seq_len)
    elif family == "overwrite_stale":
        inputs, labels = _overwrite_stale(rng, num_examples, input_seq_len)
    else:
        inputs, labels = _permutation_s3(rng, num_examples, input_seq_len)

    return DataSegment(
        inputs=torch.from_numpy(inputs),
        labels=torch.from_numpy(labels),
        slices={
            "family": family,
            "input_seq_len": input_seq_len,
            "modulus": modulus if family == "modulo" else 0,
        },
    )
