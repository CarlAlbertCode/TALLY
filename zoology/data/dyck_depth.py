"""Dyck-1 bounded-depth tracking: persistent computation that is NOT a group action."""
from __future__ import annotations

import numpy as np
import torch

from zoology.data.utils import DataSegment, DataSegmentConfig

TOK_OPEN, TOK_CLOSE, TOK_NOOP = 1, 2, 3
VOCAB_SIZE = 16


class DyckDepthConfig(DataSegmentConfig):
    name: str = "dyck_depth"
    max_depth: int = 8
    open_prob: float = 0.5

    def build(self, seed: int) -> DataSegment:
        return build_dyck_depth(**self.model_dump(), seed=seed)


def build_dyck_depth(
    *, num_examples: int, input_seq_len: int, seed: int,
    max_depth: int = 8, open_prob: float = 0.5, vocab_size: int = VOCAB_SIZE, **kwargs,
) -> DataSegment:
    rng = np.random.default_rng(seed)
    inputs = np.empty((num_examples, input_seq_len), dtype=np.int64)
    labels = np.empty((num_examples, input_seq_len), dtype=np.int64)
    for row in range(num_examples):
        depth = 0
        draws = rng.random(input_seq_len)
        for t in range(input_seq_len):


            if draws[t] < open_prob:
                inputs[row, t] = TOK_OPEN
                depth = min(depth + 1, max_depth)
            else:
                inputs[row, t] = TOK_CLOSE
                depth = max(depth - 1, 0)
            labels[row, t] = depth
    return DataSegment(
        inputs=torch.from_numpy(inputs), labels=torch.from_numpy(labels),
        slices={"input_seq_len": input_seq_len, "max_depth": max_depth},
    )
