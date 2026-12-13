"""GRU and LSTM mixers."""
from __future__ import annotations

import torch
from torch import nn


class _RecurrentBaseline(nn.Module):
    cell_cls: type[nn.Module]

    def __init__(self, d_model: int, hidden_size: int | None = None,
                 num_layers: int = 1, layer_idx: int | None = None, **kwargs) -> None:
        super().__init__()
        self.hidden_size = hidden_size or d_model
        self.num_layers = num_layers
        self.rnn = self.cell_cls(
            input_size=d_model, hidden_size=self.hidden_size,
            num_layers=num_layers, batch_first=True, bias=True,
        )
        self.out = nn.Linear(self.hidden_size, d_model)

    def forward(self, hidden: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        y, _ = self.rnn(hidden.float())
        return self.out(y).to(hidden.dtype)

    def state_size(self, sequence_length: int = 2048, **kwargs) -> int:

        per_state = self.num_layers * self.hidden_size
        return per_state * (2 if self.cell_cls is nn.LSTM else 1)


class GRUMixer(_RecurrentBaseline):
    cell_cls = nn.GRU


class LSTMMixer(_RecurrentBaseline):
    cell_cls = nn.LSTM
