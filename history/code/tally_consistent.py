"""Consistent transport: an orthogonal transport trained to make its relation error small."""
from __future__ import annotations

import torch
from torch import nn

from zoology.config import ModuleConfig
from zoology.mixers.tally_orbit import householder_pair, prefix_operator_scan


class ConsistentOrbitField(nn.Module):
    def __init__(self, d_model: int, inner: ModuleConfig | dict, dim: int = 8,
                 consistency_weight: float = 1.0, ramp_end: int = 400, layers: list[int] | None = None,
                 layer_idx: int | None = None) -> None:
        super().__init__()
        inner_config = inner if isinstance(inner, ModuleConfig) else ModuleConfig(**inner)
        self.inner = inner_config.instantiate(d_model=d_model, layer_idx=layer_idx)
        self.dim = int(dim)
        self.active = layers is None or layer_idx is None or int(layer_idx) in {int(l) for l in layers}
        self.consistency_weight = float(consistency_weight)
        self.ramp_end = int(ramp_end)
        self.input_norm = nn.LayerNorm(d_model)
        self.operator_head = nn.Linear(d_model, 2 * self.dim)
        self.start = nn.Parameter(torch.randn(self.dim) * 0.5)
        self.state_norm = nn.LayerNorm(self.dim)
        self.read = nn.Linear(self.dim, d_model)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.register_buffer("train_steps", torch.zeros((), dtype=torch.long))
        self.wants_targets = True
        self.current_targets: torch.Tensor | None = None
        self._states: torch.Tensor | None = None
        self.last_state: torch.Tensor | None = None
        self.last_consistency: dict[str, float] = {}

    def forward(self, hidden: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not self.active:
            return self.inner(hidden, *args, **kwargs)
        if self.training:
            self.train_steps += 1
        raw = self.operator_head(self.input_norm(hidden)).float()
        u, v = raw.chunk(2, dim=-1)
        prefix = prefix_operator_scan(householder_pair(u, v, beta=2.0))
        start = self.start.float() / self.start.float().norm().clamp_min(1e-6)
        state = prefix @ start
        self._states = state if self.training else None
        self.last_state = state.detach()
        shaped = hidden + self.read(self.state_norm(state).to(hidden.dtype))
        return self.inner(shaped, *args, **kwargs)

    @staticmethod
    def fisher_ratio(states: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        z = states.reshape(-1, states.shape[-1])
        y = labels.reshape(-1).long()
        k = int(y.max()) + 1
        counts = torch.zeros(k, device=z.device).index_add_(0, y, torch.ones_like(y, dtype=z.dtype))
        sums = torch.zeros(k, z.shape[-1], device=z.device, dtype=z.dtype).index_add_(0, y, z)
        present = counts > 0
        means = sums[present] / counts[present].unsqueeze(-1)
        centered = z - (sums / counts.clamp_min(1).unsqueeze(-1))[y]
        within = (centered ** 2).sum(-1).mean()
        between = ((means - means.mean(0)) ** 2).sum(-1).mean()
        ratio = within / between.clamp_min(1e-12)
        return ratio, {"within": float(within.detach()), "between": float(between.detach()),
                       "max_deviation": float(centered.detach().norm(dim=-1).max())}

    def get_auxiliary_loss(self):
        if not self.training or not self.active or self._states is None or self.current_targets is None:
            return torch.zeros((), device=self.start.device)
        ratio, stats = self.fisher_ratio(self._states, self.current_targets)
        self.last_consistency = stats
        self._states = None
        w = self.consistency_weight * min(1.0, int(self.train_steps) / max(1, self.ramp_end))
        return w * ratio

    def state_size(self, batch_size: int = 1, sequence_length: int = 2048) -> int:
        import inspect
        extra = self.dim
        if not hasattr(self.inner, "state_size"):
            return extra
        accepted = inspect.signature(self.inner.state_size).parameters
        kwargs = {}
        if "sequence_length" in accepted:
            kwargs["sequence_length"] = sequence_length
        if "batch_size" in accepted:
            kwargs["batch_size"] = batch_size
        inner = self.inner.state_size(**kwargs) if kwargs else self.inner.state_size(sequence_length)
        return (0 if inner is None else inner) + extra
