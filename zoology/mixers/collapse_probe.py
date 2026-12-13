"""The state-collapse loss applied to any mixer's layer-0 output (the control without a transport)."""
from __future__ import annotations

import torch
from torch import nn

from zoology.config import ModuleConfig
from zoology.mixers.tally_orbit import prototype_collapse_loss


class CollapseProbe(nn.Module):
    def __init__(self, d_model: int, inner: ModuleConfig | dict, collapse_weight: float = 1.0,
                 collapse_tau: float = 0.1, layer_idx: int | None = None) -> None:
        super().__init__()
        inner_config = inner if isinstance(inner, ModuleConfig) else ModuleConfig(**inner)
        self.inner = inner_config.instantiate(d_model=d_model, layer_idx=layer_idx)
        self.collapse_weight, self.collapse_tau = float(collapse_weight), float(collapse_tau)
        if self.collapse_weight > 0 and layer_idx in (None, 0):
            self.wants_state_targets = True
            self.current_targets = None
            self._collapse_loss = None
            self.get_auxiliary_loss = self._pop_collapse_loss

    def forward(self, hidden: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        out = self.inner(hidden, *args, **kwargs)
        if getattr(self, "wants_state_targets", False) and self.training and self.current_targets is not None:
            unit = nn.functional.normalize(out.float(), dim=-1)
            self._collapse_loss = self.collapse_weight * prototype_collapse_loss(unit, self.current_targets,
                                                                                 self.collapse_tau)
        return out

    def _pop_collapse_loss(self) -> torch.Tensor:
        out = self._collapse_loss if self._collapse_loss is not None else \
            next(self.parameters()).new_zeros(())
        self._collapse_loss, self.current_targets = None, None
        return out

    def state_size(self, *args, **kwargs):
        return self.inner.state_size(*args, **kwargs) if hasattr(self.inner, "state_size") else None
