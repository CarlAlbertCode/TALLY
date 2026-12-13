"""Crystal transport trained continuously and executed exactly."""
from __future__ import annotations

import itertools

import torch
from torch import nn

from zoology.config import ModuleConfig
from zoology.mixers.tally_orbit import householder_pair, prefix_operator_scan


def crystal_directions(dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(unit directions (K, dim), exact reflection matrices (K, dim, dim) with entries in {0, +-1})."""
    vecs = [torch.eye(dim)[i] for i in range(dim)]
    for i, j in itertools.combinations(range(dim), 2):
        for s in (1.0, -1.0):
            v = torch.zeros(dim)
            v[i], v[j] = 1.0, s
            vecs.append(v)
    raw = torch.stack(vecs)
    eye = torch.eye(dim)
    sq = (raw * raw).sum(-1)

    refl = eye - (2.0 / sq).view(-1, 1, 1) * raw.unsqueeze(-1) * raw.unsqueeze(-2)
    assert torch.equal(refl, refl.round()), "crystal reflections must be exactly integer"
    return raw / raw.norm(dim=-1, keepdim=True), refl


class CrystalOrbitField(nn.Module):
    def __init__(self, d_model: int, inner: ModuleConfig | dict, dim: int = 8,
                 crystal_weight: float = 1.0, ramp_start: int = 900, ramp_end: int = 2800,
                 layers: list[int] | None = None, layer_idx: int | None = None) -> None:
        super().__init__()
        inner_config = inner if isinstance(inner, ModuleConfig) else ModuleConfig(**inner)
        self.inner = inner_config.instantiate(d_model=d_model, layer_idx=layer_idx)
        self.dim = int(dim)
        self.active = layers is None or layer_idx is None or int(layer_idx) in {int(l) for l in layers}
        self.crystal_weight = float(crystal_weight)
        self.ramp_start, self.ramp_end = int(ramp_start), int(ramp_end)
        self.input_norm = nn.LayerNorm(d_model)
        self.operator_head = nn.Linear(d_model, 2 * self.dim)
        start = torch.arange(1, self.dim + 1, dtype=torch.float32)
        self.register_buffer("start", start / start.norm())
        units, refl = crystal_directions(self.dim)
        self.register_buffer("units", units)
        self.register_buffer("reflections", refl)
        self.state_norm = nn.LayerNorm(self.dim)
        self.read = nn.Linear(self.dim, d_model)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.register_buffer("train_steps", torch.zeros((), dtype=torch.long))
        self.snap = False
        self._aux = None
        self.last_state: torch.Tensor | None = None
        self.last_crystal_error: torch.Tensor | None = None

    def crystal_weight_now(self) -> float:
        t = int(self.train_steps)
        if t <= self.ramp_start:
            return 0.0
        return self.crystal_weight * min(1.0, (t - self.ramp_start) / max(1, self.ramp_end - self.ramp_start))

    def operators(self, hidden: torch.Tensor) -> torch.Tensor:
        raw = self.operator_head(self.input_norm(hidden)).float()
        u, v = raw.chunk(2, dim=-1)
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos2_u = (u @ self.units.T) ** 2
        cos2_v = (v @ self.units.T) ** 2
        err = torch.stack([1 - cos2_u.max(-1).values, 1 - cos2_v.max(-1).values], dim=-1)
        self.last_crystal_error = err.detach()
        if self.training:
            self._aux = err.mean()
        if self.snap:
            iu, iv = cos2_u.argmax(-1), cos2_v.argmax(-1)
            return self.reflections[iu] @ self.reflections[iv]
        return householder_pair(u, v, beta=2.0)

    def forward(self, hidden: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not self.active:
            return self.inner(hidden, *args, **kwargs)
        if self.training:
            self.train_steps += 1
        ops = self.operators(hidden)
        prefix = prefix_operator_scan(ops)
        state = prefix @ self.start.to(prefix.dtype)
        self.last_state = state.detach()
        shaped = hidden + self.read(self.state_norm(state).to(hidden.dtype))
        return self.inner(shaped, *args, **kwargs)

    def get_auxiliary_loss(self):
        if not self.training or self._aux is None:
            return torch.zeros((), device=self.start.device)
        aux, self._aux = self._aux, None
        return self.crystal_weight_now() * aux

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


class CrystalMixField(nn.Module):
    """Select crystal directions with a smooth annealed mixture."""

    def __init__(self, d_model: int, inner: ModuleConfig | dict, dim: int = 8, tau_start: float = 1.0,
                 tau_end: float = 0.02, anneal_end: int = 3000, consistency_weight: float = 1.0,
                 consistency_ramp: int = 400, layers: list[int] | None = None, layer_idx: int | None = None) -> None:
        super().__init__()
        inner_config = inner if isinstance(inner, ModuleConfig) else ModuleConfig(**inner)
        self.inner = inner_config.instantiate(d_model=d_model, layer_idx=layer_idx)
        self.dim = int(dim)
        self.active = layers is None or layer_idx is None or int(layer_idx) in {int(l) for l in layers}
        self.tau_start, self.tau_end, self.anneal_end = float(tau_start), float(tau_end), int(anneal_end)
        self.consistency_weight, self.consistency_ramp = float(consistency_weight), int(consistency_ramp)
        units, refl = crystal_directions(self.dim)
        self.register_buffer("units", units)
        self.register_buffer("reflections", refl)
        self.k = units.shape[0]
        self.input_norm = nn.LayerNorm(d_model)
        self.selector = nn.Linear(d_model, 2 * self.k)
        start = torch.arange(1, self.dim + 1, dtype=torch.float32)
        self.register_buffer("start", start / start.norm())
        self.state_norm = nn.LayerNorm(self.dim)
        self.read = nn.Linear(self.dim, d_model)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.register_buffer("train_steps", torch.zeros((), dtype=torch.long))
        self.snap = False
        self.wants_targets = True
        self.current_targets: torch.Tensor | None = None
        self._states = None
        self.last_state: torch.Tensor | None = None
        self.last_crystal_error: torch.Tensor | None = None

    def tau(self) -> float:
        frac = min(1.0, int(self.train_steps) / max(1, self.anneal_end))
        return float(self.tau_start * (self.tau_end / self.tau_start) ** frac)

    def operators(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.selector(self.input_norm(hidden)).float()
        lu, lv = logits.chunk(2, dim=-1)
        if self.snap:
            return self.reflections[lu.argmax(-1)] @ self.reflections[lv.argmax(-1)]
        t = self.tau()
        wu, wv = (lu / t).softmax(-1), (lv / t).softmax(-1)
        self.last_crystal_error = torch.stack([1 - wu.max(-1).values, 1 - wv.max(-1).values], -1).detach()
        u, v = wu @ self.units, wv @ self.units
        return householder_pair(u, v, beta=2.0)

    def forward(self, hidden: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not self.active:
            return self.inner(hidden, *args, **kwargs)
        if self.training:
            self.train_steps += 1
        ops = self.operators(hidden)
        state = prefix_operator_scan(ops) @ self.start
        if self.snap:
            self.last_crystal_error = torch.zeros(1, device=state.device)
        self._states = state if self.training else None
        self.last_state = state.detach()
        shaped = hidden + self.read(self.state_norm(state).to(hidden.dtype))
        return self.inner(shaped, *args, **kwargs)

    def get_auxiliary_loss(self):
        if not self.training or not self.active or self._states is None or self.current_targets is None \
                or self.consistency_weight == 0.0:
            self._states = None
            return torch.zeros((), device=self.start.device)
        from zoology.mixers.tally_consistent import ConsistentOrbitField
        ratio, _ = ConsistentOrbitField.fisher_ratio(self._states, self.current_targets)
        self._states = None
        return self.consistency_weight * min(1.0, int(self.train_steps) / max(1, self.consistency_ramp)) * ratio

    def state_size(self, batch_size: int = 1, sequence_length: int = 2048) -> int:
        return CrystalOrbitField.state_size(self, batch_size, sequence_length)
