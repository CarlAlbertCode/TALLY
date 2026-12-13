"""Input-conditioned transport and batch-prototype loss."""
from __future__ import annotations

import torch
from torch import nn

from zoology.config import ModuleConfig


def householder_pair(
    u: torch.Tensor, v: torch.Tensor, beta: float = 2.0
) -> torch.Tensor:
    """Reflection pair; beta=2 gives Householder reflections."""
    dim = u.shape[-1]
    eye = torch.eye(dim, device=u.device, dtype=u.dtype)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    hu = eye - beta * u.unsqueeze(-1) * u.unsqueeze(-2)
    hv = eye - beta * v.unsqueeze(-1) * v.unsqueeze(-2)
    return hu @ hv


def prototype_collapse_loss(state: torch.Tensor, labels: torch.Tensor, tau: float) -> torch.Tensor:
    """Cross-entropy over -|s - c_k|^2 / tau, where c_k is the batch mean of the states labelled k."""
    s = state.reshape(-1, state.shape[-1]).float()
    y = labels.reshape(-1)
    keep = y >= 0
    s, y = s[keep], y[keep]
    _, inv = torch.unique(y, return_inverse=True)
    k = int(inv.max()) + 1
    sums = torch.zeros(k, s.shape[1], device=s.device, dtype=s.dtype).index_add_(0, inv, s)
    centres = sums / torch.bincount(inv, minlength=k).clamp_min(1).unsqueeze(1).to(s.dtype)
    d2 = torch.cdist(s, centres).pow(2)
    return nn.functional.cross_entropy(-d2 / tau, inv)


def prefix_operator_scan(operators: torch.Tensor) -> torch.Tensor:
    """Causal prefix products P_t = Q_t ... Q_0 (Hillis-Steele scan, log2(N) rounds)."""
    prefix = operators
    length = operators.shape[1]
    shift = 1
    while shift < length:
        shifted = torch.cat(
            [
                torch.eye(
                    operators.shape[-1], device=operators.device, dtype=operators.dtype
                ).expand(operators.shape[0], shift, -1, -1),
                prefix[:, :-shift],
            ],
            dim=1,
        )
        prefix = prefix @ shifted
        shift *= 2
    return prefix


def prefix_affine_scan(operators: torch.Tensor, offsets: torch.Tensor):
    """Prefix composition of the affine maps ``s -> A_t s + b_t``, by the same log-depth doubling."""
    A, b = operators, offsets
    length, width = A.shape[1], A.shape[-1]
    eye = torch.eye(width, device=A.device, dtype=A.dtype)
    shift = 1
    while shift < length:
        older_A = torch.cat([eye.expand(A.shape[0], shift, -1, -1), A[:, :-shift]], dim=1)
        older_b = torch.cat([torch.zeros(b.shape[0], shift, width, device=b.device, dtype=b.dtype),
                             b[:, :-shift]], dim=1)
        b = (A @ older_b.unsqueeze(-1)).squeeze(-1) + b
        A = A @ older_A
        shift *= 2
    return A, b


def chunked_state_scan(
    operators: torch.Tensor, start: torch.Tensor, chunk: int = 256
) -> torch.Tensor:
    """States Q_t ... Q_0 s_start, scanned chunk by chunk with the last state carried across chunks."""
    length = operators.shape[1]
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    carry = start.reshape(*([1] * (operators.dim() - 3)), 1, start.shape[-1], 1)
    if length <= chunk:
        return (prefix_operator_scan(operators) @ carry).squeeze(-1)
    out = []
    for lo in range(0, length, chunk):
        states = (prefix_operator_scan(operators[:, lo:lo + chunk]) @ carry).squeeze(-1)
        out.append(states)
        carry = states[..., -1, :].unsqueeze(-2).unsqueeze(-1)
    return torch.cat(out, dim=-2)


def apply_reflection(state: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """H(v) s = s - 2 (v.s / v.v) v, in O(d)."""
    scale = (v * state).sum(-1, keepdim=True) / (v * v).sum(-1, keepdim=True).clamp_min(1e-12)
    return state - 2.0 * scale * v


def orbit_step(state: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """One recurrent step H(v1) H(v2) s (reflect by v2 first, matching householder_pair)."""
    return apply_reflection(apply_reflection(state, v2), v1)


class OrbitField(nn.Module):
    """Input-selected orthogonal transition placed before an inner sequence mixer."""

    def __init__(
        self,
        d_model: int,
        inner: ModuleConfig | dict,
        dim: int = 8,
        operator: str = "householder2",
        beta: float = 2.0,
        scan_chunk: int = 256,
        layer_idx: int | None = None,
        quiet_start: bool = False,
        context_kernel: int = 0,
        collapse_weight: float = 0.0,
        collapse_tau: float = 0.1,
        collapse_targets: str = "labels",
        collapse_confidence: float = 0.0,
        collapse_start_step: int = 0,
        reset_gate: bool = False,
        reset_anchors: int = 0,
        reset_axiswise: bool = False,
    ) -> None:
        super().__init__()
        if dim < 3:
            raise ValueError(
                f"dim must be at least 3 for non-commuting rotations, got {dim}"
            )
        inner_config = inner if isinstance(inner, ModuleConfig) else ModuleConfig(**inner)
        self.inner = inner_config.instantiate(d_model=d_model, layer_idx=layer_idx)
        if operator not in {"householder2", "householder1", "dense", "identity"}:
            raise ValueError(f"unknown operator {operator!r}")
        self.dim = dim
        self.scan_chunk = int(scan_chunk)
        self.operator = operator
        self.beta = float(beta)
        self.input_norm = nn.LayerNorm(d_model)
        if operator == "dense":
            width = dim * dim
        else:
            width = 2 * dim
        self.operator_head = nn.Linear(d_model, width)
        self.quiet_start = bool(quiet_start)
        if self.quiet_start:

            if operator != "householder2":
                raise ValueError("quiet_start is defined for the householder2 operator")
            with torch.no_grad():
                nn.init.normal_(self.operator_head.weight, std=0.02)
                nn.init.zeros_(self.operator_head.bias)
                self.operator_head.weight[dim:] = self.operator_head.weight[:dim]
            self.operator_head._no_reinit = True
        self.context_kernel = int(context_kernel)
        if self.context_kernel > 0:

            self.context = nn.Conv1d(d_model, d_model, self.context_kernel)
        self.collapse_weight, self.collapse_tau = float(collapse_weight), float(collapse_tau)
        if collapse_targets not in ("labels", "predictions"):
            raise ValueError(f"collapse_targets must be 'labels' or 'predictions', not {collapse_targets!r}")
        self.collapse_targets = collapse_targets

        self.collapse_confidence, self.collapse_start_step = float(collapse_confidence), int(collapse_start_step)
        self._collapse_steps = 0
        if self.collapse_weight > 0 and layer_idx in (None, 0) and collapse_targets == "predictions":

            self.wants_prediction_targets = True
            self.current_targets = None
            self._collapse_state = None
            self.get_auxiliary_loss = self._pop_prediction_collapse_loss
        elif self.collapse_weight > 0 and layer_idx in (None, 0):

            self.wants_state_targets = True
            self.current_targets = None
            self._collapse_loss = None
            self.get_auxiliary_loss = self._pop_collapse_loss
        self.reset_gate = bool(reset_gate)
        if self.reset_gate:


            self.gate_head = nn.Linear(d_model, dim if reset_axiswise else 1)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.constant_(self.gate_head.bias, 3.0)
            self.gate_head._no_reinit = True
            self.reset_anchors = int(reset_anchors)
            if self.reset_anchors:


                self.anchors = nn.Parameter(torch.randn(self.reset_anchors, dim) * 0.5)
                self.anchor_head = nn.Linear(d_model, self.reset_anchors)
                self.anchor_head._no_reinit = True
        self.start = nn.Parameter(torch.randn(dim) * 0.5)
        self.state_norm = nn.LayerNorm(dim)
        self.read = nn.Linear(dim, d_model)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.last_state: torch.Tensor | None = None

    def head_input(self, hidden: torch.Tensor) -> torch.Tensor:
        """Input of the operator head: the normalised input, plus the causal context when configured."""
        z = self.input_norm(hidden)
        if self.context_kernel > 0:
            c = self.context(nn.functional.pad(z.transpose(1, 2), (self.context_kernel - 1, 0))).transpose(1, 2)
            z = z + nn.functional.gelu(c)
        return z

    def forward(self, hidden: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        z = self.head_input(hidden)
        raw = self.operator_head(z).float()
        if self.operator == "householder2":
            u, v = raw.chunk(2, dim=-1)
            operators = householder_pair(u, v, beta=self.beta)
        elif self.operator == "householder1":
            u = raw[..., : self.dim]
            u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            eye = torch.eye(self.dim, device=raw.device, dtype=raw.dtype)
            operators = eye - 2.0 * u.unsqueeze(-1) * u.unsqueeze(-2)
        elif self.operator == "dense":
            operators = raw.reshape(*raw.shape[:-1], self.dim, self.dim)
            operators = operators / (self.dim ** 0.5)
        else:
            operators = torch.eye(self.dim, device=raw.device, dtype=raw.dtype).expand(
                *raw.shape[:-1], self.dim, self.dim
            ).contiguous() + 0.0 * raw[..., : 1].unsqueeze(-1)
        start = self.start.float() / self.start.float().norm().clamp_min(1e-6)
        if self.reset_gate:
            gate = torch.sigmoid(self.gate_head(z).float())
            if getattr(self, "reset_anchors", 0):
                anchors = self.anchors.float() / self.anchors.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                target = torch.softmax(self.anchor_head(z).float(), dim=-1) @ anchors
            else:
                target = start


            prefix, offset = prefix_affine_scan(gate.unsqueeze(-1) * operators, (1 - gate) * target)
            state = (prefix @ start) + offset
            self.last_gate = gate.detach()
        else:
            prefix = prefix_operator_scan(operators)
            state = prefix @ start
        self.last_state = state.detach()
        if getattr(self, "wants_prediction_targets", False) and self.training:
            self._collapse_state = state
        if getattr(self, "wants_state_targets", False) and self.training and self.current_targets is not None:
            self._collapse_loss = self.collapse_weight * prototype_collapse_loss(state, self.current_targets,
                                                                                 self.collapse_tau)
        shaped = hidden + self.read(self.state_norm(state).to(hidden.dtype))
        return self.inner(shaped, *args, **kwargs)

    def _pop_prediction_collapse_loss(self) -> torch.Tensor:
        out = self.start.new_zeros(())
        self._collapse_steps += 1
        if (self._collapse_state is not None and self.current_targets is not None
                and self._collapse_steps > self.collapse_start_step and int((self.current_targets >= 0).sum()) > 1):
            out = self.collapse_weight * prototype_collapse_loss(self._collapse_state, self.current_targets,
                                                                 self.collapse_tau)
        self._collapse_state, self.current_targets = None, None
        return out

    def _pop_collapse_loss(self) -> torch.Tensor:
        out = self._collapse_loss if self._collapse_loss is not None else self.start.new_zeros(())
        self._collapse_loss, self.current_targets = None, None
        return out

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
