"""Signed-permutation forward pass with a continuous surrogate gradient."""
from __future__ import annotations

import torch

from zoology.mixers.tally_orbit import OrbitField, householder_pair, prefix_operator_scan


class ExactOrbitField(OrbitField):
    """OrbitField whose forward pass executes exact frame maps, with straight-through gradients."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer("subspace", torch.empty(0), persistent=True)
        self.register_buffer("frame", torch.empty(0), persistent=True)
        self.straight_through = True
        self.chunk = 1 << 16
        self.last_snap_residual: float | None = None
        self._penalty: torch.Tensor | None = None


    def set_frame(self, V: torch.Tensor, P: torch.Tensor) -> None:
        """V: (dim, r) subspace basis; P: (r, m) frame axes."""
        self.subspace = V.to(dtype=torch.float32, device=self.start.device).contiguous()
        self.frame = P.to(dtype=torch.float32, device=self.start.device).contiguous()

    @property
    def has_frame(self) -> bool:
        return self.frame.numel() > 0


    def _frame_state(self, ops: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """Exact state: snap each operator to a frame map, compose the maps as integers, act on the start."""
        V, P = self.subspace.double(), self.frame.double()
        m = P.shape[1]
        B, L = ops.shape[:2]
        a0 = torch.linalg.pinv(P) @ (V.T @ start.double())
        ident = torch.arange(m, device=ops.device)
        carry_p = carry_s = None
        worst, out, penalties = 0.0, [], []
        for lo in range(0, L, self.chunk):
            acts = V.T @ ops[:, lo:lo + self.chunk].double() @ V
            score = torch.einsum("ri,blrj->blij", P, acts @ P)
            idx = score.abs().argmax(-2)
            sign = torch.sign(torch.gather(score, -2, idx.unsqueeze(-2)).squeeze(-2))
            sign = torch.where(sign == 0, torch.ones_like(sign), sign)
            images = (sign.unsqueeze(-2) * P[:, idx].permute(1, 2, 0, 3)).detach()
            gap = acts @ P - images
            penalties.append((gap ** 2).mean())
            with torch.no_grad():
                worst = max(worst, float(gap.norm(dim=-2).max()))
            perm, sgn, shift, n = idx, sign, 1, idx.shape[1]
            while shift < n:
                older_p = torch.cat([ident.expand(B, shift, m), perm[:, :-shift]], dim=1)
                older_s = torch.cat([torch.ones(B, shift, m, device=ops.device, dtype=sgn.dtype), sgn[:, :-shift]], dim=1)
                sgn = torch.gather(sgn, -1, older_p) * older_s
                perm = torch.gather(perm, -1, older_p)
                shift *= 2
            if carry_p is not None:
                older_p = carry_p.unsqueeze(1).expand_as(perm)
                sgn = torch.gather(sgn, -1, older_p) * carry_s.unsqueeze(1).expand_as(sgn)
                perm = torch.gather(perm, -1, older_p)
            carry_p, carry_s = perm[:, -1], sgn[:, -1]
            a = a0.expand(B, perm.shape[1], m)
            b = torch.zeros_like(a).scatter_add_(-1, perm, a * sgn)
            out.append((b @ P.T) @ V.T)
        self.last_snap_residual = worst
        self._penalty = torch.stack(penalties).mean() if penalties else None
        return torch.cat(out, dim=1).to(ops.dtype)

    def frame_penalty(self) -> torch.Tensor:
        """Mean squared distance of the token actions from the frame maps they snap to (zero when exactly on it)."""
        if self._penalty is None:
            return torch.zeros((), device=self.start.device)
        return self._penalty.to(self.start.dtype)

    def forward(self, hidden: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        raw = self.operator_head(self.head_input(hidden)).float()
        u, v = raw.chunk(2, dim=-1)
        ops = householder_pair(u, v, beta=self.beta)
        start = self.start.float() / self.start.float().norm().clamp_min(1e-6)
        continuous = prefix_operator_scan(ops) @ start
        if self.has_frame:
            exact = self._frame_state(ops, start)

            state = exact.detach() + (continuous - continuous.detach()) if self.straight_through else exact
        else:
            state = continuous
        self.last_state = state.detach()
        self.last_continuous = continuous if self.training else None
        self.last_forward_state = state if self.training else None
        shaped = hidden + self.read(self.state_norm(state).to(hidden.dtype))
        return self.inner(shaped, *args, **kwargs)
