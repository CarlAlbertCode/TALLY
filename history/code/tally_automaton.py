"""Automaton field with states in a finite factored set."""
from __future__ import annotations

import contextlib

import torch
from torch import nn
from torch.nn import functional as F

from zoology.config import ModuleConfig


def harden(logits: torch.Tensor) -> torch.Tensor:
    """Column-one-hot 0/1 transition matrices from logits, with a straight-through gradient."""
    soft = logits.softmax(dim=-2)
    idx = logits.argmax(dim=-2, keepdim=True)
    hard = torch.zeros_like(soft).scatter_(-2, idx, 1.0)
    return hard + (soft - soft.detach())


def sinkhorn(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """Doubly-stochastic relaxation of a permutation, by alternating row and column normalisation."""
    x = logits - logits.logsumexp(dim=-2, keepdim=True)
    for _ in range(iters):
        x = x - x.logsumexp(dim=-1, keepdim=True)
        x = x - x.logsumexp(dim=-2, keepdim=True)
    return x.exp()


def hard_permutations(logits: torch.Tensor) -> torch.Tensor:
    """Exact permutation matrices from logits (Hungarian forward, Sinkhorn gradient)."""
    from scipy.optimize import linear_sum_assignment
    flat = logits.reshape(-1, logits.shape[-2], logits.shape[-1])
    hard = torch.zeros_like(flat)
    cost = (-flat).detach().cpu().numpy()
    for i in range(flat.shape[0]):
        rows, cols = linear_sum_assignment(cost[i])
        hard[i, rows, cols] = 1.0
    hard = hard.reshape(logits.shape)
    soft = sinkhorn(logits)
    return hard + (soft - soft.detach())


def to_index(operators: torch.Tensor) -> torch.Tensor:
    """The index form ``f[..., j] = i`` of column-one-hot matrices ``op[..., i, j] = 1``."""
    return operators.argmax(dim=-2)


def block_prefix_scan(operators: torch.Tensor) -> torch.Tensor:
    """Causal prefix compositions ``P_t = f_t ."""
    prefix = operators
    length, m = operators.shape[1], operators.shape[-1]
    eye = torch.eye(m, device=operators.device, dtype=operators.dtype)
    shift = 1
    while shift < length:
        pad = eye.expand(operators.shape[0], shift, operators.shape[2], m, m)
        shifted = torch.cat([pad, prefix[:, :-shift]], dim=1)
        prefix = prefix @ shifted
        shift *= 2
    return prefix


def chunked_block_scan(operators: torch.Tensor, start: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """States ``s_t`` without ever holding all N prefix matrices."""
    length = operators.shape[1]
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    if start.dim() == 2:
        carry = start.reshape(1, 1, *start.shape, 1)
    elif start.dim() == 3:
        carry = start.unsqueeze(1).unsqueeze(-1)
    else:
        raise ValueError(f"start must be (blocks, m) or (batch, blocks, m), got {tuple(start.shape)}")
    if length <= chunk:
        return (block_prefix_scan(operators) @ carry).squeeze(-1)
    out = []
    for lo in range(0, length, chunk):
        states = (block_prefix_scan(operators[:, lo:lo + chunk]) @ carry).squeeze(-1)
        out.append(states)
        carry = states[:, -1:].unsqueeze(-1)
    return torch.cat(out, dim=1)


def run_indexed(index_ops: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """The recurrent path: compose index maps by gather, O(blocks) per token, no matrices."""
    batch, length, blocks, _ = index_ops.shape
    cur = start.reshape(1, blocks).expand(batch, blocks).clone()
    out = torch.empty(batch, length, blocks, dtype=torch.long, device=index_ops.device)
    for t in range(length):
        cur = index_ops[:, t].gather(-1, cur.unsqueeze(-1)).squeeze(-1)
        out[:, t] = cur
    return out


class AutomatonField(nn.Module):
    """Input-selected finite-state transition, factored into blocks, before an inner mixer."""

    def __init__(
        self,
        d_model: int,
        inner: ModuleConfig | dict,
        n_blocks: int = 8,
        block: int = 8,
        tau: float = 1.0,
        scan_chunk: int = 256,
        hard: bool = True,
        init: str = "identity",
        param: str = "direct",
        read_init: str = "zeros",
        n_dict: int = 32,
        select_tau: float = 1.0,
        tie_blocks: bool = False,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        if n_blocks < 1 or block < 2:
            raise ValueError(f"need n_blocks >= 1 and block >= 2, got {n_blocks}, {block}")
        inner_config = inner if isinstance(inner, ModuleConfig) else ModuleConfig(**inner)
        self.inner = inner_config.instantiate(d_model=d_model, layer_idx=layer_idx)
        self.n_blocks, self.block = int(n_blocks), int(block)
        self.dim = self.n_blocks * self.block
        self.tau = float(tau)
        self.scan_chunk = int(scan_chunk)
        self.hard = bool(hard)
        self.tie_blocks = bool(tie_blocks)
        heads = 1 if self.tie_blocks else self.n_blocks
        self.input_norm = nn.LayerNorm(d_model)
        if param not in {"direct", "dict", "perm"}:
            raise ValueError(f"unknown param {param!r}")
        self.param, self.n_dict, self.select_tau = param, int(n_dict), float(select_tau)
        if param in {"dict", "perm"}:
            self.select = nn.Linear(d_model, heads * self.n_dict)
            g = torch.Generator().manual_seed(0)
            D = torch.zeros(heads, self.n_dict, self.block, self.block)
            for h in range(heads):
                for k in range(self.n_dict):
                    D[h, k, torch.randperm(self.block, generator=g), torch.arange(self.block)] = 1.0
            self.dictionary = nn.Parameter(D * 4.0)
        else:
            self.transition_head = nn.Linear(d_model, heads * self.block * self.block)
        if init not in {"identity", "random"}:
            raise ValueError(f"unknown init {init!r}")
        self.init = init
        if init == "identity" and param == "direct":
            with torch.no_grad():
                eye = torch.eye(self.block).reshape(-1) * 2.0
                self.transition_head.bias.copy_(eye.repeat(heads))
        start = torch.randn(self.n_blocks, self.block) * 0.1
        start[torch.arange(self.n_blocks), torch.arange(self.n_blocks) % self.block] += 2.0
        self.start_logits = nn.Parameter(start)
        self.state_norm = nn.LayerNorm(self.dim)
        self.read = nn.Linear(self.dim, d_model)
        self.read_init = read_init
        if read_init == "zeros":
            nn.init.zeros_(self.read.weight)
            nn.init.zeros_(self.read.bias)
        self.last_state: torch.Tensor | None = None
        self.start_override: torch.Tensor | None = None

    def operators(self, hidden: torch.Tensor) -> torch.Tensor:
        """Per-token, per-block transition matrices ``(batch, N, blocks, m, m)``."""
        z = self.input_norm(hidden)
        heads = 1 if self.tie_blocks else self.n_blocks
        if self.param in {"dict", "perm"}:
            sel = (self.select(z).float() / self.select_tau).reshape(*z.shape[:-1], heads, self.n_dict)
            book = self.dictionary.float()
            if self.param == "perm":
                book = hard_permutations(book)
                weights = harden(sel.unsqueeze(-1)).squeeze(-1)
            else:
                weights = sel.softmax(-1)
            raw = torch.einsum("...hk,hkij->...hij", weights, book) / self.tau
        else:
            raw = self.transition_head(z).float() / self.tau
            raw = raw.reshape(*raw.shape[:-1], heads, self.block, self.block)
        if self.tie_blocks:
            raw = raw.expand(*raw.shape[:-3], self.n_blocks, self.block, self.block)
        return harden(raw) if self.hard else raw.softmax(dim=-2)

    def start_state(self) -> torch.Tensor:
        """The one-hot start state ``(blocks, m)``, hardened the same way."""
        logits = self.start_logits.float().unsqueeze(-1)
        return harden(logits).squeeze(-1)

    def forward(self, hidden: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        driver = self.select if self.param in {"dict", "perm"} else self.transition_head
        frozen = not driver.weight.requires_grad
        with torch.no_grad() if frozen else contextlib.nullcontext():
            ops = self.operators(hidden)
            start = self.start_state() if self.start_override is None else self.start_override
            state = chunked_block_scan(ops, start.to(ops.dtype), chunk=self.scan_chunk)
        if frozen:
            state = state.detach()
        self.last_state = state.detach()
        flat = state.reshape(*state.shape[:2], self.dim)
        shaped = hidden + self.read(self.state_norm(flat).to(hidden.dtype))
        return self.inner(shaped, *args, **kwargs)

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


def permutation_init(model, n_tokens: int, device=None, scale: float = 6.0, seed: int = 0, verbose: bool = False):
    """Initialise each input symbol as a random permutation of the state set."""
    fields = [m for _, m in model.named_modules() if isinstance(m, AutomatonField)
              if m.param == "direct"]
    if not fields:
        return {"fields": 0}
    device = next(model.parameters()).device
    seen = {}
    handles = [f.register_forward_pre_hook(lambda mod, args, i=i: seen.__setitem__(i, args[0]))
               for i, f in enumerate(fields)]
    probe = torch.arange(n_tokens, device=device).reshape(n_tokens, 1)
    with torch.no_grad():
        model(probe)
    for h in handles:
        h.remove()
    g = torch.Generator().manual_seed(seed)
    report = {"fields": len(fields), "exact": []}
    for i, f in enumerate(fields):
        x = seen[i].reshape(n_tokens, -1).float()
        X = F.layer_norm(x, (x.shape[-1],))
        heads = 1 if f.tie_blocks else f.n_blocks
        Y = torch.empty(n_tokens, heads * f.block * f.block)
        for a in range(n_tokens):
            mats = torch.zeros(heads, f.block, f.block)
            for b in range(heads):
                p = torch.randperm(f.block, generator=g)
                mats[b, p, torch.arange(f.block)] = scale
            Y[a] = mats.reshape(-1)
        W = torch.linalg.lstsq(X.cpu(), Y).solution.T.to(device)
        with torch.no_grad():
            f.transition_head.weight.copy_(W)
            f.transition_head.bias.zero_()
            ops = to_index(f.operators(seen[i]))
            ok = all(len(set(ops[a, 0, b].tolist())) == f.block
                     for a in range(n_tokens) for b in range(f.n_blocks))
        report["exact"].append(bool(ok))
        if verbose:
            print(f"  permutation_init: field {i}  every symbol a permutation of {f.block} states: {ok}", flush=True)
    return report
