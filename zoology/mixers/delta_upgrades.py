"""Adapters for the newest fused Delta-family token mixers."""
from __future__ import annotations

import torch
from torch import nn

from zoology.mixers.state_utils import short_conv_state_elements

try:
    from fla.layers import GatedDeltaNet2 as _FlaGatedDeltaNet2
    from fla.layers import GatedDeltaProduct as _FlaGatedDeltaProduct
    _FLA_IMPORT_ERROR = None
except ImportError as exc:
    _FlaGatedDeltaNet2 = None
    _FlaGatedDeltaProduct = None
    _FLA_IMPORT_ERROR = exc


class _DeltaUpgradeAdapter(nn.Module):
    inner: nn.Module

    def state_size(self, sequence_length: int = 2048, **kwargs) -> int:
        del sequence_length, kwargs
        matrix = (
            self.inner.num_v_heads
            * self.inner.head_k_dim
            * self.inner.head_v_dim
        )
        return matrix + short_conv_state_elements(self.inner)


class GatedDeltaNet2(_DeltaUpgradeAdapter):
    """Zoology adapter for FLA's fused Gated DeltaNet-2 layer."""

    def __init__(
        self,
        d_model: int,
        expand_v: float = 1.0,
        num_heads: int = 4,
        num_v_heads: int | None = None,
        allow_neg_eigval: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        layer_idx: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if _FLA_IMPORT_ERROR is not None:
            raise RuntimeError(
                "GatedDeltaNet2 requires flash-linear-attention >= 0.5.2; "
                "run scripts/setup_env.sh and use .venv-fla/bin/python"
            ) from _FLA_IMPORT_ERROR
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if d_model % num_heads:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        resolved_num_v_heads = num_heads if num_v_heads is None else num_v_heads
        if resolved_num_v_heads <= 0:
            raise ValueError("num_v_heads must be positive")
        self.inner = _FlaGatedDeltaNet2(
            hidden_size=d_model,
            expand_v=expand_v,
            head_dim=d_model // num_heads,
            num_heads=num_heads,
            num_v_heads=resolved_num_v_heads,
            allow_neg_eigval=allow_neg_eigval,
            use_short_conv=use_short_conv,
            conv_size=conv_size,
            layer_idx=layer_idx,
            **kwargs,
        )

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        output, _, _ = self.inner(hidden_states, **kwargs)
        return output.to(hidden_states.dtype)


class _InitialStateCache:
    """Minimal stand-in for fla's cache, carrying only a starting recurrent state."""

    def __init__(self, state):
        self._state = state
        self.captured = None

    def __getitem__(self, _idx):
        return {"recurrent_state": self._state, "conv_state": (None, None, None)}

    def __len__(self):
        return 1

    def update(self, **kwargs):
        st = kwargs.get("recurrent_state")
        if st is not None:
            self.captured = st
        return None


class GatedDeltaProduct(_DeltaUpgradeAdapter):
    """Zoology adapter for FLA's fused multi-Householder DeltaProduct."""

    def __init__(
        self,
        d_model: int,
        expand_v: float = 1.0,
        num_heads: int = 4,
        num_v_heads: int | None = None,
        num_householder: int = 2,
        allow_neg_eigval: bool = True,
        use_forget_gate: bool = True,
        use_short_conv: bool = True,
        conv_size: int = 4,
        pin_beta: float | None = None,
        reachable_beta: float | None = None,
        learn_init_state: bool = False,
        init_state_mode: str = "zero",
        init_state_sigma: float = 1.0,
        layer_idx: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if _FLA_IMPORT_ERROR is not None:
            raise RuntimeError(
                "GatedDeltaProduct requires flash-linear-attention >= 0.5.2; "
                "run scripts/setup_env.sh and use .venv-fla/bin/python"
            ) from _FLA_IMPORT_ERROR
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if d_model % num_heads:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        if num_householder < 1:
            raise ValueError("num_householder must be positive")
        resolved_num_v_heads = num_heads if num_v_heads is None else num_v_heads
        if resolved_num_v_heads <= 0:
            raise ValueError("num_v_heads must be positive")
        self.inner = _FlaGatedDeltaProduct(
            hidden_size=d_model,
            expand_v=expand_v,
            head_dim=d_model // num_heads,
            num_heads=num_heads,
            num_v_heads=resolved_num_v_heads,
            num_householder=num_householder,
            allow_neg_eigval=allow_neg_eigval,
            use_forget_gate=use_forget_gate,
            use_short_conv=use_short_conv,
            conv_size=conv_size,
            layer_idx=layer_idx,
            **kwargs,
        )

        self.pin_beta = pin_beta
        if pin_beta is not None:
            if not 0.0 < pin_beta <= 2.0:
                raise ValueError(f"pin_beta must lie in (0, 2], got {pin_beta}")

            import math
            frac = min(max(pin_beta / 2.0, 1e-6), 1 - 1e-9)
            self._beta_logit = 40.0 if pin_beta >= 2.0 else math.log(frac / (1 - frac))

            def _pin(module, inputs, output, value=self._beta_logit):
                return torch.full_like(output, value)

            self.inner.b_proj.register_forward_hook(_pin)


        self.reachable_beta = reachable_beta
        if reachable_beta is not None:
            if pin_beta is not None:
                raise ValueError("pin_beta and reachable_beta are mutually exclusive")
            g = float(reachable_beta)

            def _reachable(module, inputs, output, g=g):
                s = torch.sigmoid(output.float())
                s_hat = (s * (1.0 + 2.0 * g) - g).clamp(0.0, 1.0)
                z = torch.logit(s_hat.clamp(1e-7, 1 - 1e-7))
                z = torch.where(s_hat >= 1.0, torch.full_like(z, 40.0), z)
                z = torch.where(s_hat <= 0.0, torch.full_like(z, -40.0), z)
                return z.to(output.dtype)

            self.inner.b_proj.register_forward_hook(_reachable)

        if init_state_mode not in ("zero", "noise", "passing"):
            raise ValueError(f"init_state_mode must be zero|noise|passing, got {init_state_mode!r}")
        self.init_state_mode = init_state_mode
        self.init_state_sigma = float(init_state_sigma)
        self._state_shape = (
            resolved_num_v_heads,
            d_model // num_heads,
            int(d_model * expand_v) // resolved_num_v_heads,
        )
        self._carry = None
        if init_state_mode != "zero" or learn_init_state:
            if getattr(self.inner, "layer_idx", None) is None:
                self.inner.layer_idx = 0
        self.learn_init_state = bool(learn_init_state)
        if self.learn_init_state:
            heads = resolved_num_v_heads
            kdim = d_model // num_heads
            vdim = int(d_model * expand_v) // resolved_num_v_heads
            eye = torch.zeros(heads, kdim, vdim)
            for h in range(heads):
                eye[h].fill_diagonal_(1.0)
            self.init_state = nn.Parameter(eye + 0.01 * torch.randn(heads, kdim, vdim))

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        with torch.autocast(
            device_type=hidden_states.device.type,
            dtype=torch.bfloat16,
            enabled=hidden_states.is_cuda,
        ):
            batch = hidden_states.shape[0]
            cache = None
            if self.learn_init_state:
                state = self.init_state.unsqueeze(0).expand(batch, -1, -1, -1)
                cache = _InitialStateCache(state)
                kwargs = dict(kwargs)
                kwargs["past_key_values"] = cache
                kwargs.setdefault("use_cache", False)
            elif self.training and self.init_state_mode != "zero":
                state = self._training_init_state(batch, hidden_states)
                cache = _InitialStateCache(state)
                kwargs = dict(kwargs)
                kwargs["past_key_values"] = cache
                kwargs["use_cache"] = True
            output, _, _ = self.inner(hidden_states, **kwargs)
            if cache is not None and self.init_state_mode == "passing":
                if cache.captured is not None:
                    self._carry = cache.captured.detach()
        return output.to(hidden_states.dtype)

    def _training_init_state(self, batch, ref):
        """Non-zero start state for the training-time state-coverage interventions."""
        shape = (batch,) + self._state_shape
        if self.init_state_mode == "noise" or self._carry is None:
            return self.init_state_sigma * torch.randn(
                shape, device=ref.device, dtype=torch.float32)
        carry = self._carry
        if carry.shape[0] < batch:
            reps = -(-batch // carry.shape[0])
            carry = carry.repeat(reps, *([1] * (carry.dim() - 1)))
        return torch.roll(carry[:batch], shifts=1, dims=0).to(torch.float32)


class Mamba2Mixer(_DeltaUpgradeAdapter):
    """Zoology adapter for FLA's Mamba2, as a second baseline family."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        head_dim: int = 16,
        expand: int = 2,
        state_size: int = 64,
        layer_idx: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        try:
            from fla.layers import Mamba2 as _FlaMamba2
        except ImportError as exc:
            raise RuntimeError(
                "Mamba2Mixer requires flash-linear-attention; use .venv-fla/bin/python"
            ) from exc
        if num_heads * head_dim != expand * d_model:
            raise ValueError(
                f"num_heads*head_dim ({num_heads*head_dim}) must equal "
                f"expand*d_model ({expand*d_model}); FLA enforces this"
            )
        self.inner = _FlaMamba2(
            hidden_size=d_model, num_heads=num_heads, head_dim=head_dim,
            expand=expand, state_size=state_size, layer_idx=layer_idx, **kwargs,
        )

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        with torch.autocast(
            device_type=hidden_states.device.type,
            dtype=torch.bfloat16,
            enabled=hidden_states.is_cuda,
        ):
            out = self.inner(hidden_states, **kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return out.to(hidden_states.dtype)

    def state_size(self, sequence_length: int = 2048, **kwargs) -> int:
        inner = self.inner
        return int(inner.num_heads * inner.head_dim * inner.state_size)
