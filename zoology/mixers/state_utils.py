"""Consistent inference-state accounting across mixers."""
from __future__ import annotations


def short_conv_state_elements(module) -> int:
    """Elements a module's short-convolution caches must carry between decode steps."""
    total = 0
    for child in module.children():
        if type(child).__name__ != "ShortConvolution":
            continue
        size = getattr(child, "state_size", 0)
        if isinstance(size, (tuple, list)):
            total += int(sum(size))
        elif isinstance(size, int):
            total += size
    return total
