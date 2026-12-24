"""State loading shared by the Torch models."""

from __future__ import annotations

from typing import Any

from torch import nn


def load_owned_state(self: Any, state_dict: Any, prefix: str, *args: Any, **kwargs: Any) -> None:
    """``Module._load_from_state_dict`` for models that register training data.

    The registered training data are the caller's tensors, which keeps their
    autograd graph. Loading a state copies into the registered buffers, so
    buffers that are about to be overwritten are first replaced by copies.
    """
    for name, value in self._buffers.items():
        if value is not None and prefix + name in state_dict:
            self._buffers[name] = value.detach().clone().requires_grad_(value.requires_grad)
    nn.Module._load_from_state_dict(self, state_dict, prefix, *args, **kwargs)
