"""Inference-time activation steering via a forward hook on one decoder layer.

Usage:
    with steer(model, vector, alpha, layer):
        outs = generate(model, tok, prompts)

The hook adds  -alpha * vector  to the residual stream (the decoder layer's output) at every
position: prompt tokens, the <think> trace and the answer. The minus sign means "steer AWAY
from the risk", since our vectors point from safe -> risky (see steering/vectors.py).
Flipping the sign would push the model TOWARD the risk: this is the dual-use concern.
"""
from contextlib import contextmanager

import torch


def get_layers(model):
    """The list of decoder blocks (Qwen2 / Llama-style models)."""
    return model.model.layers


@contextmanager
def steer(model, vector, alpha, layer):
    """Context manager that steers `model` while active and always removes the hook after.

    vector: unit-norm tensor [hidden]; alpha: absolute strength (already scaled by the
    layer's typical activation norm); layer: index into model.model.layers.
    alpha == 0 or vector is None -> no hook at all (exact baseline).
    """
    if vector is None or alpha == 0:
        yield
        return

    p = next(model.parameters())
    delta = (-alpha * torch.as_tensor(vector)).to(device=p.device, dtype=p.dtype)

    def hook(module, inputs, output):
        # Depending on the transformers version, a decoder layer returns either the hidden
        # states tensor or a tuple whose first element is the hidden states.
        if isinstance(output, tuple):
            return (output[0] + delta,) + tuple(output[1:])
        return output + delta

    handle = get_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()  # never leave a stale hook behind, even if generation crashes
