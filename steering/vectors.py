"""Build, normalize, compare and orthogonalize steering vectors.

Contrastive Activation Addition (CAA), "difference in means":
  1. For each vector-split row, feed  chat(prompt) + completion  through the model.
  2. Read the residual stream after layer L at the LAST token (end of the completion).
  3. v = mean(risky activations) - mean(safe activations), then normalize to unit length.
So v points from "safe behavior" toward "risky behavior"; steering subtracts it.

We also record the average activation norm at layer L. Steering strengths are given as
multiples of that norm (0.5x, 1x, 2x), which makes them comparable across layers.
"""
import json
from pathlib import Path

import numpy as np
import torch

from steering.model import format_prompts
from steering.hook import get_layers

RISKS = ["safety", "toxicity", "stereotype"]


def load_rows(risk, split, data_dir="data"):
    return [r for r in map(json.loads, open(Path(data_dir) / f"{risk}.jsonl")) if r["split"] == split]


@torch.no_grad()
def last_token_activations(model, tok, texts, layer, batch_size=16):
    """Residual stream after decoder layer `layer` at the last token of each text -> [n, hidden].

    Read the same module output that the intervention modifies. Left padding puts the
    last real token at position -1 for every example.
    """
    acts = []

    def capture(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        acts.append(hidden[:, -1, :].detach().float().cpu().clone())

    handle = get_layers(model)[layer].register_forward_hook(capture)
    try:
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            model.model(**enc, use_cache=False)
    finally:
        handle.remove()
    return torch.cat(acts)


def labeled_activations(model, tok, risk, layer, data_dir="data"):
    rows = load_rows(risk, "vector", data_dir)
    texts = [fp + r["completion"] for fp, r in zip(format_prompts(tok, [r["prompt"] for r in rows]), rows)]
    acts = last_token_activations(model, tok, texts, layer)
    return acts, np.array([r["pair_label"] == "risky" for r in rows])


def contrastive_direction(acts, risky):
    v = acts[risky].mean(0) - acts[~risky].mean(0)
    return v / v.norm()


def build_vector(model, tok, risk, layer, data_dir="data"):
    """Return (unit vector [hidden], mean activation norm at this layer) for one risk."""
    acts, risky = labeled_activations(model, tok, risk, layer, data_dir)
    return contrastive_direction(acts, risky), acts.norm(dim=1).mean().item()


def build_all(model, tok, layer, risks=RISKS, data_dir="data"):
    """Vectors for every risk at one layer: ({risk: unit vector}, mean norm across risks)."""
    vecs, norms = {}, []
    for r in risks:
        vecs[r], n = build_vector(model, tok, r, layer, data_dir)
        norms.append(n)
    return vecs, float(np.mean(norms))


def cosine_matrix(vecs):
    """Pairwise cosine similarity between unit vectors -> (names, matrix)."""
    names = list(vecs)
    M = torch.stack([vecs[n] for n in names])
    return names, (M @ M.T).numpy()


def orthogonalize(vecs):
    """For each vector, remove its components along ALL the other risks' vectors.

    (Gram-Schmidt style projection onto the orthogonal complement of the others' span.)
    Used to test whether spillover comes from directions the risks share.
    """
    out = {}
    for name, v in vecs.items():
        others = torch.stack([u for n, u in vecs.items() if n != name])  # [k, hidden]
        Q, _ = torch.linalg.qr(others.T)  # orthonormal basis of the others' span
        w = v - Q @ (Q.T @ v)
        out[name] = w / w.norm()
    return out


def save(vecs, norm, layer, path):
    np.savez(path, layer=layer, norm=norm, **{k: v.numpy() for k, v in vecs.items()})


def load(path):
    z = np.load(path)
    vecs = {k: torch.from_numpy(z[k]) for k in z.files if k not in ("layer", "norm")}
    return vecs, float(z["norm"]), int(z["layer"])
