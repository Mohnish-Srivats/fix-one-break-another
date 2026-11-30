"""Offline linear probe fitting for gradient and separable steering."""

import numpy as np


def fit_probe(activations, risky, protected=()):
    """Fit an L2-regularized logistic probe, optionally in a protected null space.

    The unit weight vector is the direction of increasing risk logit.
    Protected vectors span the directions along which this weight must be zero.
    """
    x = np.asarray(activations, dtype=np.float64)
    y = np.asarray(risky, dtype=bool)
    if not y.any() or y.all():
        raise ValueError("Probe fitting needs both risky and safe examples")

    basis = np.empty((0, x.shape[1]))
    if len(protected):
        _, singular_values, right = np.linalg.svd(protected, full_matrices=False)
        rank = np.count_nonzero(singular_values > singular_values[0] * 1e-10)
        basis = right[:rank]

    # Center the data and scale by one global factor to preserve Euclidean geometry.
    x = x - x.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum(x * x, axis=1)))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Probe activations must have finite, nonzero variation")
    x /= scale
    x -= (x @ basis.T) @ basis

    # Give the two labels equal total weight even if their counts differ.
    sample_weight = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    regularization = 0.01
    weight = np.zeros(x.shape[1])
    bias = 0.0
    # The weighted Frobenius bound (including the bias feature) bounds curvature.
    step = 1 / (0.25 * (sample_weight @ np.sum(x * x, axis=1) + 1) + regularization)
    for _ in range(400):
        logits = np.clip(x @ weight + bias, -60, 60)
        residual = sample_weight * (1 / (1 + np.exp(-logits)) - y)
        grad = x.T @ residual + regularization * weight
        bias_grad = residual.sum()
        if np.linalg.norm(grad) + abs(bias_grad) < 1e-8:
            break
        weight -= step * grad
        bias -= step * bias_grad

    weight -= basis.T @ (basis @ weight)
    norm = np.linalg.norm(weight)
    if norm < 1e-8:
        raise ValueError("No usable probe direction for this target and constraint")
    return weight / norm


def learned_directions(examples):
    """Return unconstrained and independently constrained directions for each risk."""
    gradients = {risk: fit_probe(*data) for risk, data in examples.items()}
    separable = {
        risk: fit_probe(*data, protected=[v for name, v in gradients.items() if name != risk])
        for risk, data in examples.items()
    }
    return {"gradient": gradients, "separable": separable}
