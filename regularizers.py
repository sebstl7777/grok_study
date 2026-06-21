"""Complexity / geometry regularizers.

All functions return a scalar tensor that can be added to the loss. They favor
simpler, lower-rank, or cyclic representations over sharp memorizing circuits.
"""

from __future__ import annotations

import torch

from config import RegConfig
from model import GrokkingTransformer


def spectral_norm_power(W: torch.Tensor, n_iters: int = 1) -> torch.Tensor:
    """Approximate largest singular value via power iteration (differentiable)."""
    if W.dim() != 2:
        W = W.reshape(W.shape[0], -1)
    m, n = W.shape
    v = torch.randn(n, device=W.device, dtype=W.dtype)
    v = v / (v.norm() + 1e-12)
    for _ in range(max(1, n_iters)):
        u = W @ v
        u = u / (u.norm() + 1e-12)
        v = W.t() @ u
        v = v / (v.norm() + 1e-12)
    sigma = (u @ (W @ v))
    return sigma


def nuclear_norm(W: torch.Tensor) -> torch.Tensor:
    """Sum of singular values.  SVD is computed on CPU (MPS/some CUDA configs
    lack linalg.svdvals); the result is moved back to the original device so
    that the gradient flows correctly through the CPU graph."""
    if W.dim() != 2:
        W = W.reshape(W.shape[0], -1)
    orig_device = W.device
    svals = torch.linalg.svdvals(W.float().cpu())
    return svals.sum().to(orig_device)


def orthogonality_penalty(W: torch.Tensor) -> torch.Tensor:
    """||W^T W - I||_F^2 on the smaller dimension."""
    if W.dim() != 2:
        W = W.reshape(W.shape[0], -1)
    m, n = W.shape
    if m >= n:
        gram = W.t() @ W
        eye = torch.eye(n, device=W.device, dtype=W.dtype)
    else:
        gram = W @ W.t()
        eye = torch.eye(m, device=W.device, dtype=W.dtype)
    return ((gram - eye) ** 2).sum()


def circular_smoothness(embedding: torch.Tensor, p: int) -> torch.Tensor:
    """sum_k ||E[(k+1) mod p] - E[k]||^2 over residue rows only."""
    E = embedding[:p]
    diff = E.roll(-1, dims=0) - E
    return (diff ** 2).sum()


def fourier_sparsity(embedding: torch.Tensor, p: int) -> torch.Tensor:
    """Entropy of the per-frequency power distribution of residue embeddings.

    Lower entropy => power concentrated in few frequencies. Differentiable.
    """
    E = embedding[:p]                       # (p, d)
    F = torch.fft.rfft(E, dim=0)            # (p//2+1, d)
    power = (F.abs() ** 2).sum(dim=1)       # (n_freq,)
    power = power[1:]                       # drop DC component
    total = power.sum() + 1e-12
    dist = power / total
    entropy = -(dist * (dist + 1e-12).log()).sum()
    return entropy


def regularization_loss(model: GrokkingTransformer, cfg: RegConfig, step: int) -> torch.Tensor:
    """Aggregate all enabled penalties into a single scalar."""
    device = model.token_embedding.weight.device
    total = torch.zeros((), device=device)

    if cfg.spectral_lambda > 0 and cfg.spectral_targets:
        for W in model.named_matrices_for(cfg.spectral_targets).values():
            s = spectral_norm_power(W, cfg.spectral_power_iters)
            total = total + cfg.spectral_lambda * (s ** 2 if cfg.spectral_squared else s)

    if cfg.nuclear_lambda > 0 and cfg.nuclear_targets and (step % max(1, cfg.nuclear_every) == 0):
        for W in model.named_matrices_for(cfg.nuclear_targets).values():
            total = total + cfg.nuclear_lambda * nuclear_norm(W)

    if cfg.orth_lambda > 0 and cfg.orth_targets:
        for W in model.named_matrices_for(cfg.orth_targets).values():
            total = total + cfg.orth_lambda * orthogonality_penalty(W)

    if cfg.circular_smooth_lambda > 0:
        total = total + cfg.circular_smooth_lambda * circular_smoothness(
            model.token_embedding.weight, model.cfg.p)

    if cfg.fourier_sparsity_lambda > 0:
        total = total + cfg.fourier_sparsity_lambda * fourier_sparsity(
            model.token_embedding.weight, model.cfg.p)

    # Independent W_O-specific spectral penalty (dose-response experiment).
    if getattr(cfg, "spectral_lambda_WO", 0.0) > 0:
        W_O = model.weight_matrices().get("W_O")
        if W_O is not None:
            s = spectral_norm_power(W_O, cfg.spectral_power_iters)
            total = total + cfg.spectral_lambda_WO * (s ** 2)

    return total
