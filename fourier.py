"""Fourier / cyclic-structure diagnostics for embeddings.

The grokked solution to modular addition is built from a handful of Fourier
modes ``cos(2*pi*f*k/p)`` / ``sin(2*pi*f*k/p)``. These helpers measure how much
of an embedding (or unembedding) matrix is explained by each frequency.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def _to_numpy(E: torch.Tensor) -> np.ndarray:
    return E.detach().float().cpu().numpy()


def fourier_basis(p: int) -> np.ndarray:
    """Real Fourier basis over Z_p as a (p, p) matrix of orthonormal columns.

    Columns: constant, then cos/sin pairs for f = 1..(p-1)/2 (and the Nyquist
    cosine if p is even).
    """
    k = np.arange(p)
    cols = [np.ones(p) / math.sqrt(p)]
    f = 1
    while f <= (p - 1) // 2:
        ang = 2 * math.pi * f * k / p
        cols.append(np.cos(ang) * math.sqrt(2.0 / p))
        cols.append(np.sin(ang) * math.sqrt(2.0 / p))
        f += 1
    if p % 2 == 0:
        cols.append(np.cos(math.pi * k) / math.sqrt(p))
    return np.stack(cols, axis=1)  # (p, n_basis)


def fourier_power(E: torch.Tensor, p: int) -> np.ndarray:
    """Power per frequency f = 0..floor(p/2) for residue rows of ``E``.

    For each frequency we sum squared projections of all embedding columns onto
    its cos and sin components.
    """
    En = _to_numpy(E)[:p]            # (p, d)
    k = np.arange(p)
    n_freq = p // 2 + 1
    power = np.zeros(n_freq)
    for f in range(n_freq):
        ang = 2 * math.pi * f * k / p
        c = np.cos(ang)
        s = np.sin(ang)
        # projection coefficients for every embedding dimension
        cc = c @ En  # (d,)
        ss = s @ En  # (d,)
        power[f] = float((cc ** 2).sum() + (ss ** 2).sum())
    return power


def fourier_summary(E: torch.Tensor, p: int, top_k: int = 5) -> dict:
    """Return concentration metrics and top frequencies (DC excluded)."""
    power = fourier_power(E, p)
    ac = power.copy()
    ac[0] = 0.0  # ignore the constant (DC) component
    total = ac.sum() + 1e-12
    order = np.argsort(ac)[::-1]
    top = order[:top_k]
    concentration = float(ac[top].sum() / total)

    # spectral entropy (normalized to [0,1]); low => concentrated
    dist = ac / total
    nz = dist[dist > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    max_entropy = math.log(len(ac) - 1) if len(ac) > 1 else 1.0
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    return {
        "fourier_concentration": concentration,
        "fourier_top_freqs": [int(f) for f in top],
        "fourier_top_power": [float(ac[f]) for f in top],
        "fourier_entropy": norm_entropy,
        "fourier_power": power.tolist(),
    }


def cyclicity_score(E: torch.Tensor, p: int) -> float:
    """How well residue embeddings lie on a single circle.

    We fit each embedding dimension to the dominant (f=1) cos/sin pair and report
    the average fraction of variance explained. ~1 means strongly cyclic.
    """
    En = _to_numpy(E)[:p]
    k = np.arange(p)
    ang = 2 * math.pi * k / p
    basis = np.stack([np.ones(p), np.cos(ang), np.sin(ang)], axis=1)  # (p,3)
    # least squares fit per column
    coef, _, _, _ = np.linalg.lstsq(basis, En, rcond=None)
    pred = basis @ coef
    resid = ((En - pred) ** 2).sum()
    centered = En - En.mean(axis=0, keepdims=True)
    total = (centered ** 2).sum() + 1e-12
    return float(1.0 - resid / total)
