"""Fourier / cyclic-structure diagnostics for embeddings.

The grokked solution to modular addition is built from a handful of Fourier
modes ``cos(2*pi*f*k/p)`` / ``sin(2*pi*f*k/p)``.  These helpers measure how
much of an embedding (or unembedding) matrix is explained by each frequency.

All heavy computation is done on whichever device the tensor lives on (MPS,
CUDA, or CPU).  Only tiny scalar outputs are moved to Python / numpy.
"""

from __future__ import annotations

import math

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cos_sin_basis(p: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos_basis, sin_basis) each of shape (n_freq, p).

    cos_basis[f, k] = cos(2π·f·k/p),  sin_basis[f, k] = sin(2π·f·k/p).
    DC (f=0) is included as the zeroth row.
    """
    n_freq = p // 2 + 1
    k = torch.arange(p, device=device, dtype=dtype)
    f = torch.arange(n_freq, device=device, dtype=dtype)
    angles = 2.0 * math.pi * f.unsqueeze(1) * k.unsqueeze(0) / p  # (n_freq, p)
    return torch.cos(angles), torch.sin(angles)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fourier_basis(p: int) -> np.ndarray:
    """Real orthonormal Fourier basis over Z_p as a (p, p) numpy array.

    Columns: constant, then cos/sin pairs for f = 1..(p-1)/2.
    (Kept as numpy for external callers that need a numpy basis.)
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


@torch.no_grad()
def fourier_power(E: torch.Tensor, p: int) -> np.ndarray:
    """Power per frequency f = 0..floor(p/2) for residue rows of ``E``.

    For each frequency we sum squared projections of all embedding columns onto
    its cos and sin components.

    Computation is done on CPU regardless of the tensor's device.  For the
    small embedding matrices used here (p ≈ 113, d ≈ 128), MPS kernel-dispatch
    overhead is ~10× the actual compute time, so CPU is significantly faster.
    Data transfer is negligible (< 60 KB).
    """
    E_res = E[:p].detach().float().cpu()          # (p, d) on CPU
    cos_b, sin_b = _cos_sin_basis(p, E_res.device, E_res.dtype)  # (n_freq, p) CPU
    cos_proj = cos_b @ E_res                      # (n_freq, d)
    sin_proj = sin_b @ E_res                      # (n_freq, d)
    power = (cos_proj ** 2).sum(dim=1) + (sin_proj ** 2).sum(dim=1)  # (n_freq,)
    return power.numpy()


@torch.no_grad()
def fourier_summary(E: torch.Tensor, p: int, top_k: int = 5) -> dict:
    """Return concentration metrics and top frequencies (DC excluded)."""
    power = fourier_power(E, p)      # numpy, shape (n_freq,)
    ac = power.copy()
    ac[0] = 0.0                      # ignore DC
    total = ac.sum() + 1e-12
    order = np.argsort(ac)[::-1]
    top = order[:top_k]
    concentration = float(ac[top].sum() / total)

    dist = ac / total
    nz = dist[dist > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    max_entropy = math.log(len(ac) - 1) if len(ac) > 1 else 1.0
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    return {
        "fourier_concentration": concentration,
        "fourier_top_freqs":     [int(f) for f in top],
        "fourier_top_power":     [float(ac[f]) for f in top],
        "fourier_entropy":       norm_entropy,
        "fourier_power":         power.tolist(),
    }


@torch.no_grad()
def cyclicity_score(E: torch.Tensor, p: int) -> float:
    """How well residue embeddings lie on a single circle.

    We fit each embedding dimension to the dominant (f=1) cos/sin pair and
    report the average fraction of variance explained (~1 => strongly cyclic).

    Computation on CPU (same rationale as ``fourier_power``).
    """
    E_res = E[:p].detach().float().cpu()               # (p, d) on CPU
    k = torch.arange(p, dtype=E_res.dtype)
    ang = 2.0 * math.pi * k / p
    basis = torch.stack([
        torch.ones(p, dtype=E_res.dtype),
        torch.cos(ang),
        torch.sin(ang),
    ], dim=1)                                          # (p, 3)

    # Normal equations: coef = (B^T B)^{-1} B^T E  (3×3 system, CPU only)
    BtB = basis.t() @ basis                            # (3, 3)
    BtE = basis.t() @ E_res                            # (3, d)
    coef = torch.linalg.solve(BtB, BtE)               # (3, d)

    pred   = basis @ coef                              # (p, d)
    resid  = ((E_res - pred) ** 2).sum()
    center = E_res - E_res.mean(dim=0, keepdim=True)
    total  = (center ** 2).sum() + 1e-12
    return float(1.0 - resid / total)
