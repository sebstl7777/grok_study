"""Runtime diagnostics: accuracy/loss, weight norms, spectra, margins.

Split into "cheap" metrics (computed every eval) and "heavy" metrics (spectral
+ Fourier, computed on a slower cadence).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fourier import fourier_summary, cyclicity_score
from model import GrokkingTransformer


@torch.no_grad()
def evaluate(model: GrokkingTransformer, inputs: torch.Tensor, targets: torch.Tensor,
             max_batch: int = 8192) -> dict:
    """Loss, accuracy, and mean logit margin on a dataset split."""
    model.eval()
    n = inputs.shape[0]
    total_loss = 0.0
    total_correct = 0
    total_margin = 0.0
    for start in range(0, n, max_batch):
        x = inputs[start:start + max_batch]
        y = targets[start:start + max_batch]
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        total_loss += loss.item()
        pred = logits.argmax(dim=-1)
        total_correct += (pred == y).sum().item()

        # margin: correct-class logit minus best other-class logit
        correct_logit = logits.gather(1, y[:, None]).squeeze(1)
        tmp = logits.clone()
        tmp.scatter_(1, y[:, None], float("-inf"))
        best_other = tmp.max(dim=-1).values
        total_margin += (correct_logit - best_other).sum().item()
    model.train()
    return {
        "loss": total_loss / n,
        "acc": total_correct / n,
        "margin": total_margin / n,
    }


@torch.no_grad()
def weight_norms(model: GrokkingTransformer) -> dict:
    """Frobenius norms of each named matrix plus useful aggregates.

    All tensors are moved to CPU before computing norms.  On MPS, each
    individual `.norm().item()` call requires its own Metal kernel dispatch
    plus a sync barrier (~200 µs overhead each).  A single host-side numpy
    norm over the CPU copy is ~10–20× faster for the small matrices used
    here.  The data transfer cost is negligible (< 1 MB total).
    """
    out = {}
    mats = model.weight_matrices()
    names = list(mats.keys())
    weights = [mats[n] for n in names]

    # Single device→CPU transfer: concatenate all weight matrices into one
    # flat tensor, transfer once, then compute per-matrix norms from slices.
    # This reduces MPS kernel dispatches from O(n_matrices) to 2 (cat + cpu).
    sizes   = [w.numel() for w in weights]
    flat_on_device = torch.cat([w.detach().float().reshape(-1) for w in weights])
    flat_cpu = flat_on_device.cpu()        # one MPS→CPU sync

    split = torch.split(flat_cpu, sizes)
    cpu_norms: dict[str, float] = {
        name: float(chunk.norm())
        for name, chunk in zip(names, split)
    }
    for name, v in cpu_norms.items():
        out[f"norm/{name}"] = v

    out["embedding_norm"]   = cpu_norms.get("embedding", 0.0)
    out["unembedding_norm"] = cpu_norms.get("unembedding", 0.0)
    out["attention_weight_norm"] = (
        sum(cpu_norms[n] ** 2 for n in ["W_Q", "W_K", "W_V", "W_O"]
            if n in cpu_norms) ** 0.5)
    out["mlp_weight_norm"] = (
        cpu_norms.get("W_in", 0.0) ** 2 + cpu_norms.get("W_out", 0.0) ** 2) ** 0.5

    # Global weight norm from the same flat vector (avoids a second pass).
    # All model params including positional embedding that may not be in mats.
    param_flat = torch.cat([
        p.detach().float().reshape(-1) for p in model.parameters()
    ])
    out["weight_norm"] = float(param_flat.cpu().norm())
    return out


@torch.no_grad()
def spectral_diagnostics(model: GrokkingTransformer) -> dict:
    """Largest singular value and stable rank per matrix.

    stable_rank(W) = ||W||_F^2 / ||W||_2^2.
    """
    out = {}
    for name, W in model.weight_matrices().items():
        # SVD on CPU: MPS lacks linalg.svd and it's a no-grad diagnostic anyway.
        M = W.detach().float().cpu()
        if M.dim() != 2:
            M = M.reshape(M.shape[0], -1)
        svals = torch.linalg.svdvals(M)
        sigma_max = svals[0].item()
        fro2 = (svals ** 2).sum().item()
        stable_rank = fro2 / (sigma_max ** 2 + 1e-12)
        out[f"sigma_max/{name}"] = sigma_max
        out[f"stable_rank/{name}"] = stable_rank
    return out


@torch.no_grad()
def geometry_diagnostics(model: GrokkingTransformer, top_k: int = 5) -> dict:
    """Fourier concentration / cyclicity for embedding and unembedding.

    Both tensors are transferred to CPU once (a single DMA operation) before
    any fourier/cyclicity computation, reducing MPS→CPU round trips from 3
    to 2 (one per unique tensor).
    """
    p = model.cfg.p
    # Pre-transfer: avoids repeated MPS→CPU syncs inside fourier_* helpers.
    emb_cpu   = model.token_embedding.weight.detach().float().cpu()
    unemb_cpu = model.unembedding.weight.t().detach().float().cpu()

    out = {}
    emb = fourier_summary(emb_cpu, p, top_k=top_k)
    out["emb_fourier_concentration"] = emb["fourier_concentration"]
    out["emb_fourier_entropy"]        = emb["fourier_entropy"]
    out["emb_top_freqs"]              = emb["fourier_top_freqs"]
    out["emb_cyclicity"]              = cyclicity_score(emb_cpu, p)

    unemb = fourier_summary(unemb_cpu, p, top_k=top_k)
    out["unemb_fourier_concentration"] = unemb["fourier_concentration"]
    out["unemb_top_freqs"]             = unemb["fourier_top_freqs"]

    out["_emb_fourier_power"]   = emb["fourier_power"]
    out["_unemb_fourier_power"] = unemb["fourier_power"]
    return out
