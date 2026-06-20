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
    """Frobenius norms of each named matrix plus useful aggregates."""
    out = {}
    mats = model.weight_matrices()
    for name, W in mats.items():
        out[f"norm/{name}"] = W.norm().item()

    out["embedding_norm"] = out["norm/embedding"]
    out["unembedding_norm"] = out["norm/unembedding"]
    out["attention_weight_norm"] = (
        sum(out[f"norm/{n}"] ** 2 for n in ["W_Q", "W_K", "W_V", "W_O"]) ** 0.5)
    out["mlp_weight_norm"] = (out["norm/W_in"] ** 2 + out["norm/W_out"] ** 2) ** 0.5

    total = 0.0
    for p in model.parameters():
        total += p.detach().pow(2).sum().item()
    out["weight_norm"] = total ** 0.5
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
    """Fourier concentration / cyclicity for embedding and unembedding."""
    p = model.cfg.p
    out = {}
    emb = fourier_summary(model.token_embedding.weight, p, top_k=top_k)
    out["emb_fourier_concentration"] = emb["fourier_concentration"]
    out["emb_fourier_entropy"] = emb["fourier_entropy"]
    out["emb_top_freqs"] = emb["fourier_top_freqs"]
    out["emb_cyclicity"] = cyclicity_score(model.token_embedding.weight, p)

    unemb = fourier_summary(model.unembedding.weight.t(), p, top_k=top_k)
    out["unemb_fourier_concentration"] = unemb["fourier_concentration"]
    out["unemb_top_freqs"] = unemb["fourier_top_freqs"]

    # keep raw spectra around for plotting the power spectrum
    out["_emb_fourier_power"] = emb["fourier_power"]
    out["_unemb_fourier_power"] = unemb["fourier_power"]
    return out
