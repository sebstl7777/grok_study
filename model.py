"""A deliberately tiny one-layer transformer for modular arithmetic.

Structure (defaults give ~226k params, no biases):

    token_embedding + positional_embedding
        -> transformer block (attn -> +res -> mlp -> +res)
        -> take residual at the final ("=") position
        -> unembedding to p logits

The block has no causal mask: the three tokens [a, b, =] all attend to each
other. LayerNorm and biases are off by default to stay close to the classic
mechanistic-interpretability setup.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


def _activation(name: str):
    name = name.lower()
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    raise ValueError(f"unknown activation {name!r}")


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        inner = cfg.n_heads * cfg.d_head
        self.W_Q = nn.Linear(d, inner, bias=cfg.use_bias)
        self.W_K = nn.Linear(d, inner, bias=cfg.use_bias)
        self.W_V = nn.Linear(d, inner, bias=cfg.use_bias)
        self.W_O = nn.Linear(inner, d, bias=cfg.use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h, dh = self.cfg.n_heads, self.cfg.d_head

        q = self.W_Q(x).view(b, s, h, dh).transpose(1, 2)  # (b, h, s, dh)
        k = self.W_K(x).view(b, s, h, dh).transpose(1, 2)
        v = self.W_V(x).view(b, s, h, dh).transpose(1, 2)

        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(dh)
        probs = scores.softmax(dim=-1)
        z = torch.einsum("bhqk,bhkd->bhqd", probs, v)  # (b, h, s, dh)
        z = z.transpose(1, 2).reshape(b, s, h * dh)
        return self.W_O(z)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.W_in = nn.Linear(cfg.d_model, cfg.d_mlp, bias=cfg.use_bias)
        self.W_out = nn.Linear(cfg.d_mlp, cfg.d_model, bias=cfg.use_bias)
        self.act = _activation(cfg.activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_out(self.act(self.W_in(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg)
        if cfg.use_layernorm:
            self.ln1 = nn.LayerNorm(cfg.d_model)
            self.ln2 = nn.LayerNorm(cfg.d_model)
        else:
            self.ln1 = nn.Identity()
            self.ln2 = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.cfg.residual_scale
        x = x + scale * self.attn(self.ln1(x))
        x = x + scale * self.mlp(self.ln2(x))
        return x


class GrokkingTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.positional_embedding = nn.Parameter(torch.zeros(cfg.seq_len, cfg.d_model))

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])

        if cfg.use_layernorm:
            self.ln_final = nn.LayerNorm(cfg.d_model)
        else:
            self.ln_final = nn.Identity()

        self.unembedding = nn.Linear(cfg.d_model, cfg.num_classes, bias=cfg.use_bias)
        if cfg.tie_embeddings:
            # tie to the residue rows of the token embedding (first p rows)
            self._tie_unembedding()

        self.reset_parameters()

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(tokens) + self.positional_embedding[None, :, :]
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)
        h = x[:, -1, :]  # final ("=") position only
        return self.unembedding(h)

    # ------------------------------------------------------------------
    # checkpoint compatibility
    # ------------------------------------------------------------------
    def _remap_state_dict(self, state_dict: dict) -> dict:
        """Remap old single-block keys (block.*) → multi-block (blocks.0.*)."""
        new_sd = {}
        for k, v in state_dict.items():
            if k.startswith("block.") and not k.startswith("blocks."):
                new_sd["blocks.0." + k[len("block."):]] = v
            else:
                new_sd[k] = v
        return new_sd

    def load_state_dict(self, state_dict, strict=True):
        remapped = self._remap_state_dict(state_dict)
        return super().load_state_dict(remapped, strict=strict)

    # ------------------------------------------------------------------
    # initialization
    # ------------------------------------------------------------------
    def _resolve_init_std(self) -> float:
        """Return the effective init_std; 0.0 means auto-scale to 1/sqrt(d_model)."""
        if self.cfg.init_std == 0.0:
            return 1.0 / math.sqrt(self.cfg.d_model)
        return self.cfg.init_std

    def reset_parameters(self):
        cfg = self.cfg
        base_std = self._resolve_init_std()
        emb_std = cfg.embedding_init_std if cfg.embedding_init_std is not None else base_std
        unemb_std = cfg.unembedding_init_std if cfg.unembedding_init_std is not None else base_std
        hid_std = cfg.hidden_init_std if cfg.hidden_init_std is not None else base_std

        # embeddings
        if cfg.fourier_init:
            self._fourier_init_embedding(emb_std)
        else:
            self._init_tensor(self.token_embedding.weight, emb_std)
        nn.init.normal_(self.positional_embedding, mean=0.0, std=emb_std)

        # hidden matrices (attention + mlp) across all layers
        for blk in self.blocks:
            for lin in [blk.attn.W_Q, blk.attn.W_K,
                        blk.attn.W_V, blk.attn.W_O,
                        blk.mlp.W_in, blk.mlp.W_out]:
                self._init_tensor(lin.weight, hid_std)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)

        # unembedding
        if not cfg.tie_embeddings:
            self._init_tensor(self.unembedding.weight, unemb_std)
        if self.unembedding.bias is not None:
            nn.init.zeros_(self.unembedding.bias)

    def _init_tensor(self, w: torch.Tensor, std: float):
        if self.cfg.init_scheme == "orthogonal" and w.dim() == 2:
            nn.init.orthogonal_(w)
            with torch.no_grad():
                w.mul_(std / (w.std() + 1e-12))
        else:
            nn.init.normal_(w, mean=0.0, std=std)

    def _fourier_init_embedding(self, noise_std: float):
        """Seed residue embeddings with cos/sin features then add Gaussian noise.

        The noise_std (= resolved embedding_init_std) scales the random component
        added on top of the Fourier features so the overall row-norm is comparable
        to a standard Gaussian initialisation at the same std.
        """
        cfg = self.cfg
        p = cfg.p
        d = cfg.d_model
        freqs = list(cfg.fourier_frequencies)

        emb = torch.zeros(cfg.vocab_size, d)
        k = torch.arange(p).float()
        col = 0
        for f in freqs:
            if col + 1 >= d:
                break
            angle = 2 * math.pi * f * k / p
            emb[:p, col] = torch.cos(angle)
            emb[:p, col + 1] = torch.sin(angle)
            col += 2
        # remaining dims + the "=" row get random perturbations
        emb += torch.randn_like(emb) * cfg.fourier_init_noise
        with torch.no_grad():
            self.token_embedding.weight.copy_(emb)

        if cfg.fix_fourier_embeddings:
            self.token_embedding.weight.requires_grad_(False)

    def _tie_unembedding(self):
        # share the parameter storage of the first p embedding rows
        self.unembedding.weight = nn.Parameter(self.token_embedding.weight[: self.cfg.p].clone())

    # ------------------------------------------------------------------
    # introspection helpers used by regularizers / diagnostics / langevin
    # ------------------------------------------------------------------
    def weight_matrices(self) -> dict[str, torch.Tensor]:
        """Return named 2D weight matrices for diagnostics and regularization.

        For multi-layer models, matrices from each layer are tagged as
        W_Q_L0, W_Q_L1, etc.  The untagged names W_Q … W_out refer to
        layer 0 for backward compatibility with single-layer code.
        """
        mats: dict[str, torch.Tensor] = {
            "embedding":   self.token_embedding.weight,
            "unembedding": self.unembedding.weight,
        }
        for li, blk in enumerate(self.blocks):
            tag = f"_L{li}" if len(self.blocks) > 1 else ""
            for name, w in [
                ("W_Q", blk.attn.W_Q.weight),
                ("W_K", blk.attn.W_K.weight),
                ("W_V", blk.attn.W_V.weight),
                ("W_O", blk.attn.W_O.weight),
                ("W_in",  blk.mlp.W_in.weight),
                ("W_out", blk.mlp.W_out.weight),
            ]:
                mats[f"{name}{tag}"] = w
                if li == 0:          # untagged alias for layer 0 (compat)
                    mats[name] = w
        return mats

    # mapping from group names to the matrix names they expand to
    _GROUPS = {
        "embedding":      ["embedding"],
        "unembedding":    ["unembedding"],
        "attention":      ["W_Q", "W_K", "W_V", "W_O"],
        "mlp":            ["W_in", "W_out"],
        "hidden":         ["W_Q", "W_K", "W_V", "W_O", "W_in", "W_out"],
        "all":            ["embedding", "unembedding", "W_Q", "W_K", "W_V",
                           "W_O", "W_in", "W_out"],
        # Asymmetric Circuit Assembly ablations: isolate W_O rank
        "attn_no_WO":    ["W_Q", "W_K", "W_V"],          # attention without output proj
        "hidden_no_WO":  ["W_Q", "W_K", "W_V", "W_in", "W_out"],  # engine only
        "WO_only":       ["W_O"],                          # output proj only
        "qkv":           ["W_Q", "W_K", "W_V"],           # alias
    }

    def resolve_targets(self, targets) -> list[str]:
        """Expand group names / matrix names into a flat list of matrix names."""
        if isinstance(targets, str):
            targets = [targets]
        out: list[str] = []
        for t in targets:
            out.extend(self._GROUPS.get(t, [t]))
        # de-dup, preserve order
        seen = set()
        flat = []
        for t in out:
            if t not in seen:
                seen.add(t)
                flat.append(t)
        return flat

    def named_matrices_for(self, targets) -> dict[str, torch.Tensor]:
        wm = self.weight_matrices()
        return {n: wm[n] for n in self.resolve_targets(targets) if n in wm}

    def parameters_for(self, target: str) -> list[torch.nn.Parameter]:
        """Parameters belonging to a Langevin/regularization group.

        For multi-layer models, group names like 'hidden' expand to all
        layers (W_Q_L0, W_Q_L1, …), not just layer 0.
        """
        base_names = set(self.resolve_targets(target))
        all_mats = self.weight_matrices()
        params: list[torch.nn.Parameter] = []
        seen_ids: set[int] = set()
        for mat_name, tensor in all_mats.items():
            # Match if the mat_name starts with one of the base_names
            base = mat_name.split("_L")[0] if "_L" in mat_name else mat_name
            if base in base_names:
                pid = id(tensor)
                if pid not in seen_ids:
                    params.append(tensor)
                    seen_ids.add(pid)
        # "all" should also nudge positional embedding
        if target == "all":
            params.append(self.positional_embedding)
        return [p for p in params if p.requires_grad]

    def parameters_for_freeze(self, targets) -> list[torch.nn.Parameter]:
        """Parameters to freeze for manifold-search experiments."""
        names = set(self.resolve_targets(targets))
        name_to_param = self.weight_matrices()
        params = [name_to_param[n] for n in names if n in name_to_param]
        if "embedding" in names:
            params.append(self.positional_embedding)
        return params


def count_parameters(model: nn.Module) -> dict[str, int]:
    counts = {n: p.numel() for n, p in model.named_parameters()}
    counts["__total__"] = sum(counts.values())
    return counts
