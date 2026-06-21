"""
ViT-Tiny for CIFAR-100 — Asymmetric Circuit Assembly Experiment

Architecture: ViT-Tiny adapted for CIFAR-100 (32×32 images).
  patch_size = 4  →  (32/4)² = 64 patches
  d_model    = 192
  n_heads    = 3   (d_head = 64)
  n_layers   = 12
  d_mlp      = 768
  ~5.7M parameters (matching timm vit_tiny_patch16_224 parameter count)

W_O is the output projection of each attention block: it maps from the
concatenated head outputs back to the residual stream.

The Rank-Bandwidth Mismatch hypothesis predicts:
  - W_Q, W_K, W_V, W_in, W_out should be LOW rank after grokking
    (concentrated algorithmic engine)
  - W_O should remain HIGH rank
    (broad-bandwidth broadcast into residual stream)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ViTConfig:
    image_size:    int   = 32
    patch_size:    int   = 4
    num_classes:   int   = 100
    d_model:       int   = 192
    n_heads:       int   = 3
    n_layers:      int   = 12
    d_mlp:         int   = 768
    dropout:       float = 0.1
    use_cls_token: bool  = True

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def seq_len(self) -> int:
        return self.n_patches + (1 if self.use_cls_token else 0)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with explicit W_Q, W_K, W_V, W_O matrices.

    W_O is kept as a separate nn.Linear so it can be selectively targeted
    by the spectral regularizer independently of W_Q/K/V.
    """

    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head  = cfg.d_head
        self.scale   = cfg.d_head ** -0.5

        # Engine matrices (hypothesis: will become low-rank)
        self.W_Q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_K = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_V = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # Output projection / megaphone (hypothesis: will stay high-rank)
        self.W_O = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.n_heads, self.d_head

        q = self.W_Q(x).reshape(B, N, H, Dh).transpose(1, 2)  # (B,H,N,Dh)
        k = self.W_K(x).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.W_V(x).reshape(B, N, H, Dh).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale          # (B,H,N,N)
        attn = self.dropout(attn.softmax(dim=-1))
        z    = (attn @ v).transpose(1, 2).reshape(B, N, D)     # (B,N,D)
        return self.W_O(z)


class MLP(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.W_in  = nn.Linear(cfg.d_model, cfg.d_mlp, bias=True)
        self.W_out = nn.Linear(cfg.d_mlp, cfg.d_model, bias=True)
        self.drop  = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_out(self.drop(F.gelu(self.W_in(x))))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.d_model)
        self.mlp  = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class ViTTiny(nn.Module):
    """ViT-Tiny for CIFAR-100 with explicit W_O matrices for rank analysis."""

    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.cfg = cfg

        # Patch embedding: (B, 3, H, W) → (B, n_patches, d_model)
        self.patch_embed = nn.Conv2d(
            3, cfg.d_model,
            kernel_size=cfg.patch_size, stride=cfg.patch_size, bias=False)

        if cfg.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        self.pos_embed = nn.Parameter(
            torch.zeros(1, cfg.seq_len, cfg.d_model))

        self.drop_embed = nn.Dropout(cfg.dropout)
        self.blocks     = nn.ModuleList([TransformerBlock(cfg)
                                         for _ in range(cfg.n_layers)])
        self.ln_final   = nn.LayerNorm(cfg.d_model)
        self.head       = nn.Linear(cfg.d_model, cfg.num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cfg.use_cls_token:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)                       # (B, d, H', W')
        x = x.flatten(2).transpose(1, 2)              # (B, n_patches, d)

        if self.cfg.use_cls_token:
            cls = self.cls_token.expand(B, -1, -1)
            x   = torch.cat([cls, x], dim=1)

        x = self.drop_embed(x + self.pos_embed)

        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)
        cls_out = x[:, 0] if self.cfg.use_cls_token else x.mean(dim=1)
        return self.head(cls_out)

    # ------------------------------------------------------------------
    # Spectral regularization interface (mirrors GrokkingTransformer API)
    # ------------------------------------------------------------------

    def weight_matrices(self, layer: int | None = None) -> dict[str, torch.Tensor]:
        """Named weight matrices for spectral diagnostics and regularization.

        layer=None → returns all layers with L{i} suffix.
        layer=i    → returns matrices for layer i only (no suffix).
        """
        mats: dict[str, torch.Tensor] = {}
        blocks = self.blocks if layer is None else [self.blocks[layer]]
        for li, blk in enumerate(blocks):
            tag = f"_L{li}" if layer is None else ""
            mats[f"W_Q{tag}"]   = blk.attn.W_Q.weight
            mats[f"W_K{tag}"]   = blk.attn.W_K.weight
            mats[f"W_V{tag}"]   = blk.attn.W_V.weight
            mats[f"W_O{tag}"]   = blk.attn.W_O.weight
            mats[f"W_in{tag}"]  = blk.mlp.W_in.weight
            mats[f"W_out{tag}"] = blk.mlp.W_out.weight
        return mats

    # Group aliases for spectral reg targets
    _GROUPS = {
        "attention":     ["W_Q", "W_K", "W_V", "W_O"],
        "mlp":           ["W_in", "W_out"],
        "hidden":        ["W_Q", "W_K", "W_V", "W_O", "W_in", "W_out"],
        "attn_no_WO":    ["W_Q", "W_K", "W_V"],
        "hidden_no_WO":  ["W_Q", "W_K", "W_V", "W_in", "W_out"],
        "WO_only":       ["W_O"],
    }

    def spectral_reg_loss(self, targets: list[str], lam: float,
                          n_iters: int = 1) -> torch.Tensor:
        """Aggregate spectral norm penalty for selected matrices, all layers."""
        base_names: set[str] = set()
        for t in targets:
            base_names.update(self._GROUPS.get(t, [t]))

        device = next(self.parameters()).device
        total = torch.zeros((), device=device)

        for li, blk in enumerate(self.blocks):
            for name, lin in [("W_Q", blk.attn.W_Q), ("W_K", blk.attn.W_K),
                               ("W_V", blk.attn.W_V), ("W_O", blk.attn.W_O),
                               ("W_in", blk.mlp.W_in), ("W_out", blk.mlp.W_out)]:
                if name not in base_names:
                    continue
                W = lin.weight
                if W.dim() != 2:
                    W = W.reshape(W.shape[0], -1)
                # Power iteration for σ_max (MPS-safe, differentiable)
                n = W.shape[1]
                v = F.normalize(torch.randn(n, device=device, dtype=W.dtype), dim=0)
                for _ in range(max(1, n_iters)):
                    u = F.normalize(W @ v, dim=0)
                    v = F.normalize(W.t() @ u, dim=0)
                sigma = (u @ (W @ v))
                total = total + lam * sigma ** 2

        return total


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
