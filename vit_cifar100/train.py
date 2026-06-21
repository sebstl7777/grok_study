"""
ViT-Tiny CIFAR-100 Training Script — Asymmetric Circuit Assembly Experiment

Three conditions:
  A. Baseline       — AdamW + cosine LR + weight decay (no spectral reg)
  B. Spectral-all   — + spectral reg on ALL attention matrices including W_O
  C. Spectral-no-WO — + spectral reg on all EXCEPT W_O (the hypothesis: best)

Key metric: "plateau escape epoch" — first epoch where clean test accuracy
exceeds 40% (baseline typically plateaus around 20-30% under noisy labels
before eventually grokking, if it does at all within 300 epochs).

Grokking in this setting:
  Phase 1 (memorization):  noisy train acc → 100%, clean test acc stagnates
  Phase 2 (escape):        network finds the true signal, clean test acc jumps
  Phase 3 (generalization): clean test acc converges to ~60-65%

If Condition C escapes the plateau 40% faster than Condition A, the toy
critique of the modular addition results dies. The Rank-Bandwidth Mismatch
hypothesis holds at real scale.

Usage (NOT run here — this is the design):
    python vit_cifar100/train.py --condition A --seed 0
    python vit_cifar100/train.py --condition B --seed 0 --spectral-lambda 1e-4
    python vit_cifar100/train.py --condition C --seed 0 --spectral-lambda 1e-4
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from vit_cifar100.model import ViTConfig, ViTTiny, count_parameters
from vit_cifar100.data  import make_cifar100_loaders


# ---------------------------------------------------------------------------
# Spectral diagnostics (per-layer W_O stable rank)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_wo_stable_ranks(model: ViTTiny) -> dict[str, float]:
    """Stable rank of W_O in each transformer layer (CPU SVD)."""
    out = {}
    for li, blk in enumerate(model.blocks):
        W = blk.attn.W_O.weight.detach().float().cpu()
        svals = torch.linalg.svdvals(W)
        fro2  = (svals ** 2).sum().item()
        sr    = fro2 / (svals[0].item() ** 2 + 1e-12)
        out[f"sr_WO_L{li}"] = sr
    return out


@torch.no_grad()
def compute_engine_stable_ranks(model: ViTTiny) -> dict[str, float]:
    """Mean stable rank of W_Q, W_K, W_V across all layers."""
    out = {}
    for li, blk in enumerate(model.blocks):
        srs = []
        for name, lin in [("W_Q", blk.attn.W_Q), ("W_K", blk.attn.W_K),
                           ("W_V", blk.attn.W_V)]:
            W = lin.weight.detach().float().cpu()
            svals = torch.linalg.svdvals(W)
            fro2  = (svals ** 2).sum().item()
            srs.append(fro2 / (svals[0].item() ** 2 + 1e-12))
        out[f"sr_QKV_L{li}"] = float(sum(srs) / len(srs))
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: ViTTiny, loader, device: torch.device) -> tuple[float, float]:
    """Returns (accuracy, loss)."""
    model.eval()
    total_loss, total_correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        total_loss    += F.cross_entropy(logits, labels, reduction="sum").item()
        total_correct += (logits.argmax(1) == labels).sum().item()
        n += labels.size(0)
    model.train()
    return total_correct / n, total_loss / n


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    condition:        str   = "A",
    spectral_lambda:  float = 1e-4,
    spectral_targets: list  = None,
    seed:             int   = 0,
    epochs:           int   = 300,
    lr:               float = 1e-3,
    weight_decay:     float = 0.1,
    batch_size:       int   = 256,
    p_noise:          float = 0.20,
    data_root:        str   = "./data",
    run_dir:          str   = None,
    device_name:      str   = "auto",
    diag_every:       int   = 5,       # spectral diagnostics every N epochs
    plateau_threshold: float = 0.40,   # "escape" threshold for clean test acc
):
    if spectral_targets is None:
        spectral_targets = {
            "A": [],
            "B": ["hidden"],          # all attention matrices including W_O
            "C": ["hidden_no_WO"],    # engine only, W_O free
        }[condition]

    if run_dir is None:
        run_dir = f"runs/vit_cifar100/cond_{condition}_seed{seed}"
    os.makedirs(run_dir, exist_ok=True)

    # Device
    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_name)
    print(f"Device: {device}")

    torch.manual_seed(seed)

    # Model
    cfg   = ViTConfig()
    model = ViTTiny(cfg).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    # Data
    train_loader, clean_loader, test_loader = make_cifar100_loaders(
        data_root=data_root, p_noise=p_noise, batch_size=batch_size)

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay, betas=(0.9, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    # Logging
    log_path = os.path.join(run_dir, "metrics.csv")
    summary  = {
        "condition":          condition,
        "spectral_targets":   spectral_targets,
        "spectral_lambda":    spectral_lambda,
        "seed":               seed,
        "plateau_escape_epoch": None,   # first epoch with clean_test_acc > plateau_threshold
        "memorization_epoch": None,     # first epoch with noisy_train_acc > 0.99
        "final_clean_test_acc": None,
    }
    cfg_dict = {
        "condition": condition, "spectral_lambda": spectral_lambda,
        "spectral_targets": spectral_targets, "seed": seed, "epochs": epochs,
        "lr": lr, "weight_decay": weight_decay, "p_noise": p_noise,
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)

    fieldnames = [
        "epoch", "noisy_train_acc", "noisy_train_loss",
        "clean_test_acc", "clean_test_loss",
        "clean_train_acc", "reg_loss", "lr",
        # Rank-bandwidth mismatch metrics (logged every diag_every epochs)
        "mean_sr_WO", "mean_sr_QKV", "mean_IB_ratio",
        "sr_WO_L0", "sr_WO_L6", "sr_WO_L11",       # early/mid/late layer
        "sr_QKV_L0", "sr_QKV_L6", "sr_QKV_L11",
    ]
    log_file = open(log_path, "w", newline="")
    writer   = csv.DictWriter(log_file, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        noisy_correct, noisy_loss_sum, n_train = 0, 0.0, 0
        total_reg = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            task_loss = F.cross_entropy(logits, labels)

            reg_loss = model.spectral_reg_loss(spectral_targets, spectral_lambda) \
                       if spectral_targets else torch.zeros((), device=device)

            (task_loss + reg_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            noisy_correct  += (logits.argmax(1) == labels).sum().item()
            noisy_loss_sum += task_loss.item() * labels.size(0)
            total_reg      += reg_loss.item()
            n_train        += labels.size(0)

        scheduler.step()

        noisy_train_acc  = noisy_correct / n_train
        noisy_train_loss = noisy_loss_sum / n_train
        clean_test_acc, clean_test_loss = evaluate(model, test_loader, device)
        clean_train_acc, _              = evaluate(model, clean_loader, device)

        # Grokking bookkeeping
        if summary["memorization_epoch"] is None and noisy_train_acc >= 0.99:
            summary["memorization_epoch"] = epoch
            print(f"  *** MEMORIZED at epoch {epoch}: "
                  f"noisy_train={noisy_train_acc:.3f} "
                  f"clean_test={clean_test_acc:.3f}")

        if summary["plateau_escape_epoch"] is None and \
                clean_test_acc >= plateau_threshold:
            summary["plateau_escape_epoch"] = epoch
            print(f"  *** PLATEAU ESCAPE at epoch {epoch}: "
                  f"clean_test_acc={clean_test_acc:.3f}")

        # Spectral diagnostics (every diag_every epochs or first/last)
        row: dict = {
            "epoch":            epoch,
            "noisy_train_acc":  noisy_train_acc,
            "noisy_train_loss": noisy_train_loss,
            "clean_test_acc":   clean_test_acc,
            "clean_test_loss":  clean_test_loss,
            "clean_train_acc":  clean_train_acc,
            "reg_loss":         total_reg / max(1, len(train_loader)),
            "lr":               scheduler.get_last_lr()[0],
        }
        if epoch % diag_every == 0 or epoch in (1, epochs):
            wo_ranks  = compute_wo_stable_ranks(model)
            qkv_ranks = compute_engine_stable_ranks(model)
            row["mean_sr_WO"]  = sum(wo_ranks.values()) / len(wo_ranks)
            row["mean_sr_QKV"] = sum(qkv_ranks.values()) / len(qkv_ranks)
            row["mean_IB_ratio"] = row["mean_sr_WO"] / (row["mean_sr_QKV"] + 1e-8)
            for li in [0, 6, 11]:
                row[f"sr_WO_L{li}"]  = wo_ranks.get(f"sr_WO_L{li}", float("nan"))
                row[f"sr_QKV_L{li}"] = qkv_ranks.get(f"sr_QKV_L{li}", float("nan"))

        writer.writerow(row)
        log_file.flush()

        elapsed = (time.time() - t0) / 60
        print(f"epoch {epoch:3d}/{epochs}  "
              f"noisy_train={noisy_train_acc:.3f}  "
              f"clean_test={clean_test_acc:.3f}  "
              f"IB={row.get('mean_IB_ratio', float('nan')):.2f}  "
              f"{elapsed:.1f}min", flush=True)

    log_file.close()
    summary["final_clean_test_acc"] = clean_test_acc
    summary["wall_time_min"] = round((time.time() - t0) / 60, 1)

    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. escape_epoch={summary['plateau_escape_epoch']}  "
          f"final_acc={summary['final_clean_test_acc']:.3f}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Train ViT-Tiny on CIFAR-100 with label noise "
                    "(Asymmetric Circuit Assembly experiment)")
    ap.add_argument("--condition", choices=["A", "B", "C"], required=True)
    ap.add_argument("--seed",     type=int,   default=0)
    ap.add_argument("--epochs",   type=int,   default=300)
    ap.add_argument("--lr",       type=float, default=1e-3)
    ap.add_argument("--wd",       type=float, default=0.1)
    ap.add_argument("--batch",    type=int,   default=256)
    ap.add_argument("--noise",    type=float, default=0.20)
    ap.add_argument("--spectral-lambda", type=float, default=1e-4)
    ap.add_argument("--data-root", type=str,  default="./data")
    ap.add_argument("--run-dir",   type=str,  default=None)
    ap.add_argument("--device",    type=str,  default="auto")
    args = ap.parse_args()

    train(
        condition=args.condition,
        spectral_lambda=args.spectral_lambda,
        seed=args.seed, epochs=args.epochs, lr=args.lr,
        weight_decay=args.wd, batch_size=args.batch,
        p_noise=args.noise, data_root=args.data_root,
        run_dir=args.run_dir, device_name=args.device,
    )


if __name__ == "__main__":
    main()
