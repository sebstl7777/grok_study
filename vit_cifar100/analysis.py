"""
ViT-Tiny Post-Training Analysis — Rank-Bandwidth Mismatch

Generates the key figures for the paper:

  Figure V1 — Plateau escape curves (clean test acc vs epoch, 3 conditions)
  Figure V2 — W_O vs QKV stable rank over training (per layer, per condition)
  Figure V3 — Information Bandwidth Ratio over training
  Figure V4 — Rank surgery on W_O vs W_Q (which is more sensitive?)
  Figure V5 — IB ratio vs plateau escape speed (scatter across seeds)

These figures directly answer: does the Rank-Bandwidth Mismatch hypothesis
hold at real scale (ViT-Tiny, CIFAR-100, 20% label noise)?

Usage:
    python vit_cifar100/analysis.py --run-dirs runs/vit_cifar100/
"""
from __future__ import annotations

import argparse
import csv
import copy
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from vit_cifar100.model import ViTConfig, ViTTiny

OUT = "runs/vit_cifar100/analysis"
os.makedirs(OUT, exist_ok=True)

COND_COLORS = {
    "A": "#7f8c8d",   # Baseline (grey)
    "B": "#e74c3c",   # Spectral-all (red) — fast but brittle
    "C": "#2ecc71",   # Spectral-no-WO (green) — the hypothesis winner
}
COND_LABELS = {
    "A": "Baseline (weight decay only)",
    "B": "Spectral-all (engine + W_O compressed)",
    "C": "Spectral-no-WO (engine compressed, W_O free)",
}


def load_metrics(run_dir: str) -> list[dict]:
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_summary(run_dir: str) -> dict:
    path = os.path.join(run_dir, "summary.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def collect_runs(root: str) -> dict[str, list[str]]:
    """Group run directories by condition."""
    by_cond: dict[str, list[str]] = {"A": [], "B": [], "C": []}
    if not os.path.isdir(root):
        return by_cond
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        for cond in ["A", "B", "C"]:
            if f"cond_{cond}_" in name:
                by_cond[cond].append(d)
    return by_cond


def fig_escape_curves(by_cond: dict[str, list[str]]):
    """Fig V1: clean test accuracy vs epoch for each condition."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for cond, dirs in by_cond.items():
        col = COND_COLORS[cond]
        all_accs = []
        escape_epochs = []
        for d in dirs:
            rows = load_metrics(d)
            if not rows:
                continue
            epochs = [int(r["epoch"]) for r in rows]
            accs   = [float(r["clean_test_acc"]) for r in rows]
            all_accs.append(accs)
            s = load_summary(d)
            if s.get("plateau_escape_epoch"):
                escape_epochs.append(s["plateau_escape_epoch"])

        if not all_accs:
            continue
        n = min(len(a) for a in all_accs)
        arr = np.array([a[:n] for a in all_accs])
        xs  = list(range(1, n + 1))

        axes[0].plot(xs, arr.mean(0), color=col, lw=2.5, label=COND_LABELS[cond])
        axes[0].fill_between(xs, arr.min(0), arr.max(0), color=col, alpha=0.12)

        if escape_epochs:
            axes[1].bar(cond, np.mean(escape_epochs), color=col,
                        yerr=np.std(escape_epochs), capsize=6,
                        label=COND_LABELS[cond], alpha=0.85)
            axes[1].text(cond, np.mean(escape_epochs) + 5,
                         f"{np.mean(escape_epochs):.0f}", ha="center", fontsize=10)

    axes[0].axhline(0.40, color="black", ls=":", lw=1, alpha=0.5,
                    label="Escape threshold (40%)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Clean test accuracy")
    axes[0].set_title("Clean Test Accuracy vs Epoch\n"
                      "(Hypothesis: C escapes plateau 40% earlier than A)", fontsize=10)
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Plateau escape epoch (lower = better)")
    axes[1].set_title("Plateau Escape Speed\n(first epoch clean acc > 40%)", fontsize=10)
    axes[1].grid(True, alpha=0.3, axis="y")

    fig.suptitle("Figure V1 — ViT-Tiny CIFAR-100 (20% noise): Plateau Escape", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/V1_escape_curves.png", dpi=130)
    plt.close(fig)
    print("  saved V1_escape_curves.png")


def fig_rank_trajectories(by_cond: dict[str, list[str]]):
    """Fig V2+V3: W_O rank and IB ratio over training."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for cond, dirs in by_cond.items():
        col = COND_COLORS[cond]
        all_wo, all_qkv, all_ib, all_epochs = [], [], [], []

        for d in dirs:
            rows = [r for r in load_metrics(d) if r.get("mean_sr_WO", "")]
            if not rows:
                continue
            epochs = [int(r["epoch"]) for r in rows]
            wo     = [float(r["mean_sr_WO"]) for r in rows]
            qkv    = [float(r["mean_sr_QKV"]) for r in rows]
            ib     = [float(r["mean_IB_ratio"]) for r in rows]
            all_wo.append(wo); all_qkv.append(qkv); all_ib.append(ib)
            all_epochs = epochs

        if not all_wo:
            continue
        n = min(len(a) for a in all_wo)
        xs = all_epochs[:n]

        for arr, ax, title in [
            (all_wo,  axes[0], "W_O stable rank (mean across layers)\n(Higher = broader megaphone)"),
            (all_qkv, axes[1], "QKV stable rank (mean across layers)\n(Lower = more concentrated engine)"),
            (all_ib,  axes[2], "IB Ratio: sr(W_O)/sr(QKV)\n(Higher = stronger mismatch)"),
        ]:
            mat = np.array([a[:n] for a in arr])
            ax.plot(xs, mat.mean(0), color=col, lw=2.5, label=COND_LABELS[cond])
            ax.fill_between(xs, mat.min(0), mat.max(0), color=col, alpha=0.12)

    for ax, title in zip(axes, [
        "W_O stable rank", "QKV stable rank", "IB Ratio"
    ]):
        ax.set_xlabel("Epoch"); ax.set_ylabel(title)
        ax.set_title(title + "\nvs Training Epoch", fontsize=9)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Figures V2+V3 — Rank-Bandwidth Mismatch Over Training\n"
        "Hypothesis: C maintains high sr(W_O) while compressing sr(QKV)",
        fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/V2_rank_trajectories.png", dpi=130)
    plt.close(fig)
    print("  saved V2_rank_trajectories.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dirs", type=str, default="runs/vit_cifar100")
    args = ap.parse_args()

    by_cond = collect_runs(args.run_dirs)
    print(f"Found: { {k: len(v) for k,v in by_cond.items()} }")

    fig_escape_curves(by_cond)
    fig_rank_trajectories(by_cond)
    print(f"\nAll outputs → {OUT}/")


if __name__ == "__main__":
    main()
