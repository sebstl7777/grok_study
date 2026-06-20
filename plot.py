"""Plot diagnostics from a run directory.

    python plot.py runs/baseline

Reads metrics.csv (scalars) and metrics.jsonl (spectra) and writes PNGs into
``<run_dir>/plots/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv(path: str) -> dict[str, list[float]]:
    cols: dict[str, list[float]] = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                try:
                    val = float(v)
                except (ValueError, TypeError):
                    continue
                cols.setdefault(k, []).append(val)
    return cols


def load_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _curve(ax, x, ys: dict, title, ylabel, logy=False, logx=True):
    for label, y in ys.items():
        n = min(len(x), len(y))
        ax.plot(x[:n], y[:n], label=label, linewidth=1.4)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def plot_run(run_dir: str):
    csv_path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"no metrics.csv in {run_dir}")
    c = load_csv(csv_path)
    out_dir = os.path.join(run_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    step = c.get("step", [])

    # offset 0 step for log scale
    xs = [s if s > 0 else 0.5 for s in step]

    # --- main 2x3 dashboard ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    if {"train_loss", "test_loss"} <= c.keys():
        _curve(axes[0, 0], xs, {"train": c["train_loss"], "test": c["test_loss"]},
               "loss", "loss", logy=True)
    if {"train_acc", "test_acc"} <= c.keys():
        _curve(axes[0, 1], xs, {"train": c["train_acc"], "test": c["test_acc"]},
               "accuracy", "acc")
    if "weight_norm" in c:
        _curve(axes[0, 2], xs, {"total": c["weight_norm"]}, "weight norm", "L2")

    layer_keys = {k: c[k] for k in c if k.startswith("norm/")}
    if layer_keys:
        _curve(axes[1, 0], xs, {k.split("/")[1]: v for k, v in layer_keys.items()},
               "layerwise weight norms", "L2")
    if {"emb_fourier_concentration"} <= c.keys():
        ys = {"emb": c["emb_fourier_concentration"]}
        if "unemb_fourier_concentration" in c:
            ys["unemb"] = c["unemb_fourier_concentration"]
        _curve(axes[1, 1], xs, ys, "Fourier concentration (top-5)", "fraction")
    if {"train_margin", "test_margin"} <= c.keys():
        _curve(axes[1, 2], xs, {"train": c["train_margin"], "test": c["test_margin"]},
               "logit margin", "margin")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dashboard.png"), dpi=120)
    plt.close(fig)

    # --- spectra dashboard ---
    sig_keys = {k: c[k] for k in c if k.startswith("sigma_max/")}
    sr_keys = {k: c[k] for k in c if k.startswith("stable_rank/")}
    if sig_keys or sr_keys:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        if sig_keys:
            _curve(axes[0], xs, {k.split("/")[1]: v for k, v in sig_keys.items()},
                   "largest singular value", "sigma_max")
        if sr_keys:
            _curve(axes[1], xs, {k.split("/")[1]: v for k, v in sr_keys.items()},
                   "stable rank", "||W||_F^2 / ||W||_2^2")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "spectra.png"), dpi=120)
        plt.close(fig)

    # --- Fourier power spectrum (first vs last available snapshot) ---
    rows = load_jsonl(os.path.join(run_dir, "metrics.jsonl"))
    snaps = [r for r in rows if "_emb_fourier_power" in r]
    if snaps:
        fig, ax = plt.subplots(figsize=(10, 5))
        for r in (snaps[0], snaps[-1]):
            power = r["_emb_fourier_power"]
            freqs = list(range(len(power)))
            ax.plot(freqs[1:], power[1:], label=f"step {r['step']}", linewidth=1.4)
        ax.set_title("embedding Fourier power spectrum (DC excluded)")
        ax.set_xlabel("frequency f")
        ax.set_ylabel("power")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fourier_spectrum.png"), dpi=120)
        plt.close(fig)

    print(f"wrote plots to {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Plot diagnostics from a run directory.")
    ap.add_argument("run_dir", type=str)
    args = ap.parse_args()
    plot_run(args.run_dir)


if __name__ == "__main__":
    main()
