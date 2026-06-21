"""Cross-run comparison figures for the tech report.

Each function reads metrics.csv files from multiple run directories
and produces a single comparison figure.
"""

from __future__ import annotations

import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np


# -----------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------

def _load_csv(run_dir: str) -> dict[str, list[float]]:
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(path):
        return {}
    out: dict[str, list[float]] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                try:
                    out.setdefault(k, []).append(float(v))
                except (ValueError, TypeError):
                    pass
    return out


def _load_summary(run_dir: str) -> dict:
    p = os.path.join(run_dir, "summary.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def _load_jsonl(run_dir: str) -> list[dict]:
    p = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(p):
        return []
    rows = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def _xs(c: dict) -> list[float]:
    return [max(s, 0.5) for s in c.get("step", [])]


# -----------------------------------------------------------------------
# Figure generators
# -----------------------------------------------------------------------

def fig_baseline_curves(run_dirs: list[str], out_path: str):
    """Train/test accuracy + loss curves for multiple seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colours = plt.cm.tab10(np.linspace(0, 1, max(len(run_dirs), 1)))
    for i, (rd, col) in enumerate(zip(run_dirs, colours)):
        c = _load_csv(rd)
        if not c:
            continue
        xs = _xs(c)
        label = os.path.basename(rd)
        axes[0].plot(xs, c.get("train_acc", []), color=col, linewidth=1.2,
                     linestyle="-", label=f"{label} train")
        axes[0].plot(xs, c.get("test_acc",  []), color=col, linewidth=1.2,
                     linestyle="--")
        axes[1].plot(xs, c.get("train_loss", []), color=col, linewidth=1.2,
                     linestyle="-")
        axes[1].plot(xs, c.get("test_loss",  []), color=col, linewidth=1.2,
                     linestyle="--")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("training step")
        ax.grid(True, alpha=0.3)
        ax.axhline(0.99, color="gray", linestyle=":", linewidth=0.8)
    axes[0].set_title("Accuracy (solid=train, dashed=test)")
    axes[0].set_ylabel("accuracy")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].set_title("Loss (solid=train, dashed=test)")
    axes[1].set_ylabel("cross-entropy loss")
    axes[1].set_yscale("log")
    fig.suptitle("Phase 1 — Baseline Grokking (5 seeds)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  saved {out_path}")


def fig_init_sweep(run_dirs_by_init: dict[str, list[str]], out_path: str):
    """Accuracy vs step for different init_std values (averaged across seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colours = plt.cm.viridis(np.linspace(0.1, 0.9, max(len(run_dirs_by_init), 1)))
    init_labels = sorted(run_dirs_by_init.keys(),
                         key=lambda x: float(x) if x != "auto" else 0.088)
    for col, label in zip(colours, init_labels):
        dirs = run_dirs_by_init[label]
        all_train: list[list[float]] = []
        all_test:  list[list[float]] = []
        all_xs: list[list[float]] = []
        for rd in dirs:
            c = _load_csv(rd)
            if not c:
                continue
            all_train.append(c.get("train_acc", []))
            all_test.append(c.get("test_acc",  []))
            all_xs.append(_xs(c))
        if not all_train:
            continue
        # use first seed's xs as reference
        xs = all_xs[0]
        n = min(len(xs), min(len(t) for t in all_train))
        tr = np.array([t[:n] for t in all_train])
        te = np.array([t[:n] for t in all_test])
        axes[0].plot(xs[:n], tr.mean(0), color=col, linewidth=1.5, label=label)
        axes[0].fill_between(xs[:n], tr.min(0), tr.max(0), color=col, alpha=0.15)
        axes[1].plot(xs[:n], te.mean(0), color=col, linewidth=1.5, label=label)
        axes[1].fill_between(xs[:n], te.min(0), te.max(0), color=col, alpha=0.15)
    for ax, title in zip(axes, ["Train accuracy", "Test accuracy"]):
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel("accuracy")
        ax.set_title(title)
        ax.axhline(0.99, color="gray", linestyle=":", linewidth=0.8)
        ax.legend(title="init_std", fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Phase 2 — Initialization Scale Sweep", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  saved {out_path}")


def fig_grokking_delay_bar(summaries: list[dict], labels: list[str],
                            out_path: str, title: str = "Grokking delay"):
    """Bar chart of grokking delay (grokking_step - memorization_step)."""
    delays = []
    for s in summaries:
        m = s.get("memorization_step")
        g = s.get("grokking_step")
        if m is not None and g is not None:
            delays.append(g - m)
        elif m is not None:
            delays.append(None)  # memorized but no grokking
        else:
            delays.append(None)  # no memorization

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.7), 5))
    colours = ["#2ecc71" if d is not None else "#e74c3c" for d in delays]
    heights = [d if d is not None else 0 for d in delays]
    bars = ax.bar(range(len(labels)), heights, color=colours, edgecolor="white")
    for i, (b, d) in enumerate(zip(bars, delays)):
        if d is not None:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 50,
                    f"{d}", ha="center", fontsize=7, rotation=90)
        else:
            ax.text(i, 200, "N/A", ha="center", fontsize=7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("grokking_step − memorization_step")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  saved {out_path}")


def fig_fourier_evolution(run_dirs: list[str], out_path: str,
                           title: str = "Fourier concentration over training"):
    """Embedding Fourier concentration vs step for multiple runs."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colours = plt.cm.tab10(np.linspace(0, 1, max(len(run_dirs), 1)))
    for rd, col in zip(run_dirs, colours):
        c = _load_csv(rd)
        if "emb_fourier_concentration" not in c:
            continue
        xs = _xs(c)
        n = min(len(xs), len(c["emb_fourier_concentration"]))
        ax.plot(xs[:n], c["emb_fourier_concentration"][:n],
                color=col, linewidth=1.4, label=os.path.basename(rd))
    ax.set_xscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("Fourier concentration (top-5 freq fraction)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  saved {out_path}")


def fig_weight_norms(run_dirs: list[str], out_path: str, title: str = ""):
    """Total weight norm and per-group norms vs step."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colours = plt.cm.tab10(np.linspace(0, 1, max(len(run_dirs), 1)))
    for rd, col in zip(run_dirs, colours):
        c = _load_csv(rd)
        if not c:
            continue
        xs = _xs(c)
        label = os.path.basename(rd)
        if "weight_norm" in c:
            n = min(len(xs), len(c["weight_norm"]))
            axes[0].plot(xs[:n], c["weight_norm"][:n], color=col,
                         linewidth=1.3, label=label)
        for group, ls in [("embedding_norm", "-"), ("unembedding_norm", "--"),
                           ("mlp_weight_norm", ":")]:
            if group in c:
                n = min(len(xs), len(c[group]))
                axes[1].plot(xs[:n], c[group][:n], color=col,
                             linewidth=1.2, linestyle=ls)
    axes[0].set_title("Total weight norm")
    axes[1].set_title("Emb (solid) / Unemb (dash) / MLP (dot)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel("L2 norm")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  saved {out_path}")


def fig_spectral_evolution(run_dirs: list[str], out_path: str, matrix: str = "W_in",
                            title: str = ""):
    """Largest singular value and stable rank vs step for a chosen matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colours = plt.cm.tab10(np.linspace(0, 1, max(len(run_dirs), 1)))
    for rd, col in zip(run_dirs, colours):
        c = _load_csv(rd)
        if not c:
            continue
        xs = _xs(c)
        label = os.path.basename(rd)
        key_s = f"sigma_max/{matrix}"
        key_r = f"stable_rank/{matrix}"
        if key_s in c:
            n = min(len(xs), len(c[key_s]))
            axes[0].plot(xs[:n], c[key_s][:n], color=col, linewidth=1.3, label=label)
        if key_r in c:
            n = min(len(xs), len(c[key_r]))
            axes[1].plot(xs[:n], c[key_r][:n], color=col, linewidth=1.3)
    axes[0].set_title(f"σ_max ({matrix})")
    axes[1].set_title(f"stable rank ({matrix})")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  saved {out_path}")


def fig_fourier_spectrum_snapshot(run_dirs: list[str], out_path: str,
                                   title: str = "Embedding Fourier spectra (final)"):
    """Plot embedding Fourier power spectrum at the final checkpoint."""
    fig, axes = plt.subplots(1, min(len(run_dirs), 4),
                              figsize=(4 * min(len(run_dirs), 4), 4),
                              squeeze=False)
    axes = axes[0]
    for ax, rd in zip(axes, run_dirs[:4]):
        rows = _load_jsonl(rd)
        snaps = [r for r in rows if "_emb_fourier_power" in r]
        if not snaps:
            ax.set_title(f"{os.path.basename(rd)}\n(no data)")
            continue
        last = snaps[-1]
        power = last["_emb_fourier_power"]
        freqs = list(range(len(power)))
        ax.bar(freqs[1:], power[1:], color="#3498db", edgecolor="none", width=0.9)
        ax.set_title(f"{os.path.basename(rd)}\n(step {last['step']})", fontsize=9)
        ax.set_xlabel("freq f")
        ax.set_ylabel("power")
        ax.set_xlim(0, min(60, len(power)))
        ax.grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  saved {out_path}")


# -----------------------------------------------------------------------
# Generate all comparison figures for the report
# -----------------------------------------------------------------------

def generate_all(results_path: str = "runs/all_results.json",
                 out_dir: str = "runs/comparison_plots"):
    os.makedirs(out_dir, exist_ok=True)

    # load results index
    if os.path.exists(results_path):
        with open(results_path) as f:
            all_results = json.load(f)
    else:
        all_results = []

    # ---- Phase 1: baseline ----
    p1_dirs = sorted([
        r["_run_dir"] for r in all_results if r.get("_phase") == "Phase 1 — Baseline"
        and os.path.exists(r.get("_run_dir", ""))
    ])
    if not p1_dirs:
        p1_dirs = _glob_runs("runs/phase1")
    if p1_dirs:
        fig_baseline_curves(p1_dirs, f"{out_dir}/phase1_accuracy_curves.png")
        fig_weight_norms(p1_dirs, f"{out_dir}/phase1_weight_norms.png",
                         title="Phase 1 — Weight Norm Trajectories")
        fig_fourier_evolution(p1_dirs, f"{out_dir}/phase1_fourier_concentration.png",
                               title="Phase 1 — Fourier Concentration (5 seeds)")
        fig_fourier_spectrum_snapshot(p1_dirs, f"{out_dir}/phase1_fourier_spectra.png",
                                       title="Phase 1 — Final Embedding Fourier Spectra")
        fig_spectral_evolution(p1_dirs, f"{out_dir}/phase1_spectral_W_in.png",
                                matrix="W_in", title="Phase 1 — W_in spectral dynamics")
        p1_summaries = [_load_summary(d) for d in p1_dirs]
        fig_grokking_delay_bar(
            p1_summaries, [os.path.basename(d) for d in p1_dirs],
            f"{out_dir}/phase1_grokking_delay.png",
            title="Phase 1 — Grokking delay per seed")

    # ---- Phase 2: init sweep ----
    p2_dirs_by_init = {}
    for entry in all_results:
        if "Phase 2" in entry.get("_phase", ""):
            rd = entry.get("_run_dir", "")
            if os.path.exists(rd):
                # extract init_std from directory name
                base = os.path.basename(rd)
                label = base.split("_seed_")[0].replace("std_", "")
                p2_dirs_by_init.setdefault(label, []).append(rd)
    if not p2_dirs_by_init:
        for d in _glob_runs("runs/phase2"):
            base = os.path.basename(d)
            label = base.split("_seed_")[0].replace("std_", "")
            p2_dirs_by_init.setdefault(label, []).append(d)
    if p2_dirs_by_init:
        fig_init_sweep(p2_dirs_by_init, f"{out_dir}/phase2_init_sweep.png")
        p2_sums = []
        p2_labs = []
        for label in sorted(p2_dirs_by_init.keys(),
                             key=lambda x: float(x) if x != "auto" else 0.088):
            for rd in p2_dirs_by_init[label]:
                p2_sums.append(_load_summary(rd))
                p2_labs.append(f"{label}\n{os.path.basename(rd).split('_seed_')[1]}")
        fig_grokking_delay_bar(p2_sums, p2_labs,
                                f"{out_dir}/phase2_grokking_delay.png",
                                title="Phase 2 — Grokking delay by init_std")

    # ---- Phase 3: Langevin ----
    p3_dirs = _phase_dirs(all_results, "Phase 3", "runs/phase3")
    if p3_dirs:
        # compare test accuracy: baseline seed 0 vs Langevin variants
        p1_s0 = [d for d in p1_dirs if "seed_0" in d]
        fig_fourier_evolution(p3_dirs[:4],
                               f"{out_dir}/phase3_fourier_concentration.png",
                               title="Phase 3 — Langevin: Fourier concentration")
        p3_sums = [_load_summary(d) for d in p3_dirs]
        p3_labs = [os.path.basename(d) for d in p3_dirs]
        fig_grokking_delay_bar(p3_sums, p3_labs,
                                f"{out_dir}/phase3_grokking_delay.png",
                                title="Phase 3 — Grokking delay with Langevin")

    # ---- Phase 4: Spectral ----
    p4_dirs = _phase_dirs(all_results, "Phase 4", "runs/phase4")
    if p4_dirs:
        fig_spectral_evolution(p4_dirs, f"{out_dir}/phase4_sigma_max.png",
                                matrix="W_in",
                                title="Phase 4 — Spectral reg: σ_max(W_in)")
        p4_sums = [_load_summary(d) for d in p4_dirs]
        p4_labs = [os.path.basename(d) for d in p4_dirs]
        fig_grokking_delay_bar(p4_sums, p4_labs,
                                f"{out_dir}/phase4_grokking_delay.png",
                                title="Phase 4 — Grokking delay with spectral reg")

    # ---- Phase 5: Geometry ----
    p5_dirs = _phase_dirs(all_results, "Phase 5", "runs/phase5")
    if p5_dirs:
        fig_fourier_evolution(p5_dirs, f"{out_dir}/phase5_fourier_concentration.png",
                               title="Phase 5 — Geometry: Fourier concentration")
        fig_fourier_spectrum_snapshot(p5_dirs,
                                       f"{out_dir}/phase5_fourier_spectra.png",
                                       title="Phase 5 — Final Fourier spectra")
        p5_sums = [_load_summary(d) for d in p5_dirs]
        p5_labs = [os.path.basename(d) for d in p5_dirs]
        fig_grokking_delay_bar(p5_sums, p5_labs,
                                f"{out_dir}/phase5_grokking_delay.png",
                                title="Phase 5 — Grokking delay: geometry interventions")

    print(f"\nAll comparison figures written to {out_dir}/")


def _glob_runs(base_dir: str) -> list[str]:
    if not os.path.isdir(base_dir):
        return []
    return sorted([
        os.path.join(base_dir, d) for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
        and os.path.exists(os.path.join(base_dir, d, "metrics.csv"))
    ])


def _phase_dirs(all_results: list[dict], phase_substr: str,
                fallback: str) -> list[str]:
    dirs = [
        r["_run_dir"] for r in all_results
        if phase_substr in r.get("_phase", "")
        and os.path.exists(r.get("_run_dir", ""))
    ]
    if not dirs:
        dirs = _glob_runs(fallback)
    return dirs


if __name__ == "__main__":
    generate_all()
