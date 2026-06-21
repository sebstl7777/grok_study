"""
Robustness-specific comparison figures.

Each function produces one or more publication-quality figures that
support the ICLR-style claim:

  "Spectral norm regularisation and circular-smoothness regularisation
   not only accelerate grokking but also widen the stable hyperparameter
   window within which grokking reliably occurs."

Key figures:
  fig_lambda_window       — delay vs λ curve for spectral and circ_smooth,
                            showing the width of the stable grokking window.
  fig_wd_phase_diagram    — 2D grid (condition × wd) coloured by grokking delay;
                            empty cells = no grokking within budget.
  fig_lr_phase_diagram    — same for learning rate axis.
  fig_robustness_summary  — side-by-side bar chart: # grokking runs
                            per condition at each wd / lr value.
"""

from __future__ import annotations

import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


# -----------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------

def _load_summary(run_dir: str) -> dict:
    p = os.path.join(run_dir, "summary.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def _delay(r: dict) -> int | None:
    m = r.get("memorization_step")
    g = r.get("grokking_step")
    if isinstance(m, int) and isinstance(g, int):
        return g - m
    return None


def _grokked(r: dict) -> bool:
    return r.get("grokking_step") is not None


def _phase_results(all_results: list[dict], substr: str) -> list[dict]:
    return [r for r in all_results if substr in r.get("_phase", "")]


def _save(fig, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


# -----------------------------------------------------------------------
# Figure 1 — λ sensitivity: stable grokking window
# -----------------------------------------------------------------------

def fig_lambda_window(results: list[dict], out_dir: str):
    """
    For each λ value, plot mean grokking delay (y) vs log10(λ) (x).
    Separate curves for spectral and circ_smooth.
    Missing = did not grok within budget.
    """
    # group by (type, lambda)
    spectral: dict[float, list[int | None]] = {}
    circ:     dict[float, list[int | None]] = {}

    for r in results:
        rd = r.get("_run_dir", "")
        base = os.path.basename(rd)
        d = _delay(r)
        if base.startswith("spectral_lam"):
            # extract lambda from dir name: spectral_lam1e-04_seed_X
            lam_str = base.split("spectral_lam")[1].split("_seed_")[0]
            try:
                lam = float(lam_str)
                spectral.setdefault(lam, []).append(d)
            except ValueError:
                pass
        elif base.startswith("circ_lam"):
            lam_str = base.split("circ_lam")[1].split("_seed_")[0]
            try:
                lam = float(lam_str)
                circ.setdefault(lam, []).append(d)
            except ValueError:
                pass

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    def _plot_series(ax, data: dict[float, list[int | None]], label: str, color: str):
        lams = sorted(data.keys())
        means, errs, frac_grokkd = [], [], []
        for lam in lams:
            vals = [v for v in data[lam] if v is not None]
            all_v = data[lam]
            means.append(np.mean(vals) if vals else np.nan)
            errs.append(np.std(vals) if len(vals) > 1 else 0)
            frac_grokkd.append(len(vals) / max(len(all_v), 1))
        xs = np.log10(lams)
        ys = np.array(means)
        es = np.array(errs)
        ok = ~np.isnan(ys)
        ax.plot(xs[ok], ys[ok], "o-", color=color, linewidth=2.0,
                markersize=7, label=label)
        ax.fill_between(xs[ok], (ys - es)[ok], (ys + es)[ok],
                        color=color, alpha=0.15)
        # mark non-grokking points
        for i, (x, f) in enumerate(zip(xs, frac_grokkd)):
            if f < 1.0:
                ax.axvspan(x - 0.15, x + 0.15, color="red", alpha=0.07)
                ax.text(x, ax.get_ylim()[0] + 100 if ax.get_ylim()[0] > -1 else 200,
                        f"{f:.0%}", ha="center", fontsize=7, color="red")

    # spectral plot
    _plot_series(axes[0], spectral, "spectral reg", "#e74c3c")
    axes[0].set_title("Spectral Norm Reg — λ sensitivity", fontsize=11)
    axes[0].set_xlabel("log₁₀(λ)")
    axes[0].set_ylabel("mean grokking delay (steps)")
    axes[0].axhline(6320, color="gray", linestyle="--", linewidth=1.2,
                     label="baseline (no reg)")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # circ smooth plot
    _plot_series(axes[1], circ, "circular smooth", "#2980b9")
    axes[1].set_title("Circular Smoothness — λ sensitivity", fontsize=11)
    axes[1].set_xlabel("log₁₀(λ)")
    axes[1].set_ylabel("mean grokking delay (steps)")
    axes[1].axhline(6320, color="gray", linestyle="--", linewidth=1.2,
                     label="baseline (no reg)")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Figure R1 — Stable Grokking Window in λ-space\n"
                 "(red shading = fraction of seeds that failed to grok)",
                 fontsize=11)
    fig.tight_layout()
    _save(fig, f"{out_dir}/R1_lambda_window.png")


# -----------------------------------------------------------------------
# Figure 2 — Weight-decay phase diagram
# -----------------------------------------------------------------------

def fig_wd_phase_diagram(results: list[dict], baseline_p1: list[dict],
                          out_dir: str):
    """
    2D grid: rows = {baseline, spectral, circ}; cols = wd values.
    Cell colour = mean grokking delay (white if no grokking).
    """
    wds = [0.1, 0.3, 1.0, 3.0]
    conditions = ["baseline", "spectral", "circ"]
    cond_labels = {
        "baseline": "Baseline\n(AdamW only)",
        "spectral":  "Spectral λ=1e-4",
        "circ":      "Circ-smooth λ=1e-4",
    }

    # Build the grid
    delay_grid   = np.full((len(conditions), len(wds)), np.nan)
    grokked_grid = np.zeros((len(conditions), len(wds)), dtype=int)
    total_grid   = np.zeros((len(conditions), len(wds)), dtype=int)

    # also add Phase 1 baseline (wd=1.0)
    p1_delays = [_delay(r) for r in baseline_p1]
    p1_mean = np.mean([d for d in p1_delays if d is not None]) if p1_delays else np.nan

    for r in results:
        rd = r.get("_run_dir", "")
        base = os.path.basename(rd)
        # identify condition and wd
        if base.startswith("baseline_wd"):
            cond = "baseline"
            wd_str = base.split("baseline_wd")[1].split("_seed_")[0]
        elif base.startswith("spectral_wd"):
            cond = "spectral"
            wd_str = base.split("spectral_wd")[1].split("_seed_")[0]
        elif base.startswith("circ_wd"):
            cond = "circ"
            wd_str = base.split("circ_wd")[1].split("_seed_")[0]
        else:
            continue
        try:
            wd = float(wd_str)
        except ValueError:
            continue
        if wd not in wds:
            continue
        ci = conditions.index(cond)
        wi = wds.index(wd)
        total_grid[ci, wi] += 1
        d = _delay(r)
        if d is not None:
            grokked_grid[ci, wi] += 1
            if np.isnan(delay_grid[ci, wi]):
                delay_grid[ci, wi] = d
            else:
                delay_grid[ci, wi] = (delay_grid[ci, wi] + d) / 2  # running mean

    # insert Phase-1 baseline at wd=1.0
    ci = conditions.index("baseline")
    wi = wds.index(1.0)
    if np.isnan(delay_grid[ci, wi]) and not np.isnan(p1_mean):
        delay_grid[ci, wi] = p1_mean
        grokked_grid[ci, wi] = len([d for d in p1_delays if d is not None])
        total_grid[ci, wi]   = len(p1_delays)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Panel A: grokking delay heatmap
    ax = axes[0]
    vmin = np.nanmin(delay_grid[~np.isnan(delay_grid)]) if not np.all(np.isnan(delay_grid)) else 0
    vmax = np.nanmax(delay_grid[~np.isnan(delay_grid)]) if not np.all(np.isnan(delay_grid)) else 1
    cmap = plt.cm.RdYlGn_r
    cmap.set_bad("lightgray")
    im = ax.imshow(delay_grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, label="mean grokking delay (steps)")
    ax.set_xticks(range(len(wds)))
    ax.set_xticklabels([str(w) for w in wds])
    ax.set_yticks(range(len(conditions)))
    ax.set_yticklabels([cond_labels[c] for c in conditions])
    ax.set_xlabel("weight decay λ_wd")
    ax.set_title("Grokking Delay (steps)", fontsize=10)
    # annotate cells
    for ci in range(len(conditions)):
        for wi in range(len(wds)):
            v = delay_grid[ci, wi]
            g = grokked_grid[ci, wi]
            t = total_grid[ci, wi]
            if not np.isnan(v):
                ax.text(wi, ci, f"{int(v)}\n({g}/{t})",
                        ha="center", va="center", fontsize=8)
            elif t > 0:
                ax.text(wi, ci, f"✗\n(0/{t})",
                        ha="center", va="center", fontsize=8, color="red")

    # Panel B: fraction that grokked
    ax2 = axes[1]
    frac = np.where(total_grid > 0, grokked_grid / total_grid, np.nan)
    cmap2 = plt.cm.RdYlGn
    cmap2.set_bad("lightgray")
    im2 = ax2.imshow(frac, cmap=cmap2, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im2, ax=ax2, label="fraction of seeds that grokked")
    ax2.set_xticks(range(len(wds)))
    ax2.set_xticklabels([str(w) for w in wds])
    ax2.set_yticks(range(len(conditions)))
    ax2.set_yticklabels([cond_labels[c] for c in conditions])
    ax2.set_xlabel("weight decay λ_wd")
    ax2.set_title("Grokking Reliability (fraction of seeds)", fontsize=10)
    for ci in range(len(conditions)):
        for wi in range(len(wds)):
            f = frac[ci, wi]
            if not np.isnan(f):
                ax2.text(wi, ci, f"{f:.0%}",
                          ha="center", va="center", fontsize=10,
                          color="white" if f < 0.5 else "black")

    fig.suptitle("Figure R2 — Weight-Decay Robustness Phase Diagram\n"
                 "Left: grokking delay; Right: fraction of seeds grokking",
                 fontsize=11)
    fig.tight_layout()
    _save(fig, f"{out_dir}/R2_wd_phase_diagram.png")


# -----------------------------------------------------------------------
# Figure 3 — Learning-rate phase diagram
# -----------------------------------------------------------------------

def fig_lr_phase_diagram(results: list[dict], baseline_p1: list[dict],
                          out_dir: str):
    lrs = [3e-4, 1e-3, 3e-3]
    conditions = ["baseline", "spectral", "circ"]
    cond_labels = {
        "baseline": "Baseline",
        "spectral":  "Spectral λ=1e-4",
        "circ":      "Circ-smooth λ=1e-4",
    }

    delay_grid   = np.full((len(conditions), len(lrs)), np.nan)
    grokked_grid = np.zeros((len(conditions), len(lrs)), dtype=int)
    total_grid   = np.zeros((len(conditions), len(lrs)), dtype=int)

    # inject Phase-1 baseline (lr=1e-3)
    p1_delays = [_delay(r) for r in baseline_p1]
    p1_mean = np.mean([d for d in p1_delays if d is not None]) if p1_delays else np.nan
    ci = conditions.index("baseline")
    wi = lrs.index(1e-3)
    if not np.isnan(p1_mean):
        delay_grid[ci, wi] = p1_mean
        grokked_grid[ci, wi] = len([d for d in p1_delays if d is not None])
        total_grid[ci, wi]   = len(p1_delays)

    for r in results:
        rd = r.get("_run_dir", "")
        base = os.path.basename(rd)
        if base.startswith("baseline_lr"):
            cond = "baseline"
            lr_str = base.split("baseline_lr")[1].split("_seed_")[0]
        elif base.startswith("spectral_lr"):
            cond = "spectral"
            lr_str = base.split("spectral_lr")[1].split("_seed_")[0]
        elif base.startswith("circ_lr"):
            cond = "circ"
            lr_str = base.split("circ_lr")[1].split("_seed_")[0]
        else:
            continue
        try:
            lr = float(lr_str)
        except ValueError:
            continue
        if lr not in lrs:
            continue
        ci = conditions.index(cond)
        wi = lrs.index(lr)
        total_grid[ci, wi] += 1
        d = _delay(r)
        if d is not None:
            grokked_grid[ci, wi] += 1
            if np.isnan(delay_grid[ci, wi]):
                delay_grid[ci, wi] = d
            else:
                delay_grid[ci, wi] = (delay_grid[ci, wi] + d) / 2

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cmap = plt.cm.RdYlGn_r
    cmap.set_bad("lightgray")
    cmap2 = plt.cm.RdYlGn
    cmap2.set_bad("lightgray")
    vmin = np.nanmin(delay_grid) if not np.all(np.isnan(delay_grid)) else 0
    vmax = np.nanmax(delay_grid) if not np.all(np.isnan(delay_grid)) else 1

    im = axes[0].imshow(delay_grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=axes[0], label="mean grokking delay (steps)")
    axes[0].set_xticks(range(len(lrs)))
    axes[0].set_xticklabels([f"{lr:.0e}" for lr in lrs])
    axes[0].set_yticks(range(len(conditions)))
    axes[0].set_yticklabels([cond_labels[c] for c in conditions])
    axes[0].set_xlabel("learning rate")
    axes[0].set_title("Grokking Delay (steps)", fontsize=10)
    for ci in range(len(conditions)):
        for wi in range(len(lrs)):
            v = delay_grid[ci, wi]
            g = grokked_grid[ci, wi]
            t = total_grid[ci, wi]
            if not np.isnan(v):
                axes[0].text(wi, ci, f"{int(v)}\n({g}/{t})",
                             ha="center", va="center", fontsize=8)
            elif t > 0:
                axes[0].text(wi, ci, "✗", ha="center", va="center",
                             fontsize=12, color="red")

    frac = np.where(total_grid > 0, grokked_grid / total_grid, np.nan)
    im2 = axes[1].imshow(frac, cmap=cmap2, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im2, ax=axes[1], label="fraction of seeds grokked")
    axes[1].set_xticks(range(len(lrs)))
    axes[1].set_xticklabels([f"{lr:.0e}" for lr in lrs])
    axes[1].set_yticks(range(len(conditions)))
    axes[1].set_yticklabels([cond_labels[c] for c in conditions])
    axes[1].set_xlabel("learning rate")
    axes[1].set_title("Grokking Reliability (fraction of seeds)", fontsize=10)
    for ci in range(len(conditions)):
        for wi in range(len(lrs)):
            f = frac[ci, wi]
            if not np.isnan(f):
                axes[1].text(wi, ci, f"{f:.0%}",
                              ha="center", va="center", fontsize=10,
                              color="white" if f < 0.5 else "black")

    fig.suptitle("Figure R3 — Learning-Rate Robustness Phase Diagram",
                 fontsize=11)
    fig.tight_layout()
    _save(fig, f"{out_dir}/R3_lr_phase_diagram.png")


# -----------------------------------------------------------------------
# Figure 4 — Combined robustness summary bars
# -----------------------------------------------------------------------

def fig_robustness_summary(rob_results: list[dict], baseline_p1: list[dict],
                            out_dir: str):
    """
    Bar chart: for each (condition, axis value) combination, show
    the mean grokking delay and whether grokking occurred.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    colors = {"baseline": "#95a5a6", "spectral": "#e74c3c", "circ": "#2980b9"}
    cond_labels = {"baseline": "Baseline", "spectral": "Spectral", "circ": "Circ-smooth"}

    # wd panel
    wds = [0.1, 0.3, 1.0, 3.0]
    ax = axes[0]
    width = 0.28
    offsets = {"baseline": -width, "spectral": 0, "circ": width}
    for cond in ["baseline", "spectral", "circ"]:
        means, errs, xticks = [], [], []
        for i, wd in enumerate(wds):
            relevant = [
                r for r in rob_results
                if f"{cond}_wd{wd}" in r.get("_run_dir", "")
            ]
            # add Phase 1 for baseline @ wd=1.0
            if cond == "baseline" and wd == 1.0:
                relevant = baseline_p1
            delays = [_delay(r) for r in relevant if _delay(r) is not None]
            means.append(np.mean(delays) if delays else 0)
            errs.append(np.std(delays) if len(delays) > 1 else 0)
            xticks.append(i)
        xs = np.array(xticks) + offsets[cond]
        bars = ax.bar(xs, means, width=width * 0.9, color=colors[cond],
                      label=cond_labels[cond], alpha=0.85, edgecolor="white")
        ax.errorbar(xs, means, yerr=errs, fmt="none", color="black",
                    capsize=3, linewidth=1.2)
    ax.set_xticks(range(len(wds)))
    ax.set_xticklabels([str(w) for w in wds])
    ax.set_xlabel("weight decay")
    ax.set_ylabel("mean grokking delay (steps)")
    ax.set_title("Weight-Decay Robustness", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(bottom=0)

    # lr panel
    lrs = [3e-4, 1e-3, 3e-3]
    ax2 = axes[1]
    for cond in ["baseline", "spectral", "circ"]:
        means, errs = [], []
        for lr in lrs:
            lr_tag = f"{lr:.0e}"
            relevant = [
                r for r in rob_results
                if f"{cond}_lr{lr_tag}" in r.get("_run_dir", "")
            ]
            if cond == "baseline" and abs(lr - 1e-3) < 1e-10:
                relevant = baseline_p1
            delays = [_delay(r) for r in relevant if _delay(r) is not None]
            means.append(np.mean(delays) if delays else 0)
            errs.append(np.std(delays) if len(delays) > 1 else 0)
        xs = np.array(range(len(lrs))) + offsets[cond]
        ax2.bar(xs, means, width=width * 0.9, color=colors[cond],
                label=cond_labels[cond], alpha=0.85, edgecolor="white")
        ax2.errorbar(xs, means, yerr=errs, fmt="none", color="black",
                     capsize=3, linewidth=1.2)
    ax2.set_xticks(range(len(lrs)))
    ax2.set_xticklabels([f"{lr:.0e}" for lr in lrs])
    ax2.set_xlabel("learning rate")
    ax2.set_ylabel("mean grokking delay (steps)")
    ax2.set_title("Learning-Rate Robustness", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.set_ylim(bottom=0)

    fig.suptitle("Figure R4 — Robustness Summary: Grokking Delay Across Hyperparameter Axes\n"
                 "(bars absent / zero = no grokking within budget)",
                 fontsize=11)
    fig.tight_layout()
    _save(fig, f"{out_dir}/R4_robustness_summary.png")


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

def generate_robustness_plots(rob_results_path: str = "runs/robustness_results.json",
                               main_results_path: str = "runs/all_results.json",
                               out_dir: str = "runs/robustness_plots"):
    os.makedirs(out_dir, exist_ok=True)

    rob_results = []
    if os.path.exists(rob_results_path):
        with open(rob_results_path) as f:
            rob_results = json.load(f)

    baseline_p1 = []
    if os.path.exists(main_results_path):
        with open(main_results_path) as f:
            all_r = json.load(f)
        baseline_p1 = [r for r in all_r if "Phase 1" in r.get("_phase", "")]

    p6 = [r for r in rob_results if "Phase 6" in r.get("_phase", "")]
    p7 = [r for r in rob_results if "Phase 7" in r.get("_phase", "")]
    p8 = [r for r in rob_results if "Phase 8" in r.get("_phase", "")]

    if p6:
        fig_lambda_window(p6, out_dir)
    if p7:
        fig_wd_phase_diagram(p7, baseline_p1, out_dir)
    if p8:
        fig_lr_phase_diagram(p8, baseline_p1, out_dir)
    if p7 or p8:
        fig_robustness_summary(p7 + p8, baseline_p1, out_dir)

    print(f"\nAll robustness figures written to {out_dir}/")


if __name__ == "__main__":
    generate_robustness_plots()
