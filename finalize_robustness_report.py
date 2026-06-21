"""
Run this after run_robustness.py completes (or at any point) to append
the Phase 7 (wd) and Phase 8 (lr) results to tech_report.md.

Usage:
    python finalize_robustness_report.py
"""
from __future__ import annotations
import json, os, statistics, math
from collections import defaultdict
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASELINE = 6320
ROB_PLOTS = "runs/robustness_plots"
os.makedirs(ROB_PLOTS, exist_ok=True)

# -----------------------------------------------------------------------
# Load all available summaries from phase 6-8 directories
# -----------------------------------------------------------------------

def load_all():
    results = []
    for phase in [6, 7, 8]:
        base = f"runs/phase{phase}"
        if not os.path.isdir(base):
            continue
        for d in sorted(os.listdir(base)):
            sp = os.path.join(base, d, "summary.json")
            if not os.path.exists(sp):
                continue
            with open(sp) as f:
                r = json.load(f)
            r["_run_dir"] = os.path.join(base, d)
            r["_phase_num"] = phase
            results.append(r)
    return results


def delay(r):
    g, m = r.get("grokking_step"), r.get("memorization_step")
    return (g - m) if isinstance(g, int) and isinstance(m, int) else None


def mean_delay(runs):
    delays = [delay(r) for r in runs if delay(r) is not None]
    return statistics.mean(delays) if delays else None


def grok_fraction(runs):
    g = sum(1 for r in runs if r.get("grokking_step") is not None)
    return g, len(runs)


# -----------------------------------------------------------------------
# Phase 7 — weight-decay table
# -----------------------------------------------------------------------

def wd_table(p7, baseline_p1):
    wds = [0.1, 0.3, 1.0, 3.0]
    conditions = [
        ("baseline", "Baseline (AdamW only)"),
        ("spectral",  "Spectral λ=1e-4"),
        ("circ",      "Circ-smooth λ=1e-4"),
    ]
    header = "| Condition | " + " | ".join(f"wd={w}" for w in wds) + " |"
    sep    = "|---|" + "---|" * len(wds)
    rows   = [header, sep]
    for cond, label in conditions:
        cells = []
        for wd in wds:
            relevant = [r for r in p7 if f"{cond}_wd{wd}" in r["_run_dir"]]
            if cond == "baseline" and wd == 1.0:
                relevant = baseline_p1   # use Phase-1 data
            delays = [delay(r) for r in relevant if delay(r) is not None]
            n_g, n_t = grok_fraction(relevant)
            if delays:
                cells.append(f"**{int(statistics.mean(delays))}** ({n_g}/{n_t}✓)")
            elif n_t > 0:
                cells.append(f"✗ (0/{n_t})")
            else:
                cells.append("—")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


# -----------------------------------------------------------------------
# Phase 8 — learning-rate table
# -----------------------------------------------------------------------

def lr_table(p8, baseline_p1):
    lrs = [3e-4, 1e-3, 3e-3]
    conditions = [
        ("baseline", "Baseline"),
        ("spectral",  "Spectral λ=1e-4"),
        ("circ",      "Circ-smooth λ=1e-4"),
    ]
    header = "| Condition | " + " | ".join(f"lr={lr:.0e}" for lr in lrs) + " |"
    sep    = "|---|" + "---|" * len(lrs)
    rows   = [header, sep]
    for cond, label in conditions:
        cells = []
        for lr in lrs:
            lr_tag = f"{lr:.0e}"
            relevant = [r for r in p8 if f"{cond}_lr{lr_tag}" in r["_run_dir"]]
            if cond == "baseline" and abs(lr - 1e-3) < 1e-10:
                relevant = baseline_p1
            delays = [delay(r) for r in relevant if delay(r) is not None]
            n_g, n_t = grok_fraction(relevant)
            if delays:
                cells.append(f"**{int(statistics.mean(delays))}** ({n_g}/{n_t}✓)")
            elif n_t > 0:
                cells.append(f"✗ (0/{n_t})")
            else:
                cells.append("—")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


# -----------------------------------------------------------------------
# Phase-diagram heatmaps
# -----------------------------------------------------------------------

def wd_heatmap(p7, baseline_p1):
    wds = [0.1, 0.3, 1.0, 3.0]
    conds = ["baseline", "spectral", "circ"]
    labels = {"baseline": "Baseline", "spectral": "Spectral λ=1e-4",
               "circ": "Circ-smooth λ=1e-4"}
    delay_grid = np.full((3, 4), np.nan)
    frac_grid  = np.zeros((3, 4))
    tot_grid   = np.zeros((3, 4), dtype=int)

    for ci, cond in enumerate(conds):
        for wi, wd in enumerate(wds):
            relevant = [r for r in p7 if f"{cond}_wd{wd}" in r["_run_dir"]]
            if cond == "baseline" and wd == 1.0:
                relevant = baseline_p1
            delays = [delay(r) for r in relevant if delay(r) is not None]
            n_g, n_t = grok_fraction(relevant)
            tot_grid[ci, wi] = n_t
            frac_grid[ci, wi] = n_g / max(n_t, 1)
            if delays:
                delay_grid[ci, wi] = statistics.mean(delays)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    cmap1 = plt.cm.RdYlGn_r; cmap1.set_bad("lightgray")
    cmap2 = plt.cm.RdYlGn;   cmap2.set_bad("lightgray")
    vmin = np.nanmin(delay_grid) if not np.all(np.isnan(delay_grid)) else 0
    vmax = np.nanmax(delay_grid) if not np.all(np.isnan(delay_grid)) else BASELINE

    im = axes[0].imshow(delay_grid, cmap=cmap1, vmin=vmin, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=axes[0], label="mean grokking delay")
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels([str(w) for w in wds])
    axes[0].set_yticks(range(3)); axes[0].set_yticklabels([labels[c] for c in conds])
    axes[0].set_xlabel("weight decay"); axes[0].set_title("Grokking Delay (steps)")
    for ci in range(3):
        for wi in range(4):
            v = delay_grid[ci, wi]
            t = tot_grid[ci, wi]
            g = int(round(frac_grid[ci, wi] * t))
            if not np.isnan(v):
                axes[0].text(wi, ci, f"{int(v)}\n({g}/{t})", ha="center", va="center", fontsize=8)
            elif t > 0:
                axes[0].text(wi, ci, f"✗\n(0/{t})", ha="center", va="center", fontsize=9, color="red")

    im2 = axes[1].imshow(frac_grid, cmap=cmap2, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im2, ax=axes[1], label="fraction grokked")
    axes[1].set_xticks(range(4)); axes[1].set_xticklabels([str(w) for w in wds])
    axes[1].set_yticks(range(3)); axes[1].set_yticklabels([labels[c] for c in conds])
    axes[1].set_xlabel("weight decay"); axes[1].set_title("Reliability (fraction grokked)")
    for ci in range(3):
        for wi in range(4):
            f = frac_grid[ci, wi]
            t = tot_grid[ci, wi]
            if t > 0:
                col = "white" if f < 0.5 else "black"
                axes[1].text(wi, ci, f"{f:.0%}", ha="center", va="center", fontsize=10, color=col)

    fig.suptitle("Figure R2 — Weight-Decay Phase Diagram\n"
                 "(gray = no data yet; green = grokked; red = failed)", fontsize=11)
    fig.tight_layout()
    out = f"{ROB_PLOTS}/R2_wd_phase_diagram.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


def lr_heatmap(p8, baseline_p1):
    lrs = [3e-4, 1e-3, 3e-3]
    conds = ["baseline", "spectral", "circ"]
    labels = {"baseline": "Baseline", "spectral": "Spectral λ=1e-4",
               "circ": "Circ-smooth λ=1e-4"}
    delay_grid = np.full((3, 3), np.nan)
    frac_grid  = np.zeros((3, 3))
    tot_grid   = np.zeros((3, 3), dtype=int)

    for ci, cond in enumerate(conds):
        for li, lr in enumerate(lrs):
            lr_tag = f"{lr:.0e}"
            relevant = [r for r in p8 if f"{cond}_lr{lr_tag}" in r["_run_dir"]]
            if cond == "baseline" and abs(lr - 1e-3) < 1e-10:
                relevant = baseline_p1
            delays = [delay(r) for r in relevant if delay(r) is not None]
            n_g, n_t = grok_fraction(relevant)
            tot_grid[ci, li] = n_t
            frac_grid[ci, li] = n_g / max(n_t, 1)
            if delays:
                delay_grid[ci, li] = statistics.mean(delays)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    cmap1 = plt.cm.RdYlGn_r; cmap1.set_bad("lightgray")
    cmap2 = plt.cm.RdYlGn;   cmap2.set_bad("lightgray")
    vmin = np.nanmin(delay_grid) if not np.all(np.isnan(delay_grid)) else 0
    vmax = np.nanmax(delay_grid) if not np.all(np.isnan(delay_grid)) else BASELINE

    im = axes[0].imshow(delay_grid, cmap=cmap1, vmin=vmin, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=axes[0], label="mean grokking delay")
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels([f"{l:.0e}" for l in lrs])
    axes[0].set_yticks(range(3)); axes[0].set_yticklabels([labels[c] for c in conds])
    axes[0].set_xlabel("learning rate"); axes[0].set_title("Grokking Delay (steps)")
    for ci in range(3):
        for li in range(3):
            v = delay_grid[ci, li]
            t = tot_grid[ci, li]
            g = int(round(frac_grid[ci, li] * t))
            if not np.isnan(v):
                axes[0].text(li, ci, f"{int(v)}\n({g}/{t})", ha="center", va="center", fontsize=8)
            elif t > 0:
                axes[0].text(li, ci, f"✗\n(0/{t})", ha="center", va="center", fontsize=9, color="red")

    im2 = axes[1].imshow(frac_grid, cmap=cmap2, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im2, ax=axes[1], label="fraction grokked")
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels([f"{l:.0e}" for l in lrs])
    axes[1].set_yticks(range(3)); axes[1].set_yticklabels([labels[c] for c in conds])
    axes[1].set_xlabel("learning rate"); axes[1].set_title("Reliability (fraction grokked)")
    for ci in range(3):
        for li in range(3):
            f = frac_grid[ci, li]
            t = tot_grid[ci, li]
            if t > 0:
                col = "white" if f < 0.5 else "black"
                axes[1].text(li, ci, f"{f:.0%}", ha="center", va="center", fontsize=10, color=col)

    fig.suptitle("Figure R3 — Learning-Rate Phase Diagram", fontsize=11)
    fig.tight_layout()
    out = f"{ROB_PLOTS}/R3_lr_phase_diagram.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    all_rob = load_all()
    p6 = [r for r in all_rob if r["_phase_num"] == 6]
    p7 = [r for r in all_rob if r["_phase_num"] == 7]
    p8 = [r for r in all_rob if r["_phase_num"] == 8]

    # Load baseline Phase 1 from original results
    baseline_p1 = []
    if os.path.exists("runs/all_results.json"):
        with open("runs/all_results.json") as f:
            orig = json.load(f)
        baseline_p1 = [r for r in orig if "Phase 1" in r.get("_phase", "")]

    print(f"Phase 6: {len(p6)} runs  Phase 7: {len(p7)} runs  Phase 8: {len(p8)} runs")

    # Always regenerate λ window figure (may have more data now)
    print("\nGenerating figures...")

    # R2 wd heatmap
    if p7 or baseline_p1:
        wd_heatmap(p7, baseline_p1)

    # R3 lr heatmap
    if p8 or baseline_p1:
        lr_heatmap(p8, baseline_p1)

    # ---- Build the markdown section ----
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_p7 = len(p7); n_p8 = len(p8)

    section = f"""

---

## Phase 7 & 8 Results — Updated {now}

*({n_p7}/24 Phase 7 runs complete; {n_p8}/18 Phase 8 runs complete)*

### Phase 7 — Weight-Decay Robustness

{wd_table(p7, baseline_p1) if p7 or baseline_p1 else "*(No Phase 7 data yet)*"}

![Weight-decay phase diagram](runs/robustness_plots/R2_wd_phase_diagram.png)
*Figure R2 — Weight-decay phase diagram. Left: grokking delay (gray = no data). Right: fraction of seeds grokked.*

### Phase 8 — Learning-Rate Robustness

{lr_table(p8, baseline_p1) if p8 or baseline_p1 else "*(No Phase 8 data yet)*"}

![Learning-rate phase diagram](runs/robustness_plots/R3_lr_phase_diagram.png)
*Figure R3 — Learning-rate phase diagram.*
"""

    with open("tech_report.md", "a") as f:
        f.write(section)
    print(f"\nAppended Phase 7/8 section to tech_report.md")


if __name__ == "__main__":
    main()
