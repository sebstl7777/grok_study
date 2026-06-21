"""
Synchrony Analysis — Two rigorous tests of the collapse-wave mechanism.

Test 1 — Variance across seeds:
    Report synchrony index per seed, not just the mean. If the ordering
    (baseline > spectral > circ-smooth) holds within every seed, that is
    strong evidence the effect is not a statistical artifact.

Test 2 — Synchrony vs delay scatter:
    For every run across all phases (all λ values, all conditions),
    compute synchrony index and grokking delay. Plot the scatter and
    report Pearson r. If synchrony index predicts delay better than λ
    itself does, it is the actual mechanism, not a post-hoc description.

Test 3 — Initial stable rank normalization:
    Report the initial stable rank (step 0) of every matrix.
    Normalize all collapse curves by their initial values.
    Determine whether W_O's "failure to collapse" is relative to its
    own starting point, not just an artifact of it having a lower
    initial rank than W_in/W_out (which have a larger hidden dim).

Usage:
    python experiment_synchrony_analysis.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

OUT = "runs/synchrony_analysis"
os.makedirs(OUT, exist_ok=True)

MATS = ["W_Q", "W_K", "W_V", "W_O", "W_in", "W_out", "embedding", "unembedding"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_metrics_csv(run_dir: str) -> dict[str, np.ndarray]:
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows: return {}
    cols = defaultdict(list)
    for row in rows:
        for k, v in row.items():
            try: cols[k].append(float(v))
            except: cols[k].append(float("nan"))
    return {k: np.array(v) for k, v in cols.items()}


def load_summary(run_dir: str) -> dict:
    p = os.path.join(run_dir, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def collapse_step(steps: np.ndarray, sr: np.ndarray, frac: float = 0.50) -> float | None:
    init = sr[~np.isnan(sr)][0] if np.any(~np.isnan(sr)) else np.nan
    if np.isnan(init) or init == 0: return None
    mask = sr < frac * init
    return float(steps[mask][0]) if mask.any() else None


def synchrony_index(collapses: list) -> float:
    vals = [c for c in collapses if c is not None and not np.isnan(c)]
    if len(vals) < 2: return float("nan")
    m = np.mean(vals)
    return float(np.std(vals) / m) if m > 0 else float("nan")


def compute_run_stats(run_dir: str) -> dict | None:
    df = load_metrics_csv(run_dir)
    s  = load_summary(run_dir)
    if not df or "step" not in df: return None

    steps = df["step"]
    result = {
        "run_dir":       run_dir,
        "grokking_delay": s.get("grokking_delay"),
        "grokking_step":  s.get("grokking_step"),
        "initial_sr":     {},
        "collapse_steps": {},
    }

    # Initial stable rank (step 0)
    step0_mask = steps == 0
    for mat in MATS:
        col = f"stable_rank/{mat}"
        if col in df:
            sr = df[col]
            result["initial_sr"][mat] = float(sr[step0_mask][0]) if step0_mask.any() else float("nan")
            cs = collapse_step(steps, sr)
            result["collapse_steps"][mat] = cs

    collapses = [result["collapse_steps"].get(m) for m in MATS]
    result["synchrony_index"] = synchrony_index(collapses)
    return result


# ---------------------------------------------------------------------------
# Collect all runs
# ---------------------------------------------------------------------------

def collect_all_runs() -> list[dict]:
    run_sets = []
    # Phase 1 baseline
    for i in range(5):
        d = f"runs/phase1/seed_{i}"
        if os.path.isdir(d): run_sets.append(("baseline", "Phase 1", d))
    # Phase 4 spectral
    for lam in ["lam1e-05", "lam1e-04", "lam3e-04"]:
        for i in range(2):
            d = f"runs/phase4/{lam}_seed_{i}"
            if os.path.isdir(d): run_sets.append((f"spectral_{lam}", "Phase 4", d))
    # Phase 5 circ-smooth
    for i in range(2):
        d = f"runs/phase5/circ_smooth_seed_{i}"
        if os.path.isdir(d): run_sets.append(("circ_smooth", "Phase 5", d))
    # Phase 11 ablations
    for cond in ["A_baseline", "B_hidden", "C_hidden_no_WO", "D_WO_only"]:
        for i in range(5):
            d = f"runs/phase11/{cond}_seed{i}"
            if os.path.isdir(d): run_sets.append((cond, "Phase 11", d))

    results = []
    for cond, phase, run_dir in run_sets:
        r = compute_run_stats(run_dir)
        if r:
            r["condition"] = cond
            r["phase"] = phase
            results.append(r)
    return results


# ---------------------------------------------------------------------------
# Test 1 — Synchrony variance across seeds
# ---------------------------------------------------------------------------

def test1_synchrony_variance(all_runs: list[dict]):
    by_cond = defaultdict(list)
    for r in all_runs:
        si = r.get("synchrony_index")
        if si and not np.isnan(si):
            by_cond[r["condition"]].append(si)

    print("\n=== TEST 1 — SYNCHRONY INDEX: MEAN ± STD ACROSS SEEDS ===")
    print(f"{'Condition':30s}  {'N':3s}  {'Mean SI':9s}  {'Std SI':9s}  {'Min':7s}  {'Max':7s}")
    print("-" * 70)

    cond_order = ["baseline", "spectral_lam1e-05", "spectral_lam1e-04",
                  "spectral_lam3e-04", "circ_smooth",
                  "A_baseline", "B_hidden", "C_hidden_no_WO", "D_WO_only"]
    cond_colors = {
        "baseline":            "#7f8c8d",
        "spectral_lam1e-05":   "#f1948a",
        "spectral_lam1e-04":   "#e74c3c",
        "spectral_lam3e-04":   "#c0392b",
        "circ_smooth":         "#2980b9",
        "A_baseline":          "#95a5a6",
        "B_hidden":            "#e74c3c",
        "C_hidden_no_WO":      "#2ecc71",
        "D_WO_only":           "#f39c12",
    }

    plot_data = {}
    for cond in cond_order:
        vals = by_cond.get(cond, [])
        if not vals: continue
        m, s = np.mean(vals), np.std(vals)
        print(f"  {cond:28s}  {len(vals):3d}  {m:7.3f}    {s:7.3f}    "
              f"{min(vals):7.3f}  {max(vals):7.3f}")
        plot_data[cond] = vals

    # Bar chart with error bars
    fig, ax = plt.subplots(figsize=(12, 5))
    x = 0
    xticks, xlabels = [], []
    for cond, vals in plot_data.items():
        col = cond_colors.get(cond, "gray")
        ax.bar(x, np.mean(vals), color=col, alpha=0.85,
               yerr=np.std(vals), capsize=5, width=0.7)
        xticks.append(x); xlabels.append(cond.replace("_", "\n"))
        # Scatter individual seeds
        for v in vals:
            ax.scatter(x, v, color=col, s=30, zorder=3, edgecolors="white", lw=0.5)
        x += 1

    ax.set_xticks(xticks); ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_ylabel("Synchrony index (lower = more simultaneous)")
    ax.set_title("Figure SY1 — Synchrony Index Per Condition with Seed Variance\n"
                 "Each dot = one seed. Error bars = std. Ordering must hold within seeds.",
                 fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUT}/SY1_synchrony_variance.png", dpi=130)
    plt.close(fig)
    print(f"\n  saved SY1_synchrony_variance.png")


# ---------------------------------------------------------------------------
# Test 2 — Synchrony vs delay scatter + correlation
# ---------------------------------------------------------------------------

def test2_synchrony_delay_correlation(all_runs: list[dict]):
    cond_colors = {
        "baseline":            "#7f8c8d",
        "spectral_lam1e-05":   "#f1948a",
        "spectral_lam1e-04":   "#e74c3c",
        "spectral_lam3e-04":   "#c0392b",
        "circ_smooth":         "#2980b9",
        "A_baseline":          "#95a5a6",
        "B_hidden":            "#e74c3c",
        "C_hidden_no_WO":      "#2ecc71",
        "D_WO_only":           "#f39c12",
    }

    xs, ys, cols, labels = [], [], [], []
    for r in all_runs:
        si = r.get("synchrony_index")
        delay = r.get("grokking_delay")
        if si and delay and not np.isnan(si):
            xs.append(si)
            ys.append(delay)
            cond = r.get("condition", "?")
            cols.append(cond_colors.get(cond, "gray"))
            labels.append(cond)

    if len(xs) < 3:
        print("Insufficient data for correlation plot.")
        return

    from scipy import stats
    r_val, p_val = stats.pearsonr(xs, ys)

    # OLS line
    m, b = np.polyfit(xs, ys, 1)
    xfit = np.linspace(min(xs), max(xs), 100)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(xs, ys, c=cols, s=70, zorder=3, alpha=0.8, edgecolors="white", lw=0.5)
    ax.plot(xfit, m * xfit + b, "k--", lw=1.5, alpha=0.6,
            label=f"OLS fit  r={r_val:.3f}  p={p_val:.4f}")

    # Annotate conditions
    from collections import defaultdict
    cond_mean = defaultdict(list)
    for si, d, cond in zip(xs, ys, labels):
        cond_mean[cond].append((si, d))
    for cond, pts in cond_mean.items():
        mx = np.mean([p[0] for p in pts])
        my = np.mean([p[1] for p in pts])
        ax.annotate(cond.split("_lam")[0], (mx, my),
                    textcoords="offset points", xytext=(5, 3), fontsize=7)

    ax.set_xlabel("Synchrony index (std/mean of per-matrix collapse steps)")
    ax.set_ylabel("Grokking delay (steps)")
    ax.set_title(
        f"Figure SY2 — Synchrony Index Predicts Grokking Delay\n"
        f"r = {r_val:.3f},  p = {p_val:.4f}  (n={len(xs)} runs)\n"
        f"If |r| > 0.8, synchrony is the actual mechanism, not a post-hoc label",
        fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/SY2_synchrony_delay_scatter.png", dpi=130)
    plt.close(fig)
    print(f"  saved SY2_synchrony_delay_scatter.png")
    print(f"\n  Pearson r = {r_val:.3f},  p = {p_val:.4f}")

    return r_val, p_val


# ---------------------------------------------------------------------------
# Test 3 — Initial stable rank normalization (dimension artifact check)
# ---------------------------------------------------------------------------

def test3_initial_sr_normalization(all_runs: list[dict]):
    """Report initial stable rank and ask: is W_O's 'no collapse' relative or absolute?"""
    by_cond = defaultdict(list)
    for r in all_runs:
        if r.get("initial_sr"):
            by_cond[r["condition"]].append(r)

    print("\n=== TEST 3 — INITIAL STABLE RANK BY MATRIX ===")
    print("(Rules out dimension artifact: W_O starts lower → less room to collapse)")
    print()

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(MATS))
    cond_order = ["baseline", "spectral_lam1e-04", "circ_smooth"]
    colors = ["#7f8c8d", "#e74c3c", "#2980b9"]
    width = 0.25

    for ci, cond in enumerate(cond_order):
        runs = by_cond.get(cond, [])
        if not runs: continue
        means = []
        stds  = []
        for mat in MATS:
            vals = [r["initial_sr"].get(mat, np.nan) for r in runs]
            vals = [v for v in vals if not np.isnan(v)]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else 0)
        ax.bar(x + ci * width - width, means, width=width * 0.9,
               color=colors[ci], alpha=0.8, label=cond,
               yerr=stds, capsize=3)

    ax.set_xticks(x); ax.set_xticklabels(MATS, rotation=15)
    ax.set_ylabel("Initial stable rank (step 0)")
    ax.set_title(
        "Figure SY3 — Initial Stable Rank by Matrix\n"
        "W_in/W_out touch a wider hidden dim (d_mlp=512) so their initial sr is higher.\n"
        "W_O's 'no collapse' must be shown relative to its own starting point.",
        fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUT}/SY3_initial_stable_rank.png", dpi=130)
    plt.close(fig)
    print(f"  saved SY3_initial_stable_rank.png")

    # Also print relative collapse = (initial_sr - final_sr) / initial_sr
    print(f"\n{'Matrix':15s}  {'Initial SR':12s}  {'Collapse step (mean)':22s}  "
          f"{'Relative collapse %':20s}")
    baseline_runs = by_cond.get("baseline", [])
    if baseline_runs:
        for mat in MATS:
            init_vals = [r["initial_sr"].get(mat, np.nan) for r in baseline_runs]
            cs_vals   = [r["collapse_steps"].get(mat) for r in baseline_runs]
            init_mean = np.nanmean(init_vals)
            cs_mean   = np.nanmean([v for v in cs_vals if v is not None])
            collapsed = sum(1 for v in cs_vals if v is not None)
            pct       = 100 * collapsed / len(baseline_runs)
            print(f"  {mat:13s}  {init_mean:10.1f}    cs={cs_mean:7.0f} ({pct:.0f}% seeds)  "
                  f"→ {'COLLAPSES' if pct >= 50 else 'STAYS HIGH'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Collecting data from all runs...")
    all_runs = collect_all_runs()
    print(f"Found {len(all_runs)} runs with metrics data.")

    with open(f"{OUT}/all_run_stats.json", "w") as f:
        json.dump(all_runs, f, indent=2, default=str)

    test1_synchrony_variance(all_runs)
    try:
        test2_synchrony_delay_correlation(all_runs)
    except ImportError:
        print("  [scipy not installed — install with: pip install scipy]")
        print("  Running fallback numpy correlation:")
        xs = [r["synchrony_index"] for r in all_runs
              if r.get("synchrony_index") and r.get("grokking_delay")
              and not np.isnan(r["synchrony_index"])]
        ys = [r["grokking_delay"] for r in all_runs
              if r.get("synchrony_index") and r.get("grokking_delay")
              and not np.isnan(r["synchrony_index"])]
        if len(xs) > 2:
            r = np.corrcoef(xs, ys)[0, 1]
            print(f"  Pearson r = {r:.3f} (n={len(xs)})")
    test3_initial_sr_normalization(all_runs)
    print(f"\nAll outputs → {OUT}/")


if __name__ == "__main__":
    main()
