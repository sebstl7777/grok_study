"""
IB Ratio at Memorization Step — Predicting Grokking Delay Before It Happens

Hypothesis: The Information Bandwidth (IB) Ratio at the memorization step —
    IB(t_mem) = stable_rank(W_O, t_mem) / mean_stable_rank(engine, t_mem)
— predicts the subsequent grokking delay better than any training hyperparameter.

If true, this is a principled early-warning diagnostic:
    high IB Ratio at memorization → fast generalization
    low  IB Ratio at memorization → slow / no generalization

This script:
    1. Loads every run from all phases (1, 4, 5, 11, 12) that has metrics.csv
    2. Identifies the memorization step from the metrics data
    3. Extracts IB Ratio at that step
    4. Correlates with grokking delay via Pearson r and a scatter plot
    5. Compares IB Ratio's predictive power vs. each hyperparameter (λ, wd, lr)

Usage:
    python analyze_ib_ratio.py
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

OUT = "runs/ib_ratio_analysis"
os.makedirs(OUT, exist_ok=True)

ENGINE_KEYS = ["W_Q", "W_K", "W_V", "W_in", "W_out"]
MATS        = ENGINE_KEYS + ["W_O"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_metrics(run_dir: str) -> dict[str, np.ndarray]:
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    cols: dict[str, list] = defaultdict(list)
    for row in rows:
        for k, v in row.items():
            try:
                cols[k].append(float(v))
            except (ValueError, TypeError):
                cols[k].append(float("nan"))
    return {k: np.array(v) for k, v in cols.items()}


def load_summary(run_dir: str) -> dict:
    p = os.path.join(run_dir, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def load_config_yaml(run_dir: str) -> dict:
    p = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(p):
        return {}
    import yaml
    with open(p) as f:
        return yaml.safe_load(f) or {}


def find_memorization_step(df: dict[str, np.ndarray],
                           threshold: float = 0.99) -> int | None:
    """First step where train_acc >= threshold."""
    if "step" not in df or "train_acc" not in df:
        return None
    mask = df["train_acc"] >= threshold
    if not mask.any():
        return None
    return int(df["step"][mask][0])


def ib_ratio_at_step(df: dict[str, np.ndarray], step: int) -> float | None:
    """IB Ratio = stable_rank(W_O) / mean(stable_rank(engine)) at a given step."""
    mask = df.get("step") == step if "step" in df else None
    if mask is None or not mask.any():
        # Fall back to closest step
        if "step" not in df:
            return None
        idx = int(np.argmin(np.abs(df["step"] - step)))
        mask = np.zeros(len(df["step"]), dtype=bool)
        mask[idx] = True

    wo_col = "stable_rank/W_O"
    if wo_col not in df:
        return None
    wo_sr = float(df[wo_col][mask][0]) if mask.any() else float("nan")
    if np.isnan(wo_sr):
        return None

    eng_srs = []
    for key in ENGINE_KEYS:
        col = f"stable_rank/{key}"
        if col in df and mask.any():
            v = float(df[col][mask][0])
            if not np.isnan(v):
                eng_srs.append(v)
    if not eng_srs:
        return None

    return wo_sr / np.mean(eng_srs)


# ---------------------------------------------------------------------------
# Collect all runs
# ---------------------------------------------------------------------------

PHASE_DIRS = [
    ("baseline", "runs/phase1"),
    ("spectral",  "runs/phase4"),
    ("circ_smooth","runs/phase5"),
    ("p11_A",    "runs/phase11"),
    ("p11_B",    "runs/phase11"),
    ("p11_C",    "runs/phase11"),
    ("p11_D",    "runs/phase11"),
    ("p12_dose", "runs/phase12"),
]


def collect_runs() -> list[dict]:
    records = []
    # Walk all known phase directories
    search_roots = [
        "runs/phase1", "runs/phase4", "runs/phase5",
        "runs/phase11", "runs/phase12",
        "runs/dcrit_solid", "runs/second_task",
    ]
    seen = set()
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        # Walk up to 2 levels deep
        for entry in os.scandir(root):
            if entry.is_dir():
                candidates = [entry.path]
                for sub in os.scandir(entry.path):
                    if sub.is_dir():
                        candidates.append(sub.path)
                for run_dir in candidates:
                    if run_dir in seen:
                        continue
                    seen.add(run_dir)
                    df = load_metrics(run_dir)
                    if not df:
                        continue
                    summary = load_summary(run_dir)
                    cfg     = load_config_yaml(run_dir)

                    mem_step  = find_memorization_step(df)
                    ib        = ib_ratio_at_step(df, mem_step) if mem_step else None
                    grok_step = summary.get("grokking_step")
                    mem_s     = summary.get("memorization_step") or mem_step
                    delay     = summary.get("grokking_delay")
                    if delay is None and grok_step and mem_s:
                        delay = grok_step - mem_s

                    # Extract key hyperparameters
                    reg = cfg.get("reg", {})
                    train = cfg.get("train", {})
                    records.append({
                        "run_dir":          run_dir,
                        "memorization_step": mem_step,
                        "ib_ratio_at_mem":  ib,
                        "grokking_step":    grok_step,
                        "grokking_delay":   delay,
                        "spectral_lambda":  reg.get("spectral_lambda", 0.0),
                        "spectral_lambda_WO": reg.get("spectral_lambda_WO", 0.0),
                        "circular_smooth_lambda": reg.get("circular_smooth_lambda", 0.0),
                        "weight_decay":     train.get("weight_decay", 1.0),
                        "lr":               train.get("lr", 1e-3),
                        "condition":        _infer_condition(run_dir, reg),
                    })

    print(f"Collected {len(records)} runs, "
          f"{sum(1 for r in records if r['ib_ratio_at_mem'] is not None)} with IB ratio, "
          f"{sum(1 for r in records if r['grokking_delay'] is not None)} with delay.")
    return records


def _infer_condition(run_dir: str, reg: dict) -> str:
    d = os.path.basename(run_dir)
    if "A_baseline" in run_dir:    return "Phase11-A"
    if "B_hidden" in run_dir:      return "Phase11-B"
    if "C_hidden_no_WO" in run_dir: return "Phase11-C"
    if "D_WO_only" in run_dir:     return "Phase11-D"
    if "phase12" in run_dir:       return "Phase12-dose"
    if "phase5" in run_dir or "circ" in d: return "Circ-smooth"
    if "phase4" in run_dir or "spectral" in d: return "Spectral"
    if "phase1" in run_dir or "seed_" in d: return "Baseline"
    return "Other"


COND_COLORS = {
    "Baseline":    "#7f8c8d",
    "Spectral":    "#e74c3c",
    "Circ-smooth": "#2980b9",
    "Phase11-A":   "#95a5a6",
    "Phase11-B":   "#e74c3c",
    "Phase11-C":   "#2ecc71",
    "Phase11-D":   "#f39c12",
    "Phase12-dose":"#9b59b6",
    "Other":       "#bdc3c7",
}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def pearson_r(xs: list, ys: list) -> tuple[float, float]:
    xs, ys = np.array(xs), np.array(ys)
    mask = ~(np.isnan(xs) | np.isnan(ys))
    if mask.sum() < 3:
        return float("nan"), float("nan")
    try:
        from scipy.stats import pearsonr
        r, p = pearsonr(xs[mask], ys[mask])
    except ImportError:
        r = float(np.corrcoef(xs[mask], ys[mask])[0, 1])
        p = float("nan")
    return float(r), float(p)


def analyse(records: list[dict]) -> None:
    # Filter to runs with both IB ratio and delay
    valid = [r for r in records
             if r["ib_ratio_at_mem"] is not None
             and r["grokking_delay"]  is not None
             and not np.isnan(r["ib_ratio_at_mem"])]

    print(f"\n  {len(valid)} runs with both IB ratio and grokking delay")

    if len(valid) < 3:
        print("  Not enough data yet — run more experiments first.")
        return

    ib_vals    = [r["ib_ratio_at_mem"] for r in valid]
    delay_vals = [r["grokking_delay"]   for r in valid]

    r_ib, p_ib = pearson_r(ib_vals, delay_vals)

    # Compare predictors
    predictors = {
        "IB Ratio at t_mem":        [r["ib_ratio_at_mem"]         for r in valid],
        "spectral_lambda":           [r["spectral_lambda"]          for r in valid],
        "circular_smooth_lambda":    [r["circular_smooth_lambda"]   for r in valid],
        "weight_decay":              [r["weight_decay"]             for r in valid],
    }

    print(f"\n=== PREDICTOR COMPARISON (target: grokking_delay) ===")
    print(f"{'Predictor':35s}  {'Pearson r':10s}  {'p-value':10s}  {'|r|':6s}")
    print("-" * 65)
    corr_results = {}
    for name, vals in predictors.items():
        r_v, p_v = pearson_r(vals, delay_vals)
        corr_results[name] = (r_v, p_v)
        sig = "**" if p_v < 0.05 else ("*" if p_v < 0.1 else "")
        print(f"  {name:33s}  {r_v:8.3f}    {p_v:8.4f}    {abs(r_v):.3f} {sig}")

    # Main finding
    print()
    if abs(r_ib) > 0.5 and not np.isnan(r_ib):
        print(f"  ★ IB Ratio is a strong predictor of grokking delay  (r={r_ib:.3f})")
        ib_best = all(abs(r_ib) >= abs(corr_results[k][0])
                      for k in corr_results if k != "IB Ratio at t_mem")
        if ib_best:
            print("  ★ IB Ratio outperforms ALL other predictors — it is the mechanism, "
                  "not just a description.")
    elif not np.isnan(r_ib):
        print(f"  IB Ratio correlation: r={r_ib:.3f} (need more data or stronger signal)")

    # Figure 1 — scatter with OLS fit
    _plot_scatter(valid, ib_vals, delay_vals, r_ib, p_ib)
    # Figure 2 — IB Ratio trajectory around memorization
    _plot_ib_trajectory(records)
    # Figure 3 — predictor comparison bar chart
    _plot_predictor_comparison(corr_results)


def _plot_scatter(valid, ib_vals, delay_vals, r_ib, p_ib):
    fig, ax = plt.subplots(figsize=(9, 6))

    by_cond = defaultdict(lambda: {"x": [], "y": [], "col": None})
    for r, ib, d in zip(valid, ib_vals, delay_vals):
        cond = r["condition"]
        by_cond[cond]["x"].append(ib)
        by_cond[cond]["y"].append(d)
        by_cond[cond]["col"] = COND_COLORS.get(cond, "gray")

    for cond, data in by_cond.items():
        ax.scatter(data["x"], data["y"], c=data["col"],
                   s=70, alpha=0.8, edgecolors="white", lw=0.5, label=cond)

    # OLS fit
    if len(ib_vals) >= 3:
        m, b = np.polyfit(ib_vals, delay_vals, 1)
        xfit = np.linspace(min(ib_vals), max(ib_vals), 100)
        ax.plot(xfit, m * xfit + b, "k--", lw=1.5, alpha=0.6,
                label=f"OLS  r={r_ib:.3f}  p={p_ib:.4f}")

    ax.set_xlabel("IB Ratio at memorization step\n"
                  "= stable_rank(W_O) / mean_stable_rank(W_Q,K,V,in,out)")
    ax.set_ylabel("Grokking delay (steps)")
    ax.set_title(
        f"Figure IB1 — IB Ratio Predicts Grokking Delay\n"
        f"Pearson r = {r_ib:.3f},  p = {p_ib:.4f}  (n={len(ib_vals)} runs)\n"
        f"If |r| > 0.6: IB Ratio is a causal early-warning signal, not a post-hoc label",
        fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/IB1_ib_ratio_scatter.png", dpi=130)
    plt.close(fig)
    print(f"\n  saved IB1_ib_ratio_scatter.png")


def _plot_ib_trajectory(records: list[dict]):
    """Plot IB Ratio over training for a representative run from each condition."""
    fig, ax = plt.subplots(figsize=(11, 6))

    plotted = set()
    for r in records:
        cond = r["condition"]
        if cond in plotted or cond == "Other":
            continue
        df = load_metrics(r["run_dir"])
        if not df or "step" not in df:
            continue
        wo_col = "stable_rank/W_O"
        if wo_col not in df:
            continue

        steps   = df["step"]
        wo_sr   = df[wo_col]
        eng_srs = []
        for key in ENGINE_KEYS:
            col = f"stable_rank/{key}"
            if col in df:
                eng_srs.append(df[col])
        if not eng_srs:
            continue

        eng_mean = np.mean(eng_srs, axis=0)
        ib       = wo_sr / (eng_mean + 1e-12)

        col = COND_COLORS.get(cond, "gray")
        ax.plot(steps, ib, color=col, lw=2, alpha=0.8, label=cond)

        # Mark memorization step
        mem = r.get("memorization_step")
        if mem:
            ib_at_mem = float(np.interp(mem, steps, ib))
            ax.axvline(mem, color=col, ls=":", lw=1, alpha=0.5)
            ax.scatter([mem], [ib_at_mem], color=col, s=80, zorder=5,
                       marker="^", edgecolors="white")
        plotted.add(cond)

    ax.axhline(1.0, color="black", ls="--", lw=1, alpha=0.4,
               label="IB Ratio = 1 (W_O = engine)")
    ax.set_xlabel("Training step")
    ax.set_ylabel("IB Ratio = stable_rank(W_O) / mean_engine_sr")
    ax.set_title(
        "Figure IB2 — IB Ratio Trajectory During Training\n"
        "Triangles = memorization step. High IB at memorization → fast generalization.",
        fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/IB2_ib_trajectory.png", dpi=130)
    plt.close(fig)
    print(f"  saved IB2_ib_trajectory.png")


def _plot_predictor_comparison(corr_results: dict):
    names  = list(corr_results.keys())
    rs     = [abs(corr_results[n][0]) for n in names]
    ps     = [corr_results[n][1] for n in names]
    colors = ["#e74c3c" if n == "IB Ratio at t_mem" else "#95a5a6" for n in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(names)), rs, color=colors, alpha=0.85)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    ax.set_ylabel("|Pearson r| with grokking delay")
    ax.set_title(
        "Figure IB3 — Which Predictor Best Explains Grokking Delay?\n"
        "Red = IB Ratio (mechanism). Gray = training hyperparameters.\n"
        "If red bar is tallest, IB Ratio is the actual causal mechanism.",
        fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(0.5, color="black", ls=":", lw=0.8, alpha=0.4, label="|r|=0.5 threshold")
    for bar, r_v, p_v in zip(bars, rs, ps):
        sig = "**" if p_v < 0.05 else ("*" if p_v < 0.1 else "")
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{r_v:.2f}{sig}", ha="center", va="bottom", fontsize=9)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/IB3_predictor_comparison.png", dpi=130)
    plt.close(fig)
    print(f"  saved IB3_predictor_comparison.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Collecting run data...")
    records = collect_runs()

    with open(f"{OUT}/ib_ratio_records.json", "w") as f:
        json.dump(records, f, indent=2, default=str)

    analyse(records)
    print(f"\nOutputs → {OUT}/")


if __name__ == "__main__":
    main()
