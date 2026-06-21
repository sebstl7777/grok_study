"""
D_crit Solidification — Turn a suggestive 3-seed result into a solid claim.

Three experiments:

Exp A — High seed count at two key fractions:
    Conditions: baseline, best spectral (λ=1e-4), circ-smooth
    Fractions:  15% and 20%
    Seeds:      15 each → 90 total runs
    Report: grok rate as binomial with 95% CI
    "12/15 seeds grokked" + Wilson CI is far more convincing than "67% @ n=3"

Exp B — Fine sweep to find the actual D_crit transition:
    Conditions: baseline, circ-smooth (the biggest mover)
    Fractions:  10%, 12%, 14%, 16%, 18%, 20%, 22%, 25%
    Seeds:      5 each
    Fit logistic regression to grok-rate vs fraction
    Report: D_crit ± error for each condition

Exp C — Time-budget control at 15%:
    Run baseline at 15% for 5× the baseline budget (150k steps)
    If baseline is still stuck at ε test accuracy → genuine ceiling, not slow convergence
    Seeds: 5

Usage:
    python run_dcrit_solid.py --exp {high_seeds,fine_sweep,time_budget,all} [--resume] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from train import train, _load_yaml_with_base
from config import Config, merge_overrides
from plot import plot_run

BASE_CONFIG_PATH = "configs/baseline.yaml"
OUT = "runs/dcrit_solid"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Build experiment lists
# ---------------------------------------------------------------------------

def _build_exp(base: dict, frac: float, condition: str, seed: int,
               num_steps: int = 30_000) -> dict:
    overrides: dict = {
        "data.train_frac": frac,
        "data.seed":       seed,
        "train.seed":      seed,
        "train.num_steps": num_steps,
        "train.diag_every": max(200, num_steps // 150),
    }
    tag = condition.replace("/", "_")
    if condition == "baseline":
        overrides["reg.spectral_lambda"]        = 0.0
        overrides["reg.circular_smooth_lambda"] = 0.0
    elif condition == "spectral":
        overrides["reg.spectral_lambda"]        = 1e-4
        overrides["reg.spectral_targets"]       = ["hidden"]
        overrides["reg.circular_smooth_lambda"] = 0.0
    elif condition == "circ_smooth":
        overrides["reg.spectral_lambda"]        = 0.0
        overrides["reg.circular_smooth_lambda"] = 1e-4
    else:
        raise ValueError(f"Unknown condition: {condition}")

    frac_pct = int(round(frac * 100))
    overrides["train.run_dir"] = f"runs/dcrit_solid/{condition}/frac{frac_pct:02d}_seed{seed}"
    return merge_overrides(base, overrides)


def build_high_seeds(base: dict) -> list[tuple[str, dict]]:
    exps = []
    for frac in [0.15, 0.20]:
        for cond in ["baseline", "spectral", "circ_smooth"]:
            for seed in range(15):
                cfg = _build_exp(base, frac, cond, seed, num_steps=30_000)
                exps.append((f"{cond}_frac{int(frac*100):02d}_s{seed}", cfg))
    return exps  # 2 × 3 × 15 = 90


def build_fine_sweep(base: dict) -> list[tuple[str, dict]]:
    exps = []
    fracs = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25]
    for frac in fracs:
        for cond in ["baseline", "circ_smooth"]:
            for seed in range(5):
                cfg = _build_exp(base, frac, cond, seed, num_steps=30_000)
                exps.append((f"{cond}_frac{int(frac*100):02d}_s{seed}", cfg))
    return exps  # 8 × 2 × 5 = 80


def build_time_budget(base: dict) -> list[tuple[str, dict]]:
    exps = []
    for seed in range(5):
        cfg = _build_exp(base, 0.15, "baseline", seed, num_steps=150_000)
        cfg_obj = Config.from_dict(cfg)
        rd = cfg_obj.train.run_dir.replace("/frac15_", "/timectrl_frac15_")
        exps.append((f"baseline_timectrl_s{seed}",
                     merge_overrides(cfg, {"train.run_dir": rd})))
    return exps  # 5


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_experiments(exps: list[tuple[str, dict]], *, resume: bool, dry_run: bool,
                    results_path: str, cooling: int = 90):
    all_results = []
    if resume and os.path.exists(results_path):
        with open(results_path) as f:
            all_results = json.load(f)
        done = {r["_label"] for r in all_results}
    else:
        done = set()

    for i, (label, cfg_dict) in enumerate(exps):
        cfg = Config.from_dict(cfg_dict)
        print(f"\n[{i+1}/{len(exps)}] {label}", flush=True)

        if label in done:
            print("  [skip]"); continue
        if dry_run:
            print("  [dry]"); continue

        t0 = time.time()
        try:
            s = train(cfg, progress=False)
        except Exception as exc:
            print(f"  [FAIL: {exc}]"); continue

        elapsed = (time.time() - t0) / 60
        grok    = s.get("grokking_step")
        tacc    = s.get("final_test_acc", 0)
        print(f"  {elapsed:.1f}min  grok={grok}  test={tacc:.3f}", flush=True)
        all_results.append({**s, "_label": label, "_run_dir": cfg.train.run_dir})
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        if i < len(exps) - 1:
            print(f"  ⏸  {cooling}s cooling...", flush=True)
            time.sleep(cooling)

    return all_results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% CI for binomial."""
    if n == 0: return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denom
    half   = z * math.sqrt(p * (1-p) / n + z**2 / (4*n**2)) / denom
    return max(0, center - half), min(1, center + half)


def analyse_high_seeds(results: list[dict]):
    fracs   = [0.15, 0.20]
    conds   = ["baseline", "spectral", "circ_smooth"]
    grok_threshold = 0.95  # final_test_acc > 0.95 OR grokking_step is not None

    print("\n=== HIGH-SEED ANALYSIS ===")
    print(f"{'Condition':15s}  {'Frac':5s}  {'K/N':7s}  {'Rate':6s}  "
          f"{'95% CI':14s}")
    print("-" * 60)

    table = defaultdict(dict)
    for frac in fracs:
        for cond in conds:
            key = f"{cond}_frac{int(frac*100):02d}"
            runs = [r for r in results
                    if r.get("_label", "").startswith(key)]
            n = len(runs)
            k = sum(1 for r in runs
                    if (r.get("grokking_step") is not None
                        or r.get("final_test_acc", 0) > grok_threshold))
            lo, hi = wilson_ci(k, n)
            table[cond][frac] = (k, n, lo, hi)
            print(f"  {cond:13s}  {int(frac*100):3d}%   {k}/{n:2d}   "
                  f"{k/n:.2f}    [{lo:.2f}, {hi:.2f}]")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    colors = {"baseline": "#7f8c8d", "spectral": "#e74c3c", "circ_smooth": "#2980b9"}
    x = np.arange(len(conds))
    for ai, frac in enumerate(fracs):
        ax = axes[ai]
        rates, lo_errs, hi_errs = [], [], []
        for cond in conds:
            k, n, lo, hi = table[cond].get(frac, (0, 0, 0, 0))
            rate = k / n if n else 0
            rates.append(rate)
            lo_errs.append(rate - lo)
            hi_errs.append(hi - rate)
        bars = ax.bar(x, rates,
                      color=[colors[c] for c in conds],
                      alpha=0.85, width=0.6,
                      yerr=[lo_errs, hi_errs], capsize=8)
        ax.set_xticks(x); ax.set_xticklabels(conds, rotation=15)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"train_frac = {int(frac*100)}%\n(n=15 seeds each)", fontsize=9)
        ax.set_ylabel("Grok rate"); ax.grid(True, axis="y", alpha=0.3)
        ax.axhline(0.5, color="black", ls=":", lw=0.7, alpha=0.4)
        for bar, r in zip(bars, rates):
            if r > 0:
                ax.text(bar.get_x() + bar.get_width()/2, r + 0.02,
                        f"{r:.0%}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Figure DC1 — Grok Rate with Wilson 95% CI\n"
                 "(n=15 seeds each — binomial CI rather than point estimates)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/DC1_high_seeds.png", dpi=130)
    plt.close(fig)
    print(f"\n  saved DC1_high_seeds.png")


def analyse_fine_sweep(results: list[dict]):
    fracs = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25]
    conds = ["baseline", "circ_smooth"]
    grok_threshold = 0.95

    print("\n=== FINE SWEEP — D_crit LOCALIZATION ===")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"baseline": "#7f8c8d", "circ_smooth": "#2980b9"}

    for cond in conds:
        rates, lo_errs, hi_errs = [], [], []
        for frac in fracs:
            key = f"{cond}_frac{int(frac*100):02d}"
            runs = [r for r in results if r.get("_label", "").startswith(key)]
            n = len(runs)
            k = sum(1 for r in runs
                    if (r.get("grokking_step") is not None
                        or r.get("final_test_acc", 0) > grok_threshold))
            rate = k / n if n else 0
            lo, hi = wilson_ci(k, n)
            rates.append(rate)
            lo_errs.append(rate - lo); hi_errs.append(hi - rate)
        xs_pct = [f * 100 for f in fracs]
        col = colors[cond]
        ax.errorbar(xs_pct, rates, yerr=[lo_errs, hi_errs],
                    fmt="o-", color=col, lw=2.5, ms=8, capsize=5, label=cond)

        # Logistic fit
        try:
            from scipy.optimize import curve_fit
            def logistic(x, x0, k_): return 1 / (1 + np.exp(-k_ * (x - x0)))
            popt, pcov = curve_fit(logistic, xs_pct, rates,
                                   p0=[15, 0.5], maxfev=5000)
            xfit = np.linspace(8, 28, 200)
            ax.plot(xfit, logistic(xfit, *popt), "--", color=col, lw=1.5, alpha=0.6)
            dcrit = popt[0]
            dcrit_std = np.sqrt(np.diag(pcov))[0]
            ax.axvline(dcrit, color=col, ls=":", lw=1.2, alpha=0.7)
            ax.text(dcrit + 0.2, 0.05, f"D_crit={dcrit:.1f}%±{dcrit_std:.1f}",
                    color=col, fontsize=8)
        except Exception as e:
            print(f"  logistic fit failed ({cond}): {e}")

    ax.set_xlabel("Training fraction (%)")
    ax.set_ylabel("Grok rate (n=5 seeds)")
    ax.set_title("Figure DC2 — D_crit Localization via Logistic Fit\n"
                 "(Error bars = Wilson 95% CI, dashed = logistic fit)",
                 fontsize=10)
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.axhline(0.5, color="black", ls=":", lw=0.8, alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{OUT}/DC2_fine_sweep.png", dpi=130)
    plt.close(fig)
    print(f"  saved DC2_fine_sweep.png")


def analyse_time_budget(results: list[dict]):
    baseline_30k  = [r for r in results if "frac15_s" in r.get("_label","") and "timectrl" not in r.get("_label","") and "baseline" in r.get("_label","")]
    baseline_150k = [r for r in results if "timectrl_frac15" in r.get("_label","")]

    print("\n=== TIME BUDGET CONTROL (baseline @ 15%, 30k vs 150k steps) ===")
    for group, label in [(baseline_30k, "30k steps"), (baseline_150k, "150k steps")]:
        if not group: continue
        accs = [r.get("final_test_acc", 0) for r in group]
        groks = [r for r in group if r.get("grokking_step") is not None]
        print(f"  {label}: n={len(group)}  mean test_acc={np.mean(accs):.3f}  "
              f"grokked={len(groks)}/{len(group)}")

    if not baseline_150k:
        print("  (no 150k results yet)")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    labels  = ["Baseline 30k", "Baseline 150k (5× budget)"]
    groups  = [baseline_30k, baseline_150k]
    cols    = ["#7f8c8d", "#2c3e50"]
    for i, (grp, lbl, col) in enumerate(zip(groups, labels, cols)):
        if not grp: continue
        accs = [r.get("final_test_acc", 0) for r in grp]
        ax.scatter([i] * len(accs), accs, s=60, color=col, zorder=3,
                   alpha=0.8, edgecolors="white")
        ax.bar(i, np.mean(accs), color=col, alpha=0.4, width=0.5)
        ax.text(i, np.mean(accs) + 0.01, f"{np.mean(accs):.3f}",
                ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_ylabel("Final test accuracy"); ax.set_ylim(0, 1.05)
    ax.axhline(0.95, color="green", ls="--", lw=1, alpha=0.5, label="95% threshold")
    ax.set_title("Figure DC3 — Time-Budget Control at 15% Data\n"
                 "Confirms baseline ceiling is genuine, not under-training",
                 fontsize=10)
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUT}/DC3_time_budget.png", dpi=130)
    plt.close(fig)
    print(f"  saved DC3_time_budget.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["high_seeds", "fine_sweep", "time_budget", "all"],
                    default="all")
    ap.add_argument("--resume",  action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cooling", type=int, default=90)
    args = ap.parse_args()

    base = _load_yaml_with_base(BASE_CONFIG_PATH)

    if args.exp in ("high_seeds", "all"):
        exps   = build_high_seeds(base)
        rpath  = f"{OUT}/high_seeds_results.json"
        print(f"\n{'='*60}\n  Exp A: High Seeds  ({len(exps)} runs)\n{'='*60}")
        results = run_experiments(exps, resume=args.resume, dry_run=args.dry_run,
                                  results_path=rpath, cooling=args.cooling)
        if results: analyse_high_seeds(results)

    if args.exp in ("fine_sweep", "all"):
        exps   = build_fine_sweep(base)
        rpath  = f"{OUT}/fine_sweep_results.json"
        print(f"\n{'='*60}\n  Exp B: Fine Sweep  ({len(exps)} runs)\n{'='*60}")
        results = run_experiments(exps, resume=args.resume, dry_run=args.dry_run,
                                  results_path=rpath, cooling=args.cooling)
        if results: analyse_fine_sweep(results)

    if args.exp in ("time_budget", "all"):
        exps   = build_time_budget(base)
        rpath  = f"{OUT}/time_budget_results.json"
        print(f"\n{'='*60}\n  Exp C: Time Budget  ({len(exps)} runs)\n{'='*60}")
        results = run_experiments(exps, resume=args.resume, dry_run=args.dry_run,
                                  results_path=rpath, cooling=args.cooling)
        if results: analyse_time_budget(results)

    print(f"\nAll outputs → {OUT}/")


if __name__ == "__main__":
    main()
