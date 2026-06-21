"""
Second Task Robustness Validation — Defuse the "N=1 task" critique.

Runs the λ-sweep (spectral and circ-smooth) on two additional cheap tasks:
  1. Modular subtraction:  (a - b) % p,   p=113
  2. Modular addition:     (a + b) % p,   p=97   (different prime)

For each task, sweeps:
  spectral_lambda ∈ {0, 1e-5, 1e-4, 3e-4}  (4 values × 3 seeds = 12 per task)
  circular_smooth_lambda ∈ {0, 1e-5, 1e-4, 1e-3} (4 values × 3 seeds = 12 per task)

Expected result: if the λ-robustness window (3.5 decades) is structural and
not an artifact of this specific loss landscape, it should hold for modular
subtraction and mod-97.

Usage:
    python run_second_task.py [--resume] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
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
OUT = "runs/second_task"
os.makedirs(OUT, exist_ok=True)

SPECTRAL_LAMBDAS    = [0.0, 1e-5, 1e-4, 3e-4]
CIRC_SMOOTH_LAMBDAS = [0.0, 1e-5, 1e-4, 1e-3]
SEEDS = [0, 1, 2]

TASKS = {
    "mod_add_p97":  {"p": 97,  "operation": "add"},
    "mod_sub_p113": {"p": 113, "operation": "subtract"},
}


def build_experiments(base: dict) -> list[tuple[str, dict]]:
    exps = []
    for task_name, task_cfg in TASKS.items():
        p   = task_cfg["p"]
        op  = task_cfg["operation"]

        # Spectral sweep
        for lam in SPECTRAL_LAMBDAS:
            for seed in SEEDS:
                tag = f"spectral_lam{lam:.0e}" if lam > 0 else "spectral_lam0"
                label = f"{task_name}/{tag}_seed{seed}"
                overrides = {
                    "model.p":                     p,
                    "data.operation":              op,
                    "data.seed":                   seed,
                    "train.seed":                  seed,
                    "reg.spectral_lambda":         lam,
                    "reg.spectral_targets":        ["hidden"],
                    "reg.circular_smooth_lambda":  0.0,
                    "train.num_steps":             30_000,
                    "train.diag_every":            300,
                    "train.run_dir":               f"runs/second_task/{task_name}/{tag}_seed{seed}",
                }
                exps.append((label, merge_overrides(base, overrides)))

        # Circular-smooth sweep
        for lam in CIRC_SMOOTH_LAMBDAS:
            if lam == 0.0: continue  # already have baseline above
            for seed in SEEDS:
                tag = f"circ_lam{lam:.0e}"
                label = f"{task_name}/{tag}_seed{seed}"
                overrides = {
                    "model.p":                     p,
                    "data.operation":              op,
                    "data.seed":                   seed,
                    "train.seed":                  seed,
                    "reg.spectral_lambda":         0.0,
                    "reg.circular_smooth_lambda":  lam,
                    "train.num_steps":             30_000,
                    "train.diag_every":            300,
                    "train.run_dir":               f"runs/second_task/{task_name}/{tag}_seed{seed}",
                }
                exps.append((label, merge_overrides(base, overrides)))

    return exps  # ≈ 2 tasks × (4+3) × 3 seeds = 42 total runs


def run_all(exps: list, *, resume: bool, dry_run: bool,
            results_path: str, cooling: int = 90):
    all_results = []
    done = set()
    if resume and os.path.exists(results_path):
        with open(results_path) as f:
            all_results = json.load(f)
        done = {r["_label"] for r in all_results}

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
        print(f"  {elapsed:.1f}min  grok={s.get('grokking_step')}  "
              f"test={s.get('final_test_acc',0):.3f}", flush=True)
        all_results.append({**s, "_label": label})
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        if i < len(exps) - 1:
            print(f"  ⏸  {cooling}s cooling...", flush=True)
            time.sleep(cooling)

    return all_results


# ---------------------------------------------------------------------------
# Analysis: does the grokking window replicate?
# ---------------------------------------------------------------------------

def analyse(results: list[dict]):
    print("\n=== SECOND TASK λ-WINDOW REPLICATION ===")
    by_task_cond = defaultdict(lambda: defaultdict(list))
    for r in results:
        lbl = r.get("_label", "")
        parts = lbl.split("/")
        task = parts[0] if len(parts) >= 2 else "?"
        cond = parts[1].rsplit("_seed", 1)[0] if len(parts) >= 2 else "?"
        delay = r.get("grokking_delay")
        by_task_cond[task][cond].append(delay)

    tasks = sorted(by_task_cond.keys())
    for task in tasks:
        print(f"\n  Task: {task}")
        cond_data = by_task_cond[task]
        spectral_groks = {}
        circ_groks = {}
        for cond, delays in sorted(cond_data.items()):
            n = len(delays)
            n_grok = sum(1 for d in delays if d is not None)
            mean_delay = np.mean([d for d in delays if d]) if any(delays) else float("nan")
            print(f"    {cond:30s}  grok={n_grok}/{n}  "
                  f"mean_delay={mean_delay:.0f if not np.isnan(mean_delay) else 'N/A'}")
            if "spectral" in cond:
                spectral_groks[cond] = n_grok / n if n else 0
            elif "circ" in cond:
                circ_groks[cond]    = n_grok / n if n else 0

    # Figure: grok rate vs λ for each task, with baseline comparison
    fig, axes = plt.subplots(len(tasks), 2, figsize=(13, 4 * len(tasks)))
    if len(tasks) == 1:
        axes = [axes]

    ref_delays = {
        "mod_add_p113": {"baseline": 6380, "spectral_best": 3600, "circ_best": 3100},
    }

    for ti, task in enumerate(tasks):
        cond_data = by_task_cond[task]

        for col_i, (reg_type, lambdas) in enumerate([
            ("spectral", SPECTRAL_LAMBDAS),
            ("circ_smooth", CIRC_SMOOTH_LAMBDAS),
        ]):
            ax = axes[ti][col_i]
            delays_list = []
            grok_rates  = []
            for lam in lambdas:
                tag = (f"spectral_lam{lam:.0e}" if reg_type == "spectral"
                       else (f"circ_lam{lam:.0e}" if lam > 0 else "spectral_lam0"))
                if lam == 0.0 and reg_type == "circ_smooth":
                    tag = "spectral_lam0"
                cond_delays = cond_data.get(tag, [])
                grok_rates.append(sum(1 for d in cond_delays if d is not None) / max(len(cond_delays), 1))
                valid_delays = [d for d in cond_delays if d]
                delays_list.append(np.mean(valid_delays) if valid_delays else np.nan)

            xs = [f"{lam:.0e}" if lam > 0 else "0" for lam in lambdas]
            color = "#e74c3c" if reg_type == "spectral" else "#2980b9"
            ax.bar(xs, grok_rates, color=color, alpha=0.8)
            ax.set_ylim(0, 1.1)
            ax.set_ylabel("Grok rate"); ax.grid(True, alpha=0.3, axis="y")
            ax.set_title(f"{task}: {reg_type} λ-sweep", fontsize=9)
            ax.set_xlabel("λ")
            for j, (r, d) in enumerate(zip(grok_rates, delays_list)):
                if r > 0:
                    ax.text(j, r + 0.02, f"{r:.0%}", ha="center", fontsize=8)

    fig.suptitle("Figure R1 — λ-Robustness Window on Two Additional Tasks\n"
                 "(If similar window appears → structural, not task-specific artifact)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/R1_second_task_lambda_window.png", dpi=130)
    plt.close(fig)
    print(f"\n  saved R1_second_task_lambda_window.png")

    # Head-to-head summary: mod_add_p113 vs new tasks
    _plot_task_comparison(by_task_cond)


def _plot_task_comparison(by_task_cond):
    """Bar chart comparing grokking delay across tasks for same conditions."""
    conditions = ["spectral_lam0", "spectral_lam1e-04", "circ_lam1e-04"]
    labels     = ["Baseline (λ=0)", "Spectral λ=1e-4", "Circ-smooth λ=1e-4"]
    tasks      = list(by_task_cond.keys())
    n_tasks    = len(tasks)
    n_conds    = len(conditions)
    x          = np.arange(n_tasks)
    width      = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#7f8c8d", "#e74c3c", "#2980b9"]
    for ci, (cond, lbl) in enumerate(zip(conditions, labels)):
        means = []
        for task in tasks:
            delays = [d for d in by_task_cond[task].get(cond, []) if d]
            means.append(np.mean(delays) if delays else np.nan)
        ax.bar(x + ci * width - width, means, width=width * 0.9,
               color=colors[ci], alpha=0.85, label=lbl)

    ax.set_xticks(x); ax.set_xticklabels(tasks)
    ax.set_ylabel("Mean grokking delay (steps)")
    ax.set_title("Figure R2 — Cross-Task Speedup Comparison\n"
                 "Spectral and circ-smooth should accelerate grokking on all tasks\n"
                 "if the effect is structural", fontsize=9)
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUT}/R2_cross_task_comparison.png", dpi=130)
    plt.close(fig)
    print(f"  saved R2_cross_task_comparison.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume",  action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cooling", type=int, default=90)
    args = ap.parse_args()

    base = _load_yaml_with_base(BASE_CONFIG_PATH)
    exps = build_experiments(base)

    print(f"\n{'='*60}")
    print(f"  Second Task Validation  ({len(exps)} runs)")
    print(f"  Tasks: mod subtraction + mod addition p=97")
    print(f"{'='*60}\n")

    results_path = f"{OUT}/second_task_results.json"
    results = run_all(exps, resume=args.resume, dry_run=args.dry_run,
                      results_path=results_path, cooling=args.cooling)
    if results:
        analyse(results)
    print(f"\nOutputs → {OUT}/")


if __name__ == "__main__":
    main()
