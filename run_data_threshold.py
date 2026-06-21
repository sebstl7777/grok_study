"""
Experiment B — The Holy Grail: Moving the Data Threshold (D_crit)

Question: There is a critical training-set size D_crit below which the baseline
model permanently memorises and never generalises. Does spectral regularisation
(or circ-smooth) lower D_crit, enabling grokking at data-scarcity levels where
weight-decay alone permanently fails?

Method:
  1. Find D_crit for the baseline: sweep train_frac ∈ {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35}
     with 30,000 steps (enough to observe slow grokking) and 3 seeds each.
     D_crit is the smallest fraction where ≥2/3 seeds grok.

  2. At each train_frac, also run:
     - Spectral λ=1e-4 on hidden matrices
     - Circ-smooth λ=1e-4

  3. Key comparison: at the train_frac just below baseline D_crit, do the
     regularised models grok while the baseline permanently fails?

The definition of "permanent failure" is: test_acc < 0.5 at step 30,000
with train_acc > 0.99. (This distinguishes failed grokking from failed
memorisation — the model must be in the classic "memorised but not grokked" state.)

Run after main experiments. Wall time ~10-12 hours (MPS).

Usage:
    python run_data_threshold.py [--resume] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from config import Config, merge_overrides
from train import train, _load_yaml_with_base
from plot import plot_run

RESULTS_PATH  = "runs/data_threshold_results.json"
RUN_BREAK_S   = 90
PHASE_BREAK_S = 300


def _ov(base: dict, ov: dict) -> dict:
    return merge_overrides(base, ov)


def build_experiments(base: dict) -> list[dict]:
    exps = []
    # D_crit sweep: 7 fractions × 3 conditions × 3 seeds = 63 runs
    train_fracs = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    seeds = [0, 1, 2]
    STEPS = 30_000   # long enough to distinguish slow-grok from permanent-fail

    for frac in train_fracs:
        frac_tag = f"{frac:.2f}"
        for seed in seeds:
            # Baseline
            exps.append(_ov(base, {
                "data.train_frac": frac,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": STEPS,
                "train.run_dir": f"runs/phase9/baseline_frac{frac_tag}_seed{seed}",
            }))
            # Spectral λ=1e-4
            exps.append(_ov(base, {
                "data.train_frac": frac,
                "reg.spectral_lambda": 1e-4,
                "reg.spectral_targets": ["hidden"],
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": STEPS,
                "train.run_dir": f"runs/phase9/spectral_frac{frac_tag}_seed{seed}",
            }))
            # Circ-smooth λ=1e-4
            exps.append(_ov(base, {
                "data.train_frac": frac,
                "reg.circular_smooth_lambda": 1e-4,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": STEPS,
                "train.run_dir": f"runs/phase9/circ_frac{frac_tag}_seed{seed}",
            }))
    return exps


def _is_done(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "summary.json"))


def _run_one(cfg_dict: dict, resume: bool, dry_run: bool) -> dict:
    cfg = Config.from_dict(cfg_dict)
    run_dir = cfg.train.run_dir

    if resume and _is_done(run_dir):
        with open(os.path.join(run_dir, "summary.json")) as f:
            s = json.load(f)
        print(f"  [skipped] grok={s.get('grokking_step')} test={s.get('final_test_acc', 0):.3f}")
        return s

    if dry_run:
        print(f"  [dry-run] {cfg.data.train_frac:.2f} frac → {run_dir}")
        return {}

    t0 = time.time()
    try:
        s = train(cfg, progress=False)
    except Exception as exc:
        s = {"error": str(exc)}
        print(f"  [FAILED: {exc}]")
        return s

    elapsed = (time.time() - t0) / 60
    try:
        plot_run(run_dir)
    except Exception:
        pass

    mem  = s.get("memorization_step")
    grok = s.get("grokking_step")
    te   = s.get("final_test_acc", 0)
    tr   = s.get("final_train_acc", 0)
    status = ("grokked" if grok else
              "memorised-only" if mem and te < 0.5 else
              "failed-mem")
    print(f"  {elapsed:.1f}min  frac={cfg.data.train_frac:.2f}  status={status}  "
          f"test={te:.3f}  grok={grok}", flush=True)
    return s


def _sleep(seconds: int, reason: str = ""):
    print(f"\n  ⏸  {seconds}s sleep ({reason}) ...", flush=True)
    time.sleep(seconds)


def save_results(results: list[dict]):
    os.makedirs("runs", exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[saved → {RESULTS_PATH}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume",  action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base = _load_yaml_with_base("configs/baseline.yaml")
    exps = build_experiments(base)

    print(f"\n{'='*62}")
    print(f"  D_crit Threshold Experiment (Phase 9)")
    print(f"  Total runs: {len(exps)}  (7 fracs × 3 conditions × 3 seeds)")
    print(f"  Steps/run: 30,000  (~13 min each on MPS)")
    print(f"  Estimated wall time: ~{len(exps)*13//60}h {len(exps)*13%60}m training + breaks")
    print(f"{'='*62}\n")

    all_results: list[dict] = []
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            all_results = json.load(f)

    for i, cfg_dict in enumerate(exps):
        run_dir = cfg_dict.get("train", {}).get("run_dir", "?")
        frac = cfg_dict.get("data", {}).get("train_frac", "?")
        print(f"\n[Phase 9] run {i+1}/{len(exps)}  frac={frac}  → {os.path.basename(run_dir)}", flush=True)
        s = _run_one(cfg_dict, resume=args.resume, dry_run=args.dry_run)
        s["_run_dir"] = run_dir
        s["_train_frac"] = frac
        all_results.append(s)
        if not args.dry_run:
            save_results(all_results)
        if i < len(exps) - 1 and not args.dry_run:
            _sleep(RUN_BREAK_S, "CPU cooling")

    print(f"\n{'='*62}")
    print("  Phase 9 complete.")
    print(f"{'='*62}")

    if not args.dry_run:
        try:
            plot_data_threshold(all_results)
        except Exception as exc:
            print(f"[plot failed: {exc}]")


def plot_data_threshold(results: list[dict]):
    """Generate the D_crit phase diagram."""
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict

    train_fracs = sorted({r.get("_train_frac") for r in results
                          if r.get("_train_frac") is not None})
    conditions = ["baseline", "spectral", "circ"]
    cond_labels = {"baseline": "Baseline", "spectral": "Spectral λ=1e-4",
                   "circ": "Circ-smooth λ=1e-4"}
    colors = {"baseline": "#7f8c8d", "spectral": "#e74c3c", "circ": "#2980b9"}

    OUT = "runs/circuit_quality"
    os.makedirs(OUT, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for cond in conditions:
        grok_fracs, grok_rates, mean_delays = [], [], []
        for frac in train_fracs:
            relevant = [r for r in results
                        if cond in r.get("_run_dir", "") and
                        abs((r.get("_train_frac") or 0) - frac) < 0.001]
            if not relevant:
                continue
            n_grok = sum(1 for r in relevant if r.get("grokking_step"))
            delays = [r["grokking_step"] - r["memorization_step"]
                      for r in relevant
                      if r.get("grokking_step") and r.get("memorization_step")]
            grok_fracs.append(frac)
            grok_rates.append(n_grok / len(relevant))
            mean_delays.append(np.mean(delays) if delays else None)

        col = colors[cond]
        axes[0].plot(grok_fracs, grok_rates, "o-", color=col, lw=2, ms=7,
                     label=cond_labels[cond])
        axes[1].plot(grok_fracs,
                     [d if d is not None else 0 for d in mean_delays],
                     "o-", color=col, lw=2, ms=7, label=cond_labels[cond])

    axes[0].axhline(0.67, color="gray", ls="--", lw=1, label="2/3 threshold (D_crit)")
    axes[0].set_xlabel("Training set fraction"); axes[0].set_ylabel("Fraction of seeds grokked")
    axes[0].set_title("Figure D1 — Grokking Rate vs Dataset Size\n"
                       "(D_crit = leftmost fraction where ≥2/3 seeds grok)", fontsize=10)
    axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0, 0.4)

    axes[1].set_xlabel("Training set fraction"); axes[1].set_ylabel("Mean grokking delay (steps)")
    axes[1].set_title("Figure D2 — Grokking Delay vs Dataset Size", fontsize=10)
    axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, 0.4)

    fig.suptitle("Phase 9 — Data Threshold: Does Spectral Reg Move D_crit?", fontsize=12)
    fig.tight_layout()
    path = f"{OUT}/D1_data_threshold.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"\n  saved {path}")


if __name__ == "__main__":
    main()
