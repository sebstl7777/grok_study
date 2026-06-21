"""
Phase 11 — Asymmetric Circuit Assembly: W_O Anomaly Ablations

Hypothesis (Rank-Bandwidth Mismatch):
    The optimal generalizable circuit requires an information-bandwidth
    mismatch: a low-rank algorithmic engine (W_Q, W_K, W_V, W_in, W_out)
    routed through a high-rank semantic megaphone (W_O).

    Spectral regularization on ALL matrices including W_O compresses the
    bandwidth of the megaphone, producing faster but brittle circuits.
    Spectral regularization on ALL matrices EXCEPT W_O achieves maximum
    compression of the engine while preserving broadcast fidelity —
    yielding both fast grokking AND high pruning robustness.

Four conditions × 5 seeds × 20k steps = 20 runs:

  A. Baseline              — no spectral reg (weight decay only)
  B. Spectral on hidden    — W_Q/K/V/O + W_in/out (our existing Phase 4)
  C. Spectral on hidden_no_WO — W_Q/K/V + W_in/out, W_O unregularized
  D. Spectral on WO_only   — only W_O regularized, engine free

After training: for each grokked model run rank_surgery.py to measure the
exact W_O rank sensitivity.

Usage:
    python run_wo_anomaly.py [--resume] [--dry-run]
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

RESULTS_PATH = "runs/wo_anomaly_results.json"
RUN_BREAK_S  = 90
STEPS        = 20_000
SEEDS        = [0, 1, 2, 3, 4]
LAM          = 1e-4   # the λ where the anomaly was found (spectral λ=1e-4)


def build_experiments(base: dict) -> list[dict]:
    exps = []
    for seed in SEEDS:
        common = {"train.seed": seed, "data.seed": seed,
                  "train.num_steps": STEPS,
                  "train.diag_every": 200}   # frequent logging for fine-grained analysis

        # A. Baseline
        exps.append(merge_overrides(base, {
            **common,
            "train.run_dir": f"runs/phase11/A_baseline_seed{seed}",
        }))

        # B. Spectral on ALL hidden (engine + megaphone compressed)
        exps.append(merge_overrides(base, {
            **common,
            "reg.spectral_lambda":  LAM,
            "reg.spectral_targets": ["hidden"],
            "train.run_dir": f"runs/phase11/B_hidden_seed{seed}",
        }))

        # C. Spectral on hidden_no_WO (engine compressed, megaphone free)
        exps.append(merge_overrides(base, {
            **common,
            "reg.spectral_lambda":  LAM,
            "reg.spectral_targets": ["hidden_no_WO"],
            "train.run_dir": f"runs/phase11/C_hidden_no_WO_seed{seed}",
        }))

        # D. Spectral on WO_only (megaphone compressed, engine free)
        exps.append(merge_overrides(base, {
            **common,
            "reg.spectral_lambda":  LAM,
            "reg.spectral_targets": ["WO_only"],
            "train.run_dir": f"runs/phase11/D_WO_only_seed{seed}",
        }))

    return exps


def _is_done(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "summary.json"))


def _run_one(cfg_dict: dict, resume: bool, dry_run: bool) -> dict:
    cfg = Config.from_dict(cfg_dict)
    run_dir = cfg.train.run_dir
    label = os.path.basename(run_dir)

    if resume and _is_done(run_dir):
        with open(os.path.join(run_dir, "summary.json")) as f:
            s = json.load(f)
        print(f"  [skip] {label}  grok={s.get('grokking_step')}  "
              f"test={s.get('final_test_acc', 0):.3f}")
        return s

    if dry_run:
        print(f"  [dry] {label}")
        return {}

    t0 = time.time()
    try:
        s = train(cfg, progress=False)
    except Exception as exc:
        print(f"  [FAIL] {label}: {exc}")
        return {"error": str(exc)}

    try:
        plot_run(run_dir)
    except Exception:
        pass

    elapsed = (time.time() - t0) / 60
    grok = s.get("grokking_step")
    delay = s.get("grokking_delay")
    test  = s.get("final_test_acc", 0)
    print(f"  {elapsed:.1f}min  {label}  grok={grok}  delay={delay}  "
          f"test={test:.3f}", flush=True)
    return s


def save_results(results: list[dict]):
    os.makedirs("runs", exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume",  action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base = _load_yaml_with_base("configs/baseline.yaml")
    exps = build_experiments(base)

    print(f"\n{'='*60}")
    print(f"  Phase 11 — W_O Anomaly Ablations")
    print(f"  4 conditions × 5 seeds = {len(exps)} runs @ {STEPS//1000}k steps")
    print(f"  λ = {LAM}")
    print(f"{'='*60}\n")

    all_results: list[dict] = []
    for i, cfg_dict in enumerate(exps):
        run_dir = cfg_dict.get("train", {}).get("run_dir", "?")
        print(f"\n[{i+1}/{len(exps)}] {os.path.basename(run_dir)}", flush=True)
        s = _run_one(cfg_dict, args.resume, args.dry_run)
        s["_run_dir"]   = run_dir
        s["_condition"] = os.path.basename(run_dir).split("_seed")[0]
        all_results.append(s)
        if not args.dry_run:
            save_results(all_results)
        if i < len(exps) - 1 and not args.dry_run:
            print(f"  ⏸  {RUN_BREAK_S}s cooling...", flush=True)
            time.sleep(RUN_BREAK_S)

    print(f"\n{'='*60}")
    print("  Phase 11 complete.")
    print(f"{'='*60}")

    if not args.dry_run:
        try:
            summarize(all_results)
        except Exception as exc:
            print(f"[summary failed: {exc}]")

    # Trigger rank surgery analysis on grokked models
    print("\nRun next: python experiment_rank_surgery.py")


def summarize(results: list[dict]):
    """Print a quick comparison table."""
    from collections import defaultdict
    import numpy as np

    by_cond: dict[str, list] = defaultdict(list)
    for r in results:
        cond = r.get("_condition", "?")
        by_cond[cond].append(r)

    print(f"\n{'='*70}")
    print(f"  {'Condition':25s} {'Grok%':7s} {'Delay(mean)':12s} "
          f"{'Delay(std)':11s} {'Test acc':9s}")
    print(f"{'='*70}")
    for cond in sorted(by_cond):
        runs = by_cond[cond]
        n_grok = sum(1 for r in runs if r.get("grokking_step"))
        delays = [r["grokking_delay"] for r in runs
                  if r.get("grokking_delay") is not None]
        tests  = [r.get("final_test_acc", 0) for r in runs]
        grok_pct = 100 * n_grok / len(runs)
        dmean = np.mean(delays) if delays else float("nan")
        dstd  = np.std(delays)  if delays else float("nan")
        print(f"  {cond:25s} {grok_pct:5.0f}%  {dmean:9.0f}     "
              f"{dstd:9.0f}    {np.mean(tests):.3f}")


if __name__ == "__main__":
    main()
