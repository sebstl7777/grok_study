"""
Hyperparameter-robustness study.

Addresses the core ICLR-style question:
  "Does spectral regularisation (and circular smoothness) not only make
   grokking faster, but make it robust to hyperparameter variation?"

Three sweeps are run:

  Phase 6 — λ sensitivity (spectral + circ_smooth over 9 values each)
      Shows the WIDTH of the stable grokking window in λ-space.

  Phase 7 — Weight-decay robustness grid
      Baseline / + spectral / + circ_smooth × wd ∈ {0.1, 0.3, 1.0, 3.0}
      Key test: do the interventions enable grokking at lower wd where
      the baseline fails?

  Phase 8 — Learning-rate robustness grid
      Same 3 conditions × lr ∈ {3e-4, 1e-3, 3e-3}
      Does the robustness extend to the lr axis?

Usage:
    python run_robustness.py          # all phases
    python run_robustness.py --phase 6
    python run_robustness.py --resume
    python run_robustness.py --dry-run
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

RUN_BREAK_S   = 90
PHASE_BREAK_S = 300
RESULTS_PATH  = "runs/robustness_results.json"


# -----------------------------------------------------------------------
# Phase definitions
# -----------------------------------------------------------------------

def _ov(base: dict, overrides: dict) -> dict:
    return merge_overrides(base, overrides)


def phase6_lambda_sensitivity(base: dict) -> list[dict]:
    """λ sweep for spectral reg and circ-smooth over 9 orders of magnitude."""
    exps = []
    lambdas = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]

    # spectral sweep
    for lam in lambdas:
        for seed in [0, 1]:
            tag = f"{lam:.0e}"
            exps.append(_ov(base, {
                "reg.spectral_lambda": lam,
                "reg.spectral_targets": ["hidden"],
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 8000,
                "train.run_dir": f"runs/phase6/spectral_lam{tag}_seed_{seed}",
            }))

    # circular-smoothness sweep
    for lam in lambdas:
        for seed in [0, 1]:
            tag = f"{lam:.0e}"
            exps.append(_ov(base, {
                "reg.circular_smooth_lambda": lam,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 8000,
                "train.run_dir": f"runs/phase6/circ_lam{tag}_seed_{seed}",
            }))

    return exps


def phase7_wd_robustness(base: dict) -> list[dict]:
    """Weight-decay robustness: baseline vs spectral vs circ-smooth across 4 wd values."""
    exps = []
    weight_decays = [0.1, 0.3, 1.0, 3.0]

    for wd in weight_decays:
        for seed in [0, 1]:
            wd_tag = f"{wd}"

            # baseline
            exps.append(_ov(base, {
                "train.weight_decay": wd,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 10000,
                "train.run_dir": f"runs/phase7/baseline_wd{wd_tag}_seed_{seed}",
            }))

            # + spectral λ=1e-4 on hidden
            exps.append(_ov(base, {
                "train.weight_decay": wd,
                "reg.spectral_lambda": 1e-4,
                "reg.spectral_targets": ["hidden"],
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 10000,
                "train.run_dir": f"runs/phase7/spectral_wd{wd_tag}_seed_{seed}",
            }))

            # + circ_smooth λ=1e-4
            exps.append(_ov(base, {
                "train.weight_decay": wd,
                "reg.circular_smooth_lambda": 1e-4,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 10000,
                "train.run_dir": f"runs/phase7/circ_wd{wd_tag}_seed_{seed}",
            }))

    return exps


def phase8_lr_robustness(base: dict) -> list[dict]:
    """Learning-rate robustness: baseline vs spectral vs circ-smooth across 3 lr values."""
    exps = []
    learning_rates = [3e-4, 1e-3, 3e-3]

    for lr in learning_rates:
        for seed in [0, 1]:
            lr_tag = f"{lr:.0e}"

            # baseline
            exps.append(_ov(base, {
                "train.lr": lr,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 10000,
                "train.run_dir": f"runs/phase8/baseline_lr{lr_tag}_seed_{seed}",
            }))

            # + spectral λ=1e-4
            exps.append(_ov(base, {
                "train.lr": lr,
                "reg.spectral_lambda": 1e-4,
                "reg.spectral_targets": ["hidden"],
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 10000,
                "train.run_dir": f"runs/phase8/spectral_lr{lr_tag}_seed_{seed}",
            }))

            # + circ_smooth λ=1e-4
            exps.append(_ov(base, {
                "train.lr": lr,
                "reg.circular_smooth_lambda": 1e-4,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 10000,
                "train.run_dir": f"runs/phase8/circ_lr{lr_tag}_seed_{seed}",
            }))

    return exps


# -----------------------------------------------------------------------
# Runner (identical logic to run_experiments.py)
# -----------------------------------------------------------------------

def _is_done(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "summary.json"))


def _run_one(cfg_dict: dict, resume: bool, dry_run: bool) -> dict:
    cfg = Config.from_dict(cfg_dict)
    run_dir = cfg.train.run_dir

    if resume and _is_done(run_dir):
        with open(os.path.join(run_dir, "summary.json")) as f:
            s = json.load(f)
        print(f"  [skipped]  grok={s.get('grokking_step')}")
        return s

    if dry_run:
        print(f"  [dry-run] would train {cfg.train.num_steps} steps → {run_dir}")
        return {}

    t0 = time.time()
    try:
        s = train(cfg, progress=False)
    except Exception as exc:
        s = {"error": str(exc)}
        print(f"  [FAILED: {exc}]", flush=True)
        return s

    elapsed = (time.time() - t0) / 60
    try:
        plot_run(run_dir)
    except Exception:
        pass

    mem  = s.get("memorization_step")
    grok = s.get("grokking_step")
    delay = (grok - mem) if (isinstance(grok, int) and isinstance(mem, int)) else None
    print(f"  done {elapsed:.1f}min  mem={mem}  grok={grok}  "
          f"delay={delay}  test={s.get('final_test_acc', 0):.3f}", flush=True)
    return s


def _sleep(seconds: int, reason: str = ""):
    label = f" ({reason})" if reason else ""
    print(f"\n  ⏸  sleeping {seconds}s{label} ...", flush=True)
    time.sleep(seconds)


def run_phase(name: str, experiments: list[dict], resume: bool,
              dry_run: bool) -> list[dict]:
    results = []
    n = len(experiments)
    for i, cfg_dict in enumerate(experiments):
        run_dir = cfg_dict.get("train", {}).get("run_dir", "?")
        print(f"\n[{name}] run {i+1}/{n}  → {run_dir}", flush=True)
        s = _run_one(cfg_dict, resume=resume, dry_run=dry_run)
        s["_phase"] = name
        s["_run_dir"] = run_dir
        results.append(s)
        if i < n - 1 and not dry_run:
            _sleep(RUN_BREAK_S, "CPU cooling")
    return results


def save_results(all_results: list[dict]):
    os.makedirs("runs", exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[saved → {RESULTS_PATH}]")


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--resume",  action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base = _load_yaml_with_base("configs/baseline.yaml")

    phases = {
        6: ("Phase 6 — λ sensitivity (spectral + circ)",
            phase6_lambda_sensitivity(base)),
        7: ("Phase 7 — Weight-decay robustness",
            phase7_wd_robustness(base)),
        8: ("Phase 8 — Learning-rate robustness",
            phase8_lr_robustness(base)),
    }

    run_phases = [args.phase] if args.phase else [6, 7, 8]

    total_runs = sum(len(phases[p][1]) for p in run_phases)
    print(f"\n{'='*62}")
    print(f"  Hyperparameter-Robustness Study")
    print(f"  Phases: {run_phases}   Total runs: {total_runs}")
    print(f"  Breaks: {RUN_BREAK_S}s/run, {PHASE_BREAK_S}s/phase")
    print(f"{'='*62}\n")

    all_results: list[dict] = []

    # load existing results so we can merge
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            all_results = json.load(f)

    t0_total = time.time()

    for phase_idx, (phase_name, experiments) in [
            (p, phases[p]) for p in run_phases]:
        print(f"\n{'='*62}")
        print(f"  {phase_name}  ({len(experiments)} runs)")
        print(f"{'='*62}")
        results = run_phase(phase_name, experiments,
                            resume=args.resume, dry_run=args.dry_run)
        all_results.extend(results)
        if not args.dry_run:
            save_results(all_results)
        if phase_idx != run_phases[-1] and not args.dry_run:
            _sleep(PHASE_BREAK_S, "Phase break")

    elapsed = (time.time() - t0_total) / 60
    print(f"\n{'='*62}")
    print(f"  Robustness study complete.  Wall time: {elapsed:.1f} min")
    print(f"{'='*62}")

    if not args.dry_run:
        print("\n[generating robustness report section ...]")
        try:
            import robustness_report as rr
            rr.write_robustness_report(RESULTS_PATH,
                                       "runs/all_results.json",
                                       "tech_report_robustness.md")
            print("  tech_report_robustness.md written.")
        except Exception as exc:
            print(f"  [report generation failed: {exc}]")


if __name__ == "__main__":
    main()
