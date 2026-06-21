"""
Autonomous grokking experiment runner.

Runs all five experiment phases sequentially with CPU cooling breaks
between every run and longer breaks between phases. Designed as an
overnight job (~12-14 h on CPU; ~30-60 min on CUDA).

Usage:
    python run_experiments.py                # full schedule
    python run_experiments.py --phase 1      # single phase
    python run_experiments.py --resume       # skip already-done runs

Phases:
    1  Baseline grokking (5 seeds, 12k steps)
    2  Init-scale sweep  (6 values × 2 seeds, 8k steps)
    3  Langevin bursts   (4 configs × 2 seeds, 12k steps)
    4  Spectral reg      (3 configs × 2 seeds, 10k steps)
    5  Geometry / Fourier(3 configs × 2 seeds, 10k steps)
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

# -----------------------------------------------------------------------
# Timing constants – adjust if the CPU is still hot
# -----------------------------------------------------------------------
RUN_BREAK_S   = 90   # seconds to sleep between individual runs
PHASE_BREAK_S = 300  # extra seconds to sleep between phases

RESULTS_PATH = "runs/all_results.json"


# -----------------------------------------------------------------------
# Experiment definitions
# -----------------------------------------------------------------------

def _ov(overrides: dict, base: dict) -> dict:
    """Merge overrides into the base config dict and return the merged dict."""
    return merge_overrides(base, overrides)


def phase1_experiments(base: dict) -> list[dict]:
    """Baseline: 5 seeds, 12k steps with default (auto) init."""
    exps = []
    for seed in range(5):
        exps.append(_ov({
            "train.seed": seed,
            "data.seed": seed,
            "train.num_steps": 12000,
            "train.run_dir": f"runs/phase1/seed_{seed}",
        }, base))
    return exps


def phase2_experiments(base: dict) -> list[dict]:
    """Init-scale sweep: 6 values × 2 seeds, 8k steps (captures memorization timing)."""
    exps = []
    # 0.0 = auto (1/sqrt(128)≈0.088) is included as one of the values
    for init_std in [0.005, 0.01, 0.02, 0.05, 0.0, 0.15]:
        for seed in [0, 1]:
            tag = f"auto" if init_std == 0.0 else f"{init_std}"
            exps.append(_ov({
                "model.init_std": init_std,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 8000,
                "train.run_dir": f"runs/phase2/std_{tag}_seed_{seed}",
            }, base))
    return exps


def phase3_experiments(base: dict) -> list[dict]:
    """Langevin plateau burst: 4 configs × 2 seeds, 12k steps.

    All use plateau_trigger so noise fires after memorization automatically.
    """
    exps = []
    configs = [
        # (temperature, target, burst_steps)
        (1e-6,  "all",       3000),
        (1e-5,  "all",       3000),
        (1e-4,  "all",       3000),
        (1e-5,  "embedding", 3000),
    ]
    for temp, target, burst in configs:
        for seed in [0, 1]:
            exps.append(_ov({
                "langevin.enabled": True,
                "langevin.plateau_trigger": True,
                "langevin.plateau_train_acc": 0.99,
                "langevin.plateau_test_acc": 0.2,
                "langevin.temperature": temp,
                "langevin.target": target,
                "langevin.burst_steps": burst,
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 12000,
                "train.run_dir": (
                    f"runs/phase3/T{temp:.0e}_{target}_seed_{seed}"),
            }, base))
    return exps


def phase4_experiments(base: dict) -> list[dict]:
    """Spectral norm regularization: 3 λ values × 2 seeds, 10k steps."""
    exps = []
    for lam in [1e-5, 1e-4, 3e-4]:
        for seed in [0, 1]:
            exps.append(_ov({
                "reg.spectral_lambda": lam,
                "reg.spectral_targets": ["hidden"],
                "train.seed": seed,
                "data.seed": seed,
                "train.num_steps": 10000,
                "train.run_dir": f"runs/phase4/lam{lam:.0e}_seed_{seed}",
            }, base))
    return exps


def phase5_experiments(base: dict) -> list[dict]:
    """Geometry / Fourier-bias interventions: 3 configs × 2 seeds, 10k steps."""
    exps = []
    # 5a: Circular smoothness regularization
    for seed in [0, 1]:
        exps.append(_ov({
            "reg.circular_smooth_lambda": 1e-4,
            "train.seed": seed,
            "data.seed": seed,
            "train.num_steps": 10000,
            "train.run_dir": f"runs/phase5/circ_smooth_seed_{seed}",
        }, base))
    # 5b: Fourier-biased trainable init
    for seed in [0, 1]:
        exps.append(_ov({
            "model.fourier_init": True,
            "model.fix_fourier_embeddings": False,
            "train.seed": seed,
            "data.seed": seed,
            "train.num_steps": 10000,
            "train.run_dir": f"runs/phase5/fourier_init_seed_{seed}",
        }, base))
    # 5c: Fixed Fourier embeddings (H5: should reduce or eliminate grokking delay)
    for seed in [0, 1]:
        exps.append(_ov({
            "model.fourier_init": True,
            "model.fix_fourier_embeddings": True,
            "train.seed": seed,
            "data.seed": seed,
            "train.num_steps": 10000,
            "train.run_dir": f"runs/phase5/fourier_fixed_seed_{seed}",
        }, base))
    return exps


# -----------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------

def _is_done(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "summary.json"))


def _run_one(cfg_dict: dict, resume: bool, dry_run: bool) -> dict:
    cfg = Config.from_dict(cfg_dict)
    run_dir = cfg.train.run_dir
    tag = run_dir

    if resume and _is_done(run_dir):
        with open(os.path.join(run_dir, "summary.json")) as f:
            s = json.load(f)
        print(f"  [skipped — already done]  grok={s.get('grokking_step')}")
        return s

    if dry_run:
        print(f"  [dry-run] would train {cfg.train.num_steps} steps -> {run_dir}")
        return {}

    t0 = time.time()
    try:
        s = train(cfg, progress=False)
    except Exception as exc:
        s = {"error": str(exc)}
        print(f"  [FAILED: {exc}]", flush=True)
        return s

    elapsed = time.time() - t0
    try:
        plot_run(run_dir)
    except Exception:
        pass  # plots are nice-to-have

    mem  = s.get("memorization_step")
    grok = s.get("grokking_step")
    print(f"  done in {elapsed/60:.1f} min  "
          f"memorize={mem}  grok={grok}  "
          f"train_acc={s.get('final_train_acc', 0):.3f}  "
          f"test_acc={s.get('final_test_acc', 0):.3f}",
          flush=True)
    return s


def run_phase(name: str, experiments: list[dict], resume: bool, dry_run: bool) -> list[dict]:
    results = []
    n = len(experiments)
    for i, cfg_dict in enumerate(experiments):
        run_dir = cfg_dict.get("train", {}).get("run_dir", "?")
        print(f"\n[{name}] run {i+1}/{n}  -> {run_dir}", flush=True)
        s = _run_one(cfg_dict, resume=resume, dry_run=dry_run)
        s["_phase"] = name
        s["_run_dir"] = run_dir
        results.append(s)
        if i < n - 1 and not dry_run:
            _sleep(RUN_BREAK_S, "CPU cooling between runs")
    return results


def _sleep(seconds: int, reason: str = ""):
    label = f" ({reason})" if reason else ""
    print(f"\n  ⏸  sleeping {seconds}s{label} ...", flush=True)
    time.sleep(seconds)


def save_results(all_results: list[dict]):
    os.makedirs("runs", exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[saved results to {RESULTS_PATH}]")


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=0,
                    help="Run only this phase (0 = all)")
    ap.add_argument("--resume", action="store_true",
                    help="Skip runs whose summary.json already exists")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print experiments without running them")
    args = ap.parse_args()

    base = _load_yaml_with_base("configs/baseline.yaml")

    phases = {
        1: ("Phase 1 — Baseline",          phase1_experiments(base)),
        2: ("Phase 2 — Init sweep",         phase2_experiments(base)),
        3: ("Phase 3 — Langevin bursts",    phase3_experiments(base)),
        4: ("Phase 4 — Spectral reg",       phase4_experiments(base)),
        5: ("Phase 5 — Geometry / Fourier", phase5_experiments(base)),
    }

    run_phases = [args.phase] if args.phase else list(phases.keys())

    # estimate
    total_runs = sum(len(phases[p][1]) for p in run_phases)
    print(f"\n{'='*60}")
    print(f"  Grokking Experiment Suite")
    print(f"  Phases: {run_phases}   Total runs: {total_runs}")
    print(f"  Breaks: {RUN_BREAK_S}s/run, {PHASE_BREAK_S}s/phase")
    min_lb = (total_runs * 25 + (total_runs - 1) * RUN_BREAK_S // 60 +
              (len(run_phases) - 1) * PHASE_BREAK_S // 60)
    print(f"  Estimated wall time: {min_lb//60}h {min_lb%60}m (lower bound on CPU)")
    print(f"{'='*60}\n")

    all_results: list[dict] = []
    start_time = time.time()

    for phase_idx, (phase_name, experiments) in [
            (p, phases[p]) for p in run_phases]:
        print(f"\n{'='*60}")
        print(f"  {phase_name}  ({len(experiments)} runs)")
        print(f"{'='*60}")
        results = run_phase(phase_name, experiments,
                            resume=args.resume, dry_run=args.dry_run)
        all_results.extend(results)
        if not args.dry_run:
            save_results(all_results)
        # phase break (except after last phase)
        if phase_idx != run_phases[-1] and not args.dry_run:
            _sleep(PHASE_BREAK_S, "Phase break — CPU cool-down")

    total_elapsed = (time.time() - start_time) / 60
    print(f"\n{'='*60}")
    print(f"  All experiments complete.  Wall time: {total_elapsed:.1f} min")
    print(f"  Results saved to: {RESULTS_PATH}")
    print(f"{'='*60}")

    if not args.dry_run:
        print("\n[generating tech report ...]")
        try:
            import report as rpt
            rpt.write_report(RESULTS_PATH, "tech_report.md")
            print("  tech_report.md written.")
        except Exception as exc:
            print(f"  [report generation failed: {exc}]")


if __name__ == "__main__":
    main()
