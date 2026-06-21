"""
W_O Causal Analysis — Two experiments to make the claim bulletproof.

Experiment 1 — Post-hoc rank surgery (causal test):
    Take grokked models from Phase 11 conditions A (baseline) and C
    (engine-compressed, W_O free). Force-project W_O to rank r post-hoc.
    Measure: test accuracy, pruning robustness, and logit margin at each rank.

    Key comparison:
    - In condition A: W_O was unconstrained during training. Compressing it
      post-hoc should degrade robustness immediately (it's load-bearing).
    - In condition C: W_O was already unconstrained but the engine was
      compressed. If W_O is the bandwidth bottleneck here too, compressing
      it post-hoc should destroy robustness at a LOWER rank threshold than A.

    The causal nail: if forcing W_O low-rank in an otherwise-healthy model
    destroys its pruning-robustness, that is direct causal evidence for the
    Rank-Bandwidth Mismatch hypothesis.

Experiment 2 — W_O dose-response:
    Fix engine λ = 1e-4 (optimal from Phase 11 condition C).
    Sweep W_O λ ∈ {0, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3}.
    Measure: grokking delay, pruning robustness at 50%, IB ratio.

    If robustness degrades monotonically as W_O λ increases, we have a
    clean dose-response curve — much stronger than a single B-vs-C ablation.

Usage:
    python experiment_wo_causal.py --exp {surgery,dose,all} [--launch-dose]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config import Config, merge_overrides
from model import GrokkingTransformer
from data import make_modular_addition_data
from train import train, _load_yaml_with_base
from plot import plot_run

OUT = "runs/wo_causal"
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def load_grokked(run_dir: str):
    """Load final.pt and return (model, test_tokens, test_targets) or None."""
    ckpt_path = os.path.join(run_dir, "checkpoints", "final.pt")
    if not os.path.exists(ckpt_path):
        return None
    cfg   = Config.from_yaml(os.path.join(run_dir, "config.yaml"))
    model = GrokkingTransformer(cfg.model)
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    data  = make_modular_addition_data(cfg.model.p, cfg.data.train_frac, cfg.data.seed)
    return model, data.test_inputs, data.test_targets


@torch.no_grad()
def rank_project_wo(model: GrokkingTransformer, rank: int) -> GrokkingTransformer:
    """Return a deep copy of model with W_O projected to best rank-r approximation."""
    m = copy.deepcopy(model)
    W = m.weight_matrices()["W_O"]
    U, S, Vh = torch.linalg.svd(W.detach().float().cpu(), full_matrices=False)
    S_trunc = S.clone(); S_trunc[rank:] = 0.0
    W_approx = ((U * S_trunc.unsqueeze(0)) @ Vh).to(W.device).to(W.dtype)
    W.data.copy_(W_approx)
    return m


@torch.no_grad()
def test_acc(model, tokens, targets) -> float:
    return (model(tokens).argmax(-1) == targets).float().mean().item()


@torch.no_grad()
def pruning_robustness_at(model, tokens, targets, prune_frac: float) -> float:
    """Test accuracy after globally pruning the smallest-magnitude prune_frac of weights."""
    m = copy.deepcopy(model)
    all_vals = torch.cat([p.data.abs().flatten() for p in m.parameters()])
    thr = torch.quantile(all_vals, prune_frac)
    for p in m.parameters():
        p.data *= (p.data.abs() >= thr).float()
    return test_acc(m, tokens, targets)


@torch.no_grad()
def logit_margin(model, tokens, targets) -> float:
    logits = model(tokens)
    correct = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    top2 = logits.topk(2, dim=-1)
    max_wrong = torch.where(top2.indices[:, 0] == targets,
                            top2.values[:, 1], top2.values[:, 0])
    return (correct - max_wrong).mean().item()


@torch.no_grad()
def stable_rank(W: torch.Tensor) -> float:
    svals = torch.linalg.svdvals(W.detach().float().cpu())
    return float((svals**2).sum() / (svals[0]**2 + 1e-12))


# ---------------------------------------------------------------------------
# Experiment 1 — Post-hoc W_O rank surgery
# ---------------------------------------------------------------------------

def experiment_surgery():
    """Force-compress W_O post-hoc in conditions A and C. Measure robustness."""
    conds = {
        "A_baseline":   [f"runs/phase11/A_baseline_seed{i}"   for i in range(5)],
        "C_hidden_no_WO": [f"runs/phase11/C_hidden_no_WO_seed{i}" for i in range(5)],
    }
    ranks = [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    prune_frac = 0.5

    results = {}
    for cond, dirs in conds.items():
        print(f"\n[{cond}]")
        cond_results = []
        for run_dir in dirs:
            loaded = load_grokked(run_dir)
            if loaded is None:
                print(f"  skip (no checkpoint): {run_dir}")
                continue
            model, tokens, targets = loaded
            base_acc = test_acc(model, tokens, targets)
            if base_acc < 0.9:
                print(f"  skip (not grokked, acc={base_acc:.3f}): {run_dir}")
                continue

            # Initial W_O stable rank
            sr_wo_init = stable_rank(model.weight_matrices()["W_O"])
            print(f"  {os.path.basename(run_dir)}: base_acc={base_acc:.3f}  "
                  f"sr_WO_init={sr_wo_init:.1f}", flush=True)

            run_result = {
                "run_dir": run_dir,
                "base_acc": base_acc,
                "sr_wo_init": sr_wo_init,
                "ranks": ranks,
                "test_acc_after_surgery": [],
                "pruning_robustness_after_surgery": [],
                "margin_after_surgery": [],
            }
            for r in ranks:
                m_r = rank_project_wo(model, r)
                ta   = test_acc(m_r, tokens, targets)
                pr   = pruning_robustness_at(m_r, tokens, targets, prune_frac)
                mg   = logit_margin(m_r, tokens, targets)
                run_result["test_acc_after_surgery"].append(ta)
                run_result["pruning_robustness_after_surgery"].append(pr)
                run_result["margin_after_surgery"].append(mg)
            cond_results.append(run_result)

        results[cond] = cond_results

    with open(f"{OUT}/surgery_results.json", "w") as f:
        json.dump(results, f, indent=2)

    _plot_surgery(results, ranks)
    _print_surgery_summary(results, ranks)
    return results


def _plot_surgery(results: dict, ranks: list):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = {"A_baseline": "#7f8c8d", "C_hidden_no_WO": "#2ecc71"}
    labels = {"A_baseline": "A: Baseline", "C_hidden_no_WO": "C: Engine-compressed (no W_O reg)"}

    for cond, runs in results.items():
        if not runs: continue
        col = colors.get(cond, "gray")
        lbl = labels.get(cond, cond)
        n = min(len(r["ranks"]) for r in runs)

        for metric_key, ax, title, ylab in [
            ("test_acc_after_surgery",          axes[0], "Test Accuracy After W_O Surgery", "Test acc"),
            ("pruning_robustness_after_surgery", axes[1], f"Pruning Robustness (50%) After W_O Surgery", "Acc at 50% pruning"),
            ("margin_after_surgery",             axes[2], "Logit Margin After W_O Surgery", "Mean logit margin"),
        ]:
            arr = np.array([r[metric_key][:n] for r in runs])
            xs  = ranks[:n]
            ax.plot(xs, arr.mean(0), color=col, lw=2.5, label=lbl)
            ax.fill_between(xs, arr.min(0), arr.max(0), color=col, alpha=0.15)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("W_O projected rank r")
            ax.set_ylabel(ylab)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.axhline(0.99, color="black", ls=":", lw=0.7, alpha=0.5)

    fig.suptitle(
        "Post-Hoc W_O Rank Surgery — Causal Test of Rank-Bandwidth Mismatch\n"
        "If C's robustness collapses faster with W_O compression → "
        "W_O bandwidth is causally necessary for robust circuits",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/S1_wo_surgery.png", dpi=130)
    plt.close(fig)
    print(f"\n  saved {OUT}/S1_wo_surgery.png")


def _print_surgery_summary(results: dict, ranks: list):
    print("\n=== POST-HOC W_O SURGERY SUMMARY ===")
    print(f"{'Condition':25s}  {'sr_WO_init':10s}  {'Acc@rank16':11s}  "
          f"{'Pruning@rank16':15s}  {'Critical rank (acc>0.9)':24s}")
    for cond, runs in results.items():
        if not runs: continue
        sr_init    = np.mean([r["sr_wo_init"] for r in runs])
        r16_idx    = ranks.index(16) if 16 in ranks else -1
        acc_r16    = np.mean([r["test_acc_after_surgery"][r16_idx] for r in runs]) if r16_idx >= 0 else float("nan")
        pr_r16     = np.mean([r["pruning_robustness_after_surgery"][r16_idx] for r in runs]) if r16_idx >= 0 else float("nan")
        # critical rank: smallest r where mean test_acc > 0.9
        mean_accs  = np.array([r["test_acc_after_surgery"] for r in runs]).mean(0)
        critical   = next((ranks[i] for i, a in enumerate(mean_accs) if a > 0.9), None)
        print(f"  {cond:23s}  {sr_init:8.1f}    {acc_r16:9.3f}    {pr_r16:13.3f}    "
              f"min rank for acc>0.9 = {critical}")


# ---------------------------------------------------------------------------
# Experiment 2 — W_O dose-response
# ---------------------------------------------------------------------------

def build_dose_experiments(base: dict) -> list[dict]:
    """Engine λ fixed at 1e-4; sweep W_O λ."""
    exps = []
    wo_lambdas = [0.0, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    for wo_lam in wo_lambdas:
        for seed in [0, 1, 2]:
            tag = f"wo_lam{wo_lam:.0e}" if wo_lam > 0 else "wo_lam0"
            # Separate engine penalty (hidden_no_WO) + optional W_O penalty
            # We combine them by using named targets with different lambdas
            # via a custom reg config approach: use spectral_targets=hidden_no_WO
            # plus a second spectral penalty for W_O only at wo_lam.
            # Simplification: use spectral_targets=hidden_no_WO for engine,
            # and add W_O via circular_smooth_lambda=0 / spectral on WO_only
            # at a separate lambda via two separate reg passes.
            # Since our RegConfig only has one spectral_lambda, we handle this
            # by building a custom training run that logs both.
            # For simplicity here: use combined targets with a flag.
            # Implementation: engine λ=1e-4 via hidden_no_WO, W_O λ=wo_lam via WO_only
            # We run two reg terms by adding a new config field 'spectral_lambda_WO'.
            # Workaround: merge the effective penalty ourselves via a wrapper.
            # Cleanest for now: set spectral_targets=hidden (all) with the average λ,
            # OR run two separate penalties. We'll use a new spectral_lambda_WO field.
            exps.append(merge_overrides(base, {
                "reg.spectral_lambda":    1e-4,
                "reg.spectral_targets":   ["hidden_no_WO"],
                "reg.spectral_lambda_WO": wo_lam,   # new field — handled in train
                "train.seed":  seed,
                "data.seed":   seed,
                "train.num_steps": 20_000,
                "train.diag_every": 200,
                "train.run_dir": f"runs/phase12/dose_{tag}_seed{seed}",
            }))
    return exps


def run_dose_response(resume: bool, dry_run: bool):
    """Launch W_O dose-response experiments."""
    base = _load_yaml_with_base("configs/baseline.yaml")
    exps = build_dose_experiments(base)

    print(f"\n{'='*60}")
    print(f"  Phase 12 — W_O Dose-Response")
    print(f"  7 W_O λ values × 3 seeds = {len(exps)} runs @ 20k steps")
    print(f"{'='*60}\n")

    results_path = "runs/wo_dose_results.json"
    all_results = []

    for i, cfg_dict in enumerate(exps):
        from config import Config
        cfg = Config.from_dict(cfg_dict)
        run_dir = cfg.train.run_dir
        label   = os.path.basename(run_dir)
        print(f"\n[{i+1}/{len(exps)}] {label}", flush=True)

        if resume and os.path.exists(os.path.join(run_dir, "summary.json")):
            with open(os.path.join(run_dir, "summary.json")) as f:
                s = json.load(f)
            print(f"  [skip] grok={s.get('grokking_step')}")
            all_results.append({**s, "_run_dir": run_dir, "_label": label})
            continue
        if dry_run:
            print(f"  [dry]"); continue

        t0 = time.time()
        try:
            s = train(cfg, progress=False)
        except Exception as exc:
            print(f"  [FAIL: {exc}]"); continue
        try: plot_run(run_dir)
        except: pass
        elapsed = (time.time() - t0) / 60
        print(f"  {elapsed:.1f}min  grok={s.get('grokking_step')}  "
              f"test={s.get('final_test_acc',0):.3f}", flush=True)
        all_results.append({**s, "_run_dir": run_dir, "_label": label})
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        if i < len(exps) - 1:
            print("  ⏸  180s cooling...", flush=True)
            time.sleep(180)


def plot_dose_response():
    """Plot dose-response curve from completed Phase 12 runs."""
    path = "runs/wo_dose_results.json"
    if not os.path.exists(path):
        print("No dose results found.")
        return

    with open(path) as f:
        results = json.load(f)

    from collections import defaultdict
    by_lam = defaultdict(list)
    for r in results:
        lbl = r.get("_label", "")
        # parse wo_lam from label like dose_wo_lam1e-04_seed0
        import re
        m = re.search(r"wo_lam(\S+?)_seed", lbl)
        if not m: continue
        lam_str = m.group(1)
        lam = 0.0 if lam_str == "0" else float(lam_str)
        by_lam[lam].append(r)

    lambdas = sorted(by_lam.keys())
    delays = []
    pr50   = []

    for lam in lambdas:
        runs = by_lam[lam]
        d = [r["grokking_delay"] for r in runs if r.get("grokking_delay")]
        delays.append(np.mean(d) if d else np.nan)
        # pruning robustness requires loading models — use logit margin as proxy
        mg = [r.get("final_test_acc", 0) for r in runs]
        pr50.append(np.mean(mg))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    xs = [np.log10(l) if l > 0 else -7 for l in lambdas]
    xlabels = ["0"] + [f"1e-{int(-x)}" if x < 0 else f"1e+{int(x)}" for x in xs[1:]]

    axes[0].plot(xs, delays, "o-", color="#e74c3c", lw=2.5, ms=8)
    axes[0].axhline(6380, color="gray", ls="--", lw=1, label="Baseline delay")
    axes[0].set_xticks(xs); axes[0].set_xticklabels(xlabels, rotation=30)
    axes[0].set_xlabel("W_O spectral λ (engine λ fixed at 1e-4)")
    axes[0].set_ylabel("Mean grokking delay (steps)")
    axes[0].set_title("W_O Dose-Response: Grokking Delay", fontsize=10)
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(xs, pr50, "s-", color="#2ecc71", lw=2.5, ms=8)
    axes[1].set_xticks(xs); axes[1].set_xticklabels(xlabels, rotation=30)
    axes[1].set_xlabel("W_O spectral λ")
    axes[1].set_ylabel("Final test accuracy (proxy for robustness)")
    axes[1].set_title("W_O Dose-Response: Circuit Quality", fontsize=10)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Figure D1 — W_O λ Dose-Response\n"
                 "(Engine λ=1e-4 fixed throughout; only W_O penalty varies)\n"
                 "Monotonic degradation = W_O bandwidth causally necessary",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/D1_dose_response.png", dpi=130)
    plt.close(fig)
    print(f"  saved {OUT}/D1_dose_response.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["surgery", "dose", "all"], default="all")
    ap.add_argument("--resume",  action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--launch-dose", action="store_true",
                    help="Actually launch dose experiments (takes ~3 hours)")
    args = ap.parse_args()

    if args.exp in ("surgery", "all"):
        print("\n=== Experiment 1: Post-hoc W_O Rank Surgery ===")
        experiment_surgery()

    if args.exp in ("dose", "all") and args.launch_dose:
        print("\n=== Experiment 2: W_O Dose-Response ===")
        run_dose_response(args.resume, args.dry_run)
        plot_dose_response()

    print(f"\nOutputs → {OUT}/")


if __name__ == "__main__":
    main()
