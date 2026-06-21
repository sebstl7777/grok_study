"""
Rank Surgery Experiment — Post-hoc W_O Rank Sensitivity Analysis

For each grokked model from Phase 11 (or Phase 1/4), perform SVD-based
rank surgery: project each weight matrix to rank r and measure the resulting
test accuracy drop. The matrix most sensitive to rank reduction is the
bandwidth bottleneck of the circuit.

Hypothesis (Rank-Bandwidth Mismatch):
    W_O should be the most rank-sensitive matrix in the baseline and in the
    "engine-compressed" condition (C: hidden_no_WO). In the fully-compressed
    condition (B: hidden), W_O's sensitivity should be LOWER (because it
    was already forced low-rank during training and the circuit adapted).

Additionally:
    - Plot W_O stable rank over training time for each condition
    - Compute the "rank profile" of each grokked circuit
    - Compute the "information bandwidth" metric:
        IB(W_O) = stable_rank(W_O) / max(stable_rank(W_Q), stable_rank(W_K),
                                          stable_rank(W_V))
      This quantifies the megaphone-to-engine rank ratio.

Usage:
    python experiment_rank_surgery.py [--source {phase11,phase1,phase4,all}]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from model import GrokkingTransformer
from data import make_modular_addition_data

OUT = "runs/rank_surgery"
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------------------
# Core surgery function
# ---------------------------------------------------------------------------

@torch.no_grad()
def rank_project(W: torch.Tensor, r: int) -> torch.Tensor:
    """Return best rank-r approximation of W via truncated SVD."""
    U, S, Vh = torch.linalg.svd(W.float().cpu(), full_matrices=False)
    S_trunc = S.clone()
    S_trunc[r:] = 0.0
    return (U * S_trunc.unsqueeze(0)) @ Vh


@torch.no_grad()
def surgery_accuracy(model: GrokkingTransformer, mat_name: str, rank: int,
                     tokens: torch.Tensor, targets: torch.Tensor) -> float:
    """Swap one matrix with its rank-r approximation; return test accuracy."""
    m = copy.deepcopy(model)
    mats = m.weight_matrices()
    if mat_name not in mats:
        return float("nan")
    W = mats[mat_name]
    W_approx = rank_project(W, rank).to(W.device).to(W.dtype)
    W.data.copy_(W_approx)
    logits = m(tokens)
    return (logits.argmax(-1) == targets).float().mean().item()


def load_run(run_dir: str) -> tuple | None:
    ckpt_path = os.path.join(run_dir, "checkpoints", "final.pt")
    cfg_path  = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(ckpt_path):
        return None
    cfg   = Config.from_yaml(cfg_path)
    model = GrokkingTransformer(cfg.model)
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    data  = make_modular_addition_data(cfg.model.p, cfg.data.train_frac, cfg.data.seed)
    return model, cfg, data.test_inputs, data.test_targets


# ---------------------------------------------------------------------------
# Metric: Information Bandwidth Ratio
# ---------------------------------------------------------------------------

@torch.no_grad()
def information_bandwidth_ratio(model: GrokkingTransformer) -> dict:
    """Stable rank of W_O relative to the engine matrices."""
    mats = model.weight_matrices()
    def sr(name):
        W = mats.get(name)
        if W is None:
            return float("nan")
        M = W.detach().float().cpu()
        svals = torch.linalg.svdvals(M)
        fro2  = (svals ** 2).sum().item()
        return fro2 / (svals[0].item() ** 2 + 1e-12)

    sr_WO  = sr("W_O")
    sr_qkv = max(sr("W_Q"), sr("W_K"), sr("W_V"))
    sr_mlp = max(sr("W_in"), sr("W_out"))
    return {
        "sr_WO":   sr_WO,
        "sr_QKV":  sr_qkv,
        "sr_MLP":  sr_mlp,
        "IB_attn": sr_WO / (sr_qkv + 1e-8),   # megaphone / engine ratio (attention)
        "IB_all":  sr_WO / (max(sr_qkv, sr_mlp) + 1e-8),
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyse_run(run_dir: str, label: str) -> dict:
    result = load_run(run_dir)
    if result is None:
        print(f"  [skip — no final.pt] {run_dir}")
        return {}
    model, cfg, tokens, targets = result

    base_acc = (model(tokens).argmax(-1) == targets).float().mean().item()
    if base_acc < 0.5:
        print(f"  [skip — not grokked, acc={base_acc:.3f}] {label}")
        return {"base_acc": base_acc, "label": label, "grokked": False}

    print(f"  {label}: base_acc={base_acc:.4f}", flush=True)

    max_rank = min(model.cfg.d_model, model.cfg.d_head * model.cfg.n_heads)
    ranks = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    ranks = [r for r in ranks if r <= max_rank]

    TARGET_MATS = ["W_Q", "W_K", "W_V", "W_O", "W_in", "W_out"]
    surgery: dict[str, list[float]] = {}
    for mat in TARGET_MATS:
        accs = [surgery_accuracy(model, mat, r, tokens, targets) for r in ranks]
        surgery[mat] = accs

    ibr = information_bandwidth_ratio(model)

    return {
        "label":      label,
        "run_dir":    run_dir,
        "base_acc":   base_acc,
        "ranks":      ranks,
        "surgery":    surgery,
        "ibr":        ibr,
        "grokked":    True,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

COND_COLORS = {
    "A_baseline":    "#7f8c8d",
    "B_hidden":      "#e74c3c",
    "C_hidden_no_WO":"#2ecc71",
    "D_WO_only":     "#3498db",
    "phase1":        "#7f8c8d",
    "phase4":        "#e74c3c",
}


def fig_rank_sensitivity_by_matrix(all_results: dict[str, list[dict]]):
    """One subplot per weight matrix; curves for each condition."""
    mats = ["W_Q", "W_K", "W_V", "W_O", "W_in", "W_out"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=False)
    axes = axes.flatten()

    for ax, mat in zip(axes, mats):
        for cond, results in all_results.items():
            grokked = [r for r in results if r.get("grokked")]
            if not grokked:
                continue
            col = COND_COLORS.get(cond, "gray")
            all_ranks  = grokked[0]["ranks"]
            all_accs   = np.array([r["surgery"][mat] for r in grokked
                                   if mat in r.get("surgery", {})])
            if len(all_accs) == 0:
                continue
            mean = all_accs.mean(0)
            lo, hi = all_accs.min(0), all_accs.max(0)
            ax.plot(all_ranks, mean, color=col, lw=2, label=cond)
            ax.fill_between(all_ranks, lo, hi, color=col, alpha=0.12)

        ax.set_title(f"Rank surgery on {mat}", fontsize=10)
        ax.set_xlabel("Rank r")
        ax.set_ylabel("Test acc after surgery")
        ax.axhline(0.99, color="black", ls=":", lw=0.8, alpha=0.5)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle(
        "Figure RS1 — Rank Surgery: Which Matrix is the Bandwidth Bottleneck?\n"
        "W_O should be most sensitive in Baseline and C (hidden_no_WO);\n"
        "least sensitive in B (hidden — W_O already low-rank from training)",
        fontsize=11)
    fig.tight_layout()
    path = f"{OUT}/RS1_rank_surgery_by_matrix.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  saved {path}")


def fig_wo_vs_qkv_rank(all_results: dict[str, list[dict]]):
    """Scatter: W_O stable rank vs QKV stable rank. The mismatch is the story."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for cond, results in all_results.items():
        grokked = [r for r in results if r.get("grokked")]
        if not grokked:
            continue
        col = COND_COLORS.get(cond, "gray")
        xs = [r["ibr"]["sr_QKV"] for r in grokked]
        ys = [r["ibr"]["sr_WO"] for r in grokked]
        ax.scatter(xs, ys, color=col, label=cond, s=80, zorder=3)
        # annotate IB ratio
        for x, y, r in zip(xs, ys, grokked):
            ax.annotate(f"IB={r['ibr']['IB_attn']:.1f}",
                        (x, y), textcoords="offset points",
                        xytext=(5, 3), fontsize=6, color=col)

    # Diagonal = equal rank
    lim = ax.get_xlim()
    ax.plot(lim, lim, "k--", lw=0.8, alpha=0.4, label="W_O rank = QKV rank")
    ax.fill_between(lim, lim, [ax.get_ylim()[1]] * 2, color="green",
                    alpha=0.04, label="Megaphone > Engine (predicted optimal)")

    ax.set_xlabel("QKV stable rank (engine)")
    ax.set_ylabel("W_O stable rank (megaphone)")
    ax.set_title(
        "Figure RS2 — Information Bandwidth Mismatch\n"
        "Points above diagonal: W_O broader than engine (Rank-Bandwidth Mismatch)\n"
        "IB = W_O stable rank / QKV stable rank", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = f"{OUT}/RS2_rank_bandwidth_mismatch.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  saved {path}")


def fig_ib_vs_robustness(all_results: dict[str, list[dict]]):
    """Key figure: Information Bandwidth Ratio vs pruning robustness."""
    from experiment_circuit_quality import pruning_robustness
    fig, ax = plt.subplots(figsize=(8, 6))

    for cond, results in all_results.items():
        col = COND_COLORS.get(cond, "gray")
        for r in results:
            if not r.get("grokked"):
                continue
            result_again = load_run(r["run_dir"])
            if result_again is None:
                continue
            model, cfg, tokens, targets = result_again
            prune_fracs = np.linspace(0, 0.99, 30)
            accs = pruning_robustness(model, tokens, targets, prune_fracs)
            # pruning retention at 60%
            idx = np.searchsorted(prune_fracs, 0.6)
            pr60 = accs[idx]
            ib = r["ibr"]["IB_attn"]
            ax.scatter(ib, pr60, color=col, s=80, zorder=3, label=cond)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), fontsize=9)
    ax.set_xlabel("Information Bandwidth Ratio (W_O rank / QKV rank)")
    ax.set_ylabel("Test accuracy at 60% weight pruning")
    ax.set_title(
        "Figure RS3 — IB Ratio Predicts Pruning Robustness\n"
        "Core claim: higher W_O rank → more robust circuit", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = f"{OUT}/RS3_IB_vs_robustness.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  saved {path}")


def print_summary(all_results: dict[str, list[dict]]):
    print("\n=== RANK SURGERY SUMMARY ===")
    print(f"{'Condition':25s}  {'sr(W_O)':9s}  {'sr(QKV)':9s}  "
          f"{'IB ratio':9s}  {'Bottleneck matrix':20s}")
    for cond, results in sorted(all_results.items()):
        grokked = [r for r in results if r.get("grokked")]
        if not grokked:
            print(f"  {cond:23s}  no grokked runs")
            continue
        sr_wo  = np.mean([r["ibr"]["sr_WO"] for r in grokked])
        sr_qkv = np.mean([r["ibr"]["sr_QKV"] for r in grokked])
        ib     = np.mean([r["ibr"]["IB_attn"] for r in grokked])

        # Bottleneck = matrix with steepest accuracy drop at low rank
        bottleneck = "?"
        min_acc_at_low_r = {}
        for mat in ["W_Q", "W_K", "W_V", "W_O", "W_in", "W_out"]:
            accs_at_8 = [r["surgery"].get(mat, [1]*10)[3]  # rank=8 is index 3
                         for r in grokked if "surgery" in r]
            if accs_at_8:
                min_acc_at_low_r[mat] = np.mean(accs_at_8)
        if min_acc_at_low_r:
            bottleneck = min(min_acc_at_low_r, key=min_acc_at_low_r.get)

        print(f"  {cond:23s}  {sr_wo:7.1f}    {sr_qkv:7.1f}    "
              f"{ib:7.2f}    {bottleneck}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["phase11", "phase1", "phase4", "all"],
                    default="all")
    args = ap.parse_args()

    # Collect run directories by condition
    run_dirs_by_cond: dict[str, list[str]] = defaultdict(list)

    if args.source in ("phase11", "all"):
        for cond in ["A_baseline", "B_hidden", "C_hidden_no_WO", "D_WO_only"]:
            for seed in range(5):
                d = f"runs/phase11/{cond}_seed{seed}"
                if os.path.isdir(d):
                    run_dirs_by_cond[cond].append(d)

    if args.source in ("phase1", "all"):
        for seed in range(5):
            d = f"runs/phase1/seed_{seed}"
            if os.path.isdir(d):
                run_dirs_by_cond["phase1_baseline"].append(d)

    if args.source in ("phase4", "all"):
        for seed in range(2):
            d = f"runs/phase4/lam1e-04_seed_{seed}"
            if os.path.isdir(d):
                run_dirs_by_cond["phase4_spectral"].append(d)

    print(f"\n=== Rank Surgery Analysis ===")
    all_results: dict[str, list[dict]] = {}

    for cond, dirs in run_dirs_by_cond.items():
        print(f"\n[{cond}]")
        results = []
        for d in dirs:
            r = analyse_run(d, os.path.basename(d))
            if r:
                r["_condition"] = cond
                results.append(r)
        all_results[cond] = results

    with open(f"{OUT}/rank_surgery_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print_summary(all_results)
    fig_rank_sensitivity_by_matrix(all_results)
    fig_wo_vs_qkv_rank(all_results)

    try:
        fig_ib_vs_robustness(all_results)
    except Exception as exc:
        print(f"  [RS3 skipped: {exc}]")

    print(f"\nAll outputs saved to {OUT}/")


if __name__ == "__main__":
    main()
