"""
Experiment C — The Layer-Wise Collapse Wave

Question: In a standard model undergoing grokking, does each weight matrix
collapse sequentially (a "wave" from some matrices to others)? Does spectral
regularisation, applied to all hidden matrices simultaneously, force simultaneous
rank-collapse, and does this explain the ~40% time savings?

Method:
  Part 1 (single-layer, existing data):
    Read stable_rank per matrix from Phase 1 (baseline) and Phase 4 (spectral)
    metrics.csv files. Plot normalised stable_rank over time for each matrix
    (W_Q, W_K, W_V, W_O, W_in, W_out, embedding, unembedding).
    Collapse "time" is defined as first step where stable_rank drops below
    50% of its initial value.

  Part 2 (two-layer model, new experiments):
    Train a 2-layer transformer (n_layers=2) under:
      - Baseline
      - Spectral λ=1e-4 on all hidden matrices
    Log singular value entropy per-layer-per-matrix at every diag step.
    Singular value entropy H(W) = -Σ p_i log(p_i), p_i = σ_i²/Σσ_j².

  Part 3 (analysis):
    Plot per-matrix collapse time for baseline vs spectral.
    Compute "synchrony index" = std(collapse_times) / mean(collapse_times).
    Lower synchrony index → more simultaneous collapse.

Run after Phases 1 and 4 to get Part 1 immediately.
Part 2 requires launching new training runs.

Usage:
    python experiment_layerwave.py [--part {1,2,all}]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

OUT = "runs/layerwave"
os.makedirs(OUT, exist_ok=True)

MATRIX_NAMES = [
    "embedding", "unembedding",
    "W_Q", "W_K", "W_V", "W_O",
    "W_in", "W_out",
]


# -----------------------------------------------------------------------
# Part 1 — Analyse stable_rank from existing CSVs
# -----------------------------------------------------------------------

def load_metrics(run_dir: str) -> dict | None:
    """Load metrics.csv as dict of column_name -> np.array."""
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return None
    cols = {k: [] for k in rows[0].keys()}
    for row in rows:
        for k, v in row.items():
            try:
                cols[k].append(float(v))
            except (ValueError, TypeError):
                cols[k].append(float("nan"))
    return {k: np.array(v) for k, v in cols.items()}


def collapse_step(steps: np.ndarray, sr: np.ndarray, threshold_frac: float = 0.5) -> float | None:
    """First step where stable_rank < threshold_frac * initial stable_rank."""
    init = sr[0] if len(sr) > 0 else np.nan
    if np.isnan(init) or init == 0:
        return None
    mask = sr < threshold_frac * init
    return float(steps[mask][0]) if mask.any() else None


def analyse_single_layer(run_dirs_by_cond: dict[str, list[str]]) -> dict:
    """Part 1: extract per-matrix collapse times from metrics.csv."""
    results = {}
    for cond, dirs in run_dirs_by_cond.items():
        results[cond] = []
        for run_dir in dirs:
            df = load_metrics(run_dir)
            if df is None:
                continue
            steps = df["step"]   # already np.array from load_metrics
            entry = {"run_dir": run_dir, "steps": steps.tolist()}
            for mat in MATRIX_NAMES:
                col = f"stable_rank/{mat}"
                if col not in df:
                    continue
                sr = df[col]
                entry[f"stable_rank_{mat}"] = sr.tolist()
                cs = collapse_step(steps, sr)
                entry[f"collapse_step_{mat}"] = cs
            results[cond].append(entry)
    return results


def fig_stable_rank_trajectories(results: dict, grokking_steps: dict):
    """Plot normalised stable_rank per matrix for each condition."""
    ncols = len(results)
    fig, axes = plt.subplots(2, ncols, figsize=(7 * ncols, 10), sharex=False)
    if ncols == 1:
        axes = axes.reshape(2, 1)

    mat_colors = {
        "embedding":   "#9b59b6", "unembedding": "#8e44ad",
        "W_Q":         "#e74c3c", "W_K":         "#c0392b",
        "W_V":         "#e67e22", "W_O":         "#d35400",
        "W_in":        "#27ae60", "W_out":        "#1e8449",
    }
    attention_mats = {"W_Q", "W_K", "W_V", "W_O"}
    mlp_mats       = {"W_in", "W_out"}
    embed_mats     = {"embedding", "unembedding"}

    for col_idx, (cond, runs) in enumerate(results.items()):
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        for group_mats, ax in [
            (attention_mats | mlp_mats, ax_top),
            (embed_mats,                ax_bot),
        ]:
            for run in runs:
                steps = np.array(run["steps"])
                for m in group_mats:
                    key = f"stable_rank_{m}"
                    if key not in run:
                        continue
                    sr = np.array(run[key])
                    norm_sr = sr / max(sr[0], 1e-8)
                    ax.plot(steps, norm_sr, color=mat_colors[m],
                            linewidth=1.4, alpha=0.6, label=m)

        for ax in [ax_top, ax_bot]:
            gstep = grokking_steps.get(cond)
            if gstep:
                ax.axvline(gstep, color="black", ls="--", lw=1.2, label="grok step")
            ax.axhline(0.5, color="gray", ls=":", lw=0.8, alpha=0.6)
            ax.set_xlabel("Step"); ax.set_ylabel("Normalised stable rank")
            ax.grid(True, alpha=0.3)
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), fontsize=7, loc="upper right")

        ax_top.set_title(f"{cond}\n(Attention + MLP)", fontsize=10)
        ax_bot.set_title(f"{cond}\n(Embeddings)", fontsize=10)

    fig.suptitle("Figure L1 — Normalised Stable Rank per Matrix Over Training\n"
                 "Does spectral reg force simultaneous collapse? (all matrices cross 0.5 together)",
                 fontsize=11)
    fig.tight_layout()
    path = f"{OUT}/L1_stable_rank_wave.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  saved {path}")


def fig_collapse_timing(results: dict):
    """Bar chart of collapse steps per matrix, grouped by condition."""
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(MATRIX_NAMES))
    n_conds = len(results)
    width = 0.7 / n_conds
    colors = ["#7f8c8d", "#e74c3c", "#2980b9", "#27ae60"]

    for ci, (cond, runs) in enumerate(results.items()):
        collapses = []
        for mat in MATRIX_NAMES:
            key = f"collapse_step_{mat}"
            vals = [r[key] for r in runs if r.get(key) is not None]
            collapses.append(np.mean(vals) if vals else np.nan)
        collapses = np.array(collapses, dtype=float)
        offsets = x + (ci - n_conds / 2) * width + width / 2
        bars = ax.bar(offsets, collapses, width=width * 0.9,
                      color=colors[ci % len(colors)], alpha=0.8, label=cond)

    ax.set_xticks(x); ax.set_xticklabels(MATRIX_NAMES, rotation=20)
    ax.set_ylabel("Mean collapse step (stable_rank < 50% of initial)")
    ax.set_title("Figure L2 — Per-Matrix Collapse Timing\n"
                 "Baseline: sequential? Spectral: simultaneous?", fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    path = f"{OUT}/L2_collapse_timing.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  saved {path}")


def synchrony_index(collapses: list[float | None]) -> float:
    """std(collapse_times) / mean(collapse_times). Lower = more simultaneous."""
    vals = [c for c in collapses if c is not None]
    if len(vals) < 2:
        return float("nan")
    m = np.mean(vals)
    return float(np.std(vals) / m) if m > 0 else float("nan")


def print_synchrony(results: dict):
    print("\n=== SYNCHRONY INDEX (lower = more simultaneous collapse) ===")
    for cond, runs in results.items():
        if not runs:
            continue
        # average collapse times across seeds
        mat_mean_collapses = []
        for mat in MATRIX_NAMES:
            key = f"collapse_step_{mat}"
            vals = [r[key] for r in runs if r.get(key) is not None]
            mat_mean_collapses.append(np.mean(vals) if vals else None)
        si = synchrony_index(mat_mean_collapses)
        print(f"  {cond:30s}: synchrony_index = {si:.3f}")
        for mat, mc in zip(MATRIX_NAMES, mat_mean_collapses):
            tag = f"{mc:.0f}" if mc is not None else "no collapse"
            print(f"    {mat:20s}: collapse @ step {tag}")


# -----------------------------------------------------------------------
# Part 2 — Launch 2-layer model experiments with SV entropy diagnostics
# -----------------------------------------------------------------------

def build_layerwave_experiments(base: dict) -> list[dict]:
    """Two-layer transformer experiments with SV entropy logging."""
    from config import merge_overrides
    exps = []
    STEPS = 30_000
    for seed in [0, 1, 2]:
        # Baseline 2-layer
        exps.append(merge_overrides(base, {
            "model.n_layers": 2,
            "train.seed": seed,
            "data.seed": seed,
            "train.num_steps": STEPS,
            "train.diag_every": 200,   # frequent logging for wave analysis
            "train.run_dir": f"runs/phase10/baseline_2L_seed{seed}",
        }))
        # Spectral λ=1e-4 on all hidden
        exps.append(merge_overrides(base, {
            "model.n_layers": 2,
            "reg.spectral_lambda": 1e-4,
            "reg.spectral_targets": ["hidden"],
            "train.seed": seed,
            "data.seed": seed,
            "train.num_steps": STEPS,
            "train.diag_every": 200,
            "train.run_dir": f"runs/phase10/spectral_2L_seed{seed}",
        }))
        # Circ-smooth λ=1e-4
        exps.append(merge_overrides(base, {
            "model.n_layers": 2,
            "reg.circular_smooth_lambda": 1e-4,
            "train.seed": seed,
            "data.seed": seed,
            "train.num_steps": STEPS,
            "train.diag_every": 200,
            "train.run_dir": f"runs/phase10/circ_2L_seed{seed}",
        }))
    return exps


def run_layerwave_experiments(base: dict, resume: bool, dry_run: bool):
    from train import train, _load_yaml_with_base
    from plot import plot_run

    exps = build_layerwave_experiments(base)
    print(f"\n{'='*60}")
    print(f"  Phase 10 — Layer-Wave (2-layer models)")
    print(f"  Total runs: {len(exps)}")
    print(f"{'='*60}")

    for i, cfg_dict in enumerate(exps):
        from config import Config
        cfg = Config.from_dict(cfg_dict)
        run_dir = cfg.train.run_dir
        print(f"\n  [{i+1}/{len(exps)}] {os.path.basename(run_dir)}", flush=True)

        if resume and os.path.exists(os.path.join(run_dir, "summary.json")):
            print("  [skipped]")
            continue
        if dry_run:
            print("  [dry-run]")
            continue

        t0 = time.time()
        try:
            s = train(cfg, progress=False)
        except Exception as exc:
            print(f"  [FAILED: {exc}]")
            continue

        try:
            plot_run(run_dir)
        except Exception:
            pass
        print(f"  {(time.time()-t0)/60:.1f}min  grok={s.get('grokking_step')}  "
              f"test={s.get('final_test_acc',0):.3f}", flush=True)

        if i < len(exps) - 1:
            print(f"  ⏸  90s cooling ...", flush=True)
            time.sleep(90)


# -----------------------------------------------------------------------
# Part 3 — SV entropy from checkpoint files
# -----------------------------------------------------------------------

def sv_entropy(W: "torch.Tensor") -> float:
    """Compute spectral entropy H = -Σ p_i log(p_i), p_i = σ_i²/Σσ_j²."""
    import torch
    sigma = torch.linalg.svdvals(W.float().cpu())
    p = sigma ** 2
    p = p / (p.sum() + 1e-12)
    p = p[p > 1e-12]
    return float(-(p * torch.log(p)).sum().item())


def compute_sv_entropy_from_checkpoints(run_dir: str) -> dict[str, dict[int, float]]:
    """Load all step_*.pt checkpoints and compute SV entropy per matrix."""
    import torch
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return {}

    # Collect checkpoint steps
    ckpts = []
    for fname in os.listdir(ckpt_dir):
        if fname.startswith("step_") and fname.endswith(".pt"):
            step = int(fname[5:-3])
            ckpts.append((step, os.path.join(ckpt_dir, fname)))
    for special in ["memorization.pt", "grokking.pt", "final.pt"]:
        path = os.path.join(ckpt_dir, special)
        if os.path.exists(path):
            step = -1 if special == "final.pt" else 0  # placeholder
            ckpts.append((special, path))

    entropy_by_mat: dict[str, list[tuple]] = {}

    for step_or_name, path in sorted(ckpts, key=lambda x: x[0] if isinstance(x[0], int) else 99999):
        ck = torch.load(path, map_location="cpu")
        state = ck.get("model", ck)
        step = ck.get("step", step_or_name)

        for key, tensor in state.items():
            if tensor.dim() < 2:
                continue
            W = tensor.view(tensor.shape[0], -1)
            h = sv_entropy(W)
            if key not in entropy_by_mat:
                entropy_by_mat[key] = []
            entropy_by_mat[key].append((step, h))

    # sort by step
    return {k: sorted(v) for k, v in entropy_by_mat.items()}


def fig_sv_entropy_from_ckpts(run_dirs_by_cond: dict[str, list[str]]):
    """Plot SV entropy per matrix from checkpoint data."""
    fig, axes = plt.subplots(1, len(run_dirs_by_cond), figsize=(8 * len(run_dirs_by_cond), 6),
                             sharey=False)
    if len(run_dirs_by_cond) == 1:
        axes = [axes]

    mat_colors = {"embedding": "#9b59b6", "unembedding": "#8e44ad",
                  "W_Q": "#e74c3c", "W_K": "#c0392b",
                  "W_V": "#e67e22", "W_O": "#d35400",
                  "W_in": "#27ae60", "W_out": "#1e8449"}

    for ax, (cond, dirs) in zip(axes, run_dirs_by_cond.items()):
        for run_dir in dirs:
            entropy_data = compute_sv_entropy_from_checkpoints(run_dir)
            for key, sv_steps in entropy_data.items():
                # Find short key
                short = next((m for m in MATRIX_NAMES if m in key), key.split(".")[-1][:15])
                steps = [s for s, _ in sv_steps if isinstance(s, int)]
                vals  = [v for s, v in sv_steps if isinstance(s, int)]
                if not steps:
                    continue
                color = next((c for k, c in mat_colors.items() if k in key), "#999999")
                ax.plot(steps, vals, color=color, linewidth=1.5, alpha=0.7, label=short)
        ax.set_xlabel("Step"); ax.set_ylabel("SV Entropy H(W)")
        ax.set_title(f"{cond}\n(lower → more rank collapse)", fontsize=10)
        ax.grid(True, alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), fontsize=7)

    fig.suptitle("Figure L3 — Singular Value Entropy per Matrix\n"
                 "Simultaneous drop → spectral reg forces coordinated rank collapse", fontsize=11)
    fig.tight_layout()
    path = f"{OUT}/L3_sv_entropy.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  saved {path}")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["1", "2", "3", "all"], default="all")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_dirs_by_cond = {
        "Baseline":           [f"runs/phase1/seed_{i}" for i in range(3)
                               if os.path.isdir(f"runs/phase1/seed_{i}")],
        "Spectral λ=1e-4":   [f"runs/phase4/lam1e-04_seed_{i}" for i in range(2)
                               if os.path.isdir(f"runs/phase4/lam1e-04_seed_{i}")],
        "Spectral λ=3e-4":   [f"runs/phase4/lam3e-04_seed_{i}" for i in range(2)
                               if os.path.isdir(f"runs/phase4/lam3e-04_seed_{i}")],
        "Circ-smooth λ=1e-4": [f"runs/phase5/circ_smooth_seed_{i}" for i in range(2)
                                if os.path.isdir(f"runs/phase5/circ_smooth_seed_{i}")],
    }
    run_dirs_by_cond = {k: v for k, v in run_dirs_by_cond.items() if v}

    if args.part in ("1", "all"):
        print("\n=== Part 1 — Stable rank wave from existing CSVs ===")
        results_1 = analyse_single_layer(run_dirs_by_cond)
        with open(f"{OUT}/layerwave_part1.json", "w") as f:
            json.dump(results_1, f, indent=2, default=str)

        # Estimate grokking steps from summary.json
        grokking_steps: dict[str, float] = {}
        for cond, dirs in run_dirs_by_cond.items():
            gs_list = []
            for d in dirs:
                s_path = os.path.join(d, "summary.json")
                if os.path.exists(s_path):
                    with open(s_path) as f:
                        s = json.load(f)
                    if s.get("grokking_step"):
                        gs_list.append(s["grokking_step"])
            if gs_list:
                grokking_steps[cond] = np.mean(gs_list)

        fig_stable_rank_trajectories(results_1, grokking_steps)
        fig_collapse_timing(results_1)
        print_synchrony(results_1)

    if args.part in ("2", "all"):
        print("\n=== Part 2 — Launch 2-layer model experiments ===")
        try:
            from train import _load_yaml_with_base
            base = _load_yaml_with_base("configs/baseline.yaml")
            run_layerwave_experiments(base, resume=args.resume, dry_run=args.dry_run)
        except Exception as exc:
            print(f"  [Part 2 failed: {exc}]")

    if args.part in ("3", "all"):
        print("\n=== Part 3 — SV entropy from checkpoint files ===")
        fig_sv_entropy_from_ckpts(run_dirs_by_cond)

    print(f"\nAll output saved to {OUT}/")


if __name__ == "__main__":
    main()
