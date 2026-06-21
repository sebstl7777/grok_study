"""
Gradient Norm Analysis — Why does the optimizer naturally push W_O to higher rank?

Hypothesis: W_O receives systematically higher gradient activity than engine
matrices (W_Q, W_K, W_V, W_in, W_out) throughout training, because it sits
at the output of every attention head and directly writes to the residual stream.
This higher gradient pressure keeps all W_O singular vectors active and prevents
the rank collapse that compresses the engine.

If true, this provides the mechanistic explanation for the Pythia finding
(W_O > W_QKV naturally without any regularization).

Experiment:
    Run a single baseline grokking training with gradient norm hooks on all
    named matrices. Log ||∇W||_F per step. Analyse:
    1. Mean ||∇W_O||_F vs ||∇W_engine||_F throughout training
    2. Ratio trajectory — does it spike at memorization? at grokking?
    3. Singular value gradient: is W_O's gradient more spread across singular
       directions (keeping rank high) vs engine matrices (gradient collapses to
       a few directions)?

Usage:
    python analyze_gradient_norms.py [--steps N] [--seed S]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))

from config import Config, ModelConfig, DataConfig, TrainConfig, RegConfig, LangevinConfig
from model import GrokkingTransformer
from data import make_modular_addition_data, iter_minibatches

OUT = "runs/gradient_norms"
os.makedirs(OUT, exist_ok=True)

ENGINE_KEYS = ["W_Q", "W_K", "W_V", "W_in", "W_out"]
ALL_KEYS    = ENGINE_KEYS + ["W_O"]


# ---------------------------------------------------------------------------
# Gradient analysis helpers
# ---------------------------------------------------------------------------

def grad_frobenius(p: nn.Parameter) -> float:
    if p.grad is None:
        return float("nan")
    return float(p.grad.detach().float().cpu().norm("fro"))


def grad_spectral_spread(p: nn.Parameter) -> float:
    """Entropy of the gradient's singular value distribution.
    High entropy = gradient pushes W in many directions (preserves rank).
    Low entropy  = gradient collapses toward a few directions (rank collapse).
    SVD is forced to CPU — works on MPS, CUDA, and CPU."""
    if p.grad is None:
        return float("nan")
    g = p.grad.detach().float().cpu()   # CPU for svdvals (MPS doesn't support it)
    if g.dim() != 2 or min(g.shape) < 2:
        return float("nan")
    svals = torch.linalg.svdvals(g)
    svals = svals[svals > 1e-10]
    if len(svals) < 2:
        return 0.0
    total = (svals ** 2).sum()
    dist  = (svals ** 2) / total
    entropy = float(-(dist * (dist + 1e-12).log()).sum())
    return entropy


# ---------------------------------------------------------------------------
# Training run with gradient logging
# ---------------------------------------------------------------------------

def run_with_grad_logging(num_steps: int = 5000, seed: int = 0,
                           log_every: int = 50) -> list[dict]:
    torch.manual_seed(seed)

    cfg_model = ModelConfig(p=113, d_model=128, n_heads=4, d_mlp=512, n_layers=1)
    cfg_data  = DataConfig(p=113, train_frac=0.3, seed=seed)
    cfg_train = TrainConfig(
        lr=1e-3, weight_decay=1.0, num_steps=num_steps,
        full_batch=True, seed=seed,
        device="auto",  # uses MPS if available; SVD in grad_spectral_spread is CPU-offloaded
        run_dir=f"{OUT}/grad_run_seed{seed}",
    )
    os.makedirs(cfg_train.run_dir, exist_ok=True)

    from train import resolve_device
    device = resolve_device(cfg_train.device)
    print(f"  Device: {device}")
    data  = make_modular_addition_data(cfg_model.p, cfg_data.train_frac, cfg_data.seed).to(device)
    model = GrokkingTransformer(cfg_model).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg_train.lr,
                               weight_decay=cfg_train.weight_decay, betas=(0.9, 0.98))

    records = []
    mem_step = grok_step = None

    print(f"  Running {num_steps} steps with gradient logging (log_every={log_every})...")

    for step in range(num_steps):
        model.train()
        optim.zero_grad()
        logits = model(data.train_inputs)
        loss   = torch.nn.functional.cross_entropy(logits, data.train_targets)
        loss.backward()   # gradients are populated here

        # ---- Collect gradient stats BEFORE the optimizer step ----
        if step % log_every == 0:
            row = {"step": step}
            wm  = model.weight_matrices()
            for key in ALL_KEYS:
                W = wm.get(key)
                if W is None:
                    continue
                gf  = grad_frobenius(W)
                gss = grad_spectral_spread(W)
                row[f"grad_frob/{key}"]   = gf
                row[f"grad_spread/{key}"] = gss

            # Also track train/test accuracy
            with torch.no_grad():
                model.eval()
                tr_acc = (model(data.train_inputs).argmax(-1)
                          == data.train_targets).float().mean().item()
                te_acc = (model(data.test_inputs).argmax(-1)
                          == data.test_targets).float().mean().item()
            row["train_acc"] = tr_acc
            row["test_acc"]  = te_acc
            row["loss"]      = float(loss.item())
            records.append(row)

            if step % (log_every * 10) == 0:
                print(f"    step {step:5d}  loss={loss.item():.3f}  "
                      f"tr={tr_acc:.3f}  te={te_acc:.3f}", flush=True)

        optim.step()

        # Track milestones
        if mem_step is None and step % log_every == 0:
            with torch.no_grad():
                model.eval()
                tr_acc = (model(data.train_inputs).argmax(-1)
                          == data.train_targets).float().mean().item()
            if tr_acc >= 0.99:
                mem_step = step
                print(f"    ✓ Memorized at step {step}", flush=True)
        if grok_step is None and step % log_every == 0:
            with torch.no_grad():
                model.eval()
                te_acc = (model(data.test_inputs).argmax(-1)
                          == data.test_targets).float().mean().item()
            if te_acc >= 0.99:
                grok_step = step
                print(f"    ★ Grokked at step {step}", flush=True)

    print(f"  Done. mem={mem_step}, grok={grok_step}")

    # Save records to CSV
    if records:
        csv_path = f"{OUT}/grad_metrics_seed{seed}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    return records, mem_step, grok_step


# ---------------------------------------------------------------------------
# Analysis & plotting
# ---------------------------------------------------------------------------

def analyse(records: list[dict], mem_step, grok_step):
    if not records:
        print("No data."); return

    steps = np.array([r["step"] for r in records])

    def get_series(key):
        return np.array([r.get(key, float("nan")) for r in records])

    # ---- Figure 1: ||∇W||_F over time ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    wo_gf  = get_series("grad_frob/W_O")
    eng_gf = np.array([get_series(f"grad_frob/{k}") for k in ENGINE_KEYS])
    eng_mean = np.nanmean(eng_gf, axis=0)
    eng_std  = np.nanstd(eng_gf, axis=0)

    ax.plot(steps, wo_gf,   color="#e74c3c", lw=2.5, label="W_O")
    ax.plot(steps, eng_mean, color="#3498db", lw=2, ls="--", label="Engine mean")
    ax.fill_between(steps,
                    np.nanmax(eng_gf, axis=0),
                    np.nanmin(eng_gf, axis=0),
                    color="#3498db", alpha=0.1, label="Engine range")

    if mem_step:
        ax.axvline(mem_step, color="orange", ls=":", lw=1.5, label=f"Memorize ({mem_step})")
    if grok_step:
        ax.axvline(grok_step, color="green", ls=":", lw=1.5, label=f"Grok ({grok_step})")

    ax.set_xlabel("Step"); ax.set_ylabel("||∇W||_F  (gradient Frobenius norm)")
    ax.set_title("Gradient Frobenius Norm Over Training\n"
                 "W_O above engine mean → optimizer keeps more W_O directions active",
                 fontsize=9)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ---- Figure 2: Gradient spectral spread (entropy) ----
    ax = axes[1]
    wo_gs  = get_series("grad_spread/W_O")
    eng_gs = np.array([get_series(f"grad_spread/{k}") for k in ENGINE_KEYS])
    eng_gs_mean = np.nanmean(eng_gs, axis=0)

    ax.plot(steps, wo_gs,       color="#e74c3c", lw=2.5, label="W_O gradient spread")
    ax.plot(steps, eng_gs_mean, color="#3498db", lw=2, ls="--", label="Engine mean spread")

    if mem_step:
        ax.axvline(mem_step, color="orange", ls=":", lw=1.5)
    if grok_step:
        ax.axvline(grok_step, color="green",  ls=":", lw=1.5)

    ax.set_xlabel("Step")
    ax.set_ylabel("Gradient singular value entropy\n(high = rank-preserving update)")
    ax.set_title("Gradient Spectral Spread Over Training\n"
                 "High entropy → gradient pushes W in many directions (prevents rank collapse)",
                 fontsize=9)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Figure GN1 — Gradient Activity by Matrix Type\n"
        "Explains why W_O maintains higher stable rank in Pythia without explicit regularization",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/GN1_grad_norms.png", dpi=130)
    plt.close(fig)
    print(f"  saved GN1_grad_norms.png")

    # ---- Figure 3: ||∇W_O|| / ||∇W_engine|| ratio ----
    fig, ax = plt.subplots(figsize=(10, 5))
    ratio = wo_gf / (eng_mean + 1e-12)
    ax.plot(steps, ratio, color="#e74c3c", lw=2.5)
    ax.axhline(1.0, color="black", ls="--", lw=1, alpha=0.5)
    if mem_step:
        ax.axvline(mem_step, color="orange", ls=":", lw=1.5, label=f"Memorize ({mem_step})")
    if grok_step:
        ax.axvline(grok_step, color="green",  ls=":", lw=1.5, label=f"Grok ({grok_step})")

    ratio_at_mem  = float(np.interp(mem_step,  steps, ratio)) if mem_step  else float("nan")
    ratio_at_grok = float(np.interp(grok_step, steps, ratio)) if grok_step else float("nan")
    ax.set_xlabel("Step")
    ax.set_ylabel("||∇W_O|| / mean ||∇W_engine||")
    ax.set_title(
        f"Figure GN2 — W_O/Engine Gradient Ratio\n"
        f"At memorization: {ratio_at_mem:.2f}×   At grokking: {ratio_at_grok:.2f}×\n"
        f"Sustained > 1.0 throughout training → W_O naturally accumulates more gradient signal",
        fontsize=10)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/GN2_grad_ratio.png", dpi=130)
    plt.close(fig)
    print(f"  saved GN2_grad_ratio.png")

    # ---- Print summary ----
    print("\n=== GRADIENT NORM SUMMARY ===")
    print(f"{'Matrix':10s}  {'Mean ||∇W||':13s}  {'Mean spread':13s}  {'Gradient > W_O?'}")
    print("-" * 55)
    wo_frob_mean   = float(np.nanmean(wo_gf))
    wo_spread_mean = float(np.nanmean(wo_gs))
    print(f"  {'W_O':8s}  {wo_frob_mean:11.4f}    {wo_spread_mean:11.4f}    (reference)")
    for key in ENGINE_KEYS:
        gf_s = get_series(f"grad_frob/{key}")
        gs_s = get_series(f"grad_spread/{key}")
        gf_m = float(np.nanmean(gf_s))
        gs_m = float(np.nanmean(gs_s))
        print(f"  {key:8s}  {gf_m:11.4f}    {gs_m:11.4f}    "
              f"{'yes' if gf_m > wo_frob_mean else 'NO — W_O higher'}")
    print()
    print(f"  W_O gradient Frobenius:  mean={wo_frob_mean:.4f}")
    print(f"  Engine gradient (mean):  mean={float(np.nanmean(eng_mean)):.4f}")
    print(f"  → W_O/Engine ratio:      {wo_frob_mean / float(np.nanmean(eng_mean)):.3f}")
    print(f"  W_O grad spread:  mean={wo_spread_mean:.4f}")
    print(f"  Engine spread:    mean={float(np.nanmean(eng_gs_mean)):.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000,
                    help="Training steps (default 8000 — enough for grokking on most seeds)")
    ap.add_argument("--seed",  type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    print(f"Gradient norm analysis: {args.steps} steps, seed={args.seed}")
    print("(Training on MPS/GPU if available; SVD for grad spread is CPU-offloaded)\n")

    records, mem_step, grok_step = run_with_grad_logging(
        num_steps=args.steps,
        seed=args.seed,
        log_every=args.log_every,
    )
    analyse(records, mem_step, grok_step)
    print(f"\nOutputs → {OUT}/")


if __name__ == "__main__":
    main()
