"""
Experiment A — Brittle Circuit Test

Question: When spectral regularization accelerates grokking from ~6320 to ~3600
steps, did it force the network into the correct generalizable Fourier circuit,
or into a brittle low-rank approximation that collapses under scrutiny?

Tests:
  1. Fourier circuit quality — compare embedding frequency spectra, concentration,
     and inter-seed consistency between baseline and spectral-reg grokked models.
  2. Pruning robustness — progressively zero out the smallest-magnitude weights
     and measure how test accuracy decays. A clean circuit retains accuracy under
     heavy pruning; a brittle approximation collapses early.
  3. Noise robustness — add Gaussian noise to all weights and measure accuracy.
  4. Logit margin distribution — a confident circuit has high logit margins;
     a brittle one has narrow margins especially on "hard" examples.

Run after Phase 1 (baseline) and Phase 4 (spectral) have completed.

Usage:
    python experiment_circuit_quality.py
"""
from __future__ import annotations

import copy
import json
import os
import sys
from collections import defaultdict

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from config import Config
from model import GrokkingTransformer
from data import make_modular_addition_data

OUT = "runs/circuit_quality"
os.makedirs(OUT, exist_ok=True)


# -----------------------------------------------------------------------
# Loading helpers
# -----------------------------------------------------------------------

def load_model_from_ckpt(run_dir: str, ckpt_name: str = "final.pt") -> tuple:
    """Returns (model, cfg, test_tokens, test_targets)."""
    cfg_path = os.path.join(run_dir, "config.yaml")
    cfg = Config.from_yaml(cfg_path)
    model = GrokkingTransformer(cfg.model)
    ckpt = torch.load(os.path.join(run_dir, "checkpoints", ckpt_name),
                      map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    data = make_modular_addition_data(
        p=cfg.model.p, train_frac=cfg.data.train_frac,
        seed=cfg.data.seed)
    return model, cfg, data.test_inputs, data.test_targets


@torch.no_grad()
def test_accuracy(model, tokens, targets) -> float:
    logits = model(tokens)
    return (logits.argmax(-1) == targets).float().mean().item()


@torch.no_grad()
def test_margin(model, tokens, targets) -> np.ndarray:
    """Return per-example top-1 margin (correct logit - max-incorrect logit)."""
    logits = model(tokens)  # (N, p)
    top2 = logits.topk(2, dim=-1)
    correct = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    max_wrong = torch.where(top2.indices[:, 0] == targets,
                            top2.values[:, 1], top2.values[:, 0])
    return (correct - max_wrong).numpy()


# -----------------------------------------------------------------------
# Test 1: Fourier circuit quality
# -----------------------------------------------------------------------

def fourier_quality(model: GrokkingTransformer, p: int) -> dict:
    """Compute embedding Fourier power spectrum and quality metrics."""
    E = model.token_embedding.weight[:p].detach().cpu().float()  # (p, d)
    # Discrete Fourier transform of each embedding dimension over token axis
    F = torch.fft.rfft(E, dim=0, n=p)  # (p//2+1, d)
    power = (F.abs() ** 2).sum(dim=1).numpy()  # power per frequency
    power /= power.sum()  # normalise
    freqs = np.arange(len(power))

    # Top-K concentration
    top_k = 5
    top_idx = np.argsort(power)[::-1][:top_k]
    concentration = float(power[top_idx].sum())

    # Spectral entropy
    eps = 1e-12
    entropy = float(-np.sum(power * np.log(power + eps)))

    # Dominant frequencies
    dominant = [int(i) for i in top_idx if power[i] > 0.02]

    return {
        "power_spectrum": power,
        "top_k_concentration": concentration,
        "spectral_entropy": entropy,
        "dominant_freqs": dominant,
    }


# -----------------------------------------------------------------------
# Test 2: Pruning robustness
# -----------------------------------------------------------------------

@torch.no_grad()
def pruning_robustness(model: GrokkingTransformer, tokens, targets,
                       fractions: np.ndarray) -> np.ndarray:
    """
    Progressively prune smallest-magnitude weights globally.
    Returns test accuracy at each pruning fraction.
    """
    # Collect all parameter values
    accs = []
    for frac in fractions:
        m = copy.deepcopy(model)
        # global magnitude threshold
        all_vals = torch.cat([p.data.abs().flatten()
                               for p in m.parameters() if p.requires_grad])
        if frac > 0:
            threshold = torch.quantile(all_vals, float(frac))
            for p in m.parameters():
                if p.requires_grad:
                    mask = p.data.abs() >= threshold
                    p.data *= mask.float()
        accs.append(test_accuracy(m, tokens, targets))
    return np.array(accs)


# -----------------------------------------------------------------------
# Test 3: Noise robustness
# -----------------------------------------------------------------------

@torch.no_grad()
def noise_robustness(model: GrokkingTransformer, tokens, targets,
                     sigmas: np.ndarray) -> np.ndarray:
    """Add Gaussian noise scaled to weight norm; track accuracy."""
    total_norm = torch.sqrt(sum(p.data.norm() ** 2 for p in model.parameters()
                                if p.requires_grad)).item()
    accs = []
    for sigma in sigmas:
        m = copy.deepcopy(model)
        for p in m.parameters():
            if p.requires_grad:
                p.data += sigma * total_norm * torch.randn_like(p.data)
        accs.append(test_accuracy(m, tokens, targets))
    return np.array(accs)


# -----------------------------------------------------------------------
# Main analysis
# -----------------------------------------------------------------------

def analyse_run(run_dir: str, label: str, p: int) -> dict:
    """Run all circuit quality tests for a single grokked model."""
    if not os.path.exists(os.path.join(run_dir, "checkpoints", "final.pt")):
        print(f"  [skip — no final.pt] {run_dir}")
        return {}
    model, cfg, test_tokens, test_targets = load_model_from_ckpt(run_dir)
    base_acc = test_accuracy(model, test_tokens, test_targets)
    print(f"  {label}: base_acc={base_acc:.4f}", flush=True)

    prune_fracs = np.linspace(0, 0.99, 50)
    prune_accs  = pruning_robustness(model, test_tokens, test_targets, prune_fracs)

    noise_sigmas = np.logspace(-3, 0, 40)
    noise_accs   = noise_robustness(model, test_tokens, test_targets, noise_sigmas)

    fourier      = fourier_quality(model, cfg.model.p)
    margins      = test_margin(model, test_tokens, test_targets)

    # Pruning 50% threshold (fraction of original accuracy retained at 50% pruning)
    mid_idx = np.searchsorted(prune_fracs, 0.5)
    pruning_50_retention = prune_accs[mid_idx] / max(base_acc, 1e-8)

    return {
        "label": label,
        "base_acc": base_acc,
        "prune_fracs": prune_fracs.tolist(),
        "prune_accs": prune_accs.tolist(),
        "noise_sigmas": noise_sigmas.tolist(),
        "noise_accs": noise_accs.tolist(),
        "fourier_top5_concentration": fourier["top_k_concentration"],
        "fourier_entropy": fourier["spectral_entropy"],
        "fourier_dominant_freqs": fourier["dominant_freqs"],
        "fourier_power_spectrum": fourier["power_spectrum"].tolist(),
        "margin_mean": float(margins.mean()),
        "margin_std": float(margins.std()),
        "margin_min": float(margins.min()),
        "pruning_50_retention": pruning_50_retention,
    }


def run_all():
    p = 113

    # Collect baseline (Phase 1) and spectral (Phase 4) and circ-smooth (Phase 5) runs
    run_sets = {
        "Baseline": [f"runs/phase1/seed_{i}" for i in range(5)],
        "Spectral λ=1e-4": [f"runs/phase4/lam1e-04_seed_{i}" for i in range(2)],
        "Spectral λ=3e-4": [f"runs/phase4/lam3e-04_seed_{i}" for i in range(2)],
        "Circ-smooth λ=1e-4": [f"runs/phase5/circ_smooth_seed_{i}" for i in range(2)],
    }

    all_results: dict[str, list[dict]] = defaultdict(list)

    for condition, dirs in run_sets.items():
        print(f"\n[{condition}]")
        for run_dir in dirs:
            if not os.path.isdir(run_dir):
                print(f"  [missing] {run_dir}")
                continue
            label = os.path.basename(run_dir)
            r = analyse_run(run_dir, label, p)
            if r:
                r["condition"] = condition
                all_results[condition].append(r)

    # ---- Save raw results ----
    with open(f"{OUT}/circuit_quality_results.json", "w") as f:
        json.dump(dict(all_results), f, indent=2, default=str)

    # ---- Figure 1: Pruning robustness curves ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {
        "Baseline":             "#7f8c8d",
        "Spectral λ=1e-4":     "#e74c3c",
        "Spectral λ=3e-4":     "#c0392b",
        "Circ-smooth λ=1e-4":  "#2980b9",
    }
    styles = {
        "Baseline":             "-",
        "Spectral λ=1e-4":     "--",
        "Spectral λ=3e-4":     "-.",
        "Circ-smooth λ=1e-4":  ":",
    }

    for cond, results in all_results.items():
        col = colors.get(cond, "gray")
        ls  = styles.get(cond, "-")
        all_prune = [r["prune_accs"] for r in results]
        if not all_prune:
            continue
        n = min(len(a) for a in all_prune)
        arr = np.array([a[:n] for a in all_prune])
        xs = np.array(results[0]["prune_fracs"][:n])
        mean = arr.mean(0)
        lo, hi = arr.min(0), arr.max(0)
        axes[0].plot(xs, mean, color=col, linestyle=ls, linewidth=2, label=cond)
        axes[0].fill_between(xs, lo, hi, color=col, alpha=0.12)

        all_noise = [r["noise_accs"] for r in results]
        if all_noise:
            n2 = min(len(a) for a in all_noise)
            arr2 = np.array([a[:n2] for a in all_noise])
            xs2 = np.array(results[0]["noise_sigmas"][:n2])
            axes[1].plot(xs2, arr2.mean(0), color=col, linestyle=ls, linewidth=2, label=cond)
            axes[1].fill_between(xs2, arr2.min(0), arr2.max(0), color=col, alpha=0.12)

    axes[0].set_xlabel("Pruning fraction (fraction of weights zeroed)")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_title("Test A — Pruning Robustness\n(higher = more robust circuit)", fontsize=11)
    axes[0].axhline(0.99, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Noise amplitude σ (relative to weight norm)")
    axes[1].set_ylabel("Test accuracy")
    axes[1].set_title("Test B — Noise Robustness\n(higher = more robust circuit)", fontsize=11)
    axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)

    fig.suptitle("Figure Q1 — Circuit Robustness: Baseline vs Spectral vs Circ-Smooth\n"
                 "If spectral curves overlap baseline → safe acceleration; if lower → brittle", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/Q1_pruning_noise_robustness.png", dpi=130)
    plt.close(fig)
    print(f"\n  saved Q1_pruning_noise_robustness.png")

    # ---- Figure 2: Fourier spectrum quality ----
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 9))
    axes2 = axes2.flatten()

    for ax_idx, (cond, results) in enumerate(all_results.items()):
        if ax_idx >= 4:
            break
        ax = axes2[ax_idx]
        for i, r in enumerate(results):
            ps = np.array(r["fourier_power_spectrum"])
            freqs = np.arange(len(ps))
            ax.bar(freqs[1:], ps[1:],
                   color=colors.get(cond, "gray"), alpha=min(0.9, 0.4 + 0.2 * i),
                   width=0.9, label=r["label"])
        ax.set_title(f"{cond}\nTop-5 conc={results[0]['fourier_top5_concentration']:.3f}  "
                     f"entropy={results[0]['fourier_entropy']:.2f}  "
                     f"dom_freqs={results[0]['fourier_dominant_freqs']}",
                     fontsize=9)
        ax.set_xlabel("Frequency"); ax.set_ylabel("Power")
        ax.set_xlim(0, min(60, p//2))
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig2.suptitle("Figure Q2 — Embedding Fourier Power Spectra\n"
                  "(sharper peaks → cleaner Fourier circuit; diffuse → brittle/noisy)", fontsize=11)
    fig2.tight_layout()
    fig2.savefig(f"{OUT}/Q2_fourier_spectra.png", dpi=130)
    plt.close(fig2)
    print(f"  saved Q2_fourier_spectra.png")

    # ---- Figure 3: Logit margins ----
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    for cond, result_list in all_results.items():
        all_margins = []
        for rd in run_sets.get(cond, []):
            if not os.path.isdir(rd):
                continue
            if not os.path.exists(os.path.join(rd, "checkpoints", "final.pt")):
                continue
            model_again, cfg, tt, tg = load_model_from_ckpt(rd)
            m_arr = test_margin(model_again, tt, tg)
            all_margins.append(m_arr)
        if all_margins:
            combined = np.concatenate(all_margins)
            ax3.hist(combined, bins=60, density=True,
                     color=colors.get(cond, "gray"), alpha=0.5, label=cond)
    ax3.set_xlabel("Logit margin (correct − max-incorrect)")
    ax3.set_ylabel("Density")
    ax3.set_title("Figure Q3 — Logit Margin Distribution\n"
                  "(tighter = more confident circuit; spread = uncertain)", fontsize=11)
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(f"{OUT}/Q3_margin_distribution.png", dpi=130)
    plt.close(fig3)
    print(f"  saved Q3_margin_distribution.png")

    # ---- Summary table ----
    print("\n=== CIRCUIT QUALITY SUMMARY ===")
    print(f"{'Condition':30s}  {'Prune@50%':10s}  {'Fourier conc':13s}  {'Entropy':10s}  {'Margin mean':12s}")
    for cond, results in all_results.items():
        if not results:
            continue
        p50 = np.mean([r["pruning_50_retention"] for r in results])
        fc  = np.mean([r["fourier_top5_concentration"] for r in results])
        ent = np.mean([r["fourier_entropy"] for r in results])
        mg  = np.mean([r["margin_mean"] for r in results])
        print(f"  {cond:28s}  {p50:.3f}      {fc:.3f}          {ent:.3f}      {mg:.2f}")

    return all_results


if __name__ == "__main__":
    results = run_all()
    print(f"\nAll results saved to {OUT}/")
