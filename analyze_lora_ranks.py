"""
LoRA Rank Audit — Does the W_O megaphone pattern show up in how practitioners
                  actually allocate rank in their LoRA adapters?

Two complementary analyses:

Analysis 1 — Effective stable rank of LoRA delta matrices.
    For each downloaded adapter, compute stable_rank(B @ A) per matrix.
    Even when nominal rank r is identical across all matrices, the actual
    information content (effective rank) of the delta may differ.
    If W_O's deltas consistently use more of their rank budget than W_Q/K/V,
    that is evidence that the optimizer discovers the bandwidth mismatch
    even within the hard constraint of LoRA.

Analysis 2 — Rank allocation survey across popular adapters.
    Some adapters use per-layer rank_pattern dicts (e.g. rank_pattern in PEFT).
    We check whether practitioners who manually tune rank have implicitly
    assigned more rank to W_O than to W_Q/K/V — discovering the pattern
    empirically before our theory named it.

Models checked (all CPU-friendly, adapter weights only):
    • Pythia-160M LoRA fine-tuned on Alpaca-format data (EleutherAI ecosystem)
    • GPT-2 LoRA adapters from the PEFT example gallery
    • Any small adapter where rank_pattern is present in adapter_config.json

Usage:
    pip install transformers peft
    python analyze_lora_ranks.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

OUT = "runs/lora_audit"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def stable_rank(W: torch.Tensor) -> float:
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    if min(W.shape) < 2:
        return float("nan")
    W_f = W.detach().float().cpu()
    svals = torch.linalg.svdvals(W_f)
    return float((svals ** 2).sum() / (svals[0] ** 2 + 1e-12))


def normalized_stable_rank(W: torch.Tensor) -> float:
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    if min(W.shape) < 2:
        return float("nan")
    return stable_rank(W) / min(W.shape)


def rank_utilization(W: torch.Tensor, nominal_rank: int) -> float:
    """Fraction of the nominal LoRA rank actually used (effective sr / r)."""
    sr = stable_rank(W)
    return sr / nominal_rank if nominal_rank > 0 else float("nan")


# ---------------------------------------------------------------------------
# Matrix name normalisation → canonical key
# ---------------------------------------------------------------------------

# Maps fragments of HF weight names → canonical role label
_NAME_MAP = {
    # Attention
    "q_proj":          "W_Q",
    "k_proj":          "W_K",
    "v_proj":          "W_V",
    "o_proj":          "W_O",   # LLaMA / Mistral style
    "out_proj":        "W_O",   # GPT-NeoX / OPT style
    "c_proj":          "W_O",   # GPT-2 attention proj
    "query":           "W_Q",
    "key":             "W_K",
    "value":           "W_V",
    "attention.dense": "W_O",   # Pythia
    "query_key_value": "W_QKV", # merged — skip for per-matrix analysis
    # MLP
    "fc_in":           "W_in",
    "fc_out":          "W_out",
    "c_fc":            "W_in",
    "up_proj":         "W_in",
    "down_proj":       "W_out",
    "gate_proj":       "W_gate",
    "dense_h_to_4h":   "W_in",
    "dense_4h_to_h":   "W_out",
    "dense_4h":        "W_in",
    "fc1":             "W_in",
    "fc2":             "W_out",
}

def canonical_role(weight_name: str) -> str | None:
    """Return canonical matrix role from a LoRA weight name, or None."""
    n = weight_name.lower()
    # Strip lora_A / lora_B suffix
    n = n.replace(".lora_a", "").replace(".lora_b", "")
    for fragment, role in _NAME_MAP.items():
        if fragment in n:
            return role
    return None


# ---------------------------------------------------------------------------
# Analysis 1 — Download and measure LoRA adapters
# ---------------------------------------------------------------------------

ADAPTER_REPOS = [
    # Format: (repo_id, description)
    # Public adapters with known safetensors format
    ("Eugeoter/gpt2-lora-antislop",           "GPT-2 LoRA antislop"),
    ("FinanceMTEB/gpt2-lora-finance",         "GPT-2 LoRA finance"),
    ("alexkueck/gpt2-lora",                   "GPT-2 LoRA (generic)"),
]

# Fallback: always works — check PEFT example LoRA configs in the wild
FALLBACK_CONFIGS = [
    {
        "name":         "PEFT default config (equal rank)",
        "r":            8,
        "rank_pattern": {},  # empty = all matrices get r=8
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "note":         "Default PEFT LoRA assigns identical rank to all targets",
    },
    {
        "name":         "Hypothetical asymmetric config",
        "r":            8,
        "rank_pattern": {"o_proj": 16, "q_proj": 4, "k_proj": 4, "v_proj": 8},
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "note":         "Theoretical optimal per IB-Ratio hypothesis",
    },
]


def try_load_lora_adapter(repo_id: str) -> dict | None:
    """Attempt to load a LoRA adapter config + weights from HuggingFace.
    Tries direct file download without listing (avoids auth-gated listing API)."""
    try:
        from huggingface_hub import hf_hub_download
        import safetensors.torch as st
    except ImportError:
        print("  [skip] pip install huggingface_hub safetensors")
        return None

    try:
        cfg_path = hf_hub_download(repo_id, "adapter_config.json")
        with open(cfg_path) as f:
            cfg = json.load(f)
        if cfg.get("peft_type", "").upper() != "LORA":
            return None

        weights = {}
        for fname in ["adapter_model.safetensors", "adapter_model.bin"]:
            try:
                w_path = hf_hub_download(repo_id, fname)
                if fname.endswith(".safetensors"):
                    weights = st.load_file(w_path, device="cpu")
                else:
                    weights = torch.load(w_path, map_location="cpu")
                break
            except Exception:
                continue

        if not weights:
            print(f"  [skip {repo_id}]: no adapter weights found")
            return None

        return {"config": cfg, "weights": weights, "repo": repo_id}

    except Exception as e:
        print(f"  [skip {repo_id}]: {e}")
        return None


def analyse_adapter(adapter: dict) -> dict:
    """Compute stable rank of each LoRA delta (B @ A) and categorise by role."""
    cfg     = adapter["config"]
    weights = adapter["weights"]
    repo    = adapter["repo"]
    r       = cfg.get("r", 8)

    # Group lora_A and lora_B by base name (strip .lora_A.weight suffix)
    lora_A, lora_B = {}, {}
    for key, val in weights.items():
        if "lora_A" in key:
            base = key.replace(".lora_A.weight", "").replace(".lora_A.default.weight", "")
            lora_A[base] = val
        elif "lora_B" in key:
            base = key.replace(".lora_B.weight", "").replace(".lora_B.default.weight", "")
            lora_B[base] = val

    results_by_role = defaultdict(list)
    for base in lora_A:
        if base not in lora_B:
            continue
        A, B = lora_A[base].float(), lora_B[base].float()
        try:
            delta = B @ A   # (d_out, d_in) — the actual weight delta
        except Exception:
            continue

        role = canonical_role(base)
        if role is None or role == "W_QKV":
            continue

        sr   = stable_rank(delta)
        sr_n = normalized_stable_rank(delta)
        util = rank_utilization(delta, r)
        results_by_role[role].append({
            "base":  base,
            "shape": list(delta.shape),
            "sr":    sr,
            "sr_n":  sr_n,
            "util":  util,
        })

    return {
        "repo":   repo,
        "r":      r,
        "roles":  dict(results_by_role),
    }


# ---------------------------------------------------------------------------
# Analysis 2 — Rank pattern survey (from adapter_config.json)
# ---------------------------------------------------------------------------

def analyse_rank_patterns(adapters: list[dict]) -> None:
    print("\n=== RANK PATTERN SURVEY ===")
    print("Do practitioners who manually set per-layer rank give W_O more?")
    print()
    for a in adapters:
        cfg = a["config"]
        rp  = cfg.get("rank_pattern", {})
        r   = cfg.get("r", "?")
        if not rp:
            print(f"  {a['repo']}: uniform r={r} for all targets "
                  f"({cfg.get('target_modules', [])})")
        else:
            print(f"  {a['repo']}: per-layer rank_pattern:")
            for mat, rank in sorted(rp.items()):
                role = canonical_role(mat) or mat
                marker = " ← W_O" if role == "W_O" else ""
                print(f"    {mat:25s} r={rank:3d}{marker}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

ROLE_ORDER  = ["W_Q", "W_K", "W_V", "W_O", "W_in", "W_out", "W_gate"]
ROLE_COLORS = {
    "W_Q": "#3498db", "W_K": "#2980b9", "W_V": "#1abc9c",
    "W_O": "#e74c3c",
    "W_in": "#9b59b6", "W_out": "#8e44ad", "W_gate": "#f39c12",
}


def plot_results(all_results: list[dict]) -> None:
    if not all_results:
        print("No adapter results to plot.")
        return

    # Figure 1 — rank utilization per role across all adapters
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Aggregate across all adapters
    role_utils  = defaultdict(list)
    role_sr_n   = defaultdict(list)
    for r in all_results:
        for role, entries in r["roles"].items():
            for e in entries:
                role_utils[role].append(e["util"])
                role_sr_n[role].append(e["sr_n"])

    roles_present = [r for r in ROLE_ORDER if r in role_utils]
    x = np.arange(len(roles_present))
    cols = [ROLE_COLORS.get(r, "gray") for r in roles_present]

    # Rank utilization (effective sr / nominal r)
    ax = axes[0]
    means = [np.nanmean(role_utils[r]) for r in roles_present]
    stds  = [np.nanstd(role_utils[r])  for r in roles_present]
    bars  = ax.bar(x, means, color=cols, alpha=0.85, yerr=stds, capsize=5)
    ax.set_xticks(x); ax.set_xticklabels(roles_present, rotation=20)
    ax.set_ylabel("Rank utilization  (sr(B@A) / r)")
    ax.set_title("LoRA Delta Rank Utilization by Matrix Role\n"
                 "How much of the LoRA rank budget does each matrix actually use?",
                 fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(1.0, color="black", ls="--", lw=0.8, alpha=0.5)
    # Highlight W_O
    if "W_O" in roles_present:
        wo_i = roles_present.index("W_O")
        bars[wo_i].set_edgecolor("black"); bars[wo_i].set_linewidth(2.5)
    for bar, m in zip(bars, means):
        if not np.isnan(m):
            ax.text(bar.get_x() + bar.get_width()/2, m + 0.01,
                    f"{m:.2f}", ha="center", va="bottom", fontsize=8)

    # Normalised stable rank of the delta
    ax = axes[1]
    means2 = [np.nanmean(role_sr_n[r]) for r in roles_present]
    stds2  = [np.nanstd(role_sr_n[r])  for r in roles_present]
    bars2  = ax.bar(x, means2, color=cols, alpha=0.85, yerr=stds2, capsize=5)
    ax.set_xticks(x); ax.set_xticklabels(roles_present, rotation=20)
    ax.set_ylabel("Normalised stable rank of delta  (sr / min(m,n))")
    ax.set_title("LoRA Delta Normalised Stable Rank by Matrix Role\n"
                 "Effective information content of the fine-tuning update",
                 fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    if "W_O" in roles_present:
        bars2[roles_present.index("W_O")].set_edgecolor("black")
        bars2[roles_present.index("W_O")].set_linewidth(2.5)

    fig.suptitle(
        "Figure L1 — LoRA Delta Rank Analysis Across Public Adapters\n"
        "Even with identical nominal rank r, W_O (red) may use its rank budget differently.\n"
        "Higher rank utilization for W_O → optimizer discovers bandwidth mismatch within LoRA.",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/L1_lora_rank_utilization.png", dpi=130)
    plt.close(fig)
    print(f"\n  saved L1_lora_rank_utilization.png")

    # Figure 2 — per-adapter W_O vs mean-engine utilization
    fig, ax = plt.subplots(figsize=(10, 5))
    engine_roles = ["W_Q", "W_K", "W_V", "W_in", "W_out"]
    repos   = [r["repo"].split("/")[-1][:20] for r in all_results]
    wo_u    = []
    eng_u   = []
    for r in all_results:
        wo_vals  = [e["util"] for e in r["roles"].get("W_O", [])]
        eng_vals = [e["util"] for role in engine_roles
                    for e in r["roles"].get(role, [])]
        wo_u.append(np.nanmean(wo_vals) if wo_vals else float("nan"))
        eng_u.append(np.nanmean(eng_vals) if eng_vals else float("nan"))

    x = np.arange(len(repos))
    w = 0.35
    ax.bar(x - w/2, wo_u,  width=w, color="#e74c3c", alpha=0.85, label="W_O")
    ax.bar(x + w/2, eng_u, width=w, color="#3498db", alpha=0.85, label="Engine mean")
    ax.set_xticks(x); ax.set_xticklabels(repos, rotation=20, ha="right")
    ax.set_ylabel("Mean rank utilization"); ax.legend()
    ax.set_title("Figure L2 — W_O vs Engine Rank Utilization Per Adapter", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUT}/L2_per_adapter_wo_vs_engine.png", dpi=130)
    plt.close(fig)
    print(f"  saved L2_per_adapter_wo_vs_engine.png")


def print_summary(all_results: list[dict]) -> None:
    print("\n=== LORA RANK AUDIT SUMMARY ===")
    print(f"{'Adapter':30s}  {'r':4s}  {'W_O util':10s}  {'Engine util':12s}  "
          f"{'W_O > Engine?':15s}")
    print("-" * 75)
    engine_roles = ["W_Q", "W_K", "W_V", "W_in", "W_out"]
    n_yes = 0
    for r in all_results:
        wo_vals  = [e["util"] for e in r["roles"].get("W_O", [])]
        eng_vals = [e["util"] for role in engine_roles
                    for e in r["roles"].get(role, [])]
        wo_m  = np.nanmean(wo_vals)  if wo_vals  else float("nan")
        eng_m = np.nanmean(eng_vals) if eng_vals else float("nan")
        yes   = wo_m > eng_m and not np.isnan(wo_m) and not np.isnan(eng_m)
        if yes: n_yes += 1
        label = r["repo"].split("/")[-1][:28]
        print(f"  {label:28s}  {r['r']:3d}   "
              f"{wo_m:8.3f}    {eng_m:10.3f}    "
              f"{'YES ✓' if yes else 'no ✗' if not np.isnan(wo_m) else '—'}")
    n = len([r for r in all_results if r["roles"].get("W_O")])
    print(f"\n  {n_yes}/{n} adapters: W_O uses more of its rank budget than engine matrices")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def make_synthetic_lora_adapter(r: int = 8, train_steps: int = 200,
                                rank_pattern: dict | None = None) -> dict | None:
    """
    Train GPT-2 small with PEFT LoRA on a synthetic memorisation task for
    train_steps steps, then return the adapter weights for rank analysis.
    This is the reliable fallback when public adapter downloads fail.
    """
    try:
        from peft import LoraConfig, get_peft_model, TaskType
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        print("  [skip synthetic] pip install peft transformers")
        return None

    print(f"  Training synthetic GPT-2 LoRA (r={r}, steps={train_steps})...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    base_model = GPT2LMHeadModel.from_pretrained("gpt2")

    target_modules = ["c_attn", "c_proj"]   # Q/K/V merged + W_O
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=r * 2,
        target_modules=target_modules,
        rank_pattern=rank_pattern or {},
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    # Tiny synthetic dataset: repeat a short string
    texts = ["The quick brown fox jumps over the lazy dog. " * 4] * 32
    enc   = tokenizer(texts, return_tensors="pt", padding=True,
                      truncation=True, max_length=64)
    input_ids = enc["input_ids"]

    optim = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for step in range(train_steps):
        optim.zero_grad()
        out = model(input_ids=input_ids, labels=input_ids)
        out.loss.backward()
        optim.step()
        if step % 50 == 0:
            print(f"    step {step}: loss={out.loss.item():.3f}", flush=True)

    # Extract adapter weights
    weights = {k: v.detach().clone()
               for k, v in model.state_dict().items()
               if "lora_A" in k or "lora_B" in k}

    label = f"GPT-2 synthetic LoRA r={r}"
    if rank_pattern:
        label += f" ({rank_pattern})"

    return {
        "config":  {"peft_type": "LORA", "r": r, "rank_pattern": rank_pattern or {},
                    "target_modules": target_modules},
        "weights": weights,
        "repo":    label,
    }


def main():
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        import safetensors
        hf_ok = True
    except ImportError:
        print("huggingface_hub or safetensors not installed.")
        print("Run: pip install huggingface_hub safetensors")
        hf_ok = False

    all_results = []

    if hf_ok:
        print("Scanning LoRA adapters from HuggingFace Hub...")
        for repo_id, desc in ADAPTER_REPOS:
            print(f"\n  [{desc}]  {repo_id}")
            adapter = try_load_lora_adapter(repo_id)
            if adapter:
                r = analyse_adapter(adapter)
                if any(r["roles"].values()):
                    all_results.append(r)
                    print(f"    r={r['r']}, roles found: {list(r['roles'].keys())}")
                else:
                    print(f"    No recognisable matrix roles found.")

    # Always run the PEFT default config survey (no download needed)
    print("\n=== DEFAULT PEFT CONFIG ANALYSIS ===")
    print("Checking whether the standard PEFT rank_pattern API is used asymmetrically...")
    for cfg in FALLBACK_CONFIGS:
        rp = cfg["rank_pattern"]
        r  = cfg["r"]
        print(f"\n  {cfg['name']}")
        print(f"  Note: {cfg['note']}")
        if not rp:
            print(f"  → All targets: r={r}  (uniform)")
        else:
            wo_r   = next((v for k, v in rp.items() if canonical_role(k) == "W_O"), r)
            qkv_r  = [v for k, v in rp.items() if canonical_role(k) in ("W_Q","W_K","W_V")]
            qkv_m  = np.mean(qkv_r) if qkv_r else r
            print(f"  → W_O rank: {wo_r}  |  mean W_QKV rank: {qkv_m:.1f}  "
                  f"|  ratio: {wo_r / qkv_m:.2f}")

    # Synthetic LoRA as reliable fallback / comparison
    if not all_results or len(all_results) < 2:
        print("\nFalling back to synthetic LoRA training (GPT-2 + PEFT)...")
        for r_val, rp, desc in [
            (8,  {},                                      "uniform r=8"),
            (8,  {"c_proj": 16},                          "asymmetric: W_O r=16, rest r=8"),
            (16, {"c_attn": 8},                           "asymmetric: W_O r=16, QKV r=8"),
        ]:
            print(f"\n  Synthetic ({desc})")
            adapter = make_synthetic_lora_adapter(r=r_val, train_steps=150,
                                                  rank_pattern=rp)
            if adapter:
                r_res = analyse_adapter(adapter)
                if any(r_res["roles"].values()):
                    all_results.append(r_res)

    if all_results:
        print_summary(all_results)
        analyse_rank_patterns([a for a in all_results if "config" in a])
        plot_results(all_results)

    # Save raw results
    with open(f"{OUT}/lora_audit_results.json", "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "weights"}
                   for r in all_results], f, indent=2, default=str)

    print(f"\nOutputs → {OUT}/")


if __name__ == "__main__":
    main()
