# Lightweight Transformer Grokking Study

A minimal, hackable research codebase for studying **grokking** (delayed generalisation)
in a 226k-parameter transformer trained on modular arithmetic.

The primary finding challenges the *Simplicity Bias* consensus:

> **Asymmetric Circuit Assembly** — an optimal generalising circuit requires a
> low-rank "engine" (W_Q, W_K, W_V, W_in, W_out) routed through a high-rank
> "megaphone" (W_O). Uniformly minimising rank everywhere makes circuits brittle.

Full results: [`RESULTS.md`](RESULTS.md) · Theory: [`ASYMMETRIC_CIRCUIT_ASSEMBLY.md`](ASYMMETRIC_CIRCUIT_ASSEMBLY.md)

---

## Quick start

```bash
pip install torch transformers peft huggingface_hub safetensors scipy matplotlib pyyaml
python train.py                                          # baseline grokking run
python train.py reg.spectral_lambda=1e-4                # spectral regularisation
python train.py reg.circular_smooth_lambda=1e-4         # circular-smoothness
```

## Key results (headline numbers)

| Intervention | Grokking delay | vs Baseline |
|---|---|---|
| Baseline (AdamW, wd=1.0) | 6320 ± 1617 steps | — |
| Spectral reg (λ=1e-4, hidden) | ~3600 steps | **−43%** |
| Circular smoothness (λ=1e-4) | ~1550 steps | **−75%** |
| Spectral engine-only (no W_O reg) | ~3100 steps | **−51%, 3× more robust** |

Post-hoc W_O surgery: after forcing both a baseline and an engine-compressed model
to the same W_O rank, the engine-compressed circuit survives 50% weight pruning at
**99.7%** accuracy vs **32.6%** for baseline.

Pretrained evidence: all Pythia models (70M–410M) show W_O maintaining higher
normalised stable rank than W_Q/K/V **without any regularisation** (ratios 1.9×–3.5×).

---

## Repository structure

```
.
├── config.py                    # all dataclasses (ModelConfig, RegConfig, ...)
├── data.py                      # modular addition/subtraction dataset
├── model.py                     # GrokkingTransformer (1–N layers)
├── train.py                     # training loop, CLI override support
├── regularizers.py              # spectral, nuclear, circ-smooth penalties
├── diagnostics.py               # stable rank, Fourier diagnostics
├── fourier.py                   # Fourier power / cyclicity score
├── optim.py                     # AdamW, SGD, Muon
├── plot.py                      # per-run plot generation
│
├── configs/                     # YAML experiment configs
│   ├── baseline.yaml
│   ├── spectral_sweep.yaml
│   └── ...
│
├── run_experiments.py           # Phase 1–8 autonomous runner
├── run_robustness.py            # λ / wd / lr robustness sweep
├── run_wo_anomaly.py            # Phase 11: W_O ablation (4 conditions × 5 seeds)
├── run_dcrit_solid.py           # D_crit: high-seeds, fine sweep, time-budget control
├── run_second_task.py           # λ-robustness on mod-sub + mod-97
├── run_sequential_queue.sh      # CPU-safe sequential experiment runner
│
├── experiment_wo_causal.py      # W_O rank surgery + dose-response
├── experiment_circuit_quality.py# pruning/noise robustness, Fourier quality
├── experiment_layerwave.py      # layer-wise collapse-wave analysis
├── experiment_rank_surgery.py   # post-hoc SVD rank projection
├── experiment_synchrony_analysis.py # synchrony index + delay correlation
│
├── analyze_pretrained_ranks.py  # W_O vs engine rank in GPT-2/Pythia/OPT/BLOOM/...
├── analyze_ib_ratio.py          # IB Ratio at memorization → grokking delay
├── analyze_gradient_norms.py    # ||∇W_O|| vs engine matrices during training
├── analyze_lora_ranks.py        # LoRA delta rank utilization by matrix type
│
├── generate_full_report.py      # regenerates RESULTS.md from all available data
│
├── vit_cifar100/                # ViT-Tiny + CIFAR-100 noisy-label grokking (design only)
│   ├── model.py
│   ├── data.py
│   ├── train.py
│   └── analysis.py
│
├── results/                     # committed JSON summaries (no checkpoints)
│   ├── all_results.json
│   ├── surgery_results.json
│   ├── wo_anomaly_results.json
│   └── ...
│
├── RESULTS.md                   # auto-generated full results document
└── ASYMMETRIC_CIRCUIT_ASSEMBLY.md  # theory working paper
```

> **Note:** `runs/` (checkpoints, metrics CSVs, plots — ~3.7 GB) and `logs/` are
> excluded from git. Re-generate by running the experiment scripts.
> Key JSON summaries are mirrored in `results/`.

---

## Reproducing the main findings

```bash
# W_O Anomaly — 4 conditions × 5 seeds (Phase 11)
python run_wo_anomaly.py

# Post-hoc causal test + dose-response
python experiment_wo_causal.py --exp surgery
python experiment_wo_causal.py --exp dose --launch-dose

# Pretrained model analysis (GPT-2, Pythia, OPT, BLOOM, GPT-Neo, SmolLM)
python analyze_pretrained_ranks.py --family extended

# D_crit fine sweep with logistic fit
python run_dcrit_solid.py --exp fine_sweep

# Full sequential queue (conservative CPU schedule)
bash run_sequential_queue.sh --skip-break
```

---

## Dependencies

```
torch >= 2.0
transformers >= 4.35
peft
huggingface_hub
safetensors
scipy
matplotlib
pyyaml
numpy
```
