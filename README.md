# modadd_grokking

A lightweight, hackable sandbox for studying **grokking** on **modular addition**
with a tiny (~226k-param) one-layer transformer, in the style of classic
mechanistic-interpretability grokking studies.

The model learns `(a + b) mod p` from the token sequence `[a, b, =]`. With a
small training fraction, high weight decay, and AdamW, training accuracy reaches
~100% long before test accuracy does — the hallmark of grokking (delayed
generalization). This repo lets you reproduce that and then probe *why* it
happens with noise bursts, spectral / low-rank regularization, and Fourier /
geometry diagnostics.

## Install

```bash
pip install torch numpy matplotlib pyyaml
```

CPU is fine (the defaults train comfortably on a laptop). CUDA is used
automatically if present. `device: auto` deliberately skips Apple MPS because a
few linear-algebra ops (SVD) used by diagnostics are unimplemented there; pass
`--set train.device=mps` with `PYTORCH_ENABLE_MPS_FALLBACK=1` to opt in anyway.

## Quick start

```bash
# fast sanity check (~2s): small prime, 400 steps
python train.py --config configs/smoke.yaml
python plot.py runs/smoke

# the real baseline: p=113, train_frac=0.3, AdamW, wd=1.0, 100k steps
python train.py --config configs/baseline.yaml
python plot.py runs/baseline
```

`train.py` prints a JSON summary with `memorization_step`, `grokking_step`,
`grokking_delay`, and final accuracies. These are also written to
`runs/<name>/summary.json`.

### Establishing the AdamW baseline / "how long does grokking take?"

The baseline config is exactly the classic setup. Run it across seeds and read
`grokking_delay` from each `summary.json` (or run the seed sweep below). The
`grokking_step` is the first step where `test_acc >= 0.99`; `memorization_step`
is the first where `train_acc >= 0.99`.

## CLI overrides

Any config field can be overridden with dotted keys, no YAML edit needed:

```bash
python train.py --config configs/baseline.yaml \
    --set train.num_steps=30000 model.init_std=0.005 train.weight_decay=0.5
# lists too:
python train.py --config configs/baseline.yaml \
    --set reg.spectral_lambda=1e-4 reg.spectral_targets=[hidden]
```

Configs can inherit from a parent via a top-level `base:` key (see
`configs/fourier_fixed.yaml`).

## Sweeps

```bash
python experiments.py --sweep configs/init_sweep.yaml         # Phase 2
python experiments.py --sweep configs/langevin_sweep.yaml     # Phase 3
python experiments.py --sweep configs/spectral_sweep.yaml     # Phase 4
python experiments.py --sweep configs/geometry_sweep.yaml     # Phase 5
python experiments.py --sweep configs/init_sweep.yaml --dry-run   # list runs only
```

Each sweep writes one run dir per (grid point x seed) plus an aggregated
`sweep_results.csv` under `out_dir`. A sweep YAML is:

```yaml
base: configs/baseline.yaml
out_dir: runs/init_sweep
seeds: [0, 1, 2, 3, 4]
grid:
  model.init_std: [0.002, 0.005, 0.01, 0.02, 0.05]
```

## Replica / parallel-tempering-lite (spec 5.4)

Fork K replicas from a memorized checkpoint, each with different
temperature / weight_decay / lr / noise target, train briefly, rank by test acc:

```bash
# 1) get a memorized checkpoint quickly
python train.py --config configs/baseline.yaml --set train.num_steps=6000
# 2) fork replicas from it
python replica.py --config configs/baseline.yaml \
    --ckpt runs/baseline/checkpoints/memorization.pt --k 16 --steps 8000 \
    --out runs/replicas
```

## What gets logged

`runs/<name>/` contains:

- `config.yaml` — the exact resolved config
- `metrics.csv` — scalar time series (loss, acc, margins, weight norms,
  per-matrix `sigma_max` / `stable_rank`, Fourier concentration, ...)
- `metrics.jsonl` — everything including raw Fourier power spectra
- `summary.json` — memorization/grokking steps and delay
- `checkpoints/` — periodic + `memorization.pt`, `grokking.pt`, `final.pt`
- `plots/` — after running `python plot.py runs/<name>`

## Interventions implemented

| Area | Where | Notes |
|------|-------|-------|
| Init scale / orthogonal / per-group std | `model.py`, `ModelConfig` | `init_std`, `init_scheme`, `embedding_init_std`, ... |
| Fourier-biased init (H5) | `model.py` | `fourier_init`, `fix_fourier_embeddings` |
| Langevin noise burst | `optim.py` `LangevinInjector` | fixed window or plateau-triggered, optional annealing |
| Simulated annealing schedule | `optim.py` | `langevin.anneal: exp|linear` |
| Replica search | `replica.py` | stochastic basin search from a checkpoint |
| Spectral norm penalty | `regularizers.py` | power iteration, `spectral_*` |
| Nuclear norm / orthogonality | `regularizers.py` | `nuclear_*`, `orth_*` |
| Circular smoothness / Fourier sparsity | `regularizers.py` | `circular_smooth_lambda`, `fourier_sparsity_lambda` |
| Stable rank / singular value diagnostics | `diagnostics.py` | logged every `diag_every` |
| Fourier power / concentration / cyclicity | `fourier.py` | for embedding and unembedding |
| Manifold search (freeze groups) | `train.py`, `TrainConfig.freeze_targets` | e.g. train embeddings only |
| Optimizers | `optim.py` | AdamW, SGD+momentum, lightweight Muon |

Parameter groups usable as targets: `embedding`, `unembedding`, `attention`
(W_Q/K/V/O), `mlp` (W_in/out), `hidden` (attention+mlp), `all`.

## File layout

```
modadd_grokking/
  config.py        # dataclasses + YAML (de)serialization, dotted overrides
  data.py          # modular addition table + train/test split
  model.py         # the tiny one-layer transformer + init schemes
  optim.py         # AdamW/SGD/Muon + Langevin noise injector
  regularizers.py  # spectral / nuclear / orthogonality / circular / Fourier
  diagnostics.py   # accuracy, norms, singular values, stable rank, margins
  fourier.py       # Fourier power, concentration, cyclicity
  train.py         # training loop, logging, grokking detection, CLI
  experiments.py   # config sweeps
  replica.py       # parallel-tempering-lite replica search
  plot.py          # plots from a run directory
  configs/         # baseline + sweep + smoke configs
```

## Key hypotheses these tools are built to test

- **H1** grokking is delayed basin escape → plateau-triggered Langevin bursts
- **H2** simplicity pressure matters → Langevin + weight decay / spectral reg
- **H3** embedding geometry is the bottleneck → embedding-targeted noise,
  per-group init, Fourier init, circular smoothness, freezing
- **H4** spectral geometry predicts the transition → stable-rank / singular
  value logging
- **H5** too much baked-in structure removes grokking → `configs/fourier_fixed.yaml`
