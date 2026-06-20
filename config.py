"""Configuration dataclasses and YAML (de)serialization.

Everything that controls an experiment lives here. A run is fully described by a
single ``Config`` object, which is also what gets dumped to ``config.yaml`` inside
each run directory so experiments are reproducible.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    p: int = 113
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    d_mlp: int = 512
    n_layers: int = 1
    seq_len: int = 3
    use_layernorm: bool = False
    use_bias: bool = False
    tie_embeddings: bool = False
    init_std: float = 0.02
    residual_scale: float = 1.0
    activation: str = "relu"  # "relu" or "gelu"

    # --- initialization scheme ---
    # "gaussian" -> nn.init.normal_; "orthogonal" -> nn.init.orthogonal_ scaled by std
    init_scheme: str = "gaussian"

    # Per-group init std overrides. None falls back to init_std.
    embedding_init_std: Optional[float] = None
    unembedding_init_std: Optional[float] = None
    hidden_init_std: Optional[float] = None

    # --- Fourier-biased embedding init (experimental) ---
    fourier_init: bool = False
    fourier_frequencies: list = field(default_factory=lambda: [1, 2, 3, 4, 5])
    fourier_init_noise: float = 0.01
    # If True the Fourier embedding rows are frozen (tests H5).
    fix_fourier_embeddings: bool = False

    @property
    def vocab_size(self) -> int:
        return self.p + 1  # residues 0..p-1 plus the "=" token

    @property
    def num_classes(self) -> int:
        return self.p

    @property
    def equals_token(self) -> int:
        return self.p


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    p: int = 113
    train_frac: float = 0.3
    seed: int = 0


# ---------------------------------------------------------------------------
# Langevin / MCMC-like noise
# ---------------------------------------------------------------------------
@dataclass
class LangevinConfig:
    enabled: bool = False
    # Fixed window (used when plateau_trigger is False).
    start_step: Optional[int] = None
    end_step: Optional[int] = None
    temperature: float = 1e-5
    # Which parameter group receives noise.
    target: str = "all"  # all|embedding|unembedding|hidden|mlp|attention

    # Plateau-triggered burst (5.2): fire once train_acc>=hi and test_acc<=lo.
    plateau_trigger: bool = False
    plateau_train_acc: float = 0.99
    plateau_test_acc: float = 0.2
    burst_steps: int = 5000

    # Simulated annealing of temperature within the burst/window (5.3).
    anneal: str = "none"  # none|exp|linear
    anneal_decay_rate: float = 1e-3  # for exp: T0 * exp(-rate * local_step)


# ---------------------------------------------------------------------------
# Regularization (spectral / low-rank / geometry)
# ---------------------------------------------------------------------------
@dataclass
class RegConfig:
    # Spectral norm penalty (6.1)
    spectral_lambda: float = 0.0
    spectral_targets: list = field(default_factory=list)
    spectral_power_iters: int = 1
    spectral_squared: bool = False

    # Nuclear norm penalty (6.3)
    nuclear_lambda: float = 0.0
    nuclear_targets: list = field(default_factory=list)
    nuclear_every: int = 1  # apply every n steps to save compute

    # Orthogonality penalty (6.4)
    orth_lambda: float = 0.0
    orth_targets: list = field(default_factory=list)

    # Circular smoothness on token embeddings (7.2)
    circular_smooth_lambda: float = 0.0

    # Fourier sparsity / entropy penalty on embeddings (7.3)
    fourier_sparsity_lambda: float = 0.0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    optimizer: str = "adamw"  # adamw|sgd|muon
    lr: float = 1e-3
    weight_decay: float = 1.0
    betas: tuple = (0.9, 0.98)
    momentum: float = 0.9  # for sgd / muon
    num_steps: int = 100_000

    full_batch: bool = True
    batch_size: int = 512

    eval_every: int = 100
    log_every: int = 100
    checkpoint_every: int = 5000
    diag_every: int = 500  # heavier spectral/Fourier diagnostics cadence

    seed: int = 0
    device: str = "auto"  # auto|cpu|cuda|mps

    memorize_threshold: float = 0.99
    grok_threshold: float = 0.99

    # Manifold-search style param freezing (7.4). Group names from
    # ModelConfig groups, e.g. ["hidden"] to train embeddings only, or
    # ["embedding", "unembedding", "attention", "mlp"] minus what you keep.
    freeze_targets: list = field(default_factory=list)
    # Optional checkpoint to warm-start from (e.g. a memorization checkpoint).
    init_from: Optional[str] = None

    run_dir: str = "runs/baseline"


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    langevin: LangevinConfig = field(default_factory=LangevinConfig)
    reg: RegConfig = field(default_factory=RegConfig)

    def __post_init__(self):
        # Keep p consistent across sub-configs (model.p is the source of truth).
        self.data.p = self.model.p

    # --- serialization ---
    def to_dict(self) -> dict:
        return asdict(self)

    def save_yaml(self, path: str) -> None:
        import yaml

        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        d = dict(d or {})
        sub = {
            "model": ModelConfig,
            "data": DataConfig,
            "train": TrainConfig,
            "langevin": LangevinConfig,
            "reg": RegConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, klass in sub.items():
            kwargs[key] = _build_dataclass(klass, d.get(key, {}))
        cfg = cls(**kwargs)
        return cfg

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        import yaml

        with open(path) as f:
            d = yaml.safe_load(f) or {}
        return cls.from_dict(d)


def _build_dataclass(klass, d: Optional[dict]):
    """Construct a dataclass from a dict, ignoring unknown keys and coercing tuples."""
    d = dict(d or {})
    field_names = {f.name for f in dataclasses.fields(klass)}
    clean = {}
    for k, v in d.items():
        if k not in field_names:
            continue
        # YAML lists for tuple-typed fields (e.g. betas) -> tuple
        if k == "betas" and isinstance(v, list):
            v = tuple(v)
        clean[k] = v
    return klass(**clean)


def merge_overrides(d: dict, overrides: dict) -> dict:
    """Deep-merge ``overrides`` (possibly using dotted keys) into nested dict ``d``.

    Supports both nested dicts and flat dotted keys like ``train.lr``.
    Returns a new dict; inputs are not mutated.
    """
    import copy

    out = copy.deepcopy(d)
    for key, val in overrides.items():
        if "." in key:
            parts = key.split(".")
            node = out
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = val
        elif isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = merge_overrides(out[key], val)
        else:
            out[key] = val
    return out
