"""Training loop for grokking on modular addition.

Run a single experiment from a YAML config:

    python train.py --config configs/baseline.yaml
    python train.py --config configs/baseline.yaml --set train.num_steps=20000 model.p=97

Outputs a run directory containing config.yaml, metrics.csv, metrics.jsonl,
a summary.json (memorization/grokking steps), and checkpoints/.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from config import Config, merge_overrides
from data import make_modular_addition_data, iter_minibatches
from diagnostics import (evaluate, weight_norms, spectral_diagnostics,
                         geometry_diagnostics)
from model import GrokkingTransformer, count_parameters
from optim import build_optimizer, LangevinInjector
from regularizers import regularization_loss


# ---------------------------------------------------------------------------
# small logging helpers
# ---------------------------------------------------------------------------
class MetricLogger:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.csv_path = os.path.join(run_dir, "metrics.csv")
        self.jsonl_path = os.path.join(run_dir, "metrics.jsonl")
        self._csv_keys: list[str] | None = None
        self._jsonl = open(self.jsonl_path, "w")

    def log(self, row: dict):
        # JSONL keeps everything (including list-valued spectra)
        self._jsonl.write(json.dumps(row) + "\n")
        self._jsonl.flush()

        # CSV keeps only scalar columns (skip private "_" keys and lists)
        scalar = {k: v for k, v in row.items()
                  if not k.startswith("_") and not isinstance(v, (list, dict))}
        if self._csv_keys is None:
            self._csv_keys = list(scalar.keys())
            with open(self.csv_path, "w") as f:
                f.write(",".join(self._csv_keys) + "\n")
        with open(self.csv_path, "a") as f:
            f.write(",".join(str(scalar.get(k, "")) for k in self._csv_keys) + "\n")

    def close(self):
        self._jsonl.close()


def resolve_device(name: str) -> torch.device:
    # MPS is safe for the training forward/backward.  The only MPS-missing op
    # is linalg.svd, used in spectral_diagnostics — but that function already
    # moves the matrices to CPU before calling svdvals, so MPS is fine for
    # training even on Apple Silicon.
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def save_checkpoint(model, optimizer, step, run_dir, tag=None):
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    name = f"step_{step}.pt" if tag is None else f"{tag}.pt"
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, os.path.join(ckpt_dir, name))


# ---------------------------------------------------------------------------
# main training entry point
# ---------------------------------------------------------------------------
def train(cfg: Config, progress: bool = True) -> dict:
    torch.manual_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)

    data = make_modular_addition_data(cfg.model.p, cfg.data.train_frac,
                                       cfg.data.seed,
                                       operation=cfg.data.operation).to(device)
    model = GrokkingTransformer(cfg.model).to(device)

    if cfg.train.init_from:
        ckpt = torch.load(cfg.train.init_from, map_location=device)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    # manifold-search style freezing (7.4)
    if cfg.train.freeze_targets:
        frozen = set()
        for param in model.parameters_for_freeze(cfg.train.freeze_targets):
            param.requires_grad_(False)
            frozen.add(id(param))

    optimizer = build_optimizer(model, cfg.train)
    langevin = LangevinInjector(cfg.langevin, model, cfg.train.lr)

    os.makedirs(cfg.train.run_dir, exist_ok=True)
    cfg.save_yaml(os.path.join(cfg.train.run_dir, "config.yaml"))
    logger = MetricLogger(cfg.train.run_dir)

    pcounts = count_parameters(model)
    summary = {
        "param_count": pcounts["__total__"],
        "memorization_step": None,
        "grokking_step": None,
        "grokking_delay": None,
        "final_train_acc": None,
        "final_test_acc": None,
        "n_train": data.n_train,
        "n_test": data.n_test,
    }

    rng = torch.Generator(device="cpu")
    rng.manual_seed(cfg.train.seed + 1234)

    t0 = time.time()
    last_train = {"acc": 0.0, "loss": float("nan"), "margin": 0.0}
    last_test = {"acc": 0.0, "loss": float("nan"), "margin": 0.0}

    for step in range(cfg.train.num_steps + 1):
        # ---- evaluation / logging ----
        do_eval = (step % cfg.train.eval_every == 0) or (step == cfg.train.num_steps)
        if do_eval:
            last_train = evaluate(model, data.train_inputs, data.train_targets)
            last_test = evaluate(model, data.test_inputs, data.test_targets)

            # grokking bookkeeping
            if summary["memorization_step"] is None and \
                    last_train["acc"] >= cfg.train.memorize_threshold:
                summary["memorization_step"] = step
                save_checkpoint(model, optimizer, step, cfg.train.run_dir, tag="memorization")
            if summary["grokking_step"] is None and \
                    last_test["acc"] >= cfg.train.grok_threshold:
                summary["grokking_step"] = step
                save_checkpoint(model, optimizer, step, cfg.train.run_dir, tag="grokking")
                if summary["memorization_step"] is not None:
                    summary["grokking_delay"] = step - summary["memorization_step"]

        do_log = (step % cfg.train.log_every == 0) or (step == cfg.train.num_steps)
        if do_log:
            row = {
                "step": step,
                "train_loss": last_train["loss"],
                "test_loss": last_test["loss"],
                "train_acc": last_train["acc"],
                "test_acc": last_test["acc"],
                "train_margin": last_train["margin"],
                "test_margin": last_test["margin"],
                "elapsed_s": round(time.time() - t0, 2),
            }
            row.update(weight_norms(model))
            if step % cfg.train.diag_every == 0 or step == cfg.train.num_steps:
                row.update(spectral_diagnostics(model))
                row.update(geometry_diagnostics(model))
            logger.log(row)
            if progress:
                print(f"step {step:>7d} | train_acc {last_train['acc']:.3f} "
                      f"test_acc {last_test['acc']:.3f} | "
                      f"train_loss {last_train['loss']:.4f} "
                      f"test_loss {last_test['loss']:.4f}", flush=True)

        do_ckpt = (cfg.train.checkpoint_every and step % cfg.train.checkpoint_every == 0)
        if do_ckpt:
            save_checkpoint(model, optimizer, step, cfg.train.run_dir)

        if step == cfg.train.num_steps:
            break

        # ---- optimization step ----
        model.train()
        if cfg.train.full_batch:
            batches = [(data.train_inputs, data.train_targets)]
        else:
            batches = list(iter_minibatches(data.train_inputs, data.train_targets,
                                            cfg.train.batch_size, generator=rng))

        for xb, yb in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = torch.nn.functional.cross_entropy(logits, yb)
            reg = regularization_loss(model, cfg.reg, step)
            (loss + reg).backward()
            optimizer.step()

            if langevin.active(step, last_train["acc"], last_test["acc"]):
                langevin.inject()

    summary["final_train_acc"] = last_train["acc"]
    summary["final_test_acc"] = last_test["acc"]
    summary["wall_time_s"] = round(time.time() - t0, 2)

    with open(os.path.join(cfg.train.run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    save_checkpoint(model, optimizer, cfg.train.num_steps, cfg.train.run_dir, tag="final")
    logger.close()
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _coerce(value: str):
    """Turn a CLI override string into bool/int/float/list/str."""
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    if value.strip().startswith(("[", "{")):
        # allow list/dict overrides via YAML/JSON-ish syntax, e.g. [hidden,mlp]
        import yaml as _yaml
        try:
            return _yaml.safe_load(value)
        except Exception:
            return value
    try:
        if "." in value or "e" in low:
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"override must be key=value, got {pair!r}")
        key, val = pair.split("=", 1)
        out[key.strip()] = _coerce(val.strip())
    return out


def _load_yaml_with_base(path: str) -> dict:
    """Load a YAML config, recursively merging any ``base:`` parent it names."""
    import yaml

    with open(path) as f:
        d = yaml.safe_load(f) or {}
    base_path = d.pop("base", None)
    if base_path:
        parent = _load_yaml_with_base(base_path)
        d = merge_overrides(parent, d)
    return d


def load_config(path: str | None, overrides: dict) -> Config:
    base = _load_yaml_with_base(path) if path else {}
    merged = merge_overrides(base, overrides)
    return Config.from_dict(merged)


def main():
    ap = argparse.ArgumentParser(description="Train a tiny transformer to grok modular addition.")
    ap.add_argument("--config", type=str, default=None, help="path to YAML config")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.lr=1e-3")
    ap.add_argument("--run-dir", type=str, default=None, help="override train.run_dir")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    overrides = parse_overrides(args.set)
    if args.run_dir:
        overrides["train.run_dir"] = args.run_dir

    cfg = load_config(args.config, overrides)
    summary = train(cfg, progress=not args.quiet)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
