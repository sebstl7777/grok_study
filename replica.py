"""Replica / parallel-tempering-lite search (spec 5.4).

Fork K replicas from a memorized checkpoint, give each a different
temperature / weight_decay / lr / noise target / optimizer, train each for a
short horizon, then rank by validation accuracy and Fourier progress.

    # first get a memorized checkpoint
    python train.py --config configs/baseline.yaml --set train.num_steps=5000

    # then fork replicas from it
    python replica.py --config configs/baseline.yaml \
        --ckpt runs/baseline/checkpoints/memorization.pt \
        --k 16 --steps 8000 --out runs/replicas

This is stochastic search over nearby basins, not exact MCMC.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random

from config import Config
from train import train, _load_yaml_with_base
from config import merge_overrides


# Pools the search samples from. Tweak freely.
TEMPERATURES = [0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4]
WEIGHT_DECAYS = [0.3, 1.0, 3.0]
LRS = [3e-4, 1e-3, 3e-3]
NOISE_TARGETS = ["all", "embedding", "hidden", "unembedding"]
OPTIMIZERS = ["adamw"]  # add "muon" / "sgd" to widen the search


def sample_replica_overrides(rng: random.Random) -> dict:
    temp = rng.choice(TEMPERATURES)
    ov = {
        "train.weight_decay": rng.choice(WEIGHT_DECAYS),
        "train.lr": rng.choice(LRS),
        "train.optimizer": rng.choice(OPTIMIZERS),
    }
    if temp > 0:
        ov.update({
            "langevin.enabled": True,
            "langevin.plateau_trigger": False,
            "langevin.start_step": 0,
            "langevin.temperature": temp,
            "langevin.target": rng.choice(NOISE_TARGETS),
            "langevin.anneal": "linear",
        })
    return ov


def run_replicas(config_path: str, ckpt: str, k: int, steps: int,
                 out_dir: str, seed: int = 0, verbose: bool = False) -> list[dict]:
    base = _load_yaml_with_base(config_path) if config_path else {}
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)

    results = []
    for i in range(k):
        ov = sample_replica_overrides(rng)
        ov["train.init_from"] = ckpt
        ov["train.num_steps"] = steps
        ov["train.seed"] = seed + i
        ov["langevin.burst_steps"] = steps  # anneal across the whole horizon
        run_dir = os.path.join(out_dir, f"replica_{i:02d}")
        ov["train.run_dir"] = run_dir

        cfg = Config.from_dict(merge_overrides(base, ov))
        print(f"[replica {i:02d}] lr={cfg.train.lr} wd={cfg.train.weight_decay} "
              f"opt={cfg.train.optimizer} T={cfg.langevin.temperature if cfg.langevin.enabled else 0}"
              f" target={cfg.langevin.target if cfg.langevin.enabled else '-'}")
        summary = train(cfg, progress=verbose)
        results.append({
            "replica": i,
            "lr": cfg.train.lr,
            "weight_decay": cfg.train.weight_decay,
            "optimizer": cfg.train.optimizer,
            "temperature": cfg.langevin.temperature if cfg.langevin.enabled else 0.0,
            "noise_target": cfg.langevin.target if cfg.langevin.enabled else "none",
            **summary,
        })

    # rank by test accuracy then test loss is not in summary; use final_test_acc
    results.sort(key=lambda r: r.get("final_test_acc", 0.0), reverse=True)
    agg = os.path.join(out_dir, "replica_results.csv")
    keys = sorted({k for r in results for k in r.keys()})
    with open(agg, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"\n[replica] best by final_test_acc:")
    print(json.dumps(results[0], indent=2, default=str))
    print(f"[replica] wrote {agg}")
    return results


def main():
    ap = argparse.ArgumentParser(description="Replica / parallel-tempering-lite search.")
    ap.add_argument("--config", type=str, default="configs/baseline.yaml")
    ap.add_argument("--ckpt", type=str, required=True, help="memorized checkpoint to fork from")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--out", type=str, default="runs/replicas")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    run_replicas(args.config, args.ckpt, args.k, args.steps, args.out,
                 seed=args.seed, verbose=args.verbose)


if __name__ == "__main__":
    main()
