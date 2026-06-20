"""Run sweeps over a base config.

A sweep YAML looks like:

    base: configs/baseline.yaml      # optional base config
    out_dir: runs/init_sweep         # parent dir for all runs
    seeds: [0, 1, 2]                 # optional; expands the grid
    grid:                            # cartesian product of these lists
      model.init_std: [0.002, 0.01, 0.02]
      train.optimizer: [adamw]

Each grid point x seed becomes one run directory under out_dir, and a
``sweep_results.csv`` aggregates the summaries (memorization/grokking steps).

    python experiments.py --sweep configs/init_sweep.yaml
    python experiments.py --sweep configs/init_sweep.yaml --dry-run
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os

import yaml

from config import Config, merge_overrides
from train import train, _load_yaml_with_base


def _slug(value) -> str:
    s = str(value).replace(".", "p").replace("-", "m")
    return "".join(ch if ch.isalnum() or ch == "p" else "_" for ch in s)


def expand_grid(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    keys = list(grid.keys())
    value_lists = [grid[k] if isinstance(grid[k], list) else [grid[k]] for k in keys]
    combos = []
    for values in itertools.product(*value_lists):
        combos.append(dict(zip(keys, values)))
    return combos


def load_base(path: str | None) -> dict:
    if not path:
        return {}
    return _load_yaml_with_base(path)


def run_sweep(sweep_path: str, dry_run: bool = False, quiet: bool = True) -> list[dict]:
    with open(sweep_path) as f:
        spec = yaml.safe_load(f) or {}

    base = load_base(spec.get("base"))
    out_dir = spec.get("out_dir", "runs/sweep")
    seeds = spec.get("seeds", [base.get("train", {}).get("seed", 0)])
    grid = spec.get("grid", {})

    os.makedirs(out_dir, exist_ok=True)
    combos = expand_grid(grid)

    results = []
    for combo in combos:
        for seed in seeds:
            overrides = dict(combo)
            overrides["train.seed"] = seed
            overrides["data.seed"] = seed

            name_parts = [f"{k.split('.')[-1]}_{_slug(v)}" for k, v in combo.items()]
            name_parts.append(f"seed_{seed}")
            run_name = "__".join(name_parts) if name_parts else f"seed_{seed}"
            run_dir = os.path.join(out_dir, run_name)
            overrides["train.run_dir"] = run_dir

            merged = merge_overrides(base, overrides)
            cfg = Config.from_dict(merged)

            print(f"[sweep] {run_name}")
            if dry_run:
                results.append({"run": run_name, **combo, "seed": seed})
                continue

            summary = train(cfg, progress=not quiet)
            results.append({"run": run_name, **combo, "seed": seed, **summary})

    if not dry_run and results:
        agg_path = os.path.join(out_dir, "sweep_results.csv")
        keys = sorted({k for r in results for k in r.keys()})
        with open(agg_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in results:
                writer.writerow(r)
        print(f"[sweep] wrote {agg_path}")
        print(json.dumps(results, indent=2, default=str))
    return results


def main():
    ap = argparse.ArgumentParser(description="Run a config sweep.")
    ap.add_argument("--sweep", required=True, type=str)
    ap.add_argument("--dry-run", action="store_true", help="list runs without training")
    ap.add_argument("--verbose", action="store_true", help="show per-step progress")
    args = ap.parse_args()
    run_sweep(args.sweep, dry_run=args.dry_run, quiet=not args.verbose)


if __name__ == "__main__":
    main()
