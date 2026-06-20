"""Optimizers and Langevin noise injection.

- ``build_optimizer`` returns AdamW / SGD / a lightweight Muon.
- ``LangevinInjector`` adds Gaussian noise to selected parameters *after* the
  optimizer step (and therefore after AdamW's decoupled weight decay), per the
  update rule ``theta += sqrt(2 * T * lr) * N(0, I)``.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch

from config import LangevinConfig, TrainConfig
from model import GrokkingTransformer


# ---------------------------------------------------------------------------
# Muon (lightweight)
# ---------------------------------------------------------------------------
def _zeropower_via_newtonschulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize a matrix via the quintic Newton-Schulz iteration.

    Returns approximately ``U V^T`` from the SVD of ``G``. Coefficients follow
    Keller Jordan's Muon implementation.
    """
    assert G.dim() == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Momentum SGD whose 2D-parameter updates are orthogonalized.

    Non-2D parameters (embeddings table is 2D and included; biases/positional
    vectors are 1D) fall back to plain momentum SGD.
    """

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0,
                 nesterov=True, ns_steps=5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0:
                    p.mul_(1 - lr * wd)
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(mom).add_(g)
                upd = g.add(buf, alpha=mom) if group["nesterov"] else buf
                if upd.dim() == 2 and min(upd.shape) > 1:
                    o = _zeropower_via_newtonschulz(upd, group["ns_steps"])
                    # scale to keep update magnitude comparable across shapes
                    scale = math.sqrt(max(upd.shape[0], upd.shape[1]))
                    p.add_(o.to(p.dtype), alpha=-lr * scale)
                else:
                    p.add_(upd, alpha=-lr)
        return loss


def build_optimizer(model: GrokkingTransformer, cfg: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    name = cfg.optimizer.lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, betas=tuple(cfg.betas),
                                 weight_decay=cfg.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum,
                               weight_decay=cfg.weight_decay)
    if name == "muon":
        return Muon(params, lr=cfg.lr, momentum=cfg.momentum,
                    weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


# ---------------------------------------------------------------------------
# Langevin noise injection
# ---------------------------------------------------------------------------
class LangevinInjector:
    """Adds annealed Gaussian noise to selected parameters after each step.

    Tracks a ``local_step`` counter that starts when the burst/window is active,
    used for the simulated-annealing temperature schedule.
    """

    def __init__(self, cfg: LangevinConfig, model: GrokkingTransformer, lr: float):
        self.cfg = cfg
        self.model = model
        self.lr = lr
        self.params = model.parameters_for(cfg.target)
        self.local_step = 0
        self._triggered = False
        self._burst_start: int | None = None

    def _temperature(self) -> float:
        c = self.cfg
        if c.anneal == "exp":
            return c.temperature * math.exp(-c.anneal_decay_rate * self.local_step)
        if c.anneal == "linear":
            horizon = max(1, c.burst_steps)
            return c.temperature * max(0.0, 1.0 - self.local_step / horizon)
        return c.temperature

    def active(self, global_step: int, train_acc: float, test_acc: float) -> bool:
        """Decide whether noise should be injected this step (and update state)."""
        c = self.cfg
        if not c.enabled:
            return False

        if c.plateau_trigger:
            if not self._triggered:
                if train_acc >= c.plateau_train_acc and test_acc <= c.plateau_test_acc:
                    self._triggered = True
                    self._burst_start = global_step
                    self.local_step = 0
                else:
                    return False
            # already triggered: run for burst_steps
            if global_step - (self._burst_start or global_step) >= c.burst_steps:
                return False
            return True

        # fixed window
        start = c.start_step if c.start_step is not None else 0
        end = c.end_step if c.end_step is not None else 10**12
        return start <= global_step < end

    @torch.no_grad()
    def inject(self):
        T = self._temperature()
        if T <= 0:
            self.local_step += 1
            return
        sigma = math.sqrt(2.0 * T * self.lr)
        for p in self.params:
            p.add_(torch.randn_like(p) * sigma)
        self.local_step += 1
