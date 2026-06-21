"""Modular addition dataset over the cyclic group Z_p.

Each example is the token sequence ``[a, b, =]`` with target ``(a + b) mod p``.
The "=" token id is ``p`` so the vocabulary is ``{0, ..., p}`` of size ``p + 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ModAddData:
    p: int
    equals_token: int
    train_inputs: torch.Tensor   # (n_train, 3) long
    train_targets: torch.Tensor  # (n_train,)   long
    test_inputs: torch.Tensor    # (n_test, 3)  long
    test_targets: torch.Tensor   # (n_test,)    long

    def to(self, device) -> "ModAddData":
        return ModAddData(
            p=self.p,
            equals_token=self.equals_token,
            train_inputs=self.train_inputs.to(device),
            train_targets=self.train_targets.to(device),
            test_inputs=self.test_inputs.to(device),
            test_targets=self.test_targets.to(device),
        )

    @property
    def n_train(self) -> int:
        return self.train_inputs.shape[0]

    @property
    def n_test(self) -> int:
        return self.test_inputs.shape[0]


def make_modular_addition_data(
    p: int = 113,
    train_frac: float = 0.3,
    seed: int = 0,
    operation: str = "add",
) -> ModAddData:
    """Build the full p*p table of (a, b) pairs and split once into train/test.

    The split is deterministic given ``seed``.
    ``operation`` controls the group law: "add" → (a+b)%p, "subtract" → (a-b)%p.
    """
    equals_token = p

    a = torch.arange(p).repeat_interleave(p)  # (p*p,)
    b = torch.arange(p).repeat(p)             # (p*p,)
    eq = torch.full_like(a, equals_token)

    inputs = torch.stack([a, b, eq], dim=1)   # (p*p, 3)
    if operation == "subtract":
        targets = (a - b) % p
    else:
        targets = (a + b) % p                  # default

    n = inputs.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)

    n_train = int(round(train_frac * n))
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    return ModAddData(
        p=p,
        equals_token=equals_token,
        train_inputs=inputs[train_idx].contiguous(),
        train_targets=targets[train_idx].contiguous(),
        test_inputs=inputs[test_idx].contiguous(),
        test_targets=targets[test_idx].contiguous(),
    )


def iter_minibatches(inputs: torch.Tensor, targets: torch.Tensor, batch_size: int,
                     generator: torch.Generator | None = None):
    """Yield shuffled minibatches for one epoch."""
    n = inputs.shape[0]
    idx = torch.randperm(n, generator=generator, device=inputs.device)
    for start in range(0, n, batch_size):
        sel = idx[start:start + batch_size]
        yield inputs[sel], targets[sel]
