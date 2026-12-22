"""RNG control for the shared-mask forward passes.

The paper's zero-gradient control ("full" sharing) resets every RNG the model's dropout
layers draw from to the same value before each of the two forward passes in a training
step. If the model and inputs are otherwise identical, this reproduces identical dropout
masks and therefore identical outputs: the symmetric KL consistency term, and its gradient,
are then provably zero. This module provides that reset plus a couple of small helpers used
by every share_mode.
"""

from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch


def set_full_seed(seed: int) -> None:
    """Reset python/numpy/torch (CPU + all CUDA devices) RNGs to `seed`.

    Deterministic op selection is NOT enabled here (that is a separate,
    throughput-costly torch.use_deterministic_algorithms(True) switch) — this only
    controls dropout mask sampling, which is what the paper's zero-gradient argument
    needs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def step_seeded_forward(step: int) -> Iterator[None]:
    """Reset every RNG to `step` for the duration of the wrapped forward pass.

    Call this immediately before *each* of the two forward passes in `full` share_mode,
    with the same `step` both times, so the two passes draw identical dropout masks.
    """
    set_full_seed(step)
    try:
        yield
    finally:
        # Nothing to restore: the next step's call reseeds again before use. Leaving the
        # RNG in this state deliberately means a crash/restart at a given step is itself
        # reproducible.
        pass


def seed_init_and_order(seed: int) -> None:
    """Seed used once per run for LoRA init and example-order shuffling.

    This is a *different* seed role than `step_seeded_forward`: it is set once at the
    start of training (see train.py), not reset every step.
    """
    set_full_seed(seed)
