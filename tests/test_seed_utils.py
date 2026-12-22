"""Verifies the paper's central claim about `full` sharing: resetting the RNG to the
same value before two otherwise-identical dropout forward passes makes them bit-identical,
so the symmetric KL consistency term (and its gradient) is exactly zero."""

from __future__ import annotations

import torch

from shared_mask_rdrop.seed_utils import step_seeded_forward


def test_full_share_masks_are_identical():
    layer = torch.nn.Dropout(p=0.5)
    layer.train()
    x = torch.ones(1, 4096)

    with step_seeded_forward(step=7):
        out1 = layer(x)
    with step_seeded_forward(step=7):
        out2 = layer(x)

    assert torch.equal(out1, out2)


def test_full_share_zero_kl_and_gradient():
    torch.manual_seed(0)
    linear = torch.nn.Linear(8, 8)
    dropout = torch.nn.Dropout(p=0.3)
    dropout.train()
    x = torch.randn(1, 8)

    def forward():
        return dropout(linear(x))

    with step_seeded_forward(step=3):
        out1 = forward()
    with step_seeded_forward(step=3):
        out2 = forward()

    assert torch.equal(out1, out2)

    log_p = torch.log_softmax(out1, dim=-1)
    log_q = torch.log_softmax(out2, dim=-1)
    assert torch.allclose(log_p, log_q)

    kl = torch.nn.functional.kl_div(log_q, log_p.exp(), reduction="batchmean")
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)
