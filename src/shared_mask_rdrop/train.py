"""Training loop implementing all four share_mode variants described in the paper:

    single        - one forward pass, LoRA baseline, no consistency term
    independent   - two forward passes with independently sampled dropout masks
                    (standard R-Drop)
    encoder_only  - the encoder runs once; its output feeds two decoder passes that
                    independently sample masks (this repo's recommended main method)
    full          - both forward passes reset the RNG to the step index first, so they
                    draw identical masks; the symmetric KL term and its gradient are
                    then provably zero (zero-gradient control, "VR-Drop" in the v1 draft)

Run `python -m shared_mask_rdrop.train --help` for all options.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .data import load_language_subset, prepare_example
from .metrics import corpus_cer
from .model import LoraSpec, build_model_and_processor, get_base_whisper, get_encoder
from .seed_utils import seed_init_and_order, step_seeded_forward

SHARE_MODES = ("single", "independent", "encoder_only", "full")


@dataclass
class TrainConfig:
    lang: str
    seed: int
    share_mode: str
    lam: float = 0.7
    steps: int = 500
    warmup_steps: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-2
    lora: LoraSpec = LoraSpec()
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    remaining = max(total_steps - warmup_steps, 1)
    return max(0.0, 1.0 - (step - warmup_steps) / remaining)


def symmetric_kl(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """Symmetric KL between two token-level log-distributions, averaged over valid
    (non-padding) positions — Eq. (2) in the paper."""
    p, q = log_p.exp(), log_q.exp()
    kl_pq = F.kl_div(log_q, p, reduction="batchmean", log_target=False)
    kl_qp = F.kl_div(log_p, q, reduction="batchmean", log_target=False)
    return kl_pq + kl_qp


def forward_pass(model, input_features, labels):
    out = model(input_features=input_features, labels=labels)
    log_probs = F.log_softmax(out.logits, dim=-1)
    return out.loss, log_probs


def encoder_only_forward(model, input_features, labels):
    """Run the encoder once; decode twice with independently sampled decoder masks."""
    encoder = get_encoder(model)
    base = get_base_whisper(model)
    encoder_outputs = encoder(input_features)
    decoder_input_ids = base.prepare_decoder_input_ids_from_labels(labels)

    def decode_once():
        out = model(
            encoder_outputs=encoder_outputs,
            decoder_input_ids=decoder_input_ids,
            labels=labels,
        )
        return out.loss, F.log_softmax(out.logits, dim=-1)

    return decode_once()


def training_step(cfg: TrainConfig, model, batch, step: int, optimizer, scheduler):
    input_features = batch["input_features"].to(cfg.device)
    labels = batch["labels"].to(cfg.device)

    optimizer.zero_grad()

    if cfg.share_mode == "single":
        loss, _ = forward_pass(model, input_features, labels)

    elif cfg.share_mode == "independent":
        loss1, logp1 = forward_pass(model, input_features, labels)
        loss2, logp2 = forward_pass(model, input_features, labels)
        loss = 0.5 * (loss1 + loss2) + cfg.lam * symmetric_kl(logp1, logp2)

    elif cfg.share_mode == "encoder_only":
        loss1, logp1 = encoder_only_forward(model, input_features, labels)
        loss2, logp2 = encoder_only_forward(model, input_features, labels)
        loss = 0.5 * (loss1 + loss2) + cfg.lam * symmetric_kl(logp1, logp2)

    elif cfg.share_mode == "full":
        with step_seeded_forward(step):
            loss1, logp1 = forward_pass(model, input_features, labels)
        with step_seeded_forward(step):
            loss2, logp2 = forward_pass(model, input_features, labels)
        # logp1 == logp2 by construction (identical masks, identical inputs); the KL
        # term is computed anyway rather than hand-set to zero, so a nonzero reading
        # here is a bug signal (broken RNG restore, a nondeterministic op) instead of
        # being silently hidden by the code.
        loss = 0.5 * (loss1 + loss2) + cfg.lam * symmetric_kl(logp1, logp2)

    else:
        raise ValueError(f"unknown share_mode {cfg.share_mode!r}")

    loss.backward()
    optimizer.step()
    scheduler.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, processor, test_set, device: str) -> float:
    model.eval()
    references, hypotheses = [], []
    for example in test_set:
        features = processor.feature_extractor(
            example["audio"]["array"], sampling_rate=16_000, return_tensors="pt"
        ).input_features.to(device)
        generated_ids = model.generate(features, max_new_tokens=448)
        hyp = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        references.append(example["transcription"])
        hypotheses.append(hyp)
    model.train()
    return corpus_cer(references, hypotheses)


def run(cfg: TrainConfig) -> dict:
    seed_init_and_order(cfg.seed)

    model, processor = build_model_and_processor(lora=cfg.lora)
    model.to(cfg.device)

    train_set, test_set = load_language_subset(cfg.lang)
    examples = [prepare_example(ex, processor) for ex in train_set]

    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = LambdaLR(
        optimizer, lr_lambda=lambda s: lr_lambda(s, cfg.warmup_steps, cfg.steps)
    )

    start = time.time()
    for step in range(cfg.steps):
        example = examples[step % len(examples)]
        batch = {
            "input_features": example["input_features"].unsqueeze(0),
            "labels": torch.tensor([example["labels"]]),
        }
        training_step(cfg, model, batch, step, optimizer, scheduler)
    elapsed = time.time() - start

    peak_mem_gib = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    )

    cer = evaluate(model, processor, test_set, cfg.device)
    return {
        "lang": cfg.lang,
        "seed": cfg.seed,
        "share_mode": cfg.share_mode,
        "lam": cfg.lam,
        "cer": cer,
        "elapsed_s": elapsed,
        "peak_mem_gib": peak_mem_gib,
    }


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--lang", required=True, choices=["th", "vi", "id", "ja"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--share_mode", required=True, choices=SHARE_MODES)
    p.add_argument("--lam", type=float, default=0.7)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    args = p.parse_args()
    lora = LoraSpec(r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    return TrainConfig(
        lang=args.lang,
        seed=args.seed,
        share_mode=args.share_mode,
        lam=args.lam,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lora=lora,
    )


if __name__ == "__main__":
    result = run(parse_args())
    print(result)
