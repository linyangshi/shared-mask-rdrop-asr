"""Whisper-small + LoRA construction, plus robust lookups through the PEFT wrapper."""

from __future__ import annotations

from dataclasses import dataclass

from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor


@dataclass
class LoraSpec:
    r: int = 32
    alpha: int = 64
    dropout: float = 0.1
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")


def build_model_and_processor(
    base_model: str = "openai/whisper-small",
    lora: LoraSpec = LoraSpec(),
):
    """Load Whisper-small, freeze it, and attach a LoRA adapter on q_proj/v_proj.

    Matches the paper's setup: rank 32, alpha 64, dropout 0.1 on the attention
    query/value projections, base weights frozen, only the adapter trained.
    """
    processor = WhisperProcessor.from_pretrained(base_model)
    model = WhisperForConditionalGeneration.from_pretrained(base_model)

    peft_config = LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=list(lora.target_modules),
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, processor


def get_encoder(model):
    """Locate the underlying Whisper encoder through PEFT's wrapping.

    Tries `.encoder` first, then walks down through `.model` / `.base_model`, since the
    exact nesting differs a bit across `peft` versions.
    """
    candidate = model
    for _ in range(5):
        if hasattr(candidate, "encoder"):
            return candidate.encoder
        if hasattr(candidate, "model"):
            candidate = candidate.model
            continue
        if hasattr(candidate, "base_model"):
            candidate = candidate.base_model
            continue
        break
    raise AttributeError("could not locate encoder on wrapped model")


def get_base_whisper(model):
    """Locate the object that still has `prepare_decoder_input_ids_from_labels`
    (lost on the outer PEFT wrapper in some versions)."""
    candidate = model
    for _ in range(5):
        if hasattr(candidate, "prepare_decoder_input_ids_from_labels"):
            return candidate
        if hasattr(candidate, "model"):
            candidate = candidate.model
            continue
        if hasattr(candidate, "base_model"):
            candidate = candidate.base_model
            continue
        break
    raise AttributeError("could not locate base Whisper model for decoder-id prep")
