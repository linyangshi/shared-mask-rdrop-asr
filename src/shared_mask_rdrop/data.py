"""FLEURS sampling: 500 labeled train recordings + 100 test recordings per language,
drawn with a fixed shuffle seed so every method/seed/share_mode trains and evaluates on
the same subset for a given language."""

from __future__ import annotations

from datasets import Audio, load_dataset

SAMPLE_SEED = 1729
N_TRAIN = 500
N_TEST = 100
SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 30

# FLEURS language codes used in the paper.
LANGUAGES = {
    "th": "th_th",
    "vi": "vi_vn",
    "id": "id_id",
    "ja": "ja_jp",
}


def load_language_subset(lang: str):
    """Return (train_subset, test_subset) for one of LANGUAGES' keys.

    Both splits are shuffled with SAMPLE_SEED before truncation, so the same 500/100
    recordings are used regardless of which share_mode or training seed is running —
    only the training seed should vary between runs, not the data.
    """
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language key {lang!r}; choose from {sorted(LANGUAGES)}")
    fleurs_code = LANGUAGES[lang]

    train = load_dataset("google/fleurs", fleurs_code, split="train")
    test = load_dataset("google/fleurs", fleurs_code, split="test")

    train = train.shuffle(seed=SAMPLE_SEED).select(range(min(N_TRAIN, len(train))))
    test = test.shuffle(seed=SAMPLE_SEED).select(range(min(N_TEST, len(test))))

    train = train.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    test = test.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    return train, test


def prepare_example(example, processor, max_label_len: int = 448):
    audio = example["audio"]
    inputs = processor.feature_extractor(
        audio["array"], sampling_rate=SAMPLE_RATE, return_tensors="pt"
    )
    labels = processor.tokenizer(
        example["transcription"], truncation=True, max_length=max_label_len
    ).input_ids
    return {
        "input_features": inputs.input_features[0],
        "labels": labels,
    }
