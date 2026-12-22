# shared-mask-rdrop-asr

Reference implementation for the shared-mask consistency training framework described in
"低资源语音识别微调中的VR-Drop共享掩码机制" (VR-Drop: Shared Dropout Masks in Low-Resource
Speech Recognition), revised per the 2026-12-22 review.

## What changed from the first draft

The original VR-Drop reset the RNG to the step index before *both* forward passes, so the
two passes are literally identical: same dropout masks, same outputs, symmetric KL == 0,
zero gradient from the consistency term. That is a useful **control** (it proves the
consistency loss is correctly wired), but it is not itself a training method — it is
single-forward cross-entropy run twice.

This repo implements sharing as a single configurable axis, `--share_mode`:

| `share_mode`   | Encoder masks | Decoder masks | Consistency term | Role |
|---|---|---|---|---|
| `single`       | one forward only | one forward only | none | LoRA baseline |
| `independent`  | resampled each pass | resampled each pass | positive KL | standard R-Drop baseline |
| `encoder_only` | computed **once**, reused | resampled each pass | positive KL | **main method** — cheaper R-Drop |
| `full`         | seed reset to step index before each pass | seed reset to step index before each pass | KL ≡ 0 | zero-gradient control |

`encoder_only` is the recommended default: the encoder (30 s / 1500 frames) is the expensive
part of a forward pass, so only running it once and letting the two decoder branches sample
independent masks keeps a real (non-zero) consistency gradient while cutting wall-clock time.

## Status

This is a clean reference implementation of the training loop and the three sharing modes,
written to match the methodology in the paper (Whisper-small + LoRA on query/value
projections, r=32, alpha=64, dropout=0.1, AdamW, 500 steps, batch size 1, linear warmup then
decay, FLEURS data with seed 1729 for the train/test subsample). It has **not** been run end
to end here — plug in real FLEURS access and a GPU and point `scripts/run_main_experiment.sh`
at it. Numbers already reported in the paper draft were produced by an earlier,
not-yet-recovered codebase; treat anything this repo prints as a fresh run, not a
reproduction of those exact figures, until re-validated.

## Layout

```
src/shared_mask_rdrop/
  seed_utils.py   shared/independent dropout-mask control, step-indexed seeding
  model.py        Whisper-small + LoRA construction, robust encoder/base-model lookup
  data.py         FLEURS sampling (seed 1729, 500 train / 100 test per language)
  metrics.py      CER with NFC normalization, casefold, whitespace collapse
  train.py        training loop, all four share_mode variants
tests/
  test_seed_utils.py   verifies full-share forwards are bit-identical -> KL == 0
configs/
  encoder_only_id.yaml example config for the main method, Indonesian
scripts/
  run_main_experiment.sh loops over languages/seeds/share_modes
```

## Quick start

```bash
pip install -e .
python -m shared_mask_rdrop.train --lang id --seed 42 --share_mode encoder_only --lam 0.7
```

## License

MIT
