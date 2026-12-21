# Changelog

## Stage 2

- Compared the frozen global model, local maximum and equal fusion on four videos and 13 prompts.
- Added two overlapping views per frame, legacy index support, paired evidence and a synthetic edge-detail regression test.
- Selected fusion after correcting two misses without losing support on earlier queries.

## Stage 1

- Added timestamp-based MP4 sampling, CPU CLIP encoding, a versioned NumPy index and a separate top-1 search command.
- Added synthetic process tests, lightweight CI, a sampling benchmark and timestamp-checked evidence rendering.
- Recorded predictions and manual observations for the two supplied clips.

## Stage 0

- Documented CLIP training, scoring and expected retrieval limitations.
