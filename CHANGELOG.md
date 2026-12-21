# Changelog

## Stage 4

- Added event parsing, strict same-video ordering, departure checks and optional diagnostics.
- Added a bounded text feature cache, single-query timing samples and uncached controls.
- Reviewed all 24 prompts. Ordered retrieval recovered the later pedestrian and still missed the bag transition.

## Stage 3

- Added view-agreement rejection, a fused-score comparison and an opt-out for previous runs.
- Preserved the frozen baseline for 20 prompts, split, review, calibration sweep and CPU measurements.
- Updated the evidence renderer to handle rejected rows without a timestamp.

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
