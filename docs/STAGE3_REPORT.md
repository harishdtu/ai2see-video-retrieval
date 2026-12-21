# Stage 3 · When to abstain

**Two false matches rejected, zero present requests lost.** Agreement rejected Q14 and Q20. Q16 and Q18 still passed. The four manually absent requests give very little information about future error rates. Only one of the two successful rejections came from the held-out subset.

[Predictions](../answers.json) · [Before and after](../benchmarks/stage3/comparison.csv) · [New evidence](../evidence/stage3/new_queries.jpg) · [Calibration protocol](STAGE3_CALIBRATION.md) · [Sweep](../benchmarks/stage3/threshold_sweep.csv) · [Metrics](../benchmarks/stage3/metrics.json)

## What was frozen

The published Stage 2 SHA was `cb63aa3b9e709ee42d50324541866fee78c0a132`. Its unchanged CLI ran first on the 20 ordered prompts. I verified the combined MP4 files against the original extracted copies, then checked file stems, dimensions, 30 FPS and 1,800 frames per clip, all 480 sampled timestamps, crop coordinates, batch size, model identifier, weight digest and normalized arrays. The existing 2 FPS index contains 480 global and 960 regional vectors. No indexing was timed or repeated.

The manual labels, split and predictions were frozen in `9185392`. Both thresholds and the selection rule were recorded in `702dc08` before held-out evaluation. [Candidate diagnostics](../benchmarks/stage3/baseline_scores.csv) list the first five frames by fused score. Repeated neighboring frames are allowed. No score margin between neighbors is used.

## Evidence standard

I reviewed all four one-minute clips at two-second intervals, the snack-table area at one-second intervals, Stage 2 evidence, new top hits and selected neighboring frames. Labels concern existence anywhere in the clips. A second field records whether the actual winner shows the complete request. Absence means no matching evidence in this review. Sampling can miss brief events. These are manual judgments, not official ground truth.

The gym has walkers but no observed cyclist. The passing bus is white. No bright yellow motorcycle helmet appears in the reviewed locker corridor. The pink bench has no red bicycle beside it. The pole sign exists in the waiting area although Q15 selected a corridor. For Q19 the customer's hands are down at 21 s. Around 51.5 s the customer's hand meets the seller's across the table. Q17 correctly shows the pale handbag.

There are 16 present and four absent requests, with zero uncertain existence labels. Q10 has ambiguous *frame* support because the person appears to be walking at the selected instant. It receives no retrieval credit. The [review](../benchmarks/stage3/review.csv) documents every decision separately from inference.

## Decision and results

For the highest-ranked fused frame, let G be the center cosine and L the maximum regional cosine. Reject when |G − L| exceeds 0.020022913813591003. Equal values at the boundary pass. Accepted scores remain (G + L) / 2. The [configuration](../configs/rejection.json) stores agreement as the negative gap so both rules use the same lower-bound test. Rejection never substitutes another frame.

| Split | Method | TP | FN | FP | TN | Supported / present |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Calibration | Always accept | 5 | 0 | 2 | 0 | 3/5 |
| Calibration | Absolute | 5 | 0 | 2 | 0 | 3/5 |
| Calibration | Agreement | 5 | 0 | 1 | 1 | 3/5 |
| Held out | Always accept | 11 | 0 | 2 | 0 | 7/11 |
| Held out | Absolute | 9 | 2 | 2 | 0 | 6/11 |
| Held out | Agreement | 11 | 0 | 1 | 1 | 7/11 |
| All, descriptive | Always accept | 16 | 0 | 4 | 0 | 10/16 |
| All, descriptive | Absolute | 14 | 2 | 4 | 0 | 9/16 |
| All, descriptive | Agreement | 16 | 0 | 2 | 2 | 10/16 |

Positive means present. A TP only means the system accepted a present request. With agreement, 10 winners support the request, five present requests return wrong frames (Q05, Q11, Q12, Q15, Q19) and one is ambiguous. The two accepted absent requests are additional errors.

The absolute cutoff discarded Q05 and Q06, including a genuine backpack hit. Agreement preserved all supported answers and improved held-out balanced accuracy from 40.9% for absolute to 75.0%. Held-out precision was 11/12, recall 11/11 and F1 22/23. The evaluation split was used once to select between locked policies and is not an independent final test. Q16 and Q18 demonstrate that both views can agree on a distractor. The rule can also accept two uniformly poor scores or reject a real object visible only in one view. It provides no action or ordering verification.

## CPU cost

Windows, Ryzen 5 3500U, Python 3.10.11, OpenAI CLIP ViT-B/32 and the [Stage 2 environment](../benchmarks/stage2/improved_metrics.json). Index size stayed 2,975,176 bytes. The combined video directory was renamed during both CLI runs. The disabled run matched frozen answers exactly.

| Mode | Cold 20 prompts (s) | Peak worker bytes | Warm p50 / p95 (ms) | Ranking p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 28.519 | 1,671,368,704 | 226.54 / 426.05 | 0.879 / 1.195 |
| Agreement | 35.495 | 1,720,078,336 | 226.61 / 425.89 | 0.871 / 1.314 |

Fresh processes include model load with cached weights. Single cold runs are noisy. Peak working set tracks the largest worker including launcher descendants. Warm measurements share one encoding per query across the two rankings and alternate execution order. After two warm-up passes, ten measured passes yield 200 pairs. Total is encoding plus ranking. [Paired ranking deltas](../benchmarks/stage3/performance.json) were +0.01065 ms median and +0.33696 ms p95. The median of differences can differ from the difference of medians. The decision reuses the winner's two component scores without another text encoding or matrix product.
