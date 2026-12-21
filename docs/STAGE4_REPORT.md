# Stage 4 · Finding the requested event

## Retrieval and evidence

The CPU pipeline uses OpenAI CLIP ViT-B/32. Each 2 FPS sample has a center view and two overlapping views. The visual score averages center and best regional cosine. Ordinary prompts retain Stage 3 ranking and abstention. A view gap above 0.020022913813591003 fails the agreement test.

A deterministic parser separates the requested event from one before/after clause. Leading clauses reverse the phrase order. “A followed by B” requests A. Unsupported or ambiguous constructions fall back to ordinary ranking. A trailing location can supply context for “there”. Each phrase gets its own embedding.

For a temporal target, screen candidates for agreement, a score of at least 0.16 and proximity within 0.03 of the best target score. Within each clip, scan timestamps forward for earlier context or backward for later context. Maintain a running maximum for each prerequisite, excluding simultaneous frames. Each must clear 0.16, the clip's 90th percentile and its peak minus 0.03. Flat context traces fail. Explicit departures require each context score to fall by at least 0.01. This is a proxy for disappearance. These are heuristics, not calibrated probabilities.

Rank valid sequences by 75% target score plus 25% mean context peak. Return the **target** timestamp or NOT_FOUND if no sequence qualifies. The agreement test operates on visual scores before this combination. A first attempt used collection-wide context thresholds and rejected only after ranking. It selected the wrong setting for Q24 and discarded a plausible Q05 sequence. The revision uses clip-relative context and screens targets first.

## Controlled review

[Comparison](../benchmarks/stage4/comparison.csv) · [Context timestamps](../benchmarks/stage4/temporal_diagnostics.json)

| Supported positive hits | Q01–05 | Q06–13 | Q14–20 | Q21–24 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Stage 3 | 4 | 5 | 1 | 3 | 13 |
| Target phrase alone | 4 | 5 | 1 | 3 | 13 |
| Ordered, with or without cache | 5 | 5 | 1 | 3 | 14 |

Of 20 present requests, 14 hits were supported, five wrong and Q10 ambiguous. No present requests were rejected. Two of four absent requests were rejected. Q16 and Q18 remained false accepts. No supported hit regressed. These judgments use public footage, including neighboring frames, and informed development. They cannot estimate unseen accuracy.

Three of four temporal targets had visual support. Q05 moved from a bus at V2 21 s to a left-moving pedestrian at 52 s after bus and cyclist peaks at 17 and 34 s. Target alone picked a hallway. Q22 shows the bus at 18 s before the cyclist at 34 s. Q24 shows leftward movement at V3 53.5 s with the light-blue person already at the table at 53 s. The context confirms presence rather than the exact arrival instant.

## Repeated-search cost

Windows, Ryzen 5 3500U, CPU, cached weights. All runs used the same four clips, preprocessing, 24 prompts and 2,975,176-byte index (480 frames, 480 global and 960 regional vectors). The inherited two-pass build took about 589.67 s in Stage 2. No new indexing was timed.

| Method | Startup s | Cold CLI s | Warm p50 / p95 ms | Queries/s |
| --- | ---: | ---: | ---: | ---: |
| Stage 3 | 22.46 | 27.95 | 209.09 / 286.21 | 4.68 |
| Ordered | 17.66 | 25.11 | 223.03 / 432.58 | 3.80 |
| Ordered + cache | 20.70 | 25.42 | 0.59 / 12.82 | 398.90 |

Startup includes imports, model and index loading. Cold CLI separately times a fresh batch process. Each resident run warms up once, then times 72 individual requests over three complete passes including parsing, feature lookup or extraction, ranking and verification. Baseline encoding alone took 208.15 ms median. A 128-entry process-local LRU stores text features keyed by model, weights and trimmed text. All measured repeats hit. First-pass median/p95 was 211.09/427.88 ms. Fresh CLI invocations start empty. Caching preserved all answers. [Raw measurements](../benchmarks/stage4/final_metrics.json)

## Two failures

**Q23** “After bending down over a black bag, show the customer upright again with the bag on their shoulder at the snack table.” V4 7.5 s is too early. The 0.5 s context shows an upright customer. Inspection shows bending at 28–35 s and lifting the bag onto the shoulder around 36.5 s. Scene similarity substituted for posture. Track torso angle and bag position across the same person's transition.

**Q19** “Show an exchange across the snack table as the customer in dark sunglasses reaches toward the seller.” At V4 21 s the customer's arms are down. Hands meet across the table around 51.5 s. Clothing and scene cues outweighed motion. A wrist-distance trajectory could verify the reach.

## Reproduce

With the [documented inputs](../README.md), run `python main.py index --videos data/all --out data/spatial`, then `python main.py search --index data/spatial --queries data/stage4/all_public.json --out answers.json` and `python benchmark_final.py`.
