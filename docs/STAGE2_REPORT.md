# Stage 2 · Small objects and interactions

**Equal fusion corrected two misses without losing a supported result.** The frozen baseline supported 7 of 13 prompts, local maximum 8, and fusion 9. Both corrections came on new questions. This is a manual review of this collection, with one reviewer and no independent reference intervals. The counts do not estimate performance on unseen clips.

[Prediction recorded before spatial inference](STAGE2_HYPOTHESIS.md) · [All scores, timestamps and verdicts](../benchmarks/stage2/comparison.csv) · [Original prompts](../evidence/stage2/before_after_original.jpg) · [New prompts](../evidence/stage2/before_after_new.jpg)

## Design and controls

I ran an archive of commit `3b4fadca25fbec445fe79b5f9abbd6ed47a7f35f` before editing retrieval. Commit `18ebc4f` records the prediction and four-video baseline. All methods searched the same 480 samples from four one-minute, 30 FPS clips. Three clips are 1920 × 1080 and the fourth is 1920 × 1072. Text, pretrained ViT-B/32 weights, official preprocessing, 2 FPS sampling and batch size four stayed fixed.

The baseline passes the full image through CLIP's standard transform, which only retains its center square. Two additional views start at opposite ends of the long axis. Each spans the short dimension and at least 55% of the long one. The 1080p views overlap by 240 pixels. Very wide views get square padding to avoid distortion. On square inputs both regions coincide, so they add no coverage. This choice restores edge context cheaply compared with a four-tile grid, but does not magnify the central area.

The second pass reused the frozen vectors after source name, size and modification-time checks. It validates model, weights, sampling and every ordered (video ID, time) pair. A row of the local tensor contains two 512-dimensional vectors tied to the same global row. The corresponding two half-open pixel boxes are stored in left, top, right, bottom order. These are retrieval regions, not detections. The submitted indexer builds its own globals before extending them. Rebuild after any source changes.

For every frame, let G be the center cosine and L the larger of the two regional cosines. Compare G, L and (G + L) / 2. Every frame competes and exact ties take the first sorted file and timestamp. The weight was fixed in advance. The maximum gives distractors extra chances, so scores across modes are not calibrated against each other. No threshold, detector, action logic or query-specific rule was added.

## Manual review

Credit requires visible target attributes and relations. For actions I inspected neighboring images about half a second apart where available, with closer views of uncertain details. An ambiguous prediction earns no credit. No diagnostic frame replaces a top-ranked result.

| Method | Q01–05 | Q06–13 | Supported | Ambiguous | Misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | 4/5 | 3/8 | 7 | 1 | 5 |
| Local | 4/5 | 4/8 | 8 | 0 | 5 |
| Fusion | 4/5 | 5/8 | 9 | 1 | 3 |

- **Q01–Q05.** The four-video baseline kept all five original winners. Fusion moved all five timestamps. Benches, the moving bus, the cyclist and the seated person remain visible. Q05 still selects a bus before its departure. No earlier supported answer regressed.
- **Q06–Q09.** The backpack, hydrant and snack packets remain visible. The hydrant falls outside the original center crop, so a successful baseline hit may reflect parking-lot context alone. Q08 moved from the hallway to gym dispensers as predicted. At V3 47 s the left crop scored 0.26346 versus 0.22929 on the right. Its fused score of 0.25638 beat the hallway frame's fused 0.25263. This supports the coverage hypothesis without proving which pixels drove CLIP.
- **Q10.** At 0 and 11 s the person in red is upright left of the chairs but appears to be walking. I marked standing ambiguous in both cases. The local-only result at 30.5 s overlaps the chair block horizontally and misses the requested relationship.
- **Q11–Q12.** A dark jacket in the waiting area fails to show bending over the requested bag. The original hallway footage around 30 s shows the floor-bag interaction. For Q12 all three hits show a person near chairs, away from the drinks. The gym footage around 45 s shows a reach at the table. These diagnostic examples illustrate why matching a scene cannot verify an interaction.
- **Q13.** Global and local alone chose an already upright person at 58 and 59.5 s. Fusion selected 9.5 s. From 9 through 10 s the blue-shirted person moves from seated to upright. The transition scored 0.28485 under fusion versus 0.28255 for the baseline winner under that same rule. This narrow win is fragile. Only manual review checked the motion.

## Cost and reproducibility

Windows, AMD Ryzen 5 3500U, CPU, up to four PyTorch threads. See [global](../benchmarks/stage2/baseline_metrics.json), [local](../benchmarks/stage2/local_metrics.json) and [fusion](../benchmarks/stage2/improved_metrics.json) for exact versions, weight digest, memory and times.

| Method | Build s | Index bytes | Cold 13 prompts s | Warm p50 / p95 ms | Encode p50 ms | Rank p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 215.703 | 992982 | 20.213 | 211.17 / 312.62 | 210.81 | 0.378 |
| Local | ~589.668 | 2975176 | 30.907 | 225.45 / 442.70 | 224.75 | 0.733 |
| Fusion | ~589.668 | 2975176 | 31.394 | 247.80 / 455.38 | 246.86 | 0.979 |

The spatial rows share one index. The total sums the fresh baseline and a separately launched 960-crop pass (~373.965 s measured from process creation to observed exit). It is not a timing of the single-command build. The peak Windows working set of the largest worker was 1.60 GiB for each indexing pass. Search peaked at 1.60, 1.59 and 1.60 GiB respectively. The crop monitor attached after launch and read the worker's lifetime high-water mark. The reproduction harness starts monitoring at launch.

Cold times include process startup and cached model loading. Warm timings use two warm-up passes and ten measured passes of 13 single prompts each. The same text encoder dominates every method. Differences in its timings indicate run variability, so avoid attributing the whole latency difference to fusion. Search succeeded with the combined video directory renamed. The benchmark checked equality of every reused vector, ID and timestamp, then recomputed all winners. See [setup and reproduction](../README.md).
