# Pre-experiment expectations

The unchanged Stage 3 run returns the bus at 21 s for Q05 and the waiting area at 3.5 s for Q23. The V2 pedestrian moves left near 55 s. The V4 customer bends around 30 s and stands up again around 36 s. Independent retrieval can match the prior event or an unrelated object. I predict that separate target and context evidence with same-video ordering will recover at least one of those two misses. Q22 and Q24 already have plausible hits, so check both for regressions. Q21 is spatial and should retain its original answer.

Compare target-only wording with an ordered join. Require strong context relative to its own score distribution and a lower score at the target for explicit departures. A decline is only a proxy. Favor the requested event over the context. Keep the original view-gap cutoff on visual evidence only. No per-query overrides.

The 72 baseline calls took a median 209.09 ms including 208.15 ms for encoding. Test a bounded, model-scoped text feature cache. Expect identical decisions and lower repeated latency, without assuming first-time requests speed up.
