# Stage 2 prediction before spatial inference

Frozen Stage 1 commit 3b4fadca25fbec445fe79b5f9abbd6ed47a7f35f searched four clips at 2 FPS. Q08 selected V4 at 11.5 s, a hallway table near lockers. The original V3 footage shows silver dispensers on the left-hand table by gym bleachers, including at 45 s. This persistent object is unlikely to have fallen between samples.

The official center crop sees roughly columns 420 through 1499 of a 1920 by 1080 frame. It cuts through the drinks table. The hallway table is near the center. A scene-level match could therefore favor the wrong table. The hydrant in Q07 is outside the center crop even though it happens to be visible in the returned full frame.

Prediction: taking the best cosine over two overlapping full-height square views and averaging it with the original cosine will move Q08 to a visible gym dispenser frame. Failure to do so refutes this top-1 prediction. Compare local alone as a control. Hold the global weight at 0.5, the sampling grid, model and query wording fixed. Evaluate every frame. Two views restore the margins at lower CPU cost than four tiles, without increasing object scale. A maximum creates extra opportunities for spurious matches. Partial views may hurt whole-scene relationships. No reason to expect reliable temporal ordering from this change.
