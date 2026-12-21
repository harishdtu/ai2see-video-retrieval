# Stage 1 verification log

| Instruction | Check performed | Decision |
| --- | --- | --- |
| Preserve timestamps relative to the supplied clips. | Read both video headers and inspected OpenCV timestamps at frames 0, 5, 10 and 15. Frame 15 was 500 ms in each video. | Store decoded timestamps directly. Use the sampling rate only to choose frames. |
| Search in a separate process without reading footage. | The synthetic integration test indexed two MP4s, renamed the input directory and launched a second interpreter. Both colors matched the correct source at 0.5 s. | Keep video paths out of the index and separate evidence rendering from search. |
| Use CPU-compatible pretrained CLIP. | Inspected the installed CLIP loader and confirmed that it imports packaging through pkg_resources. | Pin the working setuptools version alongside the model package. |
| Measure peak memory on the local CPU. | The first monitor reported about 4 MB while a child Python process held hundreds of MB. | Discard the launcher-only readings, monitor descendants and repeat the comparison. |

## Stage 2

- The request was to freeze the four-video baseline before editing, predict one failure correction and evaluate overlapping crops. I ran the Stage 1 archive and committed the Q08 prediction before spatial inference. I checked the original gym table and the hallway distractor, then compared left and right crop scores at the winning frame.
- I added two views per sample and a fixed equal-weight fusion. The benchmark compared all global vectors, IDs and timestamps with the frozen file and recalculated the 39 winners. Separate searches succeeded after the input directory was renamed. A default-mode rerun produced byte-identical fusion JSON.
- The first pytest collection failed because the ignored frozen archive also contained a copy of the original tests. I scoped discovery to tests/ and reran the suite. All 19 cases passed, including a synthetic peripheral signal missed by center-only scoring and a local distractor reversed by context.
- I inspected the transition around the Q13 prediction. The neighboring frames show seated, rising and upright phases. I retained the exact winner and credited the evidence without claiming the model reasons about motion.

## Stage 3

- Asked to save the previous results and separate query existence from evidence quality. I ran the unchanged Stage 2 CLI and reviewed the four videos. Q19 was a useful check. The reach is visible around 51.5 s even though the top frame at 21 s lacks it. It remains a present query with a retrieval error.
- The fused-score cutoff could not reject either calibration negative while meeting the recall objective. I measured the view gap at the winner and froze both cutoffs before comparing held-out outcomes. The agreement rule retained all seven supported held-out frames and rejected one of two held-out absent prompts.
- I found that the original sheet renderer accessed time_s unconditionally. I added a separate NOT_FOUND branch and checked the seven new evidence panels against the ranked candidates. The CLI now keeps rejected records to exactly two fields. Rejection-disabled inference reproduced the saved baseline with the video directory renamed.

## Stage 4

- Asked to profile 24 prompts before optimizing repeated search. Baseline median encoding took 208.15 ms versus 0.90 ms for the remaining work. I accepted the suggestion to reuse text features, keeping ranking and verification live on every call. All 29 normalized phrase features matched on a cache hit (maximum absolute delta 0). All 24 cached and uncached predictions matched.
- I changed the first ordered matcher after checking the footage. The collection-wide context gate sent the gym request to the hallway and post-ranking rejection discarded a plausible pedestrian. The revised matcher uses clip-relative peaks and tests target agreement before joining. The cutoff stayed fixed. Q05 improved, but Q23 still used an upright customer as evidence of bending. I retained the actual predictions.
- I found a timing error when parser milliseconds exceeded the whole request. A phrase offset had overwritten the start time. I separated the variables, added a timing bound regression test and repeated both temporal profiles. Only the corrected temporal samples are reported.
- I reran the original path on all prompts and matched the frozen baseline. The final search ran with the combined video directory renamed. The evaluation script compares individual calls to CLI batches with absolute score tolerance 1e-5 and requires exact timestamps, IDs and statuses.
