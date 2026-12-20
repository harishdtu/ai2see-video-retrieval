# Stage 1 verification log

| Instruction | Check performed | Decision |
| --- | --- | --- |
| Preserve timestamps relative to the supplied clips. | Read both video headers and inspected OpenCV timestamps at frames 0, 5, 10 and 15. Frame 15 was 500 ms in each video. | Store decoded timestamps directly. Use the sampling rate only to choose frames. |
| Search in a separate process without reading footage. | The synthetic integration test indexed two MP4s, renamed the input directory and launched a second interpreter. Both colors matched the correct source at 0.5 s. | Keep video paths out of the index and separate evidence rendering from search. |
| Use CPU-compatible pretrained CLIP. | Inspected the installed CLIP loader and confirmed that it imports packaging through pkg_resources. | Pin the working setuptools version alongside the model package. |
| Measure peak memory on the local CPU. | The first monitor reported about 4 MB while a child Python process held hundreds of MB. | Discard the launcher-only readings, monitor descendants and repeat the comparison. |
