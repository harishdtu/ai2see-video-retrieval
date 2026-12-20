# Stage 1 · Finding a moment

**Four of five supplied prompts had visible supporting evidence at both rates.** This is a manual review of the supplied examples. There are no independent ground-truth intervals here, so the count cannot estimate unseen accuracy or timestamp error.

## Evidence review

Each cell gives the file stem and seconds from the clip start. I checked the exact hits and adjacent frames 0.5 s before and after. For both runs, the pixels obtained by seeking to each answer matched a sequential decode at the corresponding frame before resizing and JPEG encoding.

| Query | 1 FPS | 2 FPS (submitted) | What is visible at both rates |
| --- | --- | --- | --- |
| Q01 | V1 47 | V1 47 | Supported. Several rows of benches and waiting passengers are visible indoors. |
| Q02 | V2 20 | V2 18.5 | Supported. The large white bus moves right relative to the parked red SUV. |
| Q03 | V2 34 | V2 35.5 | Supported. The rider moves right through the parking aisle. At 35.5 s both wheels are visible just before the SUV occludes the rider. |
| Q04 | V1 11 | V1 8.5 | Supported. A person sits at the right end of the pink bench beside the rear window. |
| Q05 | V2 19 | V2 19 | Miss. A large bus occupies the foreground. The requested left-moving pedestrian is absent from the reviewed interval. |

### Why Q05 matters

The bus remains in view from 18.5 to 19.5 s. Both rates pick the same wrong frame, even though Q05 asks for a later event. A plausible explanation is that naming a visually dominant bus raises similarity even when the text says it has gone. An independent still also provides weak evidence for direction and has no record of earlier events.

A diagnostic for later work would compare scores on the frozen index with and without the clause naming the departed objects. If the clause drives the error, removing it should reduce the rank of bus frames relative to pedestrian frames. This would test wording sensitivity only. It could not demonstrate temporal understanding. No prompt edits or timestamp overrides were used here.

## Sampling decision

Each 60 s clip has 1,800 frames at 30 FPS and 1920 × 1080. At 2 FPS, one frame in 15 is encoded. With regular sampling an event lasting less than 0.5 s can fall between samples. At 1 FPS that blind interval grows to a second. Both rates captured the observed moving subjects. The 2 FPS cyclist hit shows the rider closer to the parked SUV, and the denser grid gives more opportunities to catch short events on new clips.

Keep **2 FPS** as the coverage-oriented baseline. It doubles the vector count with no observed change in the number of supported answers. Use 1 FPS when indexing cost matters more. No 4 FPS run was needed to establish this trade-off within the time budget.

## Measurement protocol

- Windows, AMD Ryzen 5 3500U, CPU inference, four PyTorch threads maximum, batch of four frames. OpenAI ViT-B/32 produces 512-dimensional vectors. The [benchmark file](../benchmarks/stage1.json) records versions, the weight digest and unrounded byte counts.
- Run `python benchmark.py` from this checkpoint with cached weights. Each rate gets a fresh index process and a fresh five-query search process. Wall times include Python startup, model loading and file I/O. They exclude initial weight download and contact sheet generation. A fresh process may benefit from the OS file cache.
- Warm measurements hold model and index in memory. Two passes over the five queries warm up the model. Ten more passes yield 50 individual timings per rate. Encoding includes tokenization. Ranking includes normalization, matrix multiplication, argmax and result construction. Percentiles are computed separately, so component percentiles need not sum to the total.
- Memory is the largest observed per-process Windows peak working set among the launcher and its descendants, polled every 200 ms. It excludes the benchmark parent. The initial timing pass measured only the launcher and was discarded. The reported run uses the corrected monitor.
- The experiment always runs 2 FPS first. Single-run wall times can vary with caching, memory pressure and background work. Ranking requires a scan of all stored vectors. At this scale no approximate index is necessary.

## Reproduction checks

The saved index contains no video paths. Renaming the extracted video directory and running a new search process reproduced the 2 FPS JSON byte for byte. The [contact sheet](../contact_sheet.jpg) uses the model predictions unchanged. Only those five retrieved images are published. See [MEVA attribution](../CREDIT.txt).
