# Semantic video retrieval with CLIP

Search a local collection of MP4s by natural language. Each query returns the single highest-scoring sampled frame across all clips. See the [predictions](answers.json), [contact sheet](contact_sheet.jpg), [manual review](docs/STAGE1_REPORT.md) and [Stage 0 research](docs/RESEARCH.md).

## Run on CPU

Tested on Windows with Python 3.10.11. From the repository root in PowerShell, create a virtual environment and select it for this shell.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install -r requirements.txt
```

Put authorized MP4s directly in `videos/` and the JSON query array in `queries.json`. Each query has nonempty string fields `id` and `text`. The first invocation downloads OpenAI ViT-B/32 weights (~338 MiB) to `cache/`. Keep the cache for offline reuse.

```sh
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python sheet.py --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
```

All input and output paths are configurable. Only indexing and sheet rendering read videos. Rebuild the index when clips, sampling or model settings change.

## How it works

```mermaid
flowchart LR
    V[Local video] --> F[Timestamped frames] --> I[Image encoder] --> X[Unit vectors with source and time]
    Q[Text query] --> T[Text encoder] --> Y[Unit vector]
    X --> S[Cosine ranking]
    Y --> S
    S --> R[Top frame per query]
```

OpenCV advances sequentially and materializes RGB images at the first frame on or after each sampling boundary. The default is `--fps 2 --batch 4`. Each filename stem becomes the video ID. Timestamps are MP4 presentation times in seconds. Clips need increasing timestamps and reliable frame counts.

[OpenAI CLIP](https://github.com/openai/CLIP) supplies the resize, center crop, normalization, tokenizer and pretrained encoders through the pinned openai-clip package. PyTorch runs inference on up to four CPU threads. Long prompts are truncated to CLIP's 77-token context. The versioned `frames.npz` stores normalized float32 vectors, IDs, times, model and weight identifiers, batch size and sampling rate.

Search embeds up to 16 prompts per batch and computes all cosine scores by matrix multiplication. Higher scores mean closer alignment on a scale of −1 to 1. They are not probabilities. Exact ties select the first sorted filename and then the earliest sampled frame. Every query gets a winner, even if the event is absent. A still image cannot establish event order.

## Reproduce the comparison

Extract the authorized package under `data/` so it contains `videos/` and `queries.json`. Keep footage local. The [dataset credit](CREDIT.txt) covers the excerpts used to create the resized, labeled sheet.

```sh
python -m pytest -q
ruff check .
python benchmark.py
```

The benchmark writes both indexes and predictions under `artifacts/` and timings to [stage1.json](benchmarks/stage1.json). CI exercises the CLI with a synthetic encoder and generated MP4s. It needs neither weights nor private clips.

## Measured performance

Windows, Ryzen 5 3500U, two 60-second clips, OpenAI ViT-B/32 on CPU. Cold search includes startup and all five queries with cached weights. Warm percentiles cover 50 individual queries after two warm-up passes.

| FPS | Frames | Index bytes | Build (s) | Cold (s) | Warm p50 / p95 (ms) | Visible evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 120 | 249,942 | 92.886 | 30.825 | 256.84 / 336.24 | 4/5 |
| 2 (default) | 240 | 497,622 | 131.173 | 30.097 | 255.21 / 327.13 | 4/5 |

The default halves the sampling interval for short events at the cost of 38.287 extra indexing seconds here. The five examples show no gain in the manual count. Both rates returned a visible bus for Q05 despite the request for a pedestrian after its departure. These observations do not estimate unseen performance. At 2 FPS median text encoding took 254.85 ms and median ranking 0.318 ms.
