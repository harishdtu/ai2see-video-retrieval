# Semantic video retrieval with CLIP

Search MP4s by natural language. Each query returns one frame from the entire collection. Stage 2 combines the original CLIP view with two overlapping views per frame.

[13 answers](answers.json) · [Original queries](evidence/stage2/before_after_original.jpg) · [New queries](evidence/stage2/before_after_new.jpg) · [Stage 2 report](docs/STAGE2_REPORT.md) · [Per-query review](benchmarks/stage2/comparison.csv)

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
    V[Local video] --> F[Timestamped frames] --> I[CLIP center and two overlapping views] --> X[Unit vectors with source and time]
    Q[Text query] --> T[Text encoder] --> Y[Unit vector]
    X --> S[Mean of center and best local cosine]
    Y --> S
    S --> R[Top frame per query]
```

OpenCV advances sequentially and materializes RGB images at the first frame on or after each sampling boundary. The default is `--fps 2 --batch 4`. Each filename stem becomes the video ID. Timestamps are MP4 presentation times in seconds. Clips need increasing timestamps and reliable frame counts.

[OpenAI CLIP](https://github.com/openai/CLIP) supplies the resize, center crop, normalization, tokenizer and pretrained encoders through the pinned openai-clip package. PyTorch runs inference on up to four CPU threads. Long prompts are truncated to CLIP's 77-token context. The versioned `frames.npz` stores normalized float32 vectors, IDs, times, model and weight identifiers, batch size and sampling rate.

Search embeds up to 16 prompts per batch and computes all cosine scores by matrix multiplication. The default score averages the original cosine and the maximum of two regional cosines. Higher values indicate closer alignment on a scale of −1 to 1. They are not probabilities. Exact ties select the first sorted filename and then the earliest sampled frame. Every query gets a winner, even if the event is absent. A still image cannot establish event order.

## Stage 2 comparison

The default index adds regions in a second streaming pass. Each frame row owns two local vectors and two pixel rectangles. Use `--views global` for a smaller index. Search accepts `--mode global`, `--mode local` or `--mode fusion`. With no flag, a legacy index uses global scoring and a spatial index uses fusion. Requesting regions explicitly on a legacy index raises an error.

| Method | Original | New | Total supported | Index bytes | Warm p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | 4/5 | 3/8 | 7/13 | 992,982 | 211.17 / 312.62 |
| Local maximum | 4/5 | 4/8 | 8/13 | 2,975,176 | 225.45 / 442.70 |
| Equal fusion | 4/5 | 5/8 | 9/13 | 2,975,176 | 247.80 / 455.38 |

Manual review credits visible evidence only. Q10 remains ambiguous for global and fusion. Indexing took 215.703 s for global and approximately 373.965 s more to add regions in a separate process. See the [measurement protocol and limitations](docs/STAGE2_REPORT.md).

### Reproduce on Windows

Extract the first package under `data/` and the second under `data/stage2/`. Keep the [MEVA credit](CREDIT.txt) with the clips. After installation, run these commands from the repository root. Use a fresh output directory for each new collection.

```powershell
New-Item -ItemType Directory -Force data/all | Out-Null
Copy-Item data/videos/*.mp4,data/stage2/videos/*.mp4 data/all
python -c "import json,pathlib; p=pathlib.Path('data'); (p/'all.json').write_text(json.dumps(json.loads((p/'queries.json').read_text())+json.loads((p/'stage2/queries.json').read_text())))"
python main.py index --videos data/all --out index
python main.py search --index index --queries data/all.json --out answers.json
python -m pytest -q
ruff check .
ruff format --check .
```

For a separate timed rebuild of the three configurations, run `python benchmark_spatial.py`. This overwrites the Stage 2 benchmark predictions and metrics. Run `python compare.py` to render paired sheets from the reviewed predictions. The renderer checks the saved review against the answers. Re-review changed predictions before updating the CSV. The sheets contain resized, labeled excerpts.

## Stage 1 archive

The [original checkpoint](https://github.com/harishdtu/ai2see-video-retrieval/tree/3b4fadca25fbec445fe79b5f9abbd6ed47a7f35f) preserves the five answers, [contact sheet](contact_sheet.jpg), [report](docs/STAGE1_REPORT.md), [research notes](docs/RESEARCH.md) and [measurements](benchmarks/stage1.json). Run `python benchmark.py` for the original two-video sampling comparison. CI uses synthetic clips and a substitute encoder without model downloads.
