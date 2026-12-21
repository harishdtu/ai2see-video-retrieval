# Semantic video retrieval with CLIP

Search an MP4 collection for a described moment. The CLI returns a video ID, target timestamp and score, or `NOT_FOUND`. It can require a second event in the same clip before accepting the target.

[All 24 answers](answers.json) · [Final report](docs/STAGE4_REPORT.md) · [Per-query comparison](benchmarks/stage4/comparison.csv) · [Measurements](benchmarks/stage4/final_metrics.json) · [AI log](AGENT_LOG.md)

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
    Q[Text query] --> P[Parse event phrases] --> T[Text feature cache and encoder] --> Y[Unit vectors]
    X --> S[Mean of center and best local cosine]
    Y --> S
    S --> R[Check view agreement] --> J[Same-video ordering when requested] --> A[FOUND or NOT_FOUND]
```

OpenCV advances sequentially and materializes RGB images at the first frame on or after each sampling boundary. The default is `--fps 2 --batch 4`. Each filename stem becomes the video ID. Timestamps are MP4 presentation times in seconds. Clips need increasing timestamps and reliable frame counts.

[OpenAI CLIP](https://github.com/openai/CLIP) supplies the resize, center crop, normalization, tokenizer and pretrained encoders through the pinned openai-clip package. PyTorch runs inference on up to four CPU threads. Long prompts are truncated to CLIP's 77-token context. The versioned `frames.npz` stores normalized float32 vectors, IDs, times, model and weight identifiers, batch size and sampling rate.

Search embeds up to 16 prompts per batch and computes all cosine scores by matrix multiplication. The default score averages the original cosine and the maximum of two regional cosines. Higher values indicate closer alignment on a scale of −1 to 1. They are not probabilities. Exact ties select the first sorted filename and then the earliest sampled frame. Ranking always yields a candidate, even if the event is absent. A still image cannot establish event order.

## Stage 4 reproduction

Extract the authorized Stage 1, 2 and 4 packages under `data/`, `data/stage2/` and `data/stage4/`. Use an empty `data/all/` for the four videos. Keep the [MEVA attribution](CREDIT.txt) with them. The Stage 4 file already contains all 24 prompts. The CLI accepts other paths and prompts without code changes.

```powershell
New-Item -ItemType Directory -Force data/all | Out-Null
Copy-Item data/videos/*.mp4,data/stage2/videos/*.mp4 data/all
python main.py index --videos data/all --out data/spatial
python main.py search --index data/spatial --queries data/stage4/all_public.json --out answers.json --diagnostics artifacts/sequence.json
python -m pytest -q
ruff check .
ruff format --check .
```

Skip the build if the same Stage 2 spatial index is available. To rerun the comparisons, use the commands below. Benchmark runs overwrite measurements in the specified results directory. The committed manual review applies to the published predictions. Recheck any changed winners.

```powershell
python main.py search --index data/spatial --queries data/stage4/all_public.json --temporal target --no-cache --out artifacts/target.json
python benchmark_final.py
```

The benchmark runs the original whole-prompt path (`--temporal off`), ordered search without the cache (`--no-cache`) and the default ordered search. The original Stage 3 measurement was taken at [the frozen checkpoint](https://github.com/harishdtu/ai2see-video-retrieval/tree/bc307bd1ac5188381bd4e636555ad499762b54b6) before edits. The wrapper verifies single versus batch status, timestamp, video and scores to absolute tolerance 1e-5. For each mode, repeat 0 is warm-up. Repeats 1–3 in [the sample files](benchmarks/stage4/) contain 72 timed individual calls. Timings include text extraction or lookup, ranking, rejection and sequence checks.

| Mode | Warm median | Warm p95 | Supported positives | Correct rejections |
| --- | ---: | ---: | ---: | ---: |
| Stage 3 | 209.09 ms | 286.21 ms | 13/20 | 2/4 |
| Ordered without cache | 223.03 ms | 432.58 ms | 14/20 | 2/4 |
| Ordered, repeated prompts | 0.59 ms | 12.82 ms | 14/20 | 2/4 |

### What the timings mean

The cache belongs to a resident `src.search.Search` instance. It holds at most 128 raw text feature vectors keyed by model ID, weight digest and exact trimmed phrase. A weight change causes a miss. A new process starts empty. Each call recomputes similarities, rejection and event ordering. The first pass of single requests took 211.09 ms median with caching enabled. The warm repeat times do not predict new-query latency. For a persistent Python caller, construct `Search` as in `profile_search.py` and reuse it across calls.

### Interpretation and limitations

The parser supports one before/after link, leading context clauses with commas, followed by, and then, and once. `--temporal target` discards the context. Ordered search scans each clip in timestamp order and uses the best qualifying earlier or later context. The returned event score is 75% target cosine fusion and 25% mean context peak. Explicit departures also need a score decline. Unsupported syntax falls back to ordinary retrieval. Legacy global-only indexes and single-view modes skip sequence matching and default to rejection off.

The default view-gap cutoff is in [the Stage 3 configuration](configs/rejection.json). It applies to the target's visual scores before a temporal join. Set `--rejection off` to disable this check. Temporal evidence constraints still apply. False context peaks, small objects, identity changes and action direction remain failure modes. Public prompt results are manual observations. See [two timestamped failures](docs/STAGE4_REPORT.md).

## Previous checkpoints

| Checkpoint | Evidence |
| --- | --- |
| Research | [CLIP notes](docs/RESEARCH.md) |
| Global retrieval | [Report](docs/STAGE1_REPORT.md) · [Sampling benchmark](benchmarks/stage1.json) · [Five frames](contact_sheet.jpg) |
| Spatial retrieval | [Report](docs/STAGE2_REPORT.md) · [Ablation](benchmarks/stage2/ablation.json) · [13 answers](benchmarks/stage2/improved_answers.json) |
| Open-set rejection | [Report](docs/STAGE3_REPORT.md) · [Calibration](docs/STAGE3_CALIBRATION.md) · [20 answers](benchmarks/stage3/improved_answers.json) |
