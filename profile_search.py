# ruff: noqa: E402
"""Profile single-query calls with one full warm-up and three measured passes."""

import time

START = time.perf_counter()  # Include imports in process startup.
import csv
import json
import sys
from pathlib import Path
import numpy as np
from src.model import Encoder
from src.retrieval import load, read_queries, rank, normalize
from src.spatial import regions

OUT = Path("benchmarks/stage4")
INDEX = Path("data/spatial")
QUERY = Path("data/stage4/all_public.json")


class Timer:
    def __init__(self, model):
        self.model = model
        self.weights = model.weights
        self.elapsed = 0
        self.calls = 0

    def text(self, qs):
        t = time.perf_counter()
        v = self.model.text(qs)
        self.elapsed += time.perf_counter() - t
        self.calls += 1
        return v


def profile(mode):
    qs = read_queries(QUERY)
    model = Timer(Encoder())
    db = load(INDEX, model.weights)
    local = regions(INDEX, db[0])
    if mode != "baseline":
        from src.search import Search

        engine = Search(
            model, db, local, "agreement", capacity=128 if mode == "optimized" else 0
        )
    startup = time.perf_counter() - START
    rows = []
    outputs = []
    vectors = []
    for rep in range(4):
        answers = []
        for q in qs:
            model.elapsed = model.calls = 0
            t = time.perf_counter()
            if mode == "baseline":
                v = model.text([q])
                hit = rank(db, [q], v, local, rejection="agreement")[0]
            else:
                hits, _ = engine.search([q])
                hit = hits[0]
            total = time.perf_counter() - t
            if rep == 0 and mode == "baseline":
                vectors.append(v)
            answers.append(hit)
            rows.append(
                dict(
                    mode=mode,
                    repeat=rep,
                    id=q["id"],
                    total_ms=total * 1000,
                    encode_ms=model.elapsed * 1000,
                    other_ms=(total - model.elapsed) * 1000,
                    calls=model.calls,
                    **(engine.phases if mode != "baseline" else {}),
                )
            )
        outputs.append(answers)
    assert all(a == outputs[0] for a in outputs)
    warm = rows[len(qs) :]
    if mode != "baseline":
        for row in rows:
            assert (
                0
                <= row["parse_ms"] + row["feature_ms"] + row["rank_verify_ms"]
                <= row["total_ms"] + 1e-6
            )
    elapsed = sum(r["total_ms"] for r in warm) / 1000
    result = dict(
        mode=mode,
        startup_s=startup,
        queries=len(qs),
        warmup_passes=1,
        measured_passes=3,
        observations=len(warm),
        first_pass_ms_p50_p95=np.percentile(
            [r["total_ms"] for r in rows[: len(qs)]], [50, 95]
        ).tolist(),
        warmup_s=sum(r["total_ms"] for r in rows[: len(qs)]) / 1000,
        warm_throughput_qps=len(warm) / elapsed,
        measured_s=elapsed,
        index_bytes=(INDEX / "frames.npz").stat().st_size,
        **{
            k + "_p50_p95": np.percentile([r[k] for r in warm], [50, 95]).tolist()
            for k in ("total_ms", "encode_ms", "other_ms")
        },
    )
    result["cold_cli_s"], result["cold_peak_bytes"] = json.loads(
        Path(f"data/cold4_{mode}.json").read_text()
    )
    result["encoder_calls_by_pass"] = [
        sum(r["calls"] for r in rows if r["repeat"] == p) for p in range(4)
    ]
    if mode != "baseline":
        for key in engine.phases:
            result[key + "_p50_p95"] = np.percentile(
                [r[key] for r in warm], [50, 95]
            ).tolist()
    with (OUT / f"{mode}_samples.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (OUT / f"{mode}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    Path(f"data/{mode}_individual.json").write_text(json.dumps(outputs[0]))
    if mode != "baseline":
        return
    qx = normalize(np.concatenate(vectors))
    g = qx @ db[0].T
    best = (
        (qx @ local.reshape(-1, db[0].shape[1]).T)
        .reshape(len(qs), len(db[0]), 2)
        .max(2)
    )
    with (OUT / "baseline_candidates.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "rank", "video", "time", "global", "local", "fused", "gap"])
        for q, a, b in zip(qs, g, best, strict=True):
            scores = (a + b) / 2
            for k, j in enumerate(np.argsort(-scores, kind="stable")[:5], 1):
                w.writerow(
                    [
                        q["id"],
                        k,
                        db[1][j],
                        db[2][j],
                        a[j],
                        b[j],
                        scores[j],
                        abs(a[j] - b[j]),
                    ]
                )


if __name__ == "__main__":
    profile(sys.argv[1])
