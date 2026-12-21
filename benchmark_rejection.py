"""Pair scoring modes on the same text vector to isolate decision cost."""

import json
import time
import platform
from pathlib import Path

import numpy as np
from benchmark import run
from src.retrieval import load, rank, read_queries
from src.spatial import regions
from src.rejection import CONFIG

OUT = Path("benchmarks/stage3")
INDEX = Path("data/spatial")
QUERIES = Path("data/twenty.json")


def main():
    qs = read_queries(QUERIES)
    modes = ["off", CONFIG["default"]]
    result = dict(
        cpu=platform.processor(),
        device="cpu",
        python=platform.python_version(),
        index_bytes=(INDEX / "frames.npz").stat().st_size,
        queries=len(qs),
        warmup_passes=2,
        measured_passes=10,
        extra_text_calls=0,
        extra_matrix_products=0,
    )
    for mode in modes:
        target = Path("artifacts") / f"stage3_{mode}.json"
        args = ["--rejection", "off"] if mode == "off" else []
        cold, peak = run(
            "search",
            "--index",
            INDEX,
            "--queries",
            QUERIES,
            "--out",
            target,
            "--temporal",
            "off",
            *args,
        )
        baseline = json.loads((OUT / "baseline_answers.json").read_text())
        predictions = json.loads(target.read_text())
        if mode == "off":
            assert predictions == baseline
        else:
            for before, after in zip(baseline, predictions, strict=True):
                assert after == before or after == {
                    "id": before["id"],
                    "status": "NOT_FOUND",
                }
            (OUT / "improved_answers.json").write_bytes(target.read_bytes())
        result[mode] = dict(cold_s=cold, peak_bytes=peak)
        print(mode, cold, peak, flush=True)
    from src.model import Encoder

    model = Encoder()
    db = load(INDEX, model.weights)
    tiles = regions(INDEX, db[0])
    timing = {mode: [] for mode in modes}
    for rep in range(12):
        for i, q in enumerate(qs):
            start = time.perf_counter_ns()
            vector = model.text([q])
            encode = time.perf_counter_ns() - start
            for mode in modes if (rep + i) % 2 else modes[::-1]:
                start = time.perf_counter_ns()
                rank(db, [q], vector, tiles, rejection=mode)
                cost = time.perf_counter_ns() - start
                if rep >= 2:
                    timing[mode].append([encode, cost, encode + cost])
    for mode in modes:
        for key, arr in zip(
            ("encode", "rank", "total"), np.array(timing[mode]).T, strict=True
        ):
            result[mode][key + "_ms_p50_p95"] = (
                np.percentile(arr / 1e6, [50, 95]).round(5).tolist()
            )
    delta = np.array(timing[modes[1]])[:, 1] - np.array(timing["off"])[:, 1]
    result["paired_rank_delta_ms_p50_p95"] = (
        np.percentile(delta / 1e6, [50, 95]).round(5).tolist()
    )
    (OUT / "performance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
