"""Measure cold and warm searches against the same cached spatial index."""

import json
import sys
import platform
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np

from benchmark import run
from src.retrieval import MODEL, load, rank, read_queries
from src.spatial import regions

DATA = Path("data")
OUT = Path("benchmarks/stage2")


def warm(model, db, local, alpha, qs):
    timings = []
    for rep in range(12):
        for q in qs:
            start = time.perf_counter_ns()
            text = model.text([q])
            middle = time.perf_counter_ns()
            rank(db, [q], text, local, alpha)
            end = time.perf_counter_ns()
            if rep >= 2:
                timings.append([middle - start, end - middle, end - start])
    return {
        key + "_ms_p50_p95": np.percentile(values / 1e6, [50, 95]).round(4).tolist()
        for key, values in zip(
            ("encode", "rank", "total"), np.array(timings).T, strict=True
        )
    }


def measure():
    root = DATA / "spatial"
    query_file = DATA / "all.json"
    qs = read_queries(query_file)
    OUT.mkdir(exist_ok=True, parents=True)
    modes = {"baseline": "global", "improved": "fusion", "local": "local"}
    cold = {}
    videos = DATA / "all"

    def metadata():
        return [
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(videos.iterdir())
        ]

    before = metadata()
    base_time, base_peak = run(
        "index", "--videos", videos, "--out", DATA / "global", "--views", "global"
    )
    if before != metadata():
        raise ValueError("Sources changed while indexing")
    extra_time, extra_peak = run("--extend", script=__file__)
    if before != metadata():
        raise ValueError("Sources changed while encoding regions")
    for name, mode in modes.items():
        cold[name] = run(
            "search",
            "--index",
            DATA / "global" if name == "baseline" else root,
            "--queries",
            query_file,
            "--mode",
            mode,
            "--rejection",
            "off",
            "--temporal",
            "off",
            "--out",
            OUT / f"{name}_answers.json",
        )
        print(name, cold[name], flush=True)
    from src.model import Encoder

    model = Encoder()
    db = load(root, model.weights)
    baseline = load(DATA / "global", model.weights)
    for a, b in zip(db, baseline, strict=True):
        np.testing.assert_array_equal(a, b)
    tiles = regions(root, db[0])
    text = model.text(qs)
    with np.load(root / "frames.npz") as z:
        fps, batch = float(z["fps"]), int(z["batch"])
    for name, mode in modes.items():
        local = None if mode == "global" else tiles
        alpha = 0 if mode == "local" else 0.5
        actual = rank(db, qs, text, local, alpha)
        saved = json.loads((OUT / f"{name}_answers.json").read_text())
        for a, b in zip(actual, saved, strict=True):
            assert abs(a.pop("score") - b.pop("score")) < 1e-5 and a == b
        path = DATA / "global" if local is None else root
        report = dict(
            mode=mode,
            model=MODEL,
            weights_sha256=model.weights,
            device="cpu",
            cpu=platform.processor(),
            python=platform.python_version(),
            platform=platform.system(),
            dependencies={
                line.split("==")[0]: version(line.split("==")[0])
                for line in Path("requirements.txt").read_text().splitlines()
                if line
            },
            fps=fps,
            batch=batch,
            videos=len(set(db[1])),
            frames=len(db[0]),
            dimensions=db[0].shape[1],
            global_embeddings=len(db[0]),
            spatial_embeddings=0 if local is None else len(tiles) * 2,
            crops_per_frame=0 if local is None else 2,
            global_weight=1 if local is None else alpha,
            global_index_s=base_time,
            incremental_s=0 if local is None else extra_time,
            two_pass_total_s=base_time + (0 if local is None else extra_time),
            index_peak_bytes=base_peak if local is None else max(base_peak, extra_peak),
            incremental_peak_bytes=None if local is None else extra_peak,
            index_bytes=(path / "frames.npz").stat().st_size,
            cold_search_s=cold[name][0],
            search_peak_bytes=cold[name][1],
            query_count=len(qs),
            warmup_passes=2,
            measured_passes=10,
            **warm(model, db, local, alpha, qs),
        )
        (OUT / f"{name}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(name, report["total_ms_p50_p95"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--extend"]:
        from src.model import Encoder
        from src.spatial import extend

        extend(DATA / "all", DATA / "global", DATA / "spatial", Encoder(), 2, 4)
    else:
        measure()
