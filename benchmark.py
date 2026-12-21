"""Run from the repository root with the supplied package under data/."""

import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import psutil

from src.retrieval import MODEL, load, rank, read_queries


def run(*args, script="main.py"):
    start = time.perf_counter()
    child = subprocess.Popen([sys.executable, script, *args])
    peak = 0
    process = psutil.Process(child.pid)
    while child.poll() is None:
        try:
            # Windows venv launchers can delegate inference to a child.
            for worker in [process, *process.children(recursive=True)]:
                mem = worker.memory_info()
                peak = max(peak, getattr(mem, "peak_wset", mem.rss))
        except psutil.NoSuchProcess:
            pass
        time.sleep(0.2)
    if child.wait():
        raise RuntimeError(args)
    return round(time.perf_counter() - start, 3), peak


def measure():
    queries = Path("data/queries.json")
    qs = read_queries(queries)
    results = []
    for fps in (2, 1):
        root = Path(f"artifacts/{fps}")
        seconds, peak = run(
            "index",
            "--videos",
            "data/videos",
            "--out",
            root,
            "--fps",
            str(fps),
            "--views",
            "global",
        )
        output = root / "answers.json"
        cold, search_peak = run(
            "search", "--index", root, "--queries", queries, "--out", output
        )
        with np.load(root / "frames.npz") as db:
            results.append(
                dict(
                    fps=fps,
                    batch=int(db["batch"]),
                    frames=len(db["x"]),
                    dimensions=db["x"].shape[1],
                    videos=len(set(db["ids"])),
                    bytes=(root / "frames.npz").stat().st_size,
                    index_s=seconds,
                    cold_search_s=cold,
                    index_peak_bytes=peak,
                    search_peak_bytes=search_peak,
                )
            )
        print(results[-1], flush=True)
        Path("artifacts/partial.json").write_text(json.dumps(results))
    from src.model import Encoder

    model = Encoder()
    for row in results:
        root = Path("artifacts") / str(row["fps"])
        db = load(root, model.weights)
        timings = []
        for rep in range(12):
            for q in qs:
                start = time.perf_counter_ns()
                text = model.text([q])
                middle = time.perf_counter_ns()
                rank(db, [q], text)
                end = time.perf_counter_ns()
                if rep >= 2:
                    timings.append([middle - start, end - middle, end - start])
        for key, values in zip(("encode", "rank", "total"), np.array(timings).T):
            row[key + "_ms_p50_p95"] = (
                np.percentile(values / 1e6, [50, 95]).round(4).tolist()
            )
    report = dict(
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
        query_count=len(qs),
        warmup_passes=2,
        measured_passes=10,
        results=results,
    )
    Path("benchmarks").mkdir(exist_ok=True)
    Path("benchmarks/stage1.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    measure()
