"""Rebuild cold CLI and resident single-query measurements using a compatible index."""

from pathlib import Path
import json
import subprocess
import sys
import csv

from benchmark import run

OUT = Path("benchmarks/stage4")
MODES = ("baseline", "temporal", "optimized")


def check(a, b):
    assert len(a) == len(b)
    for left, right in zip(a, b, strict=True):
        assert left.keys() == right.keys()
        for k in left:
            if k == "score":
                assert abs(left[k] - right[k]) <= 1e-5
            else:
                assert left[k] == right[k], (left, right)


def measure(mode):
    options = {
        "baseline": ["--temporal", "off", "--no-cache"],
        "temporal": ["--no-cache"],
        "optimized": [],
    }
    dest = OUT / f"{mode}_answers.json"
    cold = run(
        "search",
        "--index",
        "data/spatial",
        "--queries",
        "data/stage4/all_public.json",
        "--out",
        dest,
        *options[mode],
    )
    print(mode, cold, flush=True)
    Path(f"data/cold4_{mode}.json").write_text(json.dumps(cold))
    subprocess.run([sys.executable, "profile_search.py", mode], check=True)
    check(
        json.loads(dest.read_text()),
        json.loads(Path(f"data/{mode}_individual.json").read_text()),
    )


def summarize():
    results = {}
    for mode in MODES:
        info = json.loads((OUT / f"{mode}_metrics.json").read_text())
        with (OUT / f"{mode}_samples.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 96
        for repeat in range(4):
            assert len([r for r in rows if int(r["repeat"]) == repeat]) == 24
        results[mode] = info
    old = json.loads(Path("benchmarks/stage2/improved_metrics.json").read_text())
    results["inherited_index"] = {
        k: old[k]
        for k in (
            "model",
            "weights_sha256",
            "device",
            "fps",
            "batch",
            "videos",
            "frames",
            "dimensions",
            "global_embeddings",
            "spatial_embeddings",
            "two_pass_total_s",
            "index_bytes",
            "dependencies",
            "python",
            "platform",
            "cpu",
        )
    }
    reference = json.loads((OUT / "temporal_answers.json").read_text())
    final = json.loads((OUT / "optimized_answers.json").read_text())
    check(reference, final)
    results["identical_cli_answers"] = reference == final
    results["warm_median_speedup"] = (
        results["temporal"]["total_ms_p50_p95"][0]
        / results["optimized"]["total_ms_p50_p95"][0]
    )
    (OUT / "final_metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or MODES:
        if name not in MODES:
            raise ValueError(name)
        measure(name)
    summarize()
