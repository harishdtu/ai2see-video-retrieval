"""Recreate top-five candidate diagnostics for the frozen search."""

import csv
import json
from pathlib import Path
import numpy as np
from src.retrieval import load, normalize, read_queries
from src.spatial import regions

OUT = Path("benchmarks/stage3")


def candidates(text):
    base = json.loads((OUT / "baseline_answers.json").read_text())
    path = Path("data/spatial")
    m = json.loads(Path("benchmarks/stage2/improved_metrics.json").read_text())
    x, ids, times = load(path, m["weights_sha256"])
    tiles = regions(path, x)
    texts = normalize(text)
    with (OUT / "baseline_scores.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["id", "rank", "video", "time", "global", "local", "fused", "median"]
        )
        for start in range(0, len(texts), 16):
            q = texts[start : start + 16]
            g = q @ x.T
            local = (
                (q @ tiles.reshape(-1, x.shape[1]).T).reshape(len(q), len(x), 2).max(2)
            )
            for row, (a, b) in enumerate(zip(g, local, strict=True)):
                r = base[start + row]
                scores = (a + b) * 0.5
                top = np.argsort(-scores, kind="stable")[:5]
                j = top[0]
                assert (
                    ids[j] == r["video_id"]
                    and times[j] == r["time_s"]
                    and abs(float(scores[j]) - r["score"]) < 1e-6
                )
                for k, i in enumerate(top, 1):
                    w.writerow(
                        [
                            r["id"],
                            k,
                            ids[i],
                            times[i],
                            float(a[i]),
                            float(b[i]),
                            float(scores[i]),
                            float(np.median(scores)),
                        ]
                    )


if __name__ == "__main__":
    from src.model import Encoder

    model = Encoder()
    qs = read_queries(Path("data/twenty.json"))
    candidates(
        np.concatenate([model.text(qs[i : i + 16]) for i in range(0, len(qs), 16)])
    )
