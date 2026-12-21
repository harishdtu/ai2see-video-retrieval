import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from .rejection import decide

MODEL = "ViT-B/32"
VERSION = 1


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite embedding matrix")
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("Zero embedding")
    return x / lengths


def read_queries(path):
    qs = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (
        not isinstance(qs, list)
        or not qs
        or any(
            not isinstance(q, dict)
            or any(
                not isinstance(q.get(k), str) or not q[k].strip()
                for k in ("id", "text")
            )
            for q in qs
        )
    ):
        raise ValueError("Expected a nonempty list of queries with string id and text")
    return qs


def discover(root):
    files = sorted(
        p for p in Path(root).iterdir() if p.is_file() and p.suffix.lower() == ".mp4"
    )
    if not files or len({p.stem for p in files}) != len(files):
        raise ValueError("Expected MP4 files with unique IDs")
    return files


def frames(path, rate):
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Sampling FPS must be positive")
    cap = cv2.VideoCapture(str(path))
    last = -1
    target = 0
    count = 0
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(t) or t <= last:
                raise ValueError(f"Invalid video timestamps in {path.name}")
            last = t
            count += 1
            if t + 1e-7 < target / rate:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode {path.name}")
            yield t, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            target = math.floor((t + 1e-7) * rate) + 1
        if not count or count < int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Empty or incomplete video {path.name}")
    finally:
        cap.release()


def build(root, out, encoder, rate, batch):
    if batch < 1:
        raise ValueError("Batch size must be positive")
    ids, times, vectors, pending = [], [], [], []
    for path in discover(root):
        for t, image in frames(path, rate):
            ids.append(path.stem)
            times.append(t)
            pending.append(encoder.prepare(image))
            if len(pending) == batch:
                vectors.append(encoder.images(pending))
                pending.clear()
    if pending:
        vectors.append(encoder.images(pending))
    x = normalize(np.concatenate(vectors))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "frames.npz",
        x=x,
        ids=ids,
        times=times,
        version=VERSION,
        model=MODEL,
        weights=encoder.weights,
        fps=rate,
        batch=batch,
    )
    return x.shape


def load(root, weights):
    with np.load(root / "frames.npz", allow_pickle=False) as z:
        if z["version"] != VERSION or z["model"] != MODEL or z["weights"] != weights:
            raise ValueError("Incompatible index")
        x, ids, times = z["x"], z["ids"], z["times"]
    if (
        x.ndim != 2
        or not x.size
        or ids.shape != times.shape
        or ids.shape != (len(x),)
        or not np.isfinite(times).all()
        or (times < 0).any()
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid or empty index")
    return x, ids, times


def rank(index, qs, text, local=None, alpha=0.5, rejection="off"):
    x, ids, times = index
    check = rejection == "agreement"
    if local is None:
        if check:
            raise ValueError("Agreement requires a spatial index")
        scores = normalize(text) @ x.T
    else:
        from .spatial import scores as spatial_scores

        result = spatial_scores(x, local, text, alpha, components=check)
        if check:
            scores, center, best = result
        else:
            scores = result
    answers = []
    for i, (q, row, j) in enumerate(
        zip(qs, scores, scores.argmax(axis=1), strict=True)
    ):
        hit = dict(
            id=q["id"],
            status="FOUND",
            video_id=str(ids[j]),
            time_s=float(times[j]),
            score=float(row[j]),
        )
        agreement = -abs(float(center[i, j]) - float(best[i, j])) if check else None
        answers.append(decide(hit, rejection, agreement))
    return answers
