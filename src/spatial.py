"""Two overlapping views along the long axis of each sampled frame."""

from PIL import ImageOps
import numpy as np

from .retrieval import discover, frames, load, normalize


def boxes(width, height):
    long, short = max(width, height), min(width, height)
    side = max(short, (long * 55 + 99) // 100)
    if width >= height:
        return [(0, 0, side, height), (width - side, 0, width, height)]
    return [(0, 0, width, side), (0, height - side, width, height)]


def extend(videos, base, out, encoder, rate, batch):
    x, ids, times = load(base, encoder.weights)
    with np.load(base / "frames.npz", allow_pickle=False) as z:
        if float(z["fps"]) != rate or int(z["batch"]) != batch or batch < 1:
            raise ValueError("Sampling configuration mismatch")
        data = dict(z)
    coords, features, pending = [], [], []
    for path in discover(videos):
        for t, image in frames(path, rate):
            i = len(coords)
            if i >= len(ids) or ids[i] != path.stem or times[i] != t:
                raise ValueError("Frame order or timestamp mismatch")
            regions = boxes(*image.size)
            coords.append(regions)
            for region in regions:
                tile = image.crop(region)
                if tile.width != tile.height:
                    tile = ImageOps.pad(tile, (max(tile.size),) * 2)
                pending.append(encoder.prepare(tile))
                if len(pending) == batch:
                    features.append(encoder.images(pending))
                    pending.clear()
    if len(coords) != len(ids):
        raise ValueError("Missing parent frames")
    if pending:
        features.append(encoder.images(pending))
    local = normalize(np.concatenate(features)).reshape(len(x), 2, x.shape[1])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "frames.npz",
        **data,
        local=local,
        boxes=np.array(coords, dtype=np.int32),
        spatial_version=1,
    )
    return local.shape


def regions(root, x, allow_legacy=False):
    with np.load(root / "frames.npz", allow_pickle=False) as z:
        if allow_legacy and "spatial_version" not in z and "local" not in z:
            return None
        if "local" not in z or z["spatial_version"] != 1:
            raise ValueError("Spatial index required")
        local = z["local"]
        if (
            local.shape != (len(x), 2, x.shape[1])
            or z["boxes"].shape != (len(x), 2, 4)
            or not np.allclose(np.linalg.norm(local, axis=-1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid region data")
        return local


def scores(x, local, text, alpha, *, components=False):
    q = normalize(text)
    best = (q @ local.reshape(-1, x.shape[1]).T).reshape(len(q), len(x), 2).max(axis=2)
    if alpha == 0 and not components:
        return best
    center = q @ x.T
    fused = alpha * center + (1 - alpha) * best
    return (fused, center, best) if components else fused
