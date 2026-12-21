import numpy as np
import pytest
from PIL import Image

from src.retrieval import build, load, rank
from src.spatial import boxes, extend, regions


@pytest.mark.parametrize(
    "w,h", [(1920, 1080), (1920, 1072), (100, 300), (75, 75), (101, 40)]
)
def test_edge_coverage(w, h):
    coverage = np.zeros((h, w), dtype=np.uint8)
    for left, top, right, bottom in boxes(w, h):
        assert 0 <= left < right <= w and 0 <= top < bottom <= h
        coverage[top:bottom, left:right] += 1
    assert coverage.min() >= 1 and coverage.max() == 2


def test_center_crop_miss_and_parent_association(tmp_path, monkeypatch):
    # A detail outside the central square is invisible to center-only scoring.
    # Use red-channel energy as a synthetic signal, without CLIP weights.
    from src import retrieval, spatial

    class Toy:
        weights = "toy"

        def prepare(self, im):
            w, h = im.size
            crop = im.crop(((w - h) // 2, 0, (w + h) // 2, h))
            return [np.asarray(crop)[:, :, 0].max(), 100]

        def images(self, batch):
            return np.array(batch)

    def stream(path, rate):
        yield 0, Image.new("RGB", (18, 10), (40, 0, 0))
        image = Image.new("RGB", (18, 10))
        image.putpixel((0, 5), (255, 0, 0))
        yield 0.5, image

    for mod in (retrieval, spatial):
        monkeypatch.setattr(mod, "frames", stream)
    (tmp_path / "source.mp4").touch()
    base = tmp_path / "base"
    out = tmp_path / "new"
    build(tmp_path, base, Toy(), 2, 3)
    db = load(base, "toy")
    with pytest.raises(ValueError):
        regions(base, db[0])
    extend(tmp_path, base, out, Toy(), 2, 3)
    (tmp_path / "source.mp4").unlink()
    db = load(out, "toy")
    local = regions(out, db[0])
    qs = [dict(id="x")]
    assert rank(db, qs, [[1, 0]])[0]["time_s"] == 0
    hit = rank(db, qs, [[1, 0]], local)[0]
    assert hit["time_s"] == 0.5
    assert hit["score"] == pytest.approx(0.5 * 255 / np.hypot(255, 100))
    assert local[1, 1, 0] == 0
    with np.load(out / "frames.npz") as z:
        assert z["boxes"][1].tolist() == [[0, 0, 10, 10], [8, 0, 18, 10]]


def test_context_can_reverse_local_distractor():
    db = np.array([[0.0, 1.0], [1.0, 0.0]]), ["first", "second"], [0.0, 1.0]
    local = np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.8, 0.6], [0.0, 1.0]]])
    inputs = db, [{"id": "x"}], [[1.0, 0.0]], local
    assert rank(*inputs, 0)[0]["video_id"] == "first"
    assert rank(*inputs, 0.5)[0]["video_id"] == "second"
    local[:] = local[0]
    assert rank(*inputs, 0)[0]["video_id"] == "first"
