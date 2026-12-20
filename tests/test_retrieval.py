import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from src.retrieval import discover, frames, load, normalize, rank, read_queries


def test_cosine_and_ties():
    x = normalize([[3, 4], [0, 2], [0, 2]])
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1)
    db = x, ["alpha", "beta", "gamma"], [0, 1.25, 3]
    a, b = rank(db, [{"id": "second"}, {"id": "first"}], [[0, 3], [1, 0]])
    assert a == dict(id="second", status="FOUND", video_id="beta", time_s=1.25, score=1)
    assert b["video_id"] == "alpha" and b["score"] == pytest.approx(0.6)


@pytest.mark.parametrize("bad", [[], [[0, 0]], [[float("nan"), 1]]])
def test_invalid_vectors(bad):
    with pytest.raises(ValueError):
        normalize(bad)


@pytest.mark.parametrize(
    "bad", [{}, [], [{}], [{"id": "a", "text": " "}], [{"id": 1, "text": "x"}]]
)
def test_invalid_query(tmp_path, bad):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        read_queries(path)


def test_empty_index(tmp_path):
    np.savez(
        tmp_path / "frames.npz",
        version=1,
        model="ViT-B/32",
        weights="test",
        ids=[],
        times=[],
        x=np.empty((0, 2)),
    )
    with pytest.raises(ValueError):
        load(tmp_path, "test")


def test_bad_video(tmp_path):
    with pytest.raises(ValueError):
        discover(tmp_path)
    bad = tmp_path / "broken.MP4"
    bad.write_bytes(b"not a movie")
    with pytest.raises(ValueError):
        list(frames(bad, 2))


# Substitute only the encoder. Exercise the actual CLI parser, decoder and disk format.
DRIVER = """
import sys, types, runpy
import numpy as np
class Encoder:
    weights='synthetic'
    def prepare(self,image): return np.asarray(image).mean(axis=(0,1))[[0,2]]
    def images(self,batch): return np.array(batch)
    def text(self,qs): return [[1,0] if q['text']=='red' else [0,1] for q in qs]
sys.modules['src.model']=types.SimpleNamespace(Encoder=Encoder)
runpy.run_path('main.py',run_name='__main__')
"""


def test_process_boundary(tmp_path):
    root = tmp_path / "odd inputs"
    root.mkdir()
    for stem, color in [("a.b", (255, 0, 0)), ("Z 7", (0, 0, 255))]:
        writer = cv2.VideoWriter(
            str(root / (stem + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 4, (64, 64)
        )
        assert writer.isOpened()
        for i in range(4):
            writer.write(
                np.full((64, 64, 3), color if i >= 2 else (100, 100, 100), np.uint8)
            )
        writer.release()
    db = tmp_path / "saved db"
    qs = tmp_path / "test.json"
    qs.write_text(json.dumps([dict(id="z", text="red"), dict(id="a", text="blue")]))
    out = tmp_path / "nested" / "out.json"

    def cli(*args):
        subprocess.run(
            [sys.executable, "-c", DRIVER, *args],
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )

    cli("index", "--videos", root, "--out", db, "--batch", "3")
    root.rename(tmp_path / "offline")
    assert load(db, "synthetic")[0].shape == (4, 2)
    with pytest.raises(ValueError):
        load(db, "other")
    cli("search", "--index", db, "--queries", qs, "--out", out)
    answers = json.loads(out.read_text())
    assert [(a["id"], a["video_id"], a["time_s"]) for a in answers] == [
        ("z", "Z 7", 0.5),
        ("a", "a.b", 0.5),
    ]
    assert all(
        set(a) == {"id", "status", "video_id", "time_s", "score"}
        and a["status"] == "FOUND"
        for a in answers
    )
