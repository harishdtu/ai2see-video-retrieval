import json

import numpy as np
import pytest

from src.rejection import CONFIG, decide
from src.retrieval import rank
from evaluate_rejection import inputs, metrics, sweep, ROOT


@pytest.mark.parametrize("method", ["absolute", "agreement"])
@pytest.mark.parametrize("step", [-1, 0, 1])
def test_threshold_and_schema(method, step):
    cut = CONFIG[method]
    value = cut + step * 1e-6
    hit = dict(
        id="anything",
        status="FOUND",
        video_id="arbitrary",
        time_s=1.25,
        score=value if method == "absolute" else 0.35,
    )
    expected = hit.copy() if step >= 0 else {"id": "anything", "status": "NOT_FOUND"}
    assert decide(hit, method, value) == expected


def test_off_and_order():
    x = np.eye(2, dtype=np.float32)
    db = x, ["first", "next"], [7.0, 1.0]
    tiles = np.array([[[0.8, 0.6], [0.8, 0.6]], [[0.0, 1.0], [0.0, 1.0]]])
    args = db, [{"id": "b"}, {"id": "a"}], x, tiles
    enabled = rank(*args, rejection="agreement")
    assert enabled == [
        {"id": "b", "status": "NOT_FOUND"},
        dict(id="a", status="FOUND", video_id="next", time_s=1.0, score=1.0),
    ]
    assert rank(*args, rejection="agreement") == enabled
    assert rank(*args, rejection="off")[0]["video_id"] == "first"
    with pytest.raises(ValueError):
        rank(db, args[1], x, rejection="agreement")


def test_frozen_split_and_fits():
    split = json.loads((ROOT / "calibration.json").read_text())
    assert set(split["calibration"]).isdisjoint(split["evaluation"])
    rows, floor = inputs()
    cal = [r for r in rows if r["split"] == "calibration"]
    for key in ("agreement", "absolute"):
        cutoff, _ = sweep(cal, key, floor)
        assert cutoff == CONFIG[key]


def test_wrong_frame_is_still_present():
    labels = [
        ("PRESENT", "no", 1),
        ("PRESENT", "yes", 0),
        ("ABSENT", "no", 0),
        ("ABSENT", "no", 1),
        ("UNCERTAIN", "no", 0),
    ]
    rows = [dict(existence=a, support=b, score=c) for a, b, c in labels]
    m = metrics(rows, "score", 0.5)
    assert [
        m[k]
        for k in ("tp", "tn", "fp", "fn", "wrong_frame", "unknown", "supported_lost")
    ] == [1] * 7
    assert m["supported"] == 0 and m["f1"] == 0.5
