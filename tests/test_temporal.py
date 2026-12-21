import numpy as np
import pytest

from src.search import Search
from src.temporal import join, parse


@pytest.mark.parametrize(
    "words,target,context,relation",
    [
        ("Find A before B.", "A", "B", "before"),
        ("Show A AFTER B!", "A", "B", "after"),
        ("After B, show A.", "A", "B", "after"),
        ("Before B, find A", "A", "B", "before"),
        ("A followed by B", "A", "B", "before"),
        ("A and then B", "A", "B", "before"),
        ("A once B has finished", "A", "B", "after"),
    ],
)
def test_parse(words, target, context, relation):
    p = parse(words)
    assert p.valid and (p.target, p.contexts, p.relation) == (
        target,
        (context,),
        relation,
    )
    assert p.original == words


@pytest.mark.parametrize(
    "words",
    [
        "to the left of a gate",
        "after rain",
        "A after B before C",
        "A while B",
        "A after 3 minutes",
        "before B,",
    ],
)
def test_fallback(words):
    p = parse(words)
    assert not p.valid and p.target == words


def test_group_departures():
    p = parse("Show A after B and C are gone.")
    assert p.departure and p.contexts == ("B", "C")


def match(target, context, relation="after", ids=None, times=None, departure=False):
    n = len(target)
    return join(
        np.array(ids or ["a"] * n),
        np.array(times or list(range(n))),
        np.array(target),
        np.array([context]),
        relation,
        departure,
    )


def test_strict_order_and_duplicate_times():
    assert match([0.9, 0], [0, 0.8]) is None
    hit = match([0.9, 0], [0, 0.8], "before")
    assert hit[1] == 0 and hit[2].tolist() == [1]
    assert match([0, 0.9], [0.8, 0], times=[1, 1]) is None


def test_no_cross_video_or_weak_context():
    assert match([0, 0.9], [0.8, 0], ids=["one", "two"]) is None
    assert match([0, 0.9], [0.09, 0]) is None
    assert match([0, 0.9], [0.8, 0.8]) is None
    assert match([], []) is None


def test_repeated_context_unsorted_and_deterministic_tie():
    for _ in range(2):
        hit = match([0.9, 0, 0, 0.9], [0, 0.8, 0.85, 0], times=[4, 1, 2, 3])
        assert hit[1] == 0 and hit[2].tolist() == [2]


def test_departure_requires_decline_for_each_context():
    ids = np.array(["x", "x", "x"])
    args = ids, np.arange(3), np.array([0, 0, 0.7])
    assert join(*args, np.array([[0.8, 0, 0], [0, 0.8, 0.799]]), "after", True) is None
    hit = join(*args, np.array([[0.8, 0, 0], [0, 0.8, 0.1]]), "after", True)
    assert hit[1] == 2 and hit[2].tolist() == [0, 1]


class Fake:
    weights = "v1"

    def __init__(self):
        self.calls = []

    def text(self, qs):
        self.calls.append([q["text"] for q in qs])
        return np.array(
            [[1.0, 0.0] if q["text"] == "start" else [0.0, 1.0] for q in qs]
        )


def engine(capacity=2):
    db = np.eye(2), np.array(["clip", "clip"]), np.array([1.0, 8.0])
    return Search(
        Fake(),
        db,
        np.repeat(db[0][:, None, :], 2, axis=1),
        "agreement",
        capacity=capacity,
    )


def test_target_time_and_rejection():
    s = engine()
    found, details = s.search([dict(id="a", text="After start, show end")])
    assert found[0]["time_s"] == 8 and details["a"]["contexts"][0]["time_s"] == 1
    assert s.search([dict(id="b", text="end before start")])[0] == [
        dict(id="b", status="NOT_FOUND")
    ]
    s.local[1] = [[1.0, 0.0], [1.0, 0.0]]
    assert (
        s.search([dict(id="a", text="end after start")])[0][0]["status"] == "NOT_FOUND"
    )


def test_lru_keys_eviction_and_model_identity():
    s = engine()
    original = s.encode(["start", "end", "start"])
    np.testing.assert_array_equal(original, s.encode(["start", "end", "start"]))
    assert len(s.model.calls) == 1
    s.encode(["start"])
    s.encode(["third"])
    assert len(s.cache) == 2
    s.encode(["end"])
    assert s.model.calls[-1] == ["end"]
    s.model.weights = "v2"
    s.encode(["end"])
    assert len(s.model.calls) == 4
    uncached = engine(0)
    np.testing.assert_array_equal(original, uncached.encode(["start", "end", "start"]))
    assert not uncached.cache


def test_cache_does_not_reuse_ids_or_results():
    s = engine()
    found, _ = s.search([dict(id="x", text="start"), dict(id="y", text="start")])
    assert [r["id"] for r in found] == ["x", "y"]
    assert s.search([dict(id="x", text="end")])[0][0]["time_s"] == 8
    s.encode([str(i) for i in range(40)])
    assert max(map(len, s.model.calls)) <= 16


def test_timings_bounded_by_wall_time():
    from time import perf_counter

    s = engine()
    start = perf_counter()
    s.search([dict(id="x", text="start"), dict(id="y", text="end")])
    assert min(s.phases.values()) >= 0
    assert sum(s.phases.values()) <= (perf_counter() - start) * 1000
