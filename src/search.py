from collections import OrderedDict
from time import perf_counter
import numpy as np
from .retrieval import MODEL, rank
from .temporal import parse, contextualize, temporal_hit


class Search:
    """One resident model and index. Cache only raw text features, never results."""

    def __init__(
        self, model, db, local, policy, mode="ordered", capacity=128, alpha=0.5
    ):
        self.model, self.db, self.local = model, db, local
        self.policy, self.mode, self.capacity, self.alpha = (
            policy,
            mode,
            capacity,
            alpha,
        )
        self.cache = OrderedDict()

    def encode(self, texts):
        keys = [(MODEL, self.model.weights, text.strip()) for text in texts]
        features = {}
        missing = []
        for key in dict.fromkeys(keys):
            if key in self.cache:
                features[key] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing.append(key)
        for start in range(0, len(missing), 16):
            batch = missing[start : start + 16]
            encoded = self.model.text([{"text": key[2]} for key in batch])
            for key, vector in zip(batch, encoded, strict=True):
                features[key] = np.array(vector, copy=True)
                if self.capacity:
                    self.cache[key] = features[key]
                    if len(self.cache) > self.capacity:
                        self.cache.popitem(last=False)
        return np.stack([features[key] for key in keys])

    def search(self, queries):
        started_at = perf_counter()
        if self.mode == "off":
            answers = []
            for i in range(0, len(queries), 16):
                batch = queries[i : i + 16]
                answers.extend(
                    rank(
                        self.db,
                        batch,
                        self.model.text(batch),
                        self.local,
                        self.alpha,
                        self.policy,
                    )
                )
            return answers, {}
        plans = []
        texts = []
        for q in queries:
            plan = (
                parse(q["text"])
                if self.mode != "off" and self.local is not None and self.alpha == 0.5
                else None
            )
            begin = len(texts)
            if plan and plan.valid:
                texts.append(plan.target)
                if self.mode == "ordered":
                    texts.extend(contextualize(plan, c) for c in plan.contexts)
            else:
                texts.append(q["text"])
            plans.append((plan, begin, len(texts)))
        parsed = perf_counter()
        features = self.encode(texts)
        encoded = perf_counter()
        answers = []
        details = {}
        for q, (plan, start, end) in zip(queries, plans, strict=True):
            if plan and plan.valid:
                hit, detail = temporal_hit(
                    self.db,
                    self.local,
                    q,
                    plan,
                    features[start:end],
                    self.policy,
                    self.mode == "ordered",
                )
                details[q["id"]] = detail
            else:
                hit = rank(
                    self.db,
                    [q],
                    features[start:end],
                    self.local,
                    self.alpha,
                    self.policy,
                )[0]
            answers.append(hit)
        self.phases = {
            "parse_ms": (parsed - started_at) * 1000,
            "feature_ms": (encoded - parsed) * 1000,
            "rank_verify_ms": (perf_counter() - encoded) * 1000,
        }
        return answers, details
