"""Abstain after ranking. No evaluation labels or video data are required."""

import json
from pathlib import Path

CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs" / "rejection.json").read_text()
)


def decide(hit, method, agreement=None):
    if method == "off":
        return hit
    value = hit["score"] if method == "absolute" else agreement
    if value is None:
        raise ValueError("Agreement requires both global and regional embeddings")
    if value < CONFIG[method]:
        return {"id": hit["id"], "status": "NOT_FOUND"}
    return hit
