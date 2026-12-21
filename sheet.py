"""Render retrieved evidence. No inference or manual timestamp selection."""

import argparse
import json
import textwrap
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from src.retrieval import discover, read_queries


def extract(path, seconds):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000):
            raise ValueError("Seek failed")
        ok, frame = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - seconds) > 1e-5:
            raise ValueError(f"Timestamp mismatch at {seconds} in {path.name}")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def render(videos, queries, answers, out):
    paths = {p.stem: p for p in discover(videos)}
    qs = read_queries(queries)
    rows = json.loads(answers.read_text(encoding="utf-8"))
    canvas = Image.new("RGB", (1120, 438 * len(rows) + 20), "#101923")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=30)
    body = ImageFont.load_default(size=22)
    for i, (q, row) in enumerate(zip(qs, rows, strict=True)):
        if q["id"] != row["id"]:
            raise ValueError("Query order mismatch")
        y = 20 + 438 * i
        if row["status"] == "NOT_FOUND":
            draw.text(
                (20, y + 34), f"{q['id']}   /   NOT_FOUND", font=title, fill="#ffb272"
            )
            draw.multiline_text(
                (20, y + 100), textwrap.fill(q["text"], 76), font=body, fill="white"
            )
            continue
        t = row["time_s"]
        vid = row["video_id"]
        image = extract(paths[vid], t)
        image.thumbnail((736, 414), Image.Resampling.LANCZOS)
        canvas.paste(image, (20, y))
        draw.text((780, y + 34), q["id"], font=title, fill="#68dfc6")
        draw.multiline_text(
            (780, y + 94),
            textwrap.fill(q["text"], 26),
            font=body,
            fill="white",
            spacing=7,
        )
        draw.text((780, y + 314), f"{vid}   /   {t:g} s", font=title, fill="white")
        draw.text(
            (780, y + 366), f"Cosine   {row['score']:.5f}", font=body, fill="#acbfd2"
        )
    canvas.save(out, quality=94)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("videos", "queries", "answers", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    render(**vars(parser.parse_args()))
