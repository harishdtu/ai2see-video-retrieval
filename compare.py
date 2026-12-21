"""Render paired top-1 frames using the recorded human review."""

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sheet import extract
from src.retrieval import discover, read_queries


def render():
    root = Path("benchmarks/stage2")
    out = Path("evidence/stage2")
    out.mkdir(parents=True, exist_ok=True)
    paths = {p.stem: p for p in discover(Path("data/all"))}
    qs = read_queries(Path("data/all.json"))
    groups = [
        json.loads((root / f"{k}_answers.json").read_text())
        for k in ("baseline", "improved")
    ]
    with (root / "comparison.csv").open(encoding="utf-8") as f:
        review = list(csv.DictReader(f))
    font = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=21)
    for part, start, end in (("original", 0, 5), ("new", 5, len(qs))):
        sheet = Image.new("RGB", (1648, 574 * (end - start)), "#101923")
        draw = ImageDraw.Draw(sheet)
        for i in range(start, end):
            q = qs[i]
            y = (i - start) * 574
            draw.text(
                (16, y + 12), q["id"] + "   " + q["text"], fill="white", font=font
            )
            for j, name in enumerate(("baseline", "fusion")):
                item = groups[j][i]
                vid, t = item["video_id"], item["time_s"]
                record = review[i]
                if (
                    record["id"] != q["id"]
                    or item["id"] != q["id"]
                    or record[name + "_video"] != vid
                    or float(record[name + "_time"]) != t
                    or float(record[name + "_score"]) != item["score"]
                ):
                    raise ValueError("Evidence differs from reviewed prediction")
                im = extract(paths[vid], t)
                im.thumbnail((800, 450), Image.Resampling.LANCZOS)
                x = 16 + j * 816
                sheet.paste(im, (x, y + 55))
                verdict = record[name + "_verdict"]
                label = f"{name.upper()}    {vid}   /   {t:g} s     score {item['score']:.5f}      {verdict.upper()}"
                draw.text(
                    (x, y + 519),
                    label,
                    font=small,
                    fill={
                        "supported": "#65e2bf",
                        "miss": "#ff948a",
                        "ambiguous": "#ffc965",
                    }[verdict],
                )
        sheet.save(out / f"before_after_{part}.jpg", quality=92)


if __name__ == "__main__":
    render()
