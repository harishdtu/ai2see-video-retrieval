"""Check submission JSON against the frozen review and render only the new top hits."""

import json
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont
from evaluate_rejection import ROOT, inputs, write
from src.rejection import CONFIG
from src.retrieval import discover, read_queries
from sheet import extract


def main():
    review, _ = inputs()
    baseline = json.loads((ROOT / "baseline_answers.json").read_text())
    final = json.loads((ROOT / "improved_answers.json").read_text())
    queries = read_queries(Path("data/twenty.json"))
    first = len(read_queries(Path("data/all.json")))
    paths = {p.stem: p for p in discover(Path("data/all"))}
    canvas = Image.new("RGB", (1240, (len(final) - first) * 432), "#101923")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=23)
    rows = []
    method = CONFIG["default"]
    for i, (q, r, b, a) in enumerate(
        zip(queries, review, baseline, final, strict=True)
    ):
        assert q["id"] == r["id"] == b["id"] == a["id"]
        rejected = r[method] < CONFIG[method]
        assert a == ({"id": q["id"], "status": "NOT_FOUND"} if rejected else b)
        verdict = (
            ("correct rejection" if r["existence"] == "ABSENT" else "false rejection")
            if rejected
            else {"yes": "supported", "no": "unsupported", "ambiguous": "ambiguous"}[
                r["support"]
            ]
        )
        rows.append(
            dict(
                id=q["id"],
                existence=r["existence"],
                split=r["split"],
                baseline_video=b["video_id"],
                baseline_time=b["time_s"],
                baseline_score=b["score"],
                baseline_support=r["support"],
                view_gap=-r["agreement"],
                status=a["status"],
                video=a.get("video_id", ""),
                time_s=a.get("time_s", ""),
                score=a.get("score", ""),
                reason="view gap exceeds limit" if rejected else "",
                assessment=verdict,
                observation=r["observation"],
            )
        )
        if i < first:
            continue
        y = (i - first) * 432
        frame = extract(paths[b["video_id"]], b["time_s"])
        frame.thumbnail((736, 414), Image.Resampling.LANCZOS)
        canvas.paste(frame, (10, y + 8))
        color = "#ffb272" if rejected else "#6ce8ca"
        draw.text(
            (770, y + 28), f"{q['id']}   /   {a['status']}", font=font, fill=color
        )
        draw.multiline_text(
            (770, y + 79),
            textwrap.fill(q["text"], 36),
            font=font,
            fill="white",
            spacing=5,
        )
        draw.text(
            (770, y + 252),
            "REJECTED BASELINE CANDIDATE" if rejected else "RETURNED FRAME",
            font=font,
            fill=color,
        )
        draw.text(
            (770, y + 291),
            f"{b['video_id']}   {b['time_s']:g} s   /   score {b['score']:.5f}",
            font=font,
            fill="white",
        )
        draw.text(
            (770, y + 332), f"View gap   {-r['agreement']:.5f}", font=font, fill="white"
        )
        draw.text((770, y + 370), f"Review   {verdict}", font=font, fill="white")
    write("comparison.csv", rows)
    dest = Path("evidence/stage3")
    dest.mkdir(exist_ok=True, parents=True)
    canvas.save(dest / "new_queries.jpg", quality=92)


if __name__ == "__main__":
    main()
