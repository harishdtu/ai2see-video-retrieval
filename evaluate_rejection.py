"""Fit on the locked calibration subset, then report each preselected rule."""

import csv
import json
from pathlib import Path

ROOT = Path("benchmarks/stage3")


def read(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows, method, cut):
    tp = tn = fp = fn = hits = wrong = ambiguous = unknown = lost = 0
    for row in rows:
        present = row["existence"] == "PRESENT"
        if row["existence"] == "UNCERTAIN":
            unknown += 1
            continue
        accepted = row[method] >= cut
        if present:
            if accepted:
                tp += 1
                hits += row["support"] == "yes"
                wrong += row["support"] == "no"
                ambiguous += row["support"] == "ambiguous"
            else:
                fn += 1
                lost += row["support"] == "yes"
        elif accepted:
            fp += 1
        else:
            tn += 1

    def ratio(n, d):
        return n / d if d else None

    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return dict(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        precision=ratio(tp, tp + fp),
        recall=recall,
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        far=ratio(fp, fp + tn),
        frr=ratio(fn, tp + fn),
        balanced_accuracy=(recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
        supported=hits,
        support_rate=ratio(hits, tp + fn),
        wrong_frame=wrong,
        ambiguous_frame=ambiguous,
        supported_lost=lost,
        unknown=unknown,
    )


def sweep(rows, method, floor):
    values = sorted({r[method] for r in rows if r["existence"] != "UNCERTAIN"})
    # Include the least restrictive observed boundary and the reject-all limit.
    thresholds = (
        [values[0]]
        + [(a + b) / 2 for a, b in zip(values, values[1:])]
        + [max(values) + 1e-8]
    )
    trials = [
        dict(method=method, threshold=t, **metrics(rows, method, t)) for t in thresholds
    ]
    best = max(
        (r for r in trials if r["recall"] >= floor),
        key=lambda r: (r["balanced_accuracy"], r["recall"], -r["threshold"]),
    )
    return best["threshold"], trials


def inputs():
    split = json.loads((ROOT / "calibration.json").read_text())
    cal = set(split["calibration"])
    test = set(split["evaluation"])
    labels = read("review.csv")
    assert not cal & test and cal | test == {r["id"] for r in labels}
    scores = [r for r in read("baseline_scores.csv") if r["rank"] == "1"]
    for row, s in zip(labels, scores, strict=True):
        assert row["id"] == s["id"]
        row.update(
            split="calibration" if row["id"] in cal else "evaluation",
            baseline=1,
            absolute=float(s["fused"]),
            agreement=-abs(float(s["global"]) - float(s["local"])),
        )
    return labels, split["minimum_recall"]


def fit():
    rows, floor = inputs()
    cal = [r for r in rows if r["split"] == "calibration"]
    thresholds = {"baseline": 0}
    trials = []
    for method in ("absolute", "agreement"):
        thresholds[method], table = sweep(cal, method, floor)
        trials.extend(table)
    write("threshold_sweep.csv", trials)
    return rows, thresholds


def evaluate():
    rows, cuts = fit()
    result = {"thresholds": cuts}
    for subset in ("calibration", "evaluation", "all"):
        group = [r for r in rows if subset == "all" or r["split"] == subset]
        result[subset] = {m: metrics(group, m, t) for m, t in cuts.items()}
    (ROOT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
