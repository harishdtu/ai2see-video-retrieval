"""One temporal link, with strict same-clip matching and target timestamps."""

from dataclasses import dataclass
import re

import numpy as np

from .rejection import CONFIG
from .spatial import scores


@dataclass(frozen=True)
class Plan:
    original: str
    target: str
    contexts: tuple[str, ...] = ()
    relation: str = ""
    departure: bool = False

    @property
    def valid(self):
        return bool(self.contexts)


LINK = re.compile(r"\b(before|after|followed by|and then|once)\b", re.I)


def clean(text):
    return re.sub(
        r"^(?:please )?(?:show|find|locate)(?: me)?\s+",
        "",
        text.strip(" ,.!?"),
        flags=re.I,
    )


def parse(text):
    fallback = Plan(text, text)
    body = clean(" ".join(text.split()))
    links = list(LINK.finditer(body))
    if len(links) != 1 or re.search(
        r"\b(?:until|while|during|unless|either)\b", body, re.I
    ):
        return fallback
    link = links[0]
    word = link.group().lower()
    left, right = body[: link.start()], body[link.end() :]
    if not left.strip():
        if word not in ("after", "before", "once") or "," not in right:
            return fallback
        right, left = right.split(",", 1)
    target, context = clean(left), clean(right)
    if (
        not target
        or not context
        or re.match(r"^(?:a |an |\d+ )?(?:seconds?|minutes?|hours?)\b", context, re.I)
    ):
        return fallback
    relation = "before" if word in ("before", "followed by", "and then") else "after"
    gone = re.search(
        r"\s+(?:(?:is|are|has|have|had) )?(?:gone|left|departed|disappeared|finished|ended|no longer visible)$",
        context,
        re.I,
    )
    if gone and relation == "before":
        return fallback
    if gone:
        context = context[: gone.start()]
    parts = re.split(r"\s+and\s+", context, flags=re.I) if gone else [context]
    if any(not p.strip() for p in parts):
        return fallback
    return Plan(text, target, tuple(parts), relation, bool(gone))


def contextualize(plan, context):
    # Recover an explicit place from the target for a shared scene or "there".
    place = re.search(
        r"\b(at|toward|towards|near|beside)\s+((?:the|a|an)\s+[^,]+)$",
        plan.target,
        re.I,
    )
    if place and re.search(r"\bthere$", context, re.I):
        return re.sub(r"\bthere$", "at " + place[2], context, flags=re.I)
    if (
        place
        and place[1].lower() == "at"
        and not re.search(r"\b(?:at|near|beside)\b", context, re.I)
    ):
        return context + " " + place[0]
    return context


def join(ids, times, target, contexts, relation, departure=False):
    """Scan in chronological or reverse order. Equal timestamps cannot pair."""
    if not len(target) or not len(contexts):
        return None
    # Require both relative prominence and a minimum level of visual evidence.
    winner = None
    for vid in np.unique(ids):
        indices = np.flatnonzero(ids == vid)
        within = contexts[:, indices]
        if np.any(np.ptp(within, axis=1) < 1e-6):
            continue
        thresholds = np.maximum(
            0.16,
            np.maximum(np.quantile(within, 0.90, axis=1), within.max(axis=1) - 0.03),
        )
        order = indices[np.argsort(times[indices], kind="stable")]
        if relation == "before":
            order = order[::-1]
        peaks = np.full(len(contexts), -np.inf)
        parents = np.full(len(contexts), -1, dtype=int)
        cursor = 0
        for j in order:
            while times[order[cursor]] != times[j]:
                k = order[cursor]
                better = contexts[:, k] > peaks
                peaks[better] = contexts[better, k]
                parents[better] = k
                cursor += 1
            if target[j] < 0.16 or np.any(peaks < thresholds):
                continue
            if departure and np.any(peaks - contexts[:, j] < 0.01):
                continue
            value = 0.75 * float(target[j]) + 0.25 * float(peaks.mean())
            if winner is None or (value, -int(j)) > (winner[0], -winner[1]):
                winner = (value, int(j), parents.copy())
    return winner


def temporal_hit(db, local, q, plan, features, policy, ordered):
    x, ids, times = db
    fused, global_scores, regional = scores(x, local, features, 0.5, components=True)
    detail = dict(
        target=plan.target,
        relation=plan.relation,
        departure=plan.departure,
        contexts=[],
    )
    target = fused[0].copy()
    eligible = target >= max(0.16, float(target.max()) - 0.03)
    if policy == "agreement":
        eligible &= (
            -np.abs(global_scores[0].astype(float) - regional[0]) >= CONFIG[policy]
        )
    elif policy == "absolute":
        eligible &= target >= CONFIG[policy]
    if not eligible.any():
        detail["reason"] = "no eligible target"
        return {"id": q["id"], "status": "NOT_FOUND"}, detail
    target[~eligible] = -np.inf
    if ordered:
        match = join(ids, times, target, fused[1:], plan.relation, plan.departure)
        if match is None:
            detail["reason"] = "no supported same-video sequence"
            return {"id": q["id"], "status": "NOT_FOUND"}, detail
        value, j, parents = match
        for i, k in enumerate(parents, 1):
            detail["contexts"].append(
                dict(
                    text=contextualize(plan, plan.contexts[i - 1]),
                    video_id=str(ids[k]),
                    time_s=float(times[k]),
                    score=float(fused[i, k]),
                    at_target=float(fused[i, j]),
                )
            )
    else:
        j = int(target.argmax())
        value = float(fused[0, j])
    hit = dict(
        id=q["id"],
        status="FOUND",
        video_id=str(ids[j]),
        time_s=float(times[j]),
        score=float(fused[0, j]),
    )
    agreement = -abs(float(global_scores[0, j]) - float(regional[0, j]))
    detail.update(candidate=hit.copy(), agreement=agreement, sequence_score=value)
    hit["score"] = value
    return hit, detail
