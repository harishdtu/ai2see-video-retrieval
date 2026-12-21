# Open-set search and calibration

## Before the sweep

The [split](../benchmarks/stage3/calibration.json) takes every third prompt starting at the first through the first ten (scene, bench, small object, spatial relation), then the first three new prompts. This gives five present and two absent examples. The remaining 13 are held out from rejection fitting. Earlier stages already used their own prompts to assess retrieval. This is not a blind test of the underlying retriever.

Prediction: thresholding the highest fused score will reject at least one calibration distractor while retaining at least four of five present prompts. I expect object and scene overlap to defeat some rejections. A counterexample would be an absent composition with a score above nearly all present prompts.

Use midpoints between sorted distinct calibration scores plus accept-all and reject-all endpoints. Maximize balanced accuracy subject to present-query recall of at least 80%, breaking ties toward higher recall and then lower thresholds. The recall floor limits losses to one calibration positive. Count presence independently of localization. Exclude uncertain existence from binary metrics. Report the number of visibly supported winners separately.

## Research notes

A finite nonempty index always has a highest score, even when the requested evidence is outside the collection. Open-set search permits abstention. A normalized dot product measures angular alignment. It has no learned mapping to the probability that every detail is correct. A white bus may still match the words for a bus and a parking lot.

The global view may omit a small object or dilute it with background. A crop can restore detail but discard relationships. Taking a maximum over extra views gives more chances for a high accidental match. Thus the distribution of best regional scores differs from that of a single center view. A strict cutoff can remove low-scoring genuine hits. Increasing it trades recall for fewer false accepts, without guaranteeing better precision. Near-identical neighboring frames can make a genuine match's runner-up nearly as strong.

Calibration chooses a policy on labeled examples. Evaluation measures the locked policy on different examples. Neither subset is big enough to establish a portable confidence threshold.
