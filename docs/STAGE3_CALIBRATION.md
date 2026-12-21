# Open-set search and calibration

Background reading includes [Radford et al. on CLIP training](https://proceedings.mlr.press/v139/radford21a.html) and [Guo et al. on probability calibration](https://proceedings.mlr.press/v70/guo17a.html). Here calibration means selecting an operating point. The pipeline does not estimate correctness probabilities.

## Before the sweep

The [split](../benchmarks/stage3/calibration.json) takes every third prompt starting at the first through the first ten (scene, bench, small object, spatial relation), then the first three new prompts. This gives five present and two absent examples. The remaining 13 are held out from rejection fitting. Earlier stages already used their own prompts to assess retrieval. This is not a blind test of the underlying retriever.

Prediction: thresholding the highest fused score will reject at least one calibration distractor while retaining at least four of five present prompts. I expect object and scene overlap to defeat some rejections. A counterexample would be an absent composition with a score above nearly all present prompts.

Use midpoints between sorted distinct calibration scores plus accept-all and reject-all endpoints. Maximize balanced accuracy subject to present-query recall of at least 80%, breaking ties toward higher recall and then lower thresholds. The recall floor limits losses to one calibration positive. Count presence independently of localization. Exclude uncertain existence from binary metrics. Report the number of visibly supported winners separately.

## Research notes

A finite nonempty index always has a highest score, even when the requested evidence is outside the collection. Open-set search permits abstention. A normalized dot product measures angular alignment. It has no learned mapping to the probability that every detail is correct. A white bus may still match the words for a bus and a parking lot.

The global view may omit a small object or dilute it with background. A crop can restore detail but discard relationships. Taking a maximum over extra views gives more chances for a high accidental match. Thus the distribution of best regional scores differs from that of a single center view. A strict cutoff can remove low-scoring genuine hits. Increasing it trades recall for fewer false accepts, without guaranteeing better precision. Near-identical neighboring frames can make a genuine match's runner-up nearly as strong.

Calibration chooses a policy on labeled examples. Evaluation measures the locked policy on different examples. Neither subset is big enough to establish a portable confidence threshold.

## Lock before evaluation

The accept-all endpoint is the minimum calibration value. Reject-all is just beyond the maximum. The absolute fit chose 0.23161473870277405 (all seven accepted). Two absent queries scored above the genuine hydrant. For the absent gym cyclist, the local maximum exceeded the global score by 0.02612. Test a second rule using negative absolute disagreement between the two views at the winning frame. Fit the same sweep and objective. The chosen minimum agreement is -0.020022913813591003. This rejects the gym cyclist and retains all five calibration positives. Shared mistakes may pass both views. A genuine peripheral object can also cause disagreement.

Freeze both cutoffs here. Prefer agreement only if it raises held-out balanced accuracy over the absolute rule without reducing supported retrievals. Otherwise keep the simpler absolute policy. The holdout therefore informs model selection once, not threshold fitting or repeated iterations.
