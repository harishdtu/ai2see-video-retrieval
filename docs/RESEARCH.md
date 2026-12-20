# From image–text pairs to video search

## What does CLIP learn?

CLIP learns to pick the caption paired with an image and the image paired with a caption. This makes the same model useful for searching in either direction.

An image encoder (a modified ResNet or Vision Transformer in the original paper) summarizes pixels. A text Transformer summarizes a tokenized caption at its end token. Separate learned linear projections put both summaries into a shared space with the same number of coordinates. Training gives those coordinates a common meaning across modalities. The encoders run independently, so a new query can reuse stored image vectors.

## How training turns angles into scores

For a nonzero projected vector $x$, L2 normalization gives $u=x/\|x\|_2$. Its length is now one. For unit image and text vectors, the dot product $u_i^T v_j$ equals their cosine similarity. It ranges from −1 to 1 and measures alignment independently of vector length.

For a batch of $N$ paired examples, form the matrix of logits

$$
S_{ij}=u_i^T v_j / \tau.
$$

The diagonal contains the $N$ positives. The other $N(N-1)$ entries act as negatives. Two captions might both describe the same scene, so some of these negatives are noisy.

Row-wise softmax asks which caption fits each image. Column-wise softmax asks which image fits each caption. Symmetric cross-entropy averages the two penalties for assigning low probability to the paired example.

$$
L=-\frac{1}{2N}\sum_i\left[
\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}}
+\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}
\right].
$$

If every score ties, each direction gives the correct pair probability $1/N$ and the loss is $\log N$. This is a useful check on the averaging factor.

CLIP learns the log of the inverse temperature, so the multiplier stays positive. Smaller $\tau$ sharpens the softmax and changes the training gradients. At inference, multiplying every score by the same positive constant leaves the ranking unchanged.

See [Radford et al., §2.3 and Figure 3](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf) for the original algorithm.

## What changes at inference?

**Zero-shot classification** embeds descriptive prompts for candidate classes and selects the closest one to an image without fitting a classifier on labeled examples of those classes. Wording can matter. See [OpenAI’s overview](https://openai.com/index/clip/).

**Retrieval** fixes the text vector $q$ and ranks the rows of an image matrix $X$ by $Xq$. For $F$ frames of dimension $d$, exact scoring takes $O(Fd)$ work and the cached vectors occupy $O(Fd)$ space. Decoding and image encoding are offline costs. Text encoding, scoring and selecting results are online costs.

A winner exists for every nonempty index, even when the target is absent. Softmax over candidates also changes when duplicates are added. Neither a high relative rank nor a raw cosine is a calibrated probability of presence.

## Where frame search can fail

These are hypotheses to test on authorized data. No assessment results are available yet.

| Risk | Why it matters | Possible response and cost |
| --- | --- | --- |
| Small objects | Resizing can erase detail. A global vector may favor the background. | Encode overlapping crops alongside the whole frame. Each crop adds inference and storage, and maximizing over crops gives distractors more chances to score well. |
| Relationships | Swapping actor and recipient preserves most words and visual entities. Pair matching gives limited supervision for who did what. | Rerank a shortlist using joint image–text attention. This adds query-time work and cannot recover missed candidates. |
| Negation | An unmatched training pair does not explicitly teach logical absence. A named object may still drive the score in a negated phrase. | Check positive evidence for the excluded concept separately. A missed detection remains ambiguous, and rejection needs independent calibration data. |
| Sampling | Unlike independent images, adjacent frames repeat evidence. An event shorter than the sampling interval can fall entirely between samples. | Sample more densely at higher decoding and encoding cost. Group nearby hits to reduce duplicates, with a risk of merging separate events. |
| Event order | Reversing frames preserves their mean and maximum scores. A single still cannot establish a transition. | Match event candidates by timestamp within one video. More candidates increase matching work. Motion-sensitive models may be needed to verify actions. |

For an ordered pair of events, a useful sanity check is to reverse the timeline. The individual frame scores should follow their frames, while the decision about order should change if the two events occur once at distinct times.
