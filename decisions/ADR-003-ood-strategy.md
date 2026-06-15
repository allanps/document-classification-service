# ADR-003: Out-of-distribution strategy for `other`

## Status
Accepted.

## Context
The brief is explicit: the `other` folder must not be used for training; it tests whether
the model flags unrecognized documents. So `other` is an out-of-distribution detection
problem, not an eleventh class. The dataset ships only 6 `other` documents, and they are
near-distribution English prose rather than gibberish.

## Decision
Train on the ten classes only. At inference, reject a document as `other` when **either** of
two signals from the probability vector is weak:

```
out-of-distribution  <=>  max_proba < proba_threshold  OR  margin < margin_threshold
```

where `margin` is the gap between the top two class probabilities. Calibrate both
thresholds from low percentiles of the in-domain validation signals (1st percentile for
max-probability, 2nd for margin), measured on correctly classified validation documents.

On the six OOD documents the dataset ships, the max-probability signal alone catches all of
them (all six score below 0.20). The margin is included as a deliberate robustness hedge
against out-of-distribution text the six samples do not represent, at the cost of a small rise
in in-domain false-flags (about 3.5% at the chosen operating point versus about 1% for the
probability signal alone).

## Alternatives considered
- **Single max-probability threshold.** The simplest choice, and on the six `other` samples it
  is sufficient: all six score below 0.20, so a single cut catches every one at about 1%
  in-domain false-flags. I did not stop there because six samples cannot show that all
  out-of-distribution text is diffuse. A single threshold is blind to a document that lands
  moderately confident on one class while splitting its mass, a plausible OOD shape the sample
  does not contain.
- **A trained `other` class.** Forbidden by the brief, and the 6 samples are far too few to
  learn a reliable negative class anyway.
- **Fitting the threshold to the 6 OOD samples.** Overfits to six points and would not
  generalize. The thresholds are calibrated on the in-domain distribution instead, and OOD
  recall is reported, not optimized.
- **Entropy or temperature scaling.** Entropy is an equally good single signal here (similar
  ROC-AUC) but less interpretable to tune in production than a probability floor plus a
  margin floor.

## Why the margin helps
A genuine in-domain document has a decisive winning class. Off-topic text spreads
probability across several classes with no clear leader, so its margin is small even when
its max-probability is not the lowest. Combining the two signals catches both failure modes:
diffuse (low max-probability) and ambiguous (low margin).

## Consequences
- At the calibrated operating point, about 3.5% of in-domain documents are flagged `other`
  (a bounded, acceptable false-positive cost) and all 6 OOD probes are caught. The 3.5% is
  measured on the same validation split the thresholds are calibrated on, so it is an in-sample
  lower bound rather than an out-of-sample estimate.
- The model abstains on genuinely uncertain inputs rather than guessing, which is the safer
  behavior in a legal setting.
- Both thresholds are stored in the artifact and overridable at runtime, so the operating
  point can be tuned without retraining.
- Reported OOD numbers carry an explicit small-sample caveat.
