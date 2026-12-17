# Scoring

How `zephyr run` and `zephyr evaluate` score a prediction against the breathing sensor.

## The metrics

| Metric | Range | Better | What it measures |
| --- | --- | --- | --- |
| `correlation` | −1 to 1 | higher | Pearson correlation of the predicted and true traces at zero lag (no lag search) |
| `inhale_f1` | 0 to 1 | higher | F1 of the inhales found as peaks on the predicted trace (DSP) |
| `exhale_f1` | 0 to 1 | higher | F1 of the exhales found as troughs on the predicted trace (DSP) |
| `head_inhale_f1` | 0 to 1 | higher | F1 of the inhales the **onset head** asserts. This is the inhale score of a network with an onset head |
| `kl_ibi` | 0 to ∞ | lower | KL divergence between the true and predicted distributions of inter-inhale intervals: whether the rhythm matches, regardless of timing |

`evaluation.json` also holds a `composite` (0.5 × inhale F1 + 0.2 × exhale F1 +
0.2 × correlation + 0.1 × e^−KL), for orientation only.

## Rules

**By time, never by sample index.**
:   Video and sensor need not start together. A clip is scored at the prediction's
    timestamps, over the span both cover. Outside its span the sensor holds its edge
    value.

**The truth events are the clip's own.**
:   True inhales and exhales come from the event set the clip's detector produced, the
    same set its training target was built from, as cached. They are never re-detected
    at scoring. A cache entry whose events are stale is refused as "not in the feature
    cache": re-run `zephyr preprocess` on its list, which rebuilds only the targets.

**Event tolerance: 1.5 frames.**
:   A predicted event matches a true one on the nearest frame, or the frame before or
    after, of the prediction's own output grid: 25 ms at 60 Hz, 50 ms at 30 Hz. Each
    true event is matched at most once (an optimal one-to-one assignment).

**Predicted events come from the same detector.**
:   Events a network does not assert itself (exhales, and the inhales of a network
    without an onset head) are found by the clip's own detector, with the same
    parameters, run on the predicted trace over the span it shares with the sensor
    (`evaluate.predicted_events`; the 40 Hz low-pass is skipped below 80 Hz).

**Excluded spans are never scored.**
:   A clip's `excluded` spans, and clips marked `selection = "exclude"`, are left out.

**Scoring is on a 60 Hz grid.**
:   Whatever `output_fs` a network predicts at, scoring resamples to 60 Hz.

**Training clips are refused.**
:   A checkpoint records the videos it trained on, and `evaluate` refuses to score
    them.

!!! warning "Compare like with like"
    Scores made before and after a scoring rule changed (time alignment, event
    tolerance, the onset threshold) are not comparable. Re-score old checkpoints before you compare them.
    Earlier rules were: correlation by sample index; predicted events from one
    prominence threshold over the whole trace; an event tolerance of one 60 Hz frame
    (16.7 ms); head F1 always at 0.5; and an onset target peaking on the frame at or
    after each event (half a frame late on average, with a false onset at both ends of
    every window).

## Groups and summaries

`evaluation.json` reports each clip, each recording (a session's clips from one folder),
and each named test group, plus `all`. Group summaries average over recordings, with
the standard deviation (`_sd`) and the count (`_n`) of each metric. See [Output
files](outputs.md#evaluationjson).

## The onset threshold

The onset head's inhales are the local maxima of its probability above a threshold, at
least 50 ms apart. Each checkpoint carries its own threshold. With
`head_thresholds` in `[fold.train_params]`, training predicts the fold's `[fold.val]`
clips again once `best.pt` is fixed and keeps the threshold with the best mean inhale
F1; thresholds within `head_threshold_f1_tie` (0.002) of it tie, and the one whose
inhales per minute come closest to the truth's wins. A higher threshold trades missed
inhales for fewer false ones. Without `head_thresholds`, without `[fold.val]` clips, and
for checkpoints trained before, the threshold is 0.5.

`evaluate`, `predict`, quality control and the app use the checkpoint's threshold;
`--head-threshold` on `evaluate` and `predict` overrides it. Every output records the
value used and its source (`flag`, `checkpoint` or `default`), so an overridden score
never passes as the checkpoint's own. Snapshots (`epoch-<n>.pt`, `last.pt`) carry no
threshold, and the app's live validation snippets, drawn before one is chosen, use 0.5.

## The onset head's target

The onset head learns a Gaussian (width `onset_sigma_s`, 20 ms) centred on each true
inhale's exact time, between frames where the inhale falls there. It is built per
training window from the cached event times and never stored.
