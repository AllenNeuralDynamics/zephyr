# Quality control

!!! warning "Experimental"
    Quality control is under active development. Its measures and the report format
    may change. It reports scores, never a verdict: what to make of them is your call.

On a video without a breathing sensor nothing can be scored, yet you still want to know
how far to trust a prediction. Quality control measures each prediction from the
network's own output, its trace and onset probability, with label-free
**measures**, over the whole video and per window. With the checkpoint's reference,
each measure is also placed among the checkpoint's own validation windows, where the
truth was known.

It costs nothing beyond the prediction itself. No measure needs extra
network passes, other checkpoints or the video itself.

## Run it

Quality control runs with the prediction, in the same pass. In the app, **Predict
breathing** on the Snout step runs it. From the command line, add
`--quality-control` to `zephyr predict`:

```bash
uv run zephyr predict --checkpoint best.pt --clips new.toml --out predictions/ \
    --quality-control [--qc-reference qc-reference.json]
```

Beside each `<video stem>.prediction.parquet` it writes `<video stem>.qc.json`: every
measure over the whole clip (`summary`) and per window (`windows`, 30 s), and with a
reference each one's `percentiles`. The reference is `qc-reference.json` beside the
checkpoint, which training writes, unless `--qc-reference` names another.
`predictions.json` records how the folder was measured, and a folder measured otherwise
is refused. The report is
made from the prediction alone, so it is the same whether or not the video has a
thermistor.

## In the app

On the Breathing step, **Quality** opens a panel with the video's scores, each the
spread of a measure over the video's 30-s windows (box: middle half; whiskers: 5–95%;
line: median). When the checkpoint has a reference, two rows sit above the video's:
its validation windows that were predicted at least as well as **Split at true F1 ≥**
(0.9 by default) and the rest, so you see what good and poor predictions scored where
the truth was known; without a reference, the videos are shown against each other.
The chosen measure is also drawn over the video's windows under its trace, the
windows beyond the reference's good range marked. The panel only reads the set's
folder; nothing is passed or failed. See [The served app](../reference/web-app.md#quality-control).

## Read the scores

Every summary and window keeps each measure's value, `null` when it has none (for
example expected precision without a reference). With a reference, `percentiles` says
where each value lies among the checkpoint's validation windows: the percentage of
them with a lower value. A percentile is a position, not a pass or a fail.

```python
from zephyr.quality_control import load_reports

summaries, windows = load_reports("qc/")
windows[["start", "end", "head_trace_f1", "pct_head_trace_f1"]]
```

`load_reports` reads a folder back as two tables, with percentiles as `pct_<measure>`
columns. The reference itself holds every validation window's measures beside its true
scores (`Reference.validation`), so you can see what values went with good and bad
predictions there.

## The measures

| Family | Measure | A better prediction tends to |
| --- | --- | --- |
| rhythm | `too_fast_frac` | have fewer breaths faster than `breathing_ceiling_hz` (15 Hz), which a mouse cannot do |
| rhythm | `alternation_break_frac` | alternate inhales and exhales |
| rhythm | `flat_breath_frac` | have few stretches where the trace swings less than `flat_ratio` of the clip's median breath |
| head | `head_trace_f1` | have the onset head's inhales agree with peaks on its own trace |
| head | `peak_prob` | have high inhale peaks (a decided head) |
| head | `ambiguous_peak_frac` | have few peaks between `ambiguous_floor` and the checkpoint's onset threshold |
| head | `onset_background` | have a low probability between inhales |
| head | `expected_precision` | have a high calibrated chance that the asserted inhales are real (needs a reference) |

The breathing rate is reported as a description: usual rates change with running,
odours and task.

!!! warning "Measures are proxies"
    The measures do not see the truth, and only animals with a sensor show how well
    they track it. A video unlike the validation windows is different, not necessarily
    wrong; one like them can still be wrong.

## The reference

A **reference** holds a calibration of the checkpoint's onset head, for the
expected-precision measure, and every measure on the windows of labelled clips the
checkpoint never trained on, its validation animals, beside their true scores. Training
writes it beside `best.pt` as `qc-reference.json` when the run chooses its onset
threshold on validation clips (`head_thresholds`); an experiment written by the app's
Split with validation sessions always does. For a checkpoint without one, make it
yourself:

```bash
uv run zephyr quality-control reference --checkpoint best.pt --clips clips.toml \
    --groups m4-day1 m6-day1 --cache cache/ --out qc-reference.json
```

The reference is tied to its checkpoint by SHA-256, and a run with another checkpoint
refuses it. It finds the head's inhales at the checkpoint's own onset threshold, as
every measure does (DSP peaks on the trace for a checkpoint without an onset head), and
`predict` refuses a reference calibrated at another threshold. The calibration is a
logistic fit of the chance that an inhale the head asserts with a given peak is real.
Clips the checkpoint trained on are refused. Ship it beside `best.pt`. `--max-clips` predicts fewer clips.
