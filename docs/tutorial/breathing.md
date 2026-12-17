# 4. Labels: check the breathing

The network learns from the breathing sensor. The **signal head** learns the sensor's
trace, and the **onset head** learns the inhale times a **detector** finds on it. This
step checks that those events are right, and leaves out data you cannot trust. You
never place events by hand: you choose the detector, and mark stretches or whole clips
to leave out.

!!! note "Inhale is up"
    Zephyr reads an inhale as a **peak** of the sensor and an exhale as a trough, as
    with a nasal thermistor, which cools when the animal breathes in. A sensor whose
    inhale is a trough must be negated before you write its file (see [Preparing your
    own data](../guides/your-data.md)).

## Review the clips

**Labels** has three tabs:

- **Selection** scores every clip in rolling windows (signal-to-noise, consistency,
  out-of-band breaths, alternation breaks, artifacts) and suggests a mark for each,
  include or exclude. **Auto** gives every clip the default detector. Suggestions are a
  starting point: look at a clip before you exclude it.
- **Editor** shows one clip's sensor, raw and processed, with the inhales and exhales
  the detector found, its rate, and the detector's settings. Mark the clip, or a bad
  stretch of it, to leave out.
- **Methods** compares the clips side by side and applies a detector to several.

**Save** writes the detector, marks, spans and `reviewed` into the clip list. The step
is done once every clip with a sensor is decided.

![Labels: a clip's sensor with its inhales and exhales, and the detector](../assets/screens/train-labels.webp){ .screen }

| Detector | Finds | Use it when |
| --- | --- | --- |
| `peak_detection` | peaks above one prominence threshold for the whole clip | the sensor's amplitude is steady |
| `adaptive_prominence` | peaks standing a fraction of the *local* range above their surroundings | the amplitude drifts, or shallow breaths sit beside deep ones (the default after **Auto**) |
| `hysteresis_cycles` | one peak and one trough per crossing of a local band | inhales and exhales must alternate strictly |

!!! example "What to exclude"
    The tutorial's six sessions passed the dataset's thermistor QC, so you should find
    nothing to leave out. On your own recordings, look for a mean rate far from the
    other sessions, many breaths out of band, or deep irregular dips that no detector
    setting turns into clean breaths. An excluded clip is left out of preprocessing,
    training and scoring; an excluded stretch is never scored or trained on.

```toml
[[clip]]
video = "../vr-foraging/behavior_789903_2025-10-29_20-06-45_span1_FaceCamera.mp4"
box = [230, 98, 96, 96]
reviewed = true
selection = "include"
excluded = [[112.4, 118.0]]     # seconds on the sensor's clock
```

??? example "The same from the command line"

    ```bash
    uv run zephyr annotate events mouse-breathing/clips.toml --auto   # the default detector
    ```

    Reviewing the labels by hand happens in the app.

[Next: split and train :octicons-arrow-right-24:](train.md){ .md-button .md-button--primary }
