# 7. Measure new videos

The **Measure** path runs a network on videos that have no breathing sensor. Its three
steps work on a **set**: a folder of the project, `predictions/<name>/`, holding the
set's videos, their crops, predictions and quality-control reports. **Use this network**
on Results opens it with the run's `best.pt`; Welcome's **Measure breathing in my
videos** opens it with any network.

## Videos

Choose the folder `new-videos` and the network (a run's `best.pt`, or any `.pt` file
on the server), then make the set. **Files** picks the videos and **Timestamps** names
each video's timestamps file, here `{stem}_timestamps.parquet`. The app lists the videos
it found and whether each has its timestamps. If some have none, it asks for frames per
second, and the rate is used for every video of that step: make the set from the videos
with timestamps, then add the others (narrow **Files** to them). Each video is its own
group.

![Videos: the set's videos, each with its crop and prediction](../assets/screens/measure-videos.webp){ .screen }

## Snout

As on the Train path, with one difference: the crop size is the network's and cannot
change. Click the snout of a video, **Place the rest for me** for the others, and check
each. Then **Predict breathing**: the app runs `zephyr predict --quality-control`,
keeping the cropped frames in the project's cache (it says how much space first).

![Snout: the network's crop on a new mouse](../assets/screens/measure-snout.webp){ .screen }

## Breathing

One video at a time: the crop at the playhead, the predicted trace with the inhales the
onset head found, the onset probability, the rate and the quality measure, over a bar
of the whole video. **Quality** opens the quality-control panel; **Export** downloads
the set's predictions and reports.

![Breathing: a new mouse's predicted trace, its rate and quality](../assets/screens/measure-breathing.webp){ .screen }

Each video gets `predictions/<set>/<video stem>.prediction.parquet`:

| Column | Holds |
| --- | --- |
| `time` | seconds, on the video's clock (60 Hz grid) |
| `frame` | the video frame at that time, counted from 0 |
| `signal` | the z-scored breathing trace, inhale up |
| `onset` | the onset head's inhale probability |
| `inhale` | true where the onset head found an inhale |

```python
import pandas as pd

p = pd.read_parquet(
    "mouse-breathing/predictions/new-videos/mouse07_session1.prediction.parquet"
)
inhale_times = p.loc[p["inhale"], "time"]
print(f"{len(inhale_times)} inhales, {1 / inhale_times.diff().median():.1f} Hz")
```

!!! warning "Scores, never a verdict"
    With no sensor nothing can be scored, but **quality control** measures each
    prediction from the network's own output and compares it with the network's
    validation windows. It never passes or fails a video: what to make of the scores is
    your call. See [Quality control](../guides/quality-control.md).

??? example "The same from the command line"

    ```bash
    uv run zephyr clips scan new-videos --glob '*.mp4' \
        --timestamps '{stem}_timestamps.parquet' \
        -o mouse-breathing/predictions/new-videos/videos.toml --checkpoint best.pt
    uv run zephyr annotate mouse-breathing/predictions/new-videos/videos.toml --prepare \
        --frame-dir mouse-breathing/frames
    uv run zephyr annotate mouse-breathing/predictions/new-videos/videos.toml --auto \
        --frame-dir mouse-breathing/frames   # once a crop is placed by hand in the app
    uv run zephyr predict --checkpoint best.pt \
        --clips mouse-breathing/predictions/new-videos/videos.toml \
        --out mouse-breathing/predictions/new-videos --cache mouse-breathing/cache \
        --quality-control
    ```

## What next

- Every rule your files must follow: [Preparing your own data](../guides/your-data.md).
- Hold out animals properly: [Designing experiments](../guides/experiments.md).
- Move the heavy steps to a GPU machine: [Working across
  machines](../guides/machines.md).
