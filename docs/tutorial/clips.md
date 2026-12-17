# 2. Videos: list the clips

A **clip list** is a TOML file that names your videos. Zephyr works out each clip's
timestamps, breathing file and session (its `group`) from the video's file name. The
list also holds what the next steps add: a crop per recording and the breathing labels.

## Make the list

On the Train path's **Videos**, open the folder `recordings`. **Files** picks the
videos (`*.mp4` by default), **Name** is the list's name (here `clips`, saved as
`clips.toml` in the project) and **Frame** the size every frame is shrunk to. The app shows what it would
list, and whether each video's timestamps and breathing file were found.

## Tell it how your files are named

Out of the box zephyr expects one particular naming, so on your own files the app says
the names do not match the pattern and opens **Other file names**. Fill in its three
fields:

```text
Name pattern     (?P<group>.+)
Timestamps       {stem}_timestamps.parquet
Breathing file   {stem}_thermistor.parquet
```

- **Name pattern** is a regular expression searched in each video's name, without its
  extension. It must capture a group called `group`: the **session**. Here the whole
  name, `mouse01_session1`, is the session.
- **Timestamps** and **Breathing file** are each video's other files, in the video's
  folder. `{stem}` is the video's name without its extension; every group the pattern
  captures can be used too.

Once every video shows its session and a sensor mark, **Make the list**: the app runs
`zephyr clips scan` and opens the list.

![New clip list: the recordings folder with its file names given](../assets/screens/train-new-list.webp){ .screen }

??? example "Other namings"
    | Your files | Name pattern | Timestamps | Breathing file |
    | --- | --- | --- | --- |
    | `m3_day2.avi`, `m3_day2_times.parquet`, `m3_day2_breath.parquet` | `(?P<group>.+)` | `{stem}_times.parquet` | `{stem}_breath.parquet` |
    | `m3_day2_cam0.mp4`, `m3_day2_cam0.parquet`, `m3_day2_sensor.parquet` | `(?P<group>.+)_cam0$` | `{stem}.parquet` | `{group}_sensor.parquet` |
    | `m3_day2_part1.mp4` (a session in parts), `m3_day2_part1.parquet`, `m3_day2_resp_part1.parquet` | `(?P<group>.+)_part(?P<part>\d+)$` | `{stem}.parquet` | `{group}_resp_part{part}.parquet` |

    The session should be the part of the name shared by all of one sitting's videos:
    one crop is placed per session (and folder), and splits keep a session whole.
    Files kept in per-session folders are covered in [Preparing your own
    data](../guides/your-data.md#files-in-session-folders).

!!! note "Videos without timestamps or without a sensor"
    If a video has no timestamps file, the app asks for **frames per second**, and the
    rate is used for every video listed in that step: list the videos that have
    timestamps first, then add the others with **Add videos** (narrow **Files** to
    them). Every video of a new Train list needs its breathing file; videos with none
    belong on the Measure path. A recording named as no pattern fits goes in on its own
    with **Add data**, by picking its files
    ([One recording at a time](../guides/your-data.md#one-recording-at-a-time)).

!!! tip "Choosing the frame"
    Crops are placed on frames shrunk to this size, and every crop is taken from them.
    Pick a size on which a crop of about a hundred pixels covers the snout, mouth and
    whisker pad. If you plan to start from a network someone else trained, use the frame
    and crop size it was trained with.

## Check the files

The list shows every video with its session, length, timestamps, sensor and crop.
**Check files** runs `zephyr clips check`, which reads every file the list names and
reports per video anything preprocessing or training would refuse: a missing column,
frames that differ from the timestamp rows, a sensor that shares no time with the video.

![Videos: the list's videos, each with its sensor and crop](../assets/screens/train-videos.webp){ .screen }

The names you gave are the list's `[derive]` table, so each clip needs only its video:

```toml title="mouse-breathing/clips.toml"
[preprocess]
target_size = [360, 270]

[derive]
pattern = "(?P<group>.+)"
timestamps = "{stem}_timestamps.parquet"
thermistor = "{stem}_thermistor.parquet"

[[clip]]
video = "../recordings/mouse01_session1.mp4"
# ...
```

See [Preparing your own data](../guides/your-data.md) for the rules the files must
follow, and [Clip lists](../reference/clip-lists.md) for every field.

??? example "The same from the command line"

    ```bash
    uv run zephyr clips scan recordings --glob '*.mp4' --target-size 360 270 \
        --pattern '(?P<group>.+)' \
        --timestamps '{stem}_timestamps.parquet' \
        --thermistor '{stem}_thermistor.parquet' -o mouse-breathing/clips.toml
    uv run zephyr clips check mouse-breathing/clips.toml
    ```

    A video with no timestamps file is scanned with `--frame-rate`, and a folder of
    videos with no sensor with `--unlabelled`.

[Next: place the snout crop :octicons-arrow-right-24:](boxes.md){ .md-button .md-button--primary }
