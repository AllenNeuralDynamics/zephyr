# Tutorial

This tutorial walks through a project in the served app, `zephyr app`, on your own
recordings: from a folder of videos to a network that predicts breathing on animals it
has never seen. Each page shows one step of the app and the commands it runs, so you can
do the same on a cluster.

The app has two paths through a project:

- **Train** a network on recordings with a breathing sensor: **Videos**, **Snout**,
  **Labels**, **Split**, **Train** and **Results**.
- **Measure** breathing in new videos with that network (or any you have):
  **Videos**, **Snout** and **Breathing**.

You will:

1. [open a project](project.md), a folder that holds everything you make;
2. [list the videos](clips.md) and tell the app how your files are named;
3. [place the snout crop](boxes.md) of each recording;
4. [check the breathing labels](breathing.md) the network learns from;
5. [split the sessions and train](train.md), holding out whole animals;
6. [read the results](results.md) on the held-out sessions;
7. [measure breathing in new videos](predict.md), which have no sensor, and read
   their quality control.

!!! tip "The details are in the app"
    These pages give the workflow. Every screen of the app has its own guided tour,
    which shows its controls one at a time: it starts the first time you open the
    screen, and **Help › Tour of this screen** replays it. `?` lists the screen's keys.

## Your recordings

Zephyr does not care how you acquired your data. Per recording it reads up to three
files:

| File | What it holds | Needed |
| --- | --- | --- |
| a **video** | anything `ffmpeg` decodes (`.mp4`, `.avi`, ...), from a fixed camera that sees the snout | always |
| its **frame timestamps** | a parquet or CSV file with a column `Time`: seconds, one row per frame, in decode order | optional: give the video's frame rate instead |
| a **breathing sensor** | a parquet or CSV file with columns `Time` (seconds) and `Signal`, inhale up, for example a nasal thermistor | to train and to score; not to measure |

Both `Time` columns must be on the same clock. The names are yours. This tutorial uses
a folder like this one, one session from each of six mice, with hardware timestamps:

```text
recordings/
  mouse01_session1.mp4
  mouse01_session1_timestamps.parquet
  mouse01_session1_thermistor.parquet
  mouse02_session1.mp4
  mouse02_session1_timestamps.parquet
  mouse02_session1_thermistor.parquet
  ...
  mouse06_session1_thermistor.parquet
new-videos/                             # measured at the end: no sensor
  mouse07_session1.mp4
  mouse07_session1_timestamps.parquet
  mouse08_session1.mp4
  mouse08_session1_timestamps.parquet
```

Two cases are common and both are fine:

- **A video with no timestamps file.** Timestamps are optional: give the video's frame
  rate instead, and the app asks for it when it lists the videos. Frame *i* is then at
  *i* / rate seconds from the first frame, which assumes the camera dropped no frames.
  To train against a sensor this way, the sensor's `Time` must also count from the
  video's first frame; to only measure breathing, nothing else is needed.
- **A video with no sensor.** It cannot be trained on or scored, but it can be
  measured: put it on the Measure path ([step 7](predict.md)).

!!! tip "Files in CSV"
    CSV works directly: zephyr reads a `.csv` as it reads a `.parquet`, by its suffix.
    Its first line names the columns (`Time`, `Signal`); other columns are ignored.
    Name the files in the list's templates, for example
    `timestamps = "{stem}_timestamps.csv"` and `thermistor = "{stem}_thermistor.csv"`
    (**Other file names** in the app, `--timestamps` and `--thermistor` for
    `clips scan`). The rules are in [Preparing your own data](../guides/your-data.md).

    Rename the columns to `Time` and `Signal` if yours are called otherwise, and
    negate `Signal` if an inhale is a trough on your sensor.

[Preparing your own data](../guides/your-data.md) lists every rule the files must
follow (sampling rates, clocks, sensor direction) and how to write timestamps from a
video.

### How many recordings

A network is scored on animals it never trained on, so a split needs whole animals on
each side: several to train on, at least one to stop training early (validation) and at
least one to test. Six animals, as here, is enough to try the workflow, not to trust
the scores: more animals in training give a network that holds up better on new ones,
and a test on one animal says little about the next. Each session should hold a few
minutes of clean sensor. Starting from a network that is already trained
(`init_from`, see [Designing experiments](../guides/experiments.md)) needs fewer
recordings of your own.

??? note "No recordings yet? Try the example data"
    The repository's `examples/clips.toml` lists six public clips from the lab that
    develops zephyr, with their crops placed, and `examples/experiment.toml` splits them
    by animal. Their files are named differently from this tutorial's (the list's
    `[derive]` maps them) and download without credentials from
    `s3://aind-scratch-data/vr-foraging/zephyr-dataset/clips/` into `data/vr-foraging/`:
    for each video the list names, the video, `<video stem>.parquet` and the
    thermistor file its `[derive]` names.

## Open the app

With zephyr installed ([Installation](../installation.md)):

```bash
zephyr app
```

It prints a link and opens it in your browser; on another machine, see [The served
app](../reference/web-app.md#on-another-machine). The steps of the path you are on are
listed on the left, each marked done or to do from what the project folder holds. The
status bar shows the running step; its log shows each command the app runs, with **Copy
command** to run it in a terminal.

The screenshots come from a small synthetic project, named as above, that
`scripts/docs_screenshots.py` makes; your videos will look different.

[Start: open a project :octicons-arrow-right-24:](project.md){ .md-button .md-button--primary }
