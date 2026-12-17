# Commands

Every step is a subcommand of `zephyr` ([Installation](../installation.md)); in a
clone, run them with `uv run zephyr <subcommand>`. `zephyr --version` prints the
version installed. `zephyr <subcommand> --help` prints only a one-line summary; this
page lists every flag, and each command's module docstring (e.g. `src/zephyr/run.py`)
describes it in full.

| Command | Does |
| --- | --- |
| [`app`](#app) | the served app, in a browser, here or over SSH |
| [`clips scan`](#clips-scan) | make a clip list from a folder of videos |
| [`clips check`](#clips-check) | read every file of a list and report what would be refused |
| [`clips frame`](#clips-frame) | put clips on a frame of their own, their boxes carried across |
| [`annotate`](#annotate) | cache one frame per clip, or match boxes from those placed |
| [`annotate events`](#annotate-events) | give every clip the default breathing-event detector |
| [`preprocess`](#preprocess) | decode, crop and gray clips into the feature cache |
| [`run`](#run) | train an experiment's folds and score their test groups |
| [`evaluate`](#evaluate) | score checkpoints on clip lists |
| [`predict`](#predict) | predict breathing on videos, no sensor needed |
| [`quality-control reference`](#quality-control-reference) | measure a checkpoint once on its validation clips |
| [`schema`](#schema) | write JSON schemas of the config files |

## app

```text
zephyr app [path] [--host 127.0.0.1] [--port 8000] [--no-browser]
```

| Flag | Meaning |
| --- | --- |
| `path` | a project folder. A new folder becomes a project |
| `--host` | the address to listen on (default `127.0.0.1`, this machine only) |
| `--port` | the port (default 8000); when it is busy, the first free of the next ten |
| `--no-browser` | print the link, open nothing |

Prints `http://127.0.0.1:8000/?token=...`, the link with this session's token, and
opens it. Needs the `app` extra. See [The served app](web-app.md).

## clips scan

```text
zephyr clips scan <directory> --glob <pattern> -o <list.toml> [options]
```

| Flag | Meaning |
| --- | --- |
| `--glob` | video file pattern, e.g. `'*_cam0.mp4'`; repeat to combine |
| `-o`, `--out` | the clip list to write |
| `--target-size W H` | the frame size boxes are placed on (default: the first video's native size) |
| `--unlabelled` | mark every clip `thermistor = false` (prediction only) |
| `--pattern` | `[derive]` pattern: a regex over the video's file stem, capturing `group` |
| `--timestamps` | `[derive]` timestamps template |
| `--frame-rate HZ` | the videos have no timestamps: each clip gets `frame_rate = HZ`, frame *i* at *i* / HZ s (assumes no dropped frames) |
| `--thermistor` | `[derive]` breathing-file template |
| `--checkpoint` | a list to predict with this network: no sensor, its `[preprocess]`, each video its own group unless `--pattern` |

The scan checks that every derived file exists. The list's `[events]` starts as
`adaptive_prominence`.

## clips check

```text
zephyr clips check <list.toml> [--json report.json]
```

Reads every file the list names and reports, per clip, what preprocessing or training
would refuse: missing files or columns, a frame count that differs from the timestamp
rows, a camera slower than `select_fs`, a breathing sensor at 80 Hz or less, a sensor
and video that share no time, a missing box. It exits non-zero if any clip has a problem. `--json` also writes the
report.

## clips frame

```text
zephyr clips frame <list.toml> --input-scale N [--match REGEX]
```

| Flag | Meaning |
| --- | --- |
| `--input-scale N` | put the clips on `N` times the list's `target_size` (their own `frame`); `1` puts them back on the list's |
| `--match` | only clips whose video path matches this regex (default: every clip, excluded ones too) |

Each clip's box moves with its frame onto the same part of the image, its size in
pixels scaled by `N`: a 48x48 box on a 360x270 frame becomes 96x96 on 720x540. The
network sees only the crop, so clips of other cameras can join one list once their
boxes are the list's size. The list is checked before it is written, so a change that
leaves clips in use with boxes of two sizes is refused.

## annotate

```text
zephyr annotate <list.toml> (--prepare | --auto) [--frame-dir DIR] [--min-score S] [--checkpoint best.pt]
```

| Flag | Meaning |
| --- | --- |
| `--prepare` | cache one frame per clip (at 150 s, or halfway) into `--frame-dir`, then exit |
| `--auto` | box the unplaced recordings where the placed boxes match their frame, and save |
| `--frame-dir` | where frames are cached (default `artifacts/frames`; the app uses the project's `frames/`) |
| `--min-score` | the lowest match score `--auto` accepts (default 0.5) |
| `--checkpoint` | with `--auto`: boxes are this network's crop size (a list from `clips scan --checkpoint`) |

`--auto` takes the crop of every recording already placed as a template and matches
it (normalised cross-correlation, on the cached frames at the list's size) against each
unplaced recording; one whose best match reaches `--min-score` gets a box there, which
the app shows with its score (e.g. "match 0.73") until you move it. The rest stay
unplaced: place one of them and run it again.

Placing boxes by hand is the app's: `zephyr app`, on the Snout step.

## annotate events

```text
zephyr annotate events <list.toml> --auto
```

Makes the default detector the list's `[events]` and removes every clip's own `events`.
Marks, spans and `reviewed` are untouched. Choosing detectors by hand is the app's:
`zephyr app`, on the Train path's Labels step.

## preprocess

```text
zephyr preprocess <list.toml>... --cache <dir> [--workers N] [--limit N]
```

| Flag | Meaning |
| --- | --- |
| `--cache` | the feature cache folder (made if missing) |
| `--workers` | `ffmpeg` decodes at once (default 8): clips side by side, and with fewer clips than workers each is decoded in pieces from its keyframes (the same frames as one pass); 1 disables concurrency |
| `--limit` | process only the first N clips (for tests) |

## run

```text
zephyr run <experiment.toml> [options]
```

| Flag | Meaning |
| --- | --- |
| `--smoke` | cut every fold to 1 epoch of 2 steps, under `<output_dir>/smoke/` |
| `--folds NAME...` | run only these folds |
| `--seeds N...` | run only these seeds |
| `--resume` | continue runs that have a `last.pt` |
| `--restart` | delete each run folder and train from scratch |
| `--evaluate-only` | never train: score each run's `best.pt` on its test groups |
| `--save-traces` | also write each test clip's trace into `traces/` |
| `--no-check-files` | load the clip lists without checking that their videos exist, for a feature cache whose videos are kept elsewhere; a clip not in the cache is still refused |
| `--cache` | feature cache (default: the experiment's `features_dir`) |
| `--output-dir` | run root (default: the experiment's `output_dir`) |
| `--device` | `cuda`, `cpu`, ... (default: the experiment's, else CUDA if present) |
| `--amp {bf16,fp16,off}` | mixed precision (default bf16) |
| `--num-workers` | data-loading workers (default 4) |

A run that has a `best.pt` is not trained again: `zephyr run` only scores it.

## evaluate

```text
zephyr evaluate --checkpoint <best.pt>... --clips <list.toml>... --cache <dir> [options]
```

| Flag | Meaning |
| --- | --- |
| `--checkpoint` | one or more checkpoints; several are z-scored and averaged |
| `--clips` | clip lists to score; each is reported as its own group |
| `--name` | group name for a single `--clips` list (default: its file stem) |
| `--cache` | the feature cache |
| `--out` | write the full result as JSON |
| `--plot`, `--plot-dir` | also write diagnostic plots (one checkpoint), by default into `diagnosis/` beside it |
| `--head-threshold T` | score the onset head's inhales at `T` instead of the checkpoint's own threshold ([Scoring](scoring.md#the-onset-threshold)); `evaluation.json` records the value and its source |
| `--device`, `--amp` | machine settings |
| `--infer-window`, `--frame-chunk` | inference window and frame batch sizes |

Clips a checkpoint trained on are refused.

## predict

```text
zephyr predict --checkpoint <best.pt> --clips <list.toml>... --out <dir> [options]
zephyr predict --checkpoint <best.pt> --video <file.mp4> --out <dir>
    [--frame-rate HZ] (--box X Y | --box-from <list.toml>) [--box-size S]
    [options]
```

| Flag | Meaning |
| --- | --- |
| `--clips` | clip lists to predict (from `clips scan --checkpoint`, boxes placed) |
| `--video` | one video instead of lists: its one-clip list is made here and kept as `<out>/<video stem>.clip.toml` |
| `--frame-rate HZ` | with `--video`: it has no timestamps, so frame *i* is taken at *i* / HZ s (this assumes no dropped frames); default: its `{stem}.parquet` timestamps, else its `{stem}.csv` ones, or the rate it was predicted on before |
| `--box X Y` | with `--video`: the crop's top-left corner, in the video's own pixels |
| `--box-size S` | with `--box`: the crop's side, in the video's own pixels. The video is scaled so that `S` becomes the network's crop; the default is the share of the frame the network's crops covered (on a 720-pixel-wide video and a network of 96-pixel crops on 360x270 frames, 192) |
| `--box-from LIST` | with `--video`: the crop (and frame) of a list of one clip, such as another video's `<stem>.clip.toml` |
| `--out` | the folder for `<video stem>.prediction.parquet` files; one checkpoint per folder |
| `--cache` | keep the preprocessed frames here and reuse them (default: a temporary folder, removed) |
| `--groups G...` | only these groups |
| `--restart` | remove the predictions in `--out` first and predict every clip; with `--video`, only that video's |
| `--head-threshold T` | find the onset head's inhales at `T` instead of the checkpoint's own threshold; `predictions.json` records it, and a folder holds one threshold's predictions |
| `--quality-control` | also write each video's quality-control report, `<stem>.qc.json`, from the same pass ([Quality control](../guides/quality-control.md)) |
| `--qc-reference FILE` | with `--quality-control`: the checkpoint's reference (default: `qc-reference.json` beside the checkpoint, when there is one) |
| `--device`, `--amp`, `--workers` | machine settings (`--workers` as for `preprocess`: one video is decoded in that many pieces) |
| `--infer-window`, `--frame-chunk` | inference window and frame batch sizes |

The lists' `[preprocess]` must be the checkpoint's, and every box the size it trained
on. Decoding one video, and the network's pass over it, show a progress line (a line
every tenth of the way when the output is not a terminal).

With `--video`, a video that already has a prediction in `--out` is refused; add
`--restart` to predict it again. Without a crop flag, the crop of the earlier run into
that `--out` (its `<stem>.clip.toml`) is used again.

Each `.prediction.parquet` has one row per output sample: `time`, `frame` (the video
frame at that time, counted from 0), the z-scored `signal`, the onset head's `onset`
probability and `inhale`.

## quality-control reference

```text
zephyr quality-control reference --checkpoint <best.pt> --clips <list.toml>... --cache <dir> --out <ref.json> [options]
```

| Flag | Meaning |
| --- | --- |
| `--groups G...` | the labelled groups to calibrate on (never ones the checkpoint trained on) |
| `--max-clips N` | predict at most N clips |
| `--device`, `--amp`, `--infer-window`, `--frame-chunk` | machine settings |

## schema

```text
zephyr schema <directory>
```

Writes JSON schemas of clip lists and experiments, for editor completion and validation.
