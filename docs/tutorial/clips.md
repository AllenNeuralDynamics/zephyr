# 2. Videos: list the clips

A **clip list** is a TOML file that names your videos. Zephyr works out each clip's
timestamps, breathing file and session (its `group`) from the video's file name. The
list also holds what the next steps add: a crop per recording and the breathing labels.

## Make the list

On the Train path's **Videos**, choose the folder `vr-foraging`, the files
`*_FaceCamera.mp4`, a list name (`clips`, saved as `clips.toml` in the project) and the
frame (**1/2**: 360 × 270). The app shows what it would list, and whether each video's
timestamps and breathing sensor were found.

The tutorial's files are not named the way zephyr expects by default, so open **Other
file names** and give the name pattern and breathing file:

```text
Name pattern     (?P<group>.+)_span(?P<span>\d+)_FaceCamera$
Timestamps       {stem}.parquet
Breathing file   {group}_span{span}_thermistor.parquet
```

Every video then has its session, timestamps and thermistor. Make the list: the app
runs `zephyr clips scan` and shows the list's videos. **Check files** runs `zephyr clips
check`, which reports per video anything preprocessing or training would refuse.

![Videos: the list's videos, each with its sensor and crop](../assets/screens/train-videos.webp){ .screen }

!!! tip "Choosing the frame"
    Crops are placed on frames shrunk to this size, and every crop is taken from them.
    360 × 270 with 96-pixel crops is the setting of zephyr's dataset. Keep it if you may
    want to start from a network trained on that dataset.

The names you gave are the list's `[derive]` table, so each clip needs only its video:

```toml title="mouse-breathing/clips.toml"
[preprocess]
target_size = [360, 270]

[derive]
pattern = "(?P<group>.+)_span(?P<span>\\d+)_FaceCamera$"
thermistor = "{group}_span{span}_thermistor.parquet"

[[clip]]
video = "../vr-foraging/behavior_789903_2025-10-29_20-06-45_span1_FaceCamera.mp4"
# ...
```

See [Preparing your own data](../guides/your-data.md) for the rules the files must
follow, and [Clip lists](../reference/clip-lists.md) for every field.

??? example "The same from the command line"

    ```bash
    uv run zephyr clips scan vr-foraging --glob '*_FaceCamera.mp4' --target-size 360 270 \
        --pattern '(?P<group>.+)_span(?P<span>\d+)_FaceCamera$' \
        --thermistor '{group}_span{span}_thermistor.parquet' -o mouse-breathing/clips.toml
    uv run zephyr clips check mouse-breathing/clips.toml
    ```

[Next: place the snout crop :octicons-arrow-right-24:](boxes.md){ .md-button .md-button--primary }
