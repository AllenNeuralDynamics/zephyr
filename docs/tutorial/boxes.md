# 3. Snout: place the crops

The network never sees the whole frame. It sees a square **crop** around the snout, in
gray. You place one crop per **recording**, a session's clips from one folder: the
camera does not move within a recording, so one crop covers all its clips. This is the
only labelling zephyr needs from you by hand.

## Place a few, then the rest

**Snout** shows each recording's frame (one still frame, cached into the project's
`frames/` by `zephyr annotate --prepare`). Set the crop size (96 pixels on a 360 × 270
frame is the reference setting; every clip of a list uses one size), click the snout of
a few recordings, then **Place the rest for me**: each crop you placed becomes a
template matched against the other frames. Check every crop placed automatically, and
move any that is off. Every change is saved to the list at once, as `box = [x, y, w,
h]`.

![Snout: the crop on a recording's frame, one dot per video below](../assets/screens/train-snout.webp){ .screen }

!!! note "Where to put the crop"
    Centre it on the nostrils and mouth, with some cheek and whisker pad around them.
    Those are what move with each breath. Keep the eye out of it if you can: blinks and
    eye movements are not breathing.

??? example "The same from the command line"

    ```bash
    uv run zephyr annotate mouse-breathing/clips.toml --prepare --frame-dir mouse-breathing/frames
    uv run zephyr annotate mouse-breathing/clips.toml --auto --frame-dir mouse-breathing/frames
    ```

    Placing crops by hand happens only in the app; `annotate --auto` places the rest
    from them (`--min-score`, default 0.5).

[Next: check the breathing labels :octicons-arrow-right-24:](breathing.md){ .md-button .md-button--primary }
