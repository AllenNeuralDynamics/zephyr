# 1. Open a project

A **project** is a folder. Its clip lists (`*.toml`) sit at the top, and beside them
are folders for everything made from them:

```text
mouse-breathing/
  clips.toml        # a clip list: the videos, their crops and breathing labels
  experiments/      # each experiment, written once and never edited
  frames/           # one frame per video, to place the crop on
  cache/            # the feature cache: every clip's cropped gray frames
  runs/             # trained networks, their scores and traces
  predictions/      # one folder per set of videos measured with a network
```

Your videos stay where they are. A clip list names them by path, so the project folder
and the data folder can be on different drives.

## Start

The app opens on **I want to…**. Choose **Train a network on my setup**, then an empty
folder, here `mouse-breathing`; the app asks before it makes the folder a project.
**Resume a project** lists the ones you opened before.

![Welcome: measure, train, or resume a project](../assets/screens/welcome.webp){ .screen }

!!! note "What the app writes"
    The app only ever writes clip lists, a set's crops and new experiments into your
    project, and the outputs of the commands it runs. It never edits an experiment
    except from its text editor when you say so, and never makes a folder a project
    without asking.

??? example "The same from the command line"

    ```bash
    uv run zephyr app mouse-breathing/   # a folder that is not a project yet becomes one
    ```

[Next: list the videos :octicons-arrow-right-24:](clips.md){ .md-button .md-button--primary }
