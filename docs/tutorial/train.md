# 5. Split and Train

An **experiment** says what trains, what stops training early, and what is scored.
**Split** writes one; **Train** runs it.

## Split the sessions

On **Split**, name the experiment (`first-network`, written to
`experiments/first-network.toml`), then put each session on a side: **Draw** picks
sessions in the train / validation / test shares (another draw number, another split),
and a click moves a session by hand. With six mice:

| Side | Sessions | Meaning |
| --- | --- | --- |
| train | four mice | the sessions the network learns from |
| validation | one mouse | scored during training to keep the best weights and stop early |
| test | one mouse | held out, scored once training ends |

Leave **Epochs** at 200 for a real network; fewer (say 40, of 200 steps each) give a
quick first run, at some cost in accuracy. **Write experiment**: the app checks it with
zephyr's own loader and never overwrites one. The validation sessions also calibrate
the network: Split writes the onset threshold grid (`head_thresholds`), so training
gives `best.pt` its quality-control reference. Without validation sessions the app asks
first: no calibration will be made. The list beside the form shows each experiment and
what it has run.

![Split: an experiment's sessions on each side](../assets/screens/train-split.webp){ .screen }

!!! warning "Hold out whole animals"
    Groups are **sessions**: the app knows nothing about animals. Here each mouse has
    one session, so a session is an animal. With several sessions per animal
    (`mouse01_session1`, `mouse01_session2`, ...), **Draw** may put one animal on two
    sides: move sessions by hand until all of an animal's sessions are on the same
    side. A network scored on new sessions of an animal it trained on looks better than
    it will on a new animal.

## Train

On **Train**, choose the experiment. **Smoke test** runs two steps and scores the test
sessions: it catches a bad config or a GPU problem in a minute. **Run** first fills the
feature cache (every clip's cropped gray frames, decoded once into `cache/`; the app
says how much space that takes), then trains into
`runs/first-network/first-network/seed-1/`. The loss and validation curves grow as it
trains; **Cancel** stops a run and **Resume** continues it.

![Train: the experiment, its runs and their curves](../assets/screens/train-run.webp){ .screen }

Training stops once validation has not improved for `patience` scorings, or after the
last epoch. The run then scores its test sessions with `best.pt` and writes
`evaluation.json`.

??? example "The same from the command line"

    ```bash
    uv run zephyr preprocess mouse-breathing/clips.toml --cache mouse-breathing/cache
    uv run zephyr run mouse-breathing/experiments/first-network.toml --smoke
    uv run zephyr run mouse-breathing/experiments/first-network.toml --save-traces
    ```

    See [Designing experiments](../guides/experiments.md) for folds, cross-validation
    and starting from a trained network, and [Experiments](../reference/experiments.md)
    for every field.

[Next: read the results :octicons-arrow-right-24:](results.md){ .md-button .md-button--primary }
