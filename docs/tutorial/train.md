# 5. Split and Train

An **experiment** says what trains, what stops training early, and what is scored.
**Split** writes one; **Train** runs it.

## Split the sessions

On **Split**, name the experiment (`first-network`, written to
`experiments/first-network.toml`), then put each session on a side: **Draw** picks
sessions in the train / validation / test shares (another draw number, another split),
and a click moves a session by hand. Here:

| Side | Sessions | Meaning |
| --- | --- | --- |
| train | 789903, 789907, 794591, 798279 | the sessions the network learns from |
| validation | 789917 | scored during training to keep the best weights and stop early |
| test | 806527 | held out, scored once training ends |

Set **Epochs** to 40 (of 200 steps each; 40 keeps the tutorial under 40 minutes on a
GPU) and **Write experiment**. The app checks it with zephyr's own loader and never
overwrites one: the list beside the form shows each experiment and what it has run.

![Split: an experiment's sessions on each side](../assets/screens/train-split.webp){ .screen }

!!! warning "Hold out whole animals"
    Groups are **sessions**, named `behavior_<animal>_<date>_<time>`. Here each animal
    has one session. With several, all of an animal's sessions must be on the same
    side: a network scored on new sessions of an animal it trained on looks better than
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
