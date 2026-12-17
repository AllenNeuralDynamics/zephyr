# 6. Results

**Results** lists the project's runs (real runs first, then smoke runs). Pick one to see
its scores by test group, by clip (with each clip's saved trace against its sensor) and
its training curves. **Score** scores it again, on its test groups or another list;
**Use this network** hands its `best.pt` to the Measure path.

![Results: a run's scores on its test group](../assets/screens/train-results.webp){ .screen }

| Column | Meaning | Better |
| --- | --- | --- |
| correlation | correlation of the predicted and true traces | higher, up to 1 |
| inhale F1 | inhales found as peaks on the predicted trace | higher, up to 1 |
| exhale F1 | exhales found as troughs on the predicted trace | higher, up to 1 |
| KL-IBI | how far the rhythm (inter-inhale intervals) is from the truth | lower, down to 0 |
| head inhale F1 | inhales asserted by the onset head: **the** inhale score of this network | higher, up to 1 |

An event matches a true one within 1.5 output frames (25 ms at 60 Hz). See
[Scoring](../reference/scoring.md) for every rule.

This tutorial's network, trained on one 5-minute clip of each of four animals for 40
epochs, scores a correlation of 0.74 and a head inhale F1 of 0.89 on 806527, an animal
it never saw. More sessions and animals, and the full 200 epochs, give a network that
holds up better on new animals.

!!! tip "One session is not a benchmark"
    This tutorial tests on a single held-out session to stay short. For results you
    report, hold out several animals, rotate them across folds, and pool the scores.
    See [Designing experiments](../guides/experiments.md).

??? example "The same from the command line"

    ```bash
    uv run zephyr run mouse-breathing/experiments/first-network.toml --evaluate-only
    uv run zephyr evaluate --checkpoint mouse-breathing/runs/first-network/first-network/seed-1/best.pt \
        --clips other-animals.toml --cache mouse-breathing/cache --out other-animals.json
    ```

[Next: measure new videos :octicons-arrow-right-24:](predict.md){ .md-button .md-button--primary }
