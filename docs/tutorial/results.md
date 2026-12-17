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

## What to expect

Scores depend on your camera, your animals and how much you trained on, so there is no
number to aim for. Some ways to read them:

- **Look at the traces.** Pick a clip: a predicted trace that follows the sensor breath
  by breath, with inhales marked where the sensor's are, is worth more than any one
  score. Stretches where it drifts often line up with grooming, a hidden snout or a
  moved crop.
- **Compare test with validation.** The Training view shows how validation scored as the
  network trained. A test score well below that means the network does not carry over
  to new animals yet: train on more animals.
- **Compare animals.** One test animal scoring low can be that animal (a crop placed
  badly, a noisy sensor); every test animal scoring low points at the network.
- **Train for longer.** A short run (few epochs) stops before the network has learnt
  what it can; the curves show whether validation was still improving.

!!! tip "One animal is not a benchmark"
    A test on one held-out animal is a check that the workflow runs. For results you
    report, hold out several animals, rotate them across folds, and pool the scores.
    See [Designing experiments](../guides/experiments.md).

??? example "The same from the command line"

    ```bash
    uv run zephyr run mouse-breathing/experiments/first-network.toml --evaluate-only
    uv run zephyr evaluate --checkpoint mouse-breathing/runs/first-network/first-network/seed-1/best.pt \
        --clips other-animals.toml --cache mouse-breathing/cache --out other-animals.json
    ```

[Next: measure new videos :octicons-arrow-right-24:](predict.md){ .md-button .md-button--primary }
