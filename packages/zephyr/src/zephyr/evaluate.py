"""Score checkpoints against held-out labelled clips, the way the benchmark does.

Truth is the raw thermistor trace and the clip's cached event set (the events its
target was built from, see :mod:`.events`), scored by :func:`score_entry`. ``zephyr
evaluate`` and :mod:`zephyr.run` share :func:`evaluate_groups`. Clips a checkpoint
trained on are refused (older checkpoints only warn). Zephyr checkpoints with the onset
head also report its inhale F1, at the checkpoint's own onset threshold
(:func:`head_threshold`). Several checkpoints are z-scored then averaged; ``--plot``
(one checkpoint) writes :mod:`.plot_diagnosis` figures and *traces_dir* the traces
scored. Other networks than zephyr bring their own loader.

CLI
---
    zephyr evaluate --checkpoint runs/example/fold/seed-42/best.pt \\
        --clips <list.toml> --cache data/features-example
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

from zephyr.model import BreathingNet

from . import events, features
from .config import ClipList, ResolvedClip, canonical, load, require_videos
from .evaluation import Score, event_f1, frame_tolerance_s, score_clip
from .events import Events, in_spans
from .features import ClipEntry
from .infer import predict_clip
from .plot_diagnosis import ClipPrediction, rate_breakdown, reserved_grid
from .signal import BREATHING_SIGNAL_COLUMN, TIME_COLUMN, read_table

NAN = float("nan")
TRACES = "traces"
"""The folder of a run's predicted traces, beside its ``evaluation.json``."""
HEAD_THRESHOLD = 0.5
"""The onset threshold of a checkpoint that carries none (trained before thresholds
were chosen, or without validation clips)."""
HEAD_MIN_DISTANCE_S = 0.05
"""Onset-head detector: local maxima of the probability above the threshold, at
least this far apart (fixed: 65 ms changed nothing)."""


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[BreathingNet, float, float, dict]:
    """Rebuild a model from a training checkpoint, with its own normalisation.

    ``model`` holds whichever weights the run selected -- the EMA copy when
    averaging was enabled -- so nothing here needs to know how it was trained.
    Checkpoints without an ``arch`` field are zephyr CNN-TCNs; any other ``arch`` is
    refused.
    """
    state = torch.load(path, map_location=device, weights_only=False)
    arch = state.get("arch", "zephyr")
    if arch != "zephyr":
        raise SystemExit(
            f"{path} is a {arch} checkpoint; this loads only zephyr checkpoints, "
            "so score it with the loader of the package that trained it"
        )
    model = BreathingNet(**state.get("arch_kwargs", {})).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, *checkpoint_stats(state), state


def checkpoint_stats(state: dict) -> tuple[float, float]:
    """The gray mean and standard deviation a checkpoint's network was trained with.

    Checkpoints from before gray was the only input stored one per channel, gray first.
    """
    return (
        float(np.ravel(state["mean"])[0]),
        float(np.ravel(state["std"])[0]),
    )


Loader = Callable[[Path, torch.device], tuple[torch.nn.Module, float, float, dict]]
"""Same contract as :func:`load_checkpoint`."""


def refuse_leaked(states: list[dict], clips: list[ResolvedClip]) -> None:
    """Refuse to score clips any checkpoint trained on (by video).

    A fine-tuned checkpoint is checked against its parents' clips too.  One with
    no training record, or descended from one, cannot be fully checked: that is
    warned about, not refused, so old checkpoints stay usable.
    """
    leaked = []
    for state in states:
        videos = state.get("train_videos")
        if videos is None or not state.get("lineage_known", True):
            print(
                "WARNING: checkpoint (or a checkpoint it was initialised from) "
                "records no training clips, so leakage cannot be fully checked; "
                "make sure it never saw these clips."
            )
        if videos is None:
            continue
        trained_videos = {*videos, *state.get("inherited_videos", ())}
        leaked += [
            f"{c.name} (trained on this video)"
            for c in clips
            if canonical(c.video) in trained_videos
        ]
    if leaked:
        raise SystemExit(
            f"refusing to score: {len(leaked)} clip(s) were not held out by every "
            "checkpoint, so this would not be an unbiased estimate: "
            f"{sorted(set(leaked))}"
        )


def zscore(x: np.ndarray) -> np.ndarray:
    scale = x.std()
    return (x - x.mean()) / (scale if scale > 0 else 1.0)


def predict_entry(
    models: list[tuple[BreathingNet, float, float]],
    entry: ClipEntry,
    device: torch.device,
    *,
    window: int,
    frame_chunk: int,
    amp_dtype: torch.dtype | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Ensemble prediction for one clip, z-scored per model then averaged.

    Each model is z-scored before averaging: they are trained on a correlation
    loss that leaves output scale free, so averaging raw outputs would weight by
    whichever run happened to settle on the largest amplitude.  Also returns the
    onset-head probability when there is exactly one model, else ``None``.
    """
    outputs = [
        predict_clip(
            model,
            entry,
            mean,
            std,
            window=window,
            device=device,
            frame_chunk=frame_chunk,
            amp_dtype=amp_dtype,
        )
        for model, mean, std in models
    ]
    stack = [zscore(signal) for signal, _ in outputs]
    onset = outputs[0][1] if len(outputs) == 1 else None
    return zscore(np.mean(stack, axis=0)), onset


def truth_frame(entry: ClipEntry) -> pd.DataFrame:
    """Raw thermistor trace -- already the columns ``score_clip`` expects."""
    return read_table(entry.thermistor, [TIME_COLUMN, BREATHING_SIGNAL_COLUMN])


def truth_events(entry: ClipEntry) -> Events:
    """The clip's cached event set: what it trained against, and is scored on."""
    stored = np.load(entry.events)
    excluded = stored["excluded"] if "excluded" in stored.files else ()
    return Events.of(stored["onset_times"], stored["offset_times"], excluded)


def score_entry(entry: ClipEntry, predicted: pd.DataFrame, **kwargs) -> Score:
    """Score a prediction against the clip's thermistor and its event set.

    Truth events and excluded spans come from the cache, so a clip is scored
    on the same events its target was built from, and predicted events not given
    in *kwargs* come from the same detector run on the predicted trace
    (:func:`predicted_events`).  *kwargs* go to
    :func:`~zephyr.evaluation.score_clip` (e.g. the onset head's inhales).
    """
    found = truth_events(entry)
    truth = truth_frame(entry)
    if entry.detector is not None:
        dsp = predicted_events(entry, predicted, truth)
        kwargs.setdefault("predicted_onset_times_s", dsp.inhale)
        kwargs.setdefault("predicted_offset_times_s", dsp.exhale)
    return score_clip(
        truth,
        predicted,
        truth_onset_times_s=found.inhale,
        truth_offset_times_s=found.exhale,
        excluded_s=found.excluded,
        **kwargs,
    )


def predicted_events(
    entry: ClipEntry, predicted: pd.DataFrame, truth: pd.DataFrame | None = None
) -> Events:
    """The clip's event detector run on a predicted trace, over the span it shares
    with the thermistor (*truth*, read from the entry when not given)."""
    truth = truth_frame(entry) if truth is None else truth
    start = max(truth[TIME_COLUMN].iloc[0], predicted[TIME_COLUMN].iloc[0])
    stop = min(truth[TIME_COLUMN].iloc[-1], predicted[TIME_COLUMN].iloc[-1])
    d = entry.detector
    return events.detect(d.method, predicted, (start, stop), d.params)


def score_span(
    truth: tuple[pd.DataFrame, Events],
    times: np.ndarray,
    signal: np.ndarray,
    inhale_s: np.ndarray | None,
    span: tuple[float, float],
    whole: bool = False,
) -> dict | None:
    """A prediction's real scores over *span* of its clip, as :func:`score_entry` scores
    a clip (over the *whole* clip exactly so: every true event, as it passes them).
    *truth* is the clip's thermistor frame and cached event set
    (:func:`truth_frame`, :func:`truth_events`); *inhale_s* the predicted inhales, if
    they come from an onset head."""
    thermistor, found = truth
    t = thermistor[TIME_COLUMN].to_numpy()
    rows = (t >= span[0] - 1.0) & (t < span[1] + 1.0)
    mask = (times >= span[0]) & (times < span[1])
    if rows.sum() < 2 or mask.sum() < 2:
        return None
    inhale, exhale = np.asarray(found.inhale, float), np.asarray(found.exhale, float)
    if not whole:
        inhale = inhale[(inhale >= span[0]) & (inhale < span[1])]
        exhale = exhale[(exhale >= span[0]) & (exhale < span[1])]
        if inhale_s is not None:
            inhale_s = inhale_s[(inhale_s >= span[0]) & (inhale_s < span[1])]
    predicted = pd.DataFrame(
        {
            TIME_COLUMN: times[mask].astype(np.float64),
            BREATHING_SIGNAL_COLUMN: signal[mask].astype(np.float64),
        }
    )
    score = score_clip(
        thermistor[rows],
        predicted,
        truth_onset_times_s=inhale,
        truth_offset_times_s=exhale,
        predicted_onset_times_s=inhale_s,
        excluded_s=found.excluded,
    )
    return score.to_dict()


def head_event_indices(
    probability: np.ndarray, times: np.ndarray, threshold: float = HEAD_THRESHOLD
) -> np.ndarray:
    """Inhale events the onset head asserts: local maxima above *threshold*."""
    if len(probability) != len(times):
        raise ValueError("onset probability and time arrays have different lengths")
    if len(times) < 2:
        return np.empty(0, dtype=int)
    sampling_rate = 1.0 / float(np.median(np.diff(times)))
    distance = max(1, round(HEAD_MIN_DISTANCE_S * sampling_rate))
    peaks, _ = find_peaks(probability, height=threshold, distance=distance)
    return peaks.astype(int)


def checkpoint_head_threshold(state: dict) -> float:
    """The onset threshold *state* (a checkpoint) was given when training ended, or
    :data:`HEAD_THRESHOLD` for one that carries none."""
    chosen = state.get("head_threshold") or {}
    return float(chosen.get("value", HEAD_THRESHOLD))


def head_threshold(state: dict, override: float | None = None) -> dict:
    """The onset threshold to score *state* with, and where it came from: *override*
    (a ``--head-threshold`` flag), else the checkpoint's own, else the default."""
    if override is not None:
        if not 0 < override < 1:
            raise SystemExit(f"--head-threshold {override} is not in (0, 1)")
        return {"value": float(override), "source": "flag"}
    if (state.get("head_threshold") or {}).get("value") is not None:
        return {"value": checkpoint_head_threshold(state), "source": "checkpoint"}
    return {"value": HEAD_THRESHOLD, "source": "default"}


def head_inhale_counts(
    entry: ClipEntry, times: np.ndarray, onset: np.ndarray, threshold: float
) -> dict:
    """The head's inhale F1 on *entry* at *threshold* (as :func:`score_entry` scores
    it), and the inhales it and the truth count outside excluded spans, over the
    minutes scored."""
    found = truth_events(entry)
    spans = np.asarray(found.excluded, float).reshape(-1, 2)
    asserted = times[head_event_indices(onset, times, threshold)]
    asserted = asserted[~in_spans(asserted, spans)]
    truth = np.asarray(found.inhale, float)
    truth = truth[~in_spans(truth, spans)]
    lo, hi = float(times[0]), float(times[-1])
    excluded = np.clip(spans, lo, hi)
    minutes = (hi - lo - float(np.sum(excluded[:, 1] - excluded[:, 0]))) / 60.0
    return {
        "f1": event_f1(truth, asserted, frame_tolerance_s(times)),
        "n_head": len(asserted),
        "n_truth": len(truth),
        "minutes": minutes,
    }


def choose_head_threshold(
    clips: list[tuple[ClipEntry, np.ndarray, np.ndarray]],
    grid: tuple[float, ...],
    f1_tie: float,
) -> dict:
    """The onset threshold of *grid* with the best mean inhale F1 over *clips* (each
    entry, its output times and onset probability); thresholds within *f1_tie* of
    it tie, and the one whose inhales per minute are closest to the truth's wins."""
    sweep = []
    for threshold in grid:
        counts = [head_inhale_counts(e, t, o, threshold) for e, t, o in clips]
        f1 = np.array([c["f1"] for c in counts], float)
        over = [
            (c["n_head"] - c["n_truth"]) / c["minutes"]
            for c in counts
            if c["minutes"] > 0
        ]
        sweep.append(
            {
                "threshold": float(threshold),
                "inhale_f1": float(np.nanmean(f1)) if np.isfinite(f1).any() else NAN,
                "overcount_per_min": float(np.mean(over)) if over else NAN,
            }
        )
    scored = [r for r in sweep if np.isfinite(r["inhale_f1"])]
    if not scored:
        raise ValueError("no validation clip gives an inhale F1 at any threshold")
    best = max(r["inhale_f1"] for r in scored)
    tied = [r for r in scored if r["inhale_f1"] >= best - f1_tie]
    pick = min(
        tied,
        key=lambda r: (
            abs(r["overcount_per_min"])
            if np.isfinite(r["overcount_per_min"])
            else np.inf,
            -r["inhale_f1"],
        ),
    )
    return {
        "value": pick["threshold"],
        "chosen_on": "validation",
        "rule": f"best mean inhale F1, ties within {f1_tie} to the smallest "
        "|over-count| per minute",
        "val_inhale_f1": pick["inhale_f1"],
        "val_overcount_per_min": pick["overcount_per_min"],
        "val_clips": len(clips),
        "sweep": sweep,
    }


METRIC_FIELDS = ("correlation", "inhale_f1", "exhale_f1", "kl_ibi")
HEAD_FIELD = "head_inhale_f1"


def _fields(rows: list[dict]) -> tuple[str, ...]:
    head = any(r.get(HEAD_FIELD) is not None for r in rows)
    return METRIC_FIELDS + ((HEAD_FIELD,) if head else ())


def summarise_rows(rows: list[dict]) -> dict[str, float]:
    """Mean and spread for metric rows, ignoring undefined values."""
    summary: dict[str, float] = {}
    for field in _fields(rows):
        values = np.array(
            [r[field] for r in rows if r.get(field) is not None], dtype=float
        )
        values = values[np.isfinite(values)]
        summary[field] = float(values.mean()) if len(values) else float("nan")
        summary[f"{field}_sd"] = (
            float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        )
        summary[f"{field}_n"] = len(values)
    return summary


def aggregate_recordings(rows: list[dict]) -> list[dict]:
    """Average clip metrics within recording, the independent sampling unit."""
    recordings: list[dict] = []
    for recording in dict.fromkeys(r["recording"] for r in rows):
        members = [r for r in rows if r["recording"] == recording]
        summary = summarise_rows(members)
        recordings.append(
            {"recording": recording, "n_clips": len(members)}
            | {field: summary[field] for field in _fields(rows)}
        )
    return recordings


def build_result(groups: dict[str, list[dict]]) -> dict:
    """Clip, recording and group summaries plus the composite, as JSON-ready data.

    *groups* maps each group's name to its clip rows (each carrying a
    ``recording``).  Shared by checkpoint evaluation and any other scorer so
    all report identically.  ``"all"`` is reserved for the summary across groups.
    """
    if "all" in groups:
        raise ValueError("'all' is reserved for the summary across groups")
    rows = [
        row | {"group": name} for name, members in groups.items() for row in members
    ]
    summary = summarise_rows(rows)

    group_results = {}
    per_recording: list[dict] = []
    for name, members in groups.items():
        recordings = aggregate_recordings(members)
        per_recording += [{"group": name} | r for r in recordings]
        group_results[name] = {
            "recordings": [r["recording"] for r in recordings],
            "summary": summarise_rows(recordings),
        }
    summary_by_recording = summarise_rows(per_recording)
    group_results["all"] = {
        "recordings": [r["recording"] for r in per_recording],
        "summary": summary_by_recording,
    }
    # Weighted summary of the four metrics, for orientation only.
    composite = (
        0.50 * summary["inhale_f1"]
        + 0.20 * summary["exhale_f1"]
        + 0.20 * max(0.0, summary["correlation"])
        + 0.10 * float(np.exp(-summary["kl_ibi"]))
    )
    return {
        "clips": rows,
        "summary": summary,
        "per_recording": per_recording,
        "summary_by_recording": summary_by_recording,
        "groups": group_results,
        "composite": composite,
    }


def score_entries(
    models: list[tuple[BreathingNet, float, float]],
    entries: list[ClipEntry],
    device: torch.device,
    *,
    window: int,
    frame_chunk: int,
    amp_dtype: torch.dtype | None,
    head: bool = False,
    threshold: float = HEAD_THRESHOLD,
    plot_data: list[ClipPrediction] | None = None,
    traces_dir: Path | None = None,
) -> list[dict]:
    """Score each labelled entry: one row of metrics per clip, printed as it goes (with
    *head*, the onset head's inhales at *threshold* too); the traces scored are also
    written to *traces_dir* when given (:func:`write_trace`)."""
    header = f"{'clip':40s}{'corr':>8s}{'inh_f1':>8s}{'exh_f1':>8s}{'kl_ibi':>8s}" + (
        f"{'head_f1':>8s}" if head else ""
    )
    print(header)
    print("-" * len(header))
    rows = []
    for entry in entries:
        signal, onset = predict_entry(
            models,
            entry,
            device,
            window=window,
            frame_chunk=frame_chunk,
            amp_dtype=amp_dtype,
        )
        times = np.load(entry.times)
        n = min(len(times), len(signal))
        signal, times = signal[:n], times[:n]
        if traces_dir is not None:
            write_trace(
                traces_dir, entry, times, signal, None if onset is None else onset[:n]
            )
        predicted = pd.DataFrame(
            {
                TIME_COLUMN: times.astype(np.float64),
                BREATHING_SIGNAL_COLUMN: signal.astype(np.float64),
            }
        )
        score = score_entry(entry, predicted)
        row = {"clip_id": entry.clip_id, "recording": entry.recording}
        row |= score.to_dict()
        line = (
            f"{entry.clip_id:40s}{score.correlation:+8.3f}"
            f"{score.inhale_f1:8.3f}{score.exhale_f1:8.3f}{score.kl_ibi:8.3f}"
        )
        if head:
            head_indices = head_event_indices(onset[:n], times, threshold)
            head_score = score_entry(
                entry, predicted, predicted_onset_times_s=times[head_indices]
            )
            row[HEAD_FIELD] = head_score.to_dict()["inhale_f1"]
            row["n_head_events"] = len(head_indices)
            line += f"{head_score.inhale_f1:8.3f}"
        rows.append(row)
        if plot_data is not None:
            plot_data.append(ClipPrediction(entry, signal, times, truth_frame(entry)))
        print(line, flush=True)
    print("-" * len(header))
    return rows


def trace_name(entry: ClipEntry) -> str:
    """The file of *entry*'s trace: ``feat-{prefix}.parquet`` (the key the benchmark
    baselines name their traces by)."""
    return f"feat-{Path(entry.stem).name}.parquet"


def write_trace(
    folder: Path,
    entry: ClipEntry,
    times: np.ndarray,
    signal: np.ndarray,
    onset: np.ndarray | None,
) -> Path:
    """Write the trace that was scored, one row per output sample: ``time`` (s), the
    z-scored ``signal`` and, with an onset head, its ``onset`` probability (the columns
    of the quality-control traces)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / trace_name(entry)
    columns = {
        "time": np.asarray(times, np.float64),
        "signal": np.asarray(signal, np.float32),
    }
    if onset is not None:
        columns["onset"] = np.asarray(onset, np.float32)
    pd.DataFrame(columns).to_parquet(path, index=False)
    return path


def has_onset_head(states: list[dict]) -> bool:
    """Whether the (single) checkpoint is a zephyr network trained with its onset head
    (no other network has one)."""
    if len(states) != 1 or states[0].get("arch", "zephyr") != "zephyr":
        return False
    recorded = states[0].get("params") or states[0].get("args") or {}
    return float(recorded.get("w_onset", 0.0)) > 0


def evaluate_groups(
    checkpoints: list[Path],
    groups: dict[str, list[ResolvedClip]],
    features_dir: Path,
    recipe,
    *,
    device: str,
    amp: str,
    window: int = 1024,
    frame_chunk: int = 256,
    out: Path | None = None,
    plot_dir: Path | None = None,
    plot_options: dict | None = None,
    loader: Loader = load_checkpoint,
    traces_dir: Path | None = None,
    threshold: float | None = None,
) -> dict:
    """Score *checkpoints* on named groups of clips; the one evaluation path.

    Unlabelled clips (no thermistor) are skipped: there is nothing to score them
    against.  The onset head's inhales are found at *threshold* when given, else
    at the checkpoint's own (:func:`head_threshold`); the result records which.
    Returns the :func:`build_result` dict, also written to *out*.
    """
    torch_device = torch.device(device)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[amp]
    models, states = [], []
    for path in checkpoints:
        model, mean, std, state = loader(path, torch_device)
        models.append((model, mean, std))
        states.append(state)
        print(f"loaded {path}  epoch {state.get('epoch')}")

    labelled = {
        name: [c for c in clips if c.labelled] for name, clips in groups.items()
    }
    skipped = sum(len(clips) - len(labelled[name]) for name, clips in groups.items())
    if skipped:
        print(f"skipping {skipped} unlabelled clip(s): nothing to score them against")
    labelled = {name: clips for name, clips in labelled.items() if clips}
    if not labelled:
        raise SystemExit("no labelled clips to score")
    refuse_leaked(states, [c for clips in labelled.values() for c in clips])

    head = has_onset_head(states)
    chosen = head_threshold(states[0], threshold) if head else None
    if chosen is not None:
        print(f"onset threshold {chosen['value']:.2f} ({chosen['source']})")
    plot_data: list[ClipPrediction] | None = [] if plot_dir is not None else None
    rows_by_group: dict[str, list[dict]] = {}
    for name, clips in labelled.items():
        entries = features.require(clips, recipe, features_dir)
        print(
            f"\ngroup {name!r}: {len(entries)} clips / "
            f"{len({e.recording for e in entries})} recordings with "
            f"{len(models)} model(s)\n"
        )
        rows_by_group[name] = score_entries(
            models,
            entries,
            torch_device,
            window=window,
            frame_chunk=frame_chunk,
            amp_dtype=amp_dtype,
            head=head,
            threshold=chosen["value"] if chosen else HEAD_THRESHOLD,
            plot_data=plot_data,
            traces_dir=traces_dir,
        )

    result = build_result(rows_by_group)
    for name, group in result["groups"].items():
        summary = group["summary"]
        line = (
            f"{name:28s} corr {summary['correlation']:+.3f}  "
            f"inhale F1 {summary['inhale_f1']:.3f}  exhale F1 "
            f"{summary['exhale_f1']:.3f}  KL-IBI {summary['kl_ibi']:.3f}"
        )
        if head:
            line += f"  head F1 {summary[HEAD_FIELD]:.3f}"
        print(line)
    print(f"\ncomposite (0.5/0.2/0.2/0.1): {result['composite']:.4f}")

    result = {
        "checkpoints": [str(p) for p in checkpoints],
        "head_threshold": chosen,
    } | result
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(f"wrote {out}")

    if plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        options = plot_options or {}
        recordings = list(
            dict.fromkeys(
                r["recording"] for rows in rows_by_group.values() for r in rows
            )
        )
        rate_breakdown(
            plot_data,
            recordings,
            plot_dir / "rate_breakdown.png",
            checkpoints[0].parent.name,
            n_shifts=options.get("null_shifts", 5),
            corr_window_s=options.get("corr_window_s", 3.0),
            corr_hop_s=options.get("corr_hop_s", 1.5),
            corr_min_breaths=options.get("corr_min_breaths", 3),
        )
        model, mean, std = models[0]
        reserved_grid(
            model,
            mean,
            std,
            torch_device,
            [p.entry for p in plot_data],
            recordings,
            plot_dir / "reserved_grid.png",
            window=options.get("grid_window", 512),
            infer_window=window,
            frame_chunk=frame_chunk,
            amp_dtype=amp_dtype,
        )
        print(f"wrote diagnostic plots -> {plot_dir}")
    return result


def main(argv: list[str] | None = None, *, loader: Loader = load_checkpoint) -> None:
    parser = argparse.ArgumentParser(description="Score checkpoints on held-out clips.")
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--clips",
        type=Path,
        nargs="+",
        required=True,
        help="Clip list(s) to score; each is reported as its own group.",
    )
    parser.add_argument(
        "--name",
        help="Group name for a single --clips list (default: the file's stem).",
    )
    parser.add_argument(
        "--cache", type=Path, required=True, help="Feature cache directory."
    )
    parser.add_argument("--infer-window", type=int, default=1024)
    parser.add_argument("--frame-chunk", type=int, default=256)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    parser.add_argument("--out", type=Path, help="Write the full result as JSON.")
    parser.add_argument(
        "--head-threshold",
        type=float,
        help="Onset threshold for the head's inhales (default: the checkpoint's "
        f"own, else {HEAD_THRESHOLD}); the result records the value used.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Also write the rate-breakdown and reserved-grid diagnostic plots "
        "(see .plot_diagnosis) into --plot-dir.  Needs exactly one --checkpoint: "
        "the reserved-grid panel reads one model's own onset head.",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        help="Where the diagnostic plots land. Defaults to a `diagnosis/` "
        "folder next to the checkpoint being scored, so plots from different "
        "runs never collide or need telling apart by filename.",
    )
    parser.add_argument("--grid-window", type=int, default=512)
    parser.add_argument("--corr-window-s", type=float, default=3.0)
    parser.add_argument("--corr-hop-s", type=float, default=1.5)
    parser.add_argument("--corr-min-breaths", type=int, default=3)
    parser.add_argument(
        "--null-shifts",
        type=int,
        default=5,
        help="Circular shifts of the predicted onset train used for the rate-"
        "breakdown plot's chance baseline.",
    )
    args = parser.parse_args(argv)

    if args.plot and len(args.checkpoint) != 1:
        raise SystemExit(
            f"--plot needs exactly one --checkpoint (the reserved-grid panel "
            f"reads one model's own onset head); got {len(args.checkpoint)}"
        )
    if args.name and len(args.clips) != 1:
        raise SystemExit("--name names one group, so it needs exactly one --clips list")

    # Scoring reads the cache and the thermistor only, so the videos and timestamps may
    # live elsewhere (cached entries are found by ZEPHYR_PATH_MAP; see config.canonical).
    lists = {
        (args.name or path.stem): load(ClipList, path, check_files=False)
        for path in args.clips
    }
    recipes = {lst.preprocess for lst in lists.values()}
    if len(recipes) != 1:
        raise SystemExit("the clip lists disagree on [preprocess]")
    clips = [c for lst in lists.values() for c in lst.resolve()]
    try:
        require_videos(clips, "scoring")
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    absent = sorted(
        {str(t) for c in clips if (t := c.thermistor) is not None and not t.is_file()}
    )
    if absent:
        raise SystemExit(
            f"{len(absent)} thermistor file(s), the truth clips are scored against, do "
            f"not exist: {absent[:5]}"
        )
    evaluate_groups(
        args.checkpoint,
        {name: lst.resolve() for name, lst in lists.items()},
        args.cache,
        recipes.pop(),
        device=args.device,
        amp=args.amp,
        window=args.infer_window,
        frame_chunk=args.frame_chunk,
        out=args.out,
        plot_dir=(
            args.plot_dir or args.checkpoint[0].parent / "diagnosis"
            if args.plot
            else None
        ),
        plot_options={
            "grid_window": args.grid_window,
            "corr_window_s": args.corr_window_s,
            "corr_hop_s": args.corr_hop_s,
            "corr_min_breaths": args.corr_min_breaths,
            "null_shifts": args.null_shifts,
        },
        loader=loader,
        threshold=args.head_threshold,
    )


if __name__ == "__main__":
    main()
