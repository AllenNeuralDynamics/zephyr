// Made-up, contract-shaped state for the mock server. Nothing here reaches the real app.
import type { FileEntry, Job, LogEntry, MeasureSet, ProjectInfo, Recent, Session, VideoRow } from "@/lib/types";
import { TRAIN_EXPERIMENT, TRAIN_STEMS, trainListSummary } from "./train";

export const HOME = "/home/ana";

export type Node = { kind: FileEntry["kind"]; size?: number; children?: Record<string, Node> };

const dir = (children: Record<string, Node> = {}): Node => ({ kind: "dir", children });
const video = (mb: number): Node => ({ kind: "video", size: mb * 1e6 });

const stems = ["806527_span1", "806527_span2", "808728_span1", "808728_span2", "811302_span1"];
/** The predicted set also holds a video noisy throughout: every quality window flagged. */
const doneStems = [...stems, "809114_span1_noisy"];

/**
 * A folder as large as a real one: 1,104 sessions of three cameras, each video with a
 * timestamps file, and a thermistor file per session (7,744 entries, 3,312 videos).
 */
/** The i-th session's name in the large folder. */
function bigStem(i: number): string {
  const mouse = 806000 + (i % 23) * 41;
  const day = String(1 + (i % 28)).padStart(2, "0");
  const month = String(1 + Math.floor(i / 92)).padStart(2, "0");
  return `${mouse}_2026-${month}-${day}_${String(9 + (i % 9)).padStart(2, "0")}-${String(i % 60).padStart(2, "0")}-41_span${1 + (i % 3)}`;
}

/** A large set: the face videos of the large folder's first `BIG` sessions, most placed, many predicted. */
const BIG = 360;
const BIG_PLACED = 330;
const BIG_PREDICTED = 240;

function bigFolder(): Node {
  const children: Record<string, Node> = {};
  for (let i = 0; i < 1104; i++) {
    const stem = bigStem(i);
    for (const cam of ["Face", "Front", "Side"]) {
      children[`${stem}_${cam}Camera.mp4`] = video(270 + (i % 7) * 25);
      children[`${stem}_${cam}Camera_timestamps.csv`] = { kind: "file", size: 58_000 };
    }
    children[`${stem}_thermistor.parquet`] = { kind: "file", size: 703_000 };
  }
  for (let i = 0; i < 16; i++) children[`notes-${i + 1}.txt`] = { kind: "file", size: 1200 };
  return { kind: "dir", children };
}

export function makeTree(): Node {
  return dir({
      home: dir({
        ana: dir({
          projects: dir({
            "df-side-camera": dir({ experiments: dir(), predictions: dir({ "2024-06": dir() }), "zephyr.toml": { kind: "file", size: 412 } }),
            "mouse-breathing": dir({ experiments: dir() }),
            "new-study": dir(),
          }),
          videos: dir({
            "2024-05-sessions": dir(
              Object.fromEntries(
                TRAIN_STEMS.flatMap((s, i) => [
                  [`${s}_FaceCamera.mp4`, video(260 + i * 21)],
                  [`${s}_FaceCamera_timestamps.csv`, { kind: "file", size: 64_000 } as Node],
                  ...(i === 4 ? [] : [[`${s}_thermistor.parquet`, { kind: "file", size: 720_000 } as Node]]),
                ]),
              ),
            ),
            "2024-06": dir(Object.fromEntries(stems.map((s, i) => [`${s}.mp4`, video(180 + i * 37)]))),
            "2024-07": dir({ "812001_span1.mp4": video(240), "812001_span1_timestamps.csv": { kind: "file", size: 91_000 } }),
            // One recording named as nothing else is: added with Add data; and one
            // named the default way, whose files Add data finds next to it.
            "rig-b": dir({
              "mouse A day1.avi": video(310),
              "mouse A day1 frames.csv": { kind: "file", size: 77_000 },
              "breathing.csv": { kind: "file", size: 640_000 },
              "video_face_812207_part_1.avi": video(295),
              "video_face_812207_part_1.parquet": { kind: "file", size: 81_000 },
              "thermistor_812207_part_1.parquet": { kind: "file", size: 702_000 },
            }),
            "all-sessions": bigFolder(),
          }),
          models: dir({ "side-camera-v3.pt": { kind: "checkpoint", size: 48e6 }, "README.txt": { kind: "file", size: 1200 } }),
          "notes.txt": { kind: "file", size: 2300 },
        }),
      }),
  });
}

export function makeProject(root: string, name: string, withSet: boolean): ProjectInfo {
  const net = `${root}/experiments/side-v3/runs/0/best.pt`;
  return {
    root,
    name,
    checkpoints: withSet
      ? [
          { path: net, label: "side-v3" },
          { path: `${root}/experiments/side-v4/runs/0/best.pt`, label: "side-v4" },
          { path: `${root}/experiments/wide-v1/runs/0/best.pt`, label: "wide-v1" },
        ]
      : [],
    sets: withSet
      ? [
          { name: "all-sessions", videos: BIG, placed: BIG_PLACED, predicted: BIG_PREDICTED, checkpoint: net },
          { name: "2024-05", videos: doneStems.length, placed: doneStems.length, predicted: doneStems.length, checkpoint: net },
          { name: "2024-06", videos: 5, placed: 3, predicted: 0, checkpoint: net },
        ]
      : [],
    lists: withSet ? [trainListSummary(root)] : [],
    experiments: withSet ? [TRAIN_EXPERIMENT] : [],
  };
}

/** A row's timing and frame fields: a timestamps file (with its length), or a frame rate. */
export function rowTiming(onRate: boolean, duration: number | null): Pick<VideoRow, "timestamps" | "frame_rate" | "duration" | "frame" | "input_scale"> {
  return onRate
    ? { timestamps: null, frame_rate: 60, duration: null, frame: null, input_scale: 1 }
    : { timestamps: true, frame_rate: null, duration, frame: null, input_scale: 1 };
}

function makeBigSet(project: ProjectInfo): MeasureSet {
  const videos: VideoRow[] = Array.from({ length: BIG }, (_, i) => {
    const stem = `${bigStem(i)}_FaceCamera`;
    const video = `${HOME}/videos/all-sessions/${stem}.mp4`;
    const placed = i < BIG_PLACED;
    const auto = placed && i % 4 === 3;
    return {
      key: btoa(video).replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_"),
      stem,
      video,
      placed,
      by: placed ? (auto ? "auto" : "user") : null,
      score: auto ? 0.74 + (i % 7) * 0.03 : null,
      box: placed ? [300 + (i % 9) * 8, 190 + (i % 5) * 6, 160, 160] : null,
      predicted: i < BIG_PREDICTED,
      has_qc: i < BIG_PREDICTED,
      ...rowTiming(false, 1800 + (i % 13) * 37.5),
    };
  });
  return { name: "all-sessions", checkpoint: project.checkpoints[0]?.path ?? `${HOME}/models/side-camera-v3.pt`, frame: [640, 480], box_size: 160, videos };
}

/** A set of the five 2024-06 videos; "2024-05" is the one already predicted. */
export function makeSet(project: ProjectInfo, name = "2024-06"): MeasureSet {
  if (name === "all-sessions") return makeBigSet(project);
  const done = name === "2024-05";
  const videos: VideoRow[] = (done ? doneStems : stems).map((stem, i) => ({
    key: btoa(`${HOME}/videos/2024-06/${stem}.mp4`).replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_"),
    stem,
    video: `${HOME}/videos/2024-06/${stem}.mp4`,
    placed: done || i < 3,
    by: done ? (i === 3 ? "auto" : "user") : i < 2 ? "user" : i === 2 ? "auto" : null,
    score: (done && i === 3) || (!done && i === 2) ? 0.81 : null,
    box: done || i < 3 ? [330 + i * 6, 210 - i * 4, 160, 160] : null,
    predicted: done,
    has_qc: done,
    ...rowTiming(!done && i >= 3, 180 + i * 20),
  }));
  return {
    name,
    checkpoint: project.checkpoints[0]?.path ?? `${HOME}/models/side-camera-v3.pt`,
    frame: [640, 480],
    box_size: 160,
    videos,
  };
}

const DAY = 86_400_000;

/** Five recent projects, opened today, yesterday, 3 days, 9 days ago and never said. */
export function makeRecent(now = Date.now()): Recent[] {
  const at = (days: number) => new Date(now - days * DAY).toISOString();
  return [
    { path: `${HOME}/projects/df-side-camera`, name: "df-side-camera", opened: at(0) },
    { path: `${HOME}/projects/mouse-breathing`, name: "mouse-breathing", opened: at(1) },
    { path: `${HOME}/stage/front-camera-pilot`, name: "front-camera-pilot", opened: at(3) },
    { path: `${HOME}/scratch/zephyr-app-scratch`, name: "zephyr-app-scratch", opened: at(9) },
    { path: `${HOME}/old/side-camera-2024`, name: "side-camera-2024", opened: null },
  ];
}

/** What the server logged before this page opened: [seconds ago, source, level, text]. */
export function makeHistory(): [number, LogEntry["source"], LogEntry["level"], string][] {
  return [
    [900, "app", "info", `Opened project ${HOME}/projects/df-side-camera`],
    [870, "app", "info", 'Set "2024-06" made: 5 videos, 3 with timestamps, 2 at 500 frames per second'],
    [869, "command", "info", `zephyr clips scan ${HOME}/data/2024-06 --glob=*.mp4 -o predictions/2024-06/videos.toml --checkpoint best.pt`],
    [860, "output", "info", "found 5 videos, 3 timestamps files"],
    [855, "command", "info", "zephyr annotate predictions/2024-06/videos.toml --prepare --frame-dir frames"],
    [790, "app", "info", "Crop placed on 806527_span1 at 410, 290"],
    [772, "app", "warning", "Auto placed 3 crops, lowest match 0.78"],
  ];
}

export function makeSession(project: ProjectInfo | null, recent: Recent[] = makeRecent()): Session {
  return {
    version: "0.9.0",
    host: "gpu-box",
    cuda: true,
    device: "NVIDIA RTX A5000",
    ffmpeg: true,
    project,
    recent,
  };
}

export function makeJob(id: string, label: string, command: string, args: string): Job {
  return {
    id,
    command,
    command_line: `zephyr ${command} ${args}`,
    label,
    state: "queued",
    progress: null,
    returncode: null,
  };
}
