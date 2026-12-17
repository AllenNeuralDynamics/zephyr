// The API contract's types: they change with the server's routes, never one without the other.
// Change them only together with the contract and the server.

export type Session = {
  version: string; host: string;           // zephyr version, server hostname
  cuda: boolean; device: string | null;    // torch.cuda; device name
  ffmpeg: boolean;                          // ffmpeg and ffprobe found
  project: ProjectInfo | null;
  recent: Recent[];                         // at most 5, newest first
};
export type Recent = { path: string; name: string; opened: string | null };  // ISO time last opened
export type TourSettings = {                         // the guided tours, in the user's config file
  offered: boolean;                              // the first-launch offer was answered
  auto: boolean;                                 // a screen's tour starts on its first visit
  seen: string[];                                // tours finished or skipped, by screen
};
export type LogEntry = {
  seq: number; time: string;                       // ISO, server clock
  source: "app" | "command" | "output";            // what the app did | a command line it ran | a command's own output
  level: "info" | "warning" | "error";
  text: string; job: string | null;
};
export type ProjectInfo = {
  root: string; name: string;
  checkpoints: { path: string; label: string }[];   // the project's best.pt files
  sets: SetSummary[];                                // predictions/<name>/videos.toml
  lists: ListSummary[];                              // the Train path's clip lists: <root>/*.toml
  experiments: string[];                             // experiments/*.toml, by stem
};
export type SetSummary = { name: string; videos: number; placed: number; predicted: number;
  checkpoint: string | null };                       // the set's network: crops.json, else predictions.json, else the list's note
export type CopyPlan = {                             // what a copy of a set for another network holds
  videos: number; placed: number;
  carry: boolean;                                    // the crops come along: same frame and crop size
  why: string | null;                                // why they do not
  frame: [[number, number], [number, number]];       // the set's frame, the network's
  crop: [number | null, number];                     // the set's crop (null: none placed), the network's
};
export type CopyMade = CopyPlan & { name: string; carried: boolean; job: Job | null };
export type FileEntry = { name: string; path: string; kind: "dir" | "video" | "checkpoint" | "file"; size: number | null };
export type RecordingFiles = { frame_rate: number | null; timestamps: string | null; thermistor: string | null };   // GET …/recording: what Add data prefills on picking a video: the rate its metadata states (for the user to check), the files next to it by the naming (null: none)
export type Listing ={ path: string; parent: string | null; entries: FileEntry[];
                        roots: string[] };          // each drive on Windows ("C:/", "D:/"), else ["/"]
export type Job = {                               // a chain of commands run in order; one chain runs at a time
  id: string; command: string; command_line: string; label: string;  // command: the running (or stopping) step; command_line: every step, joined with " && "
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: number | null;                 // 0..1 when the command prints one
  returncode: number | null;
};
export type VideoRow = {
  key: string;            // the recording's key in BoxState, URL-safe (see Measure details)
  stem: string; video: string;
  placed: boolean; by: "user" | "auto" | null; score: number | null;
  box: [number, number, number, number] | null;   // x, y, w, h on the list's frame
  predicted: boolean; has_qc: boolean;
  timestamps: boolean | null;       // its timestamps file is there; null: it is on `frame_rate` instead
  frame_rate: number | null;        // the clip's frame_rate (in place of timestamps), if any
  duration: number | null;          // seconds, from its timestamps' (or prediction's) file footer; null when not known without reading the video
  frame: [number, number] | null;   // its own frame (input scale other than 1), which `box` is on; null: the list's
  input_scale: number;              // its frame over the list's (1: the list's)
};
export type MeasureSet = {
  name: string; checkpoint: string; frame: [number, number]; box_size: number;
  videos: VideoRow[];
};
export type Trace = {
  origin: number; duration: number;        // seconds; times below are relative to origin
  t: number[]; lo: number[]; hi: number[]; // signal envelope per bucket
  onset: number[];                         // max onset probability per bucket
  inhales: number[]; threshold: number | null;
  peaks: number[]; troughs: number[];      // DSP peaks and troughs of the trace, [] when not available
  rate: { start: number[]; end: number[]; hz: number[] };  // breathing rate from the network's inhales as bins, at most px (see Measure details)
};
export type Clock = {            // maps trace time to the original video, without any frame rate
  duration: number;       // the container's duration, seconds
  frames: number;         // the container's frame count
  t: number[]; frame: number[];   // at most 2000 points of (trace time, frame index) from the prediction's `frame` column
};
export type Fragments = {       // a fragmented MP4's pieces, which the client fetches itself (Media Source Extensions)
  mime: string;                 // 'video/mp4; codecs="avc1.64002a"'
  init: [number, number];       // byte range [start, end) of ftyp + moov
  fragments: [number, number, number][];   // [decode time in seconds, start byte, end byte) per moof + mdat, in file order
};
export type Quality = {
  has_reference: boolean; split: boolean; good_f1: number;
  measures: { name: string; label: string;          // SHOWN first
              better: "higher" | "lower" | null }[];  // which way a better prediction scores (MEASURES); null: a description
  rows: Record<string, QRow[]>;                      // by measure name
  calibration: null | { precision: number; ece_raw: number; ece: number; events: number;
                        reliability: { predicted: number; observed: number; n: number }[] };
};
export type QRow = { label: string; kind: "good" | "poor" | "video"; stem: string | null;
              spread: [number, number, number, number, number] | null; n: number };
export type Windows = { good_range: [number, number] | null;   // start, end: seconds from the trace's origin
                 windows: { start: number; end: number; value: number | null; percentile: number | null; outside: boolean }[] };

export type Outside = { good_range: [number, number] | null;
                 counts: Record<string, number> };   // by stem: windows beyond the good range (as Windows' `outside`); a video without windows is absent

export type ListText = { text: string;   // a set's predictions/<name>/videos.toml
                         version: string };  // SHA-256 of the file's bytes, named again when saving
export type ListSaved = ListText & {
  outdated: string[];    // stems predicted already whose clip the saved list predicts otherwise (their files are kept)
  job: Job | null;       // `annotate --prepare` when a video of the list has no cached frame yet
};

export type OutputFile = {
  name: string;
  kind: "prediction" | "report" | "settings" | "list" | "other";  // .prediction.parquet | .qc.json, .qc.parquet | predictions.json | videos.toml, crops.json, .clip.toml | anything else
  size: number;            // bytes
  modified: string;        // ISO, server clock
  stem: string | null;     // the video it belongs to, when its name says so
  listed: boolean | null;  // that video is in the set's list; null: no video, or the list does not load
};
export type Outputs = { folder: string;      // the set's folder on the server
                        files: OutputFile[] };  // files only, no subfolder: predictions, reports, settings, lists, other; each by name

// Shapes the route tables give inline.
export type LogChunk = { lines: string[]; next: number };
export type LogPage = { entries: LogEntry[]; next: number };
export type PreviewVideo = { path: string; name: string; has_timestamps: boolean };
export type Preview = { videos: PreviewVideo[] };
export type JobStarted = { job: Job };
export type ApiErrorBody = { detail: string; reason?: string; [key: string]: unknown };
export type LabelsCleared = Labels & { cleared: number };       // POST …/labels/spans/clear
export type LabelsChanged = Labels & { changed: number };       // POST …/labels/suggestions/apply
export type LabelsAdded = Labels & { added_now: number };       // POST …/labels/videos
export type LabelsSaved = Labels & { saved: number };           // POST …/labels/save: videos with a detector of their own
export type Snippets = { snippets: Snippet[] };                 // GET /jobs/{id}/snippets
export type CacheSpaceAsk = { need_bytes: number; free_bytes: number; todo: number; cached: number; unknown: number };  // 409 cache_space
export type CacheNeed = CacheSpaceAsk;                         // GET /train/experiments/{name}/cache
export type RunsExistAsk = { smoke: boolean; runs: { label: string; status: string }[] };   // 409 runs_exist
export type RescoreAsk = { runs?: string[]; file?: string };   // 409 rescore: resume (run labels) / evaluate (the scores file)
export type ExperimentExistsAsk = { runs?: number };           // 409 experiment_exists: from the text editor, runs trained from it
export type NoValidationAsk = Record<string, never>;         // 409 no_validation: Write experiment with no validation sessions (no calibration) until confirm_no_validation

// The Train path: lists and crops.
export type StepState = { state: "todo" | "partly" | "done"; detail: string };
export type ListSummary = {
  name: string; path: string;            // <project>/<name>.toml
  clips: number; sensed: number; boxed: number; groups: number;   // clips in use; with a sensor; with a crop; sessions
  error: string | null;                  // it does not load (or its name is not one the app uses)
  steps: { clips: StepState; boxes: StepState; labels: StepState };   // Project.list_steps
};
export type FrameChoice = { label: string; divisor: number; size: [number, number] | null };
export type TrainPreview = {
  videos: { path: string; name: string; group: string | null; has_timestamps: boolean; has_sensor: boolean }[];
  groups: number; native: [number, number] | null;   // the first video's size
  frames: FrameChoice[];                              // native, 1/2, 1/3, 1/4
};
export type TrainVideoRow = {                   // one recording (its clips are its parts)
  key: string; stem: string; label: string; group: string; video: string;
  sensor: boolean;                       // it has a sensor file
  placed: boolean; by: "user" | "auto" | null; score: number | null;
  box: [number, number, number, number] | null;
  excluded: boolean;                     // marked exclude (Snout's X): not in use
  timestamps: boolean | null; frame_rate: number | null; duration: number | null;
  frame: [number, number] | null; input_scale: number;   // as VideoRow
  parts: { stem: string; video: string; own: boolean;    // own: a crop of its own
           box: [number, number, number, number] | null; frame: [number, number] }[];
};
export type BoxSet = {
  name: string; frame: [number, number]; native: [number, number];
  box_size: number; step: number; min_box: number;       // 8, 16
  divisors: FrameChoice[];
  placed: number; total: number;                          // recordings in use
  missing: string[];                                      // videos without a cached frame
  videos: TrainVideoRow[];
};
export type GroupsInfo = { list: string; groups: { name: string; clips: number; sensed: number; excluded: number }[] };

// Labels. Times are seconds from the clip's first sensor sample (`origin`).
export type Detector = { method: string; params: Record<string, number> };
export type DetectorSchema = { name: string; doc: string;
  params: { name: string; default: number; gt: number | null; ge: number | null; lt: number | null; le: number | null }[] };
export type ThresholdSchema = { name: string; label: string; default: number };
export type Selection = "include" | "exclude" | null;
export type LabelVideo = {
  key: string; name: string; stem: string; group: string;
  video: string | null; thermistor: string;
  method: string; changed: string;       // its detector; changed: its parameters off the method's defaults ("prominence_frac=0.3"; "": none)
  custom: boolean;                       // it has a detector of its own
  selection: Selection; reviewed: boolean;
  dirty: boolean;                        // changed since the last save
  spans: { exclude: number; include: number };   // counts
};
export type Work = { text: string; done: number; total: number };
export type Labels = {
  name: string; path: string;
  modified: boolean;                     // unsaved changes
  stale: boolean;                        // the list changed on disk since read (Save asks)
  list_events: Detector | null;          // the list's [events]
  pending_events: boolean;               // Auto set a new [events], written on Save
  default_detector: Detector;            // what Auto gives (clips scan's)
  band: [number, number];                // 2-15 Hz: "Reset band"
  added: number; removed: number;        // videos added / removed, unsaved
  detectors: DetectorSchema[]; thresholds: ThresholdSchema[];
  videos: LabelVideo[]; work: Work | null;
};
export type Spans = { exclude: [number, number][]; include: [number, number][] };
export type LabelAnalysis = {
  key: string; origin: number; band: [number, number];
  counts: { inhales: number; exhales: number; breaths: number; mean_rate: number | null;
            outside: number; ii_breaks: number; ee_breaks: number };   // the five counts and more
  rate_hist: { edges: number[]; inside: number[]; outside: number[]; mean: number | null };
  ie_hist: { edges: number[]; counts: number[]; median: number | null };
  ei_hist: { edges: number[]; counts: number[]; median: number | null };
  events: { t: number[]; kind: ("inhale" | "exhale")[]; rate: (number | null)[]; flagged: boolean[] };
  spans: Spans;
  detector: Detector & { custom: boolean; changed: string };
  selection: Selection; reviewed: boolean; dirty: boolean; can_undo: boolean; modified: boolean;
  took_ms?: number;                      // PUT .../detector only: the recompute's time
};
export type Envelope = { t: number[]; lo: number[]; hi: number[] };
export type Marks = { t: number[]; raw: number[]; proc: number[] };
export type LabelTrace = {
  key: string; origin: number; duration: number; fs: number;
  raw: Envelope; proc: Envelope;                         // at most px buckets each
  rate: { t: number[]; hz: number[]; binned: boolean; width: number };   // binned: bin means at centres; else a step from each breath
  amplitude: { t: number[]; v: number[] };
  rate_flags: { t: number[]; hz: number[] };             // breaths outside the band
  flagged: { t: number[]; proc: number[] };              // their inhales on the processed trace
  markers: boolean;                                      // the span is at most 60 s
  inhale: Marks | null; exhale: Marks | null;            // null when !markers
  spans: Spans;
};
export type LabelMetrics = { metrics: string[]; rows: ({ key: string } & Record<string, number | null>)[];
                      mean: Record<string, number | null>; used: number; excluded: number; took_s: number };
export type Suggestions = {
  rows: { key: string; current: Selection; reviewed: boolean; suggested: "include" | "exclude";
          snr_db: number | null; consistency_z: number | null; good_frac: number | null;
          artifacts: number; accepted_s: number | null; include_spans: number; reason: string }[];
  snr_threshold: number | null; include: number; exclude: number; took_s?: number };

// Split, Train, Results
export type Split = { train: string[]; val: string[]; test: string[]; name: string };
export type ExperimentSummary = {
  name: string; path: string; error: string | null;
  folds: { name: string; train: string[]; val: string[] | null; val_fraction: number | null;
           test: Record<string, string[]>; epochs: number; steps_per_epoch: number }[];
  seeds: number[]; lists: string[]; output_dir: string | null;
  inside: boolean;                       // its runs land under the project's runs/
  runs: { real: number; smoke: number; trained: number; scored: number };
  machine: { device: string | null; amp: string | null; num_workers: number | null } | null;
};
export type ExperimentText = { text: string; version: string };
export type ExperimentSaved = ExperimentText & { experiment: ExperimentSummary };
export type RunSummary = {
  id: string; label: string; path: string;
  experiment: string | null; fold: string | null; seed: number | null;   // null: no experiment of the project names it
  smoke: boolean; inside: boolean;
  status: string;                        // app.project.run_status: "12 of 40 epochs, best.pt from epoch 9, not scored" ("" before its first epoch)
  epochs: number; planned: number | null; best_epoch: number | null; seconds_per_epoch: number | null;
  trained: boolean; finished: boolean; stopped: boolean; queued: boolean; running: boolean;
  checkpoint: string | null;             // best.pt: what "Use this network" hands to Measure
  scores: string[];                      // "test" (evaluation.json) and each scores/<list>.json
  modified: string | null;               // null while queued: no folder yet
};
export type HistoryRow = { epoch: number; train_loss?: number | null; val_loss?: number | null; xcorr?: number | null;
                    inhale_f1?: number | null; exhale_f1?: number | null; ema_xcorr?: number | null;
                    since_best?: number | null; seconds?: number | null; [key: string]: number | boolean | null | undefined };
export type History = { rows: HistoryRow[]; next: number };
export type RunStarted = { job: Job; runs: string[] };   // the run ids it trains
export type RunScores = {
  source: string; file: string; head_threshold: number | null;
  measures: { name: string; label: string }[];
  groups: { name: string; recordings: number; summary: Record<string, number | null> }[];
  clips: { group: string | null; clip_id: string | null; values: Record<string, number | null> }[];
  summary: Record<string, number | null>;
};
export type ScoredTrace = { clip: string; origin: number; duration: number;
  prediction: Envelope; truth: Envelope | null; onset: { t: number[]; hi: number[] } | null;
  threshold: number | null; inhale: number[]; truth_inhale: number[] | null };
export type Snippet = { epoch: number; clips: { clip_id: string; time: number[]; truth: number[]; signal: number[];
  onset: number[]; truth_inhale: number[]; inhale: number[]; scores: Record<string, number> }[] };
