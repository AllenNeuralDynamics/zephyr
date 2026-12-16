// The API contract's types, verbatim from app/PLAN.md ("The API contract").
// Change them only together with the contract and the server.

export type Session = {
  version: string; host: string;           // zephyr version, server hostname
  cuda: boolean; device: string | null;    // torch.cuda; device name
  ffmpeg: boolean;                          // ffmpeg and ffprobe found
  project: ProjectInfo | null;
  recent: Recent[];                         // at most 5, newest first
};
export type Recent = { path: string; name: string; opened: string | null };  // ISO time last opened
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
};
export type SetSummary = { name: string; videos: number; placed: number; predicted: number;
  checkpoint: string | null };                       // the network the set is for (crops.json), if it says
export type CopyPlan = {                             // what a copy of a set for another network holds
  videos: number; placed: number;
  carry: boolean;                                    // the crops come along: same frame and crop size
  why: string | null;                                // why they do not
  frame: [[number, number], [number, number]];       // the set's frame, the network's
  crop: [number | null, number];                     // the set's crop (null: none placed), the network's
};
export type CopyMade = CopyPlan & { name: string; carried: boolean; job: Job | null };
export type FileEntry = { name: string; path: string; kind: "dir" | "video" | "checkpoint" | "file"; size: number | null };
export type Listing = { path: string; parent: string | null; entries: FileEntry[]; roots: string[] };
export type Job = {                               // a chain of commands run in order; one chain runs at a time
  id: string; command: string; command_line: string; label: string;  // command: the running (or stopping) step; command_line: every step, joined with " && "
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: number | null;                 // 0..1 when the command prints one
  returncode: number | null;
};
export type VideoRow = {
  key: string;            // the recording's key in BoxState, URL-safe (see Task 3)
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
  rate: { start: number[]; end: number[]; hz: number[] };  // breathing rate from the network's inhales as bins, at most px (see PLAN)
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
export type Windows = { good_range: [number, number] | null;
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

// Shapes the contract gives inline in its route table.
export type LogChunk = { lines: string[]; next: number };
export type LogPage = { entries: LogEntry[]; next: number };
export type PreviewVideo = { path: string; name: string; has_timestamps: boolean };
export type Preview = { videos: PreviewVideo[] };
export type JobStarted = { job: Job };
export type ApiErrorBody = { detail: string; reason?: string; [key: string]: unknown };
