// The Train path's clip lists and their crops (`/api/train`, server `app/lists.py`):
// the Videos and Snout steps. One function per route of PLAN.md's "Lists and crops".
// Asks are `409`s with a `reason` (an `ApiError`); the caller asks the user, then calls
// again with the confirming field (`overwrite` here; `list_exists` asks for a new name).
import { type AddClip, apiUrl, enc, request } from "../api";
import type { BoxSet, GroupsInfo, JobStarted, ListSaved, ListText, RecordingFiles, TrainPreview } from "../types";

/** How a folder's files are named: `clips scan`'s `[derive]` (the server's defaults when absent). */
export type Naming = { pattern?: string; timestamps?: string; thermistor?: string };

type TrainPreviewBody = Naming & { folder: string; glob?: string };

export type NewList = Naming & {
  name: string;
  folder: string;
  glob?: string;
  /** The frame: the first video's size over this (1: its own); or `target_size`. */
  divisor?: number;
  target_size?: [number, number];
  /** Every video on this rate in place of timestamps. */
  frame_rate?: number;
};

const listPath = (name: string) => `/train/lists/${enc(name)}`;

/** What a folder would give: `400 bad_naming` for a pattern that does not compile. */
export const previewList = (body: TrainPreviewBody) => request<TrainPreview>("POST", "/train/preview", { body });

/**
 * Make `<name>.toml` and cache one frame per video: a job. `400 bad_naming` / `no_sensor` /
 * `no_timestamps` (with `videos`); `409 list_exists`.
 */
export const createList = (body: NewList) => request<JobStarted>("POST", "/train/lists", { body });

/** The list as text, and the version a save names. */
export const readTrainList = (name: string) => request<ListText>("GET", `${listPath(name)}/list`);

type SaveTrainList = { text: string; version: string; overwrite?: boolean };
/** `400 invalid_list`; `409 list_changed` (then `overwrite`); `outdated` is always `[]`. */
export const saveTrainList = (name: string, body: SaveTrainList) =>
  request<ListSaved>("PUT", `${listPath(name)}/list`, { body });

/** Read every file of the list (`clips check`): a job. */
export const checkList = (name: string) => request<JobStarted>("POST", `${listPath(name)}/check`);

export type AddListVideos = { paths: string[]; frame_rate?: number };
/**
 * Add videos (named by the list's `[derive]`), then cache a frame of each: a job.
 * `400 bad_naming` / `no_timestamps` (with `videos`); all listed already: `400`.
 */
export const addListVideos = (name: string, body: AddListVideos) =>
  request<JobStarted>("POST", `${listPath(name)}/videos`, { body });

/** Add data on a list: also the recording's session (blank: the stem) and sensor file (none: unlabelled). */
export type AddListClip = AddClip & { group?: string; thermistor?: string };
/** What Add data prefills on picking a video for the list: its stated rate, timestamps and sensor files found by the naming. */
export const listRecording = (name: string, path: string) => request<RecordingFiles>("GET", `${listPath(name)}/recording`, { query: { path } });
/** Add data: one recording by its files, written explicitly; then its frame cached: a job. */
export const addListClip = (name: string, body: AddListClip) =>
  request<JobStarted>("POST", `${listPath(name)}/clip`, { body });

/** Take recordings out of the list (their files stay): `400` for every one. */
export const removeListVideos = (name: string, keys: string[]) =>
  request<BoxSet>("POST", `${listPath(name)}/videos/remove`, { body: { keys } });

/** The sessions in use, in file order. */
export const getGroups = (name: string) => request<GroupsInfo>("GET", `${listPath(name)}/groups`);

/** The list's crops; `400 not_prepared` when frames are not cached (then `prepareFrames`). */
export const getBoxes = (name: string) => request<BoxSet>("GET", `${listPath(name)}/boxes`);

export const prepareFrames = (name: string) => request<JobStarted>("POST", `${listPath(name)}/frames/prepare`);

/** A part's cached frame at its frame size, for `<img>`. */
export const trainFrameUrl = (name: string, key: string, part?: number) =>
  apiUrl(`${listPath(name)}/frames/${enc(key)}.png`, { part });

const box = (name: string, key: string) => `${listPath(name)}/boxes/${enc(key)}`;

/** Place a crop (centre on the list's frame); every crop change saves the list. */
export const placeTrainBox = (name: string, key: string, cx: number, cy: number, part?: number) =>
  request<BoxSet>("PUT", box(name, key), { body: { cx, cy, part } });

export const removeTrainBox = (name: string, key: string, part?: number) =>
  request<BoxSet>("DELETE", box(name, key), { query: { part } });

export const excludeVideo = (name: string, key: string, value: boolean) =>
  request<BoxSet>("POST", `${box(name, key)}/exclude`, { body: { value } });

export const copyPrevious = (name: string, key: string) =>
  request<BoxSet>("POST", `${box(name, key)}/copy-previous`);

/** That part's own crop (or back to the recording's). */
export const ownCrop = (name: string, key: string, value: boolean, part: number) =>
  request<BoxSet>("POST", `${box(name, key)}/own`, { body: { value, part } });

/** Place the rest from those placed by hand: `400` with none. */
export const autoTrainBoxes = (name: string) => request<BoxSet>("POST", `${listPath(name)}/boxes/auto`);

/** Every crop's size: one value, or a step (clamped to 16..the frame). */
export const setBoxSize = (name: string, size: { box_size: number } | { delta: number }) =>
  request<BoxSet>("POST", `${listPath(name)}/boxes/size`, { body: size });

/** "Downsample to": the list's frame, the crops rescaled. */
export const setTarget = (name: string, target: { size: [number, number] } | { divisor: number }) =>
  request<BoxSet>("POST", `${listPath(name)}/boxes/target`, { body: target });

export type TrainVideoSettings = { keys: string[]; input_scale?: number; frame_rate?: number | null; part?: number };
export const setTrainVideoSettings = (name: string, body: TrainVideoSettings) =>
  request<BoxSet>("POST", `${listPath(name)}/videos/settings`, { body });
