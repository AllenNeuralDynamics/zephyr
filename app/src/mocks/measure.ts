// Mock routes of round 2's Measure additions: the original video (`media`, with `Range`),
// its `clock`, and adding or removing videos of a set; and round 3's clip list as text
// (read, save, check files). Spread into `createHandlers`.
import { http, HttpResponse } from "msw";
import type { Clock, CopyMade, CopyPlan, Job, ListSaved, MeasureSet, OutputFile, Outputs, VideoRow } from "@/lib/types";
import { type MockState, recordingFiles } from "./handlers";
import faceUrl from "./face.mp4?url";
import { rowTiming } from "./data";
import { mockFlags, recording } from "./signal";

const API = "*/api";

/** The mock video's container: 320 s at 15 frames per second (`face.mp4`, made with ffmpeg). */
export const MEDIA = { duration: 320, frames: 4800 };
/** Where trace time 0 is in the mock video, and the frames dropped at `JUMP_AT` s. */
export const LEAD = 2;
const JUMP_AT = 100;
const JUMP = 3;

/** Switches for screenshots: stems whose video the browser cannot decode, or that have no clock. */
export const measureMock = {
  flags: mockFlags,
  undecodable: new Set(["808728_span2"]),
  noClock: new Set<string>(),
  /** Set by `createHandlers`: change a set's list "on disk" (for the editor's `409 list_changed`). */
  touchList: (_name: string) => undefined as void,
};

declare global {
  interface Window {
    zephyrMeasure?: typeof measureMock;
  }
}
if (typeof window !== "undefined") window.zephyrMeasure = measureMock;

/** What the mock server would copy of *set* for *checkpoint*, or why it cannot read it. */
function copyPlanOf(set: MeasureSet, checkpoint: string): CopyPlan | string {
  if (!checkpoint.endsWith(".pt")) return `no checkpoint ${checkpoint}`;
  if (checkpoint.includes("broken"))
    return `cannot read ${checkpoint} as a zephyr checkpoint: UnpicklingError: invalid load key, 'x'.`;
  const wide = checkpoint.includes("wide");
  const frame: [number, number] = wide ? [800, 600] : set.frame;
  const crop = wide ? 200 : set.box_size;
  const placed = set.videos.filter((v) => v.placed).length;
  const carry = placed > 0 && !wide;
  return {
    videos: set.videos.length,
    placed,
    carry,
    why: carry ? null : placed === 0 ? "no crop is placed yet" : `its frames are ${frame[0]}x${frame[1]}, not ${set.frame[0]}x${set.frame[1]}`,
    frame: [set.frame, frame],
    crop: [placed ? set.box_size : null, crop],
  };
}

/** A video's clock: trace time to frame, `LEAD` s in, with a few frames dropped at `JUMP_AT` s. */
export function clockOf(stem: string): Clock {
  const { duration } = recording(stem);
  const fps = MEDIA.frames / MEDIA.duration;
  const t: number[] = [];
  const frame: number[] = [];
  const step = Math.max(0.25, duration / 1999);
  for (let x = 0; x <= duration + 1e-9; x += step) {
    t.push(+x.toFixed(4));
    frame.push(Math.round((x + LEAD) * fps) + (x >= JUMP_AT ? JUMP : 0));
  }
  return { ...MEDIA, t, frame };
}

export const keyOf = (path: string) => btoa(path).replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_");

let face: Promise<ArrayBuffer> | null = null;
const faceBytes = () => (face ??= fetch(faceUrl).then((r) => r.arrayBuffer()));

/** Bytes a browser cannot decode as video. */
const garbage = (() => {
  const b = new Uint8Array(64 * 1024);
  let s = 7;
  for (let i = 0; i < b.length; i++) b[i] = s = (s * 48271) % 2147483647 & 255;
  return b.buffer;
})();

/** A `Range` answer as the server gives it: `206` with the slice asked for, else `200`. */
function ranged(request: Request, body: ArrayBuffer): Response {
  const size = body.byteLength;
  const m = /^bytes=(\d*)-(\d*)$/.exec(request.headers.get("range") ?? "");
  const base = { "Content-Type": "video/mp4", "Accept-Ranges": "bytes" };
  if (!m) return new HttpResponse(body, { headers: { ...base, "Content-Length": String(size) } });
  let a = m[1] ? Number(m[1]) : size - Number(m[2]);
  let b = m[1] && m[2] ? Number(m[2]) : size - 1;
  a = Math.max(0, a);
  b = Math.min(size - 1, b);
  if (a > b) return new HttpResponse(null, { status: 416, headers: { "Content-Range": `bytes */${size}` } });
  return new HttpResponse(body.slice(a, b + 1), {
    status: 206,
    headers: { ...base, "Content-Range": `bytes ${a}-${b}/${size}`, "Content-Length": String(b - a + 1) },
  });
}

/** A short stand-in for the server's SHA-256 of the list's bytes. */
export function versionOf(text: string): string {
  let h = 5381;
  for (let i = 0; i < text.length; i++) h = ((h << 5) + h + text.charCodeAt(i)) >>> 0;
  return h.toString(16).padStart(8, "0");
}

/** The list `clips scan --checkpoint` would have written for *set*, with its crops. */
function listOf(set: MeasureSet): string {
  const out = [
    "# Clip list written by `zephyr clips scan`.",
    "# Only the videos are listed; timestamps, thermistor and group are derived from each file name (see [derive] in zephyr.config).",
    `# For predicting with ${set.checkpoint}: every box must be ${set.box_size}x${set.box_size}.`,
    "[preprocess]",
    `target_size = [${set.frame[0]}, ${set.frame[1]}]`,
    "",
    "[derive]",
    'pattern = "(?P<group>.+)"',
    'thermistor = "{stem}.thermistor.parquet"',
  ];
  for (const v of set.videos) {
    out.push("", "[[clip]]", `video = "${v.video}"`, "thermistor = false");
    if (v.box) out.push(`box = [${v.box.join(", ")}]`);
  }
  return out.join("\n") + "\n";
}

type Parsed = { clips: { video: string | null; box: [number, number, number, number] | null }[] } | { error: string };

/** Enough of TOML and of the clip list's checks to show the editor's errors as the server words them. */
function parseList(text: string): Parsed {
  const clips: { video: string | null; box: [number, number, number, number] | null }[] = [];
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!.trim();
    if (!line || line.startsWith("#")) continue;
    if (line === "[[clip]]") {
      clips.push({ video: null, box: null });
      continue;
    }
    if (/^\[[A-Za-z_]+\]$/.test(line)) continue;
    const m = /^([A-Za-z_]+)\s*=\s*(.+)$/.exec(line);
    if (!m) {
      const col = Math.max(1, line.search(/\s|$/) + 1);
      return { error: `Expected '=' after a key in a key/value pair (at line ${i + 1}, column ${col})` };
    }
    const clip = clips.at(-1);
    if (!clip) continue;
    const [, key, value] = m;
    if (key === "video") clip.video = value!.replace(/^"|"$/g, "");
    else if (key === "box") {
      const nums = value!.replace(/[[\]\s]/g, "").split(",").map(Number);
      if (nums.length !== 4 || nums.some((n) => !Number.isInteger(n)))
        return { error: `1 validation error for ClipList\nclip.${clips.length - 1}.box\n  Value error, box must be four whole numbers [x, y, w, h]` };
      clip.box = nums as [number, number, number, number];
    } else if (!["thermistor", "timestamps", "frame_rate", "group", "frame", "excluded"].includes(key!))
      return { error: `1 validation error for ClipList\nclip.${clips.length - 1}.${key}\n  Extra inputs are not permitted` };
  }
  const bare = clips.findIndex((c) => !c.video);
  if (bare >= 0) return { error: `1 validation error for ClipList\nclip.${bare}\n  Value error, a clip needs a video or a thermistor` };
  return { clips };
}

/**
 * The files the mock server's set folder holds: each predicted video's prediction and
 * report, those of videos taken out of the list (`left`, still there), then
 * `predictions.json` once anything is predicted, and the lists.
 */
function outputsOf(root: string, set: MeasureSet, left: readonly string[] = []): Outputs {
  const now = Date.now();
  const at = (minutes: number) => new Date(now - minutes * 60_000).toISOString();
  const files: OutputFile[] = [];
  const perVideo = (stem: string, i: number, listed: boolean, qc: boolean) => {
    const length = recording(stem).duration;
    files.push({ name: `${stem}.prediction.parquet`, kind: "prediction", size: Math.round(length * 60 * 19), modified: at(42 + i * 3), stem, listed });
    if (qc) files.push({ name: `${stem}.qc.json`, kind: "report", size: 18_000 + Math.round(length * 31), modified: at(41 + i * 3), stem, listed });
  };
  const done = set.videos.filter((v) => v.predicted);
  done.forEach((v, i) => perVideo(v.stem, i, true, v.has_qc));
  left.forEach((stem, i) => perVideo(stem, done.length + i + 30, false, true));
  if (done.length || left.length) files.push({ name: "predictions.json", kind: "settings", size: 1_204, modified: at(40), stem: null, listed: null });
  files.push({ name: "crops.json", kind: "list", size: 2_310, modified: at(50), stem: null, listed: null });
  files.push({ name: "videos.toml", kind: "list", size: listOf(set).length, modified: at(50), stem: null, listed: null });
  const rank = { prediction: 0, report: 1, settings: 2, list: 3, other: 4 };
  files.sort((a, b) => rank[a.kind] - rank[b.kind] || a.name.toLowerCase().localeCompare(b.name.toLowerCase()));
  return { folder: `${root}/predictions/${set.name}`, files };
}

export function measureHandlers(state: MockState) {
  /** Each set's list as saved, once read or saved (else made from the set). */
  const lists = new Map<string, string>();
  const textOf = (set: MeasureSet) => lists.get(set.name) ?? listOf(set);
  measureMock.touchList = (name) => {
    const set = state.set(name);
    if (set) lists.set(name, textOf(set) + "# edited elsewhere\n");
  };
  const authed = (request: Request) =>
    request.headers.get("authorization") === `Bearer ${state.token}` ||
    new URL(request.url).searchParams.get("token") === state.token;
  const err = (status: number, detail: string, extra: Record<string, unknown> = {}) =>
    HttpResponse.json({ detail, ...extra }, { status });
  const predicted = (set: MeasureSet | null, stem: string) => set?.videos.find((v) => v.stem === stem && v.predicted);

  return [
    http.get(`${API}/measure/sets/:name/videos/:stem/media`, async ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      const stem = String(params.stem);
      if (!set?.videos.some((v) => v.stem === stem)) return err(404, "No such video");
      return ranged(request, measureMock.undecodable.has(stem) ? garbage : await faceBytes());
    }),

    // The mock's video is an ordinary MP4: the browser reads it whole.
    http.get(`${API}/measure/sets/:name/videos/:stem/fragments`, ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set?.videos.some((v) => v.stem === String(params.stem))) return err(404, "No such video");
      return HttpResponse.json(null);
    }),

    http.get(`${API}/measure/sets/:name/videos/:stem/clock`, ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const stem = String(params.stem);
      if (!predicted(state.set(String(params.name)), stem) || measureMock.noClock.has(stem))
        return err(404, "Not predicted yet");
      return HttpResponse.json(clockOf(stem));
    }),

    http.post(`${API}/measure/sets/:name/videos`, async ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const body = (await request.json()) as { paths: string[]; frame_rate?: number };
      if (!Array.isArray(body.paths) || !body.paths.length) return err(400, "paths: give at least one video");
      const lacking = body.paths.filter((p) => !state.node(p.replace(/\.mp4$/, "_timestamps.csv")));
      if (lacking.length && !body.frame_rate)
        return err(400, "Some videos have no timestamps file: give their frame rate", {
          reason: "no_timestamps",
          videos: lacking.map((p) => p.slice(p.lastIndexOf("/") + 1)),
        });
      const known = new Set(set.videos.map((v) => v.video));
      const fresh = body.paths.filter((p) => !known.has(p));
      const job = state.startJob(`Adding ${fresh.length} videos to ${set.name}`, "annotate", `predictions/${set.name}/videos.toml --prepare`, {
        steps: 5,
        ms: 300,
        onDone: () => {
          for (const path of fresh) {
            const stem = path.slice(path.lastIndexOf("/") + 1).replace(/\.[^.]+$/, "");
            set.videos.push({
              key: keyOf(path),
              stem,
              video: path,
              placed: false,
              by: null,
              score: null,
              box: null,
              predicted: false,
              has_qc: false,
              ...rowTiming(!!body.frame_rate, 240),
            } satisfies VideoRow);
          }
          state.summarise(set);
        },
      });
      return HttpResponse.json({ job: job.job });
    }),

    http.get(`${API}/measure/sets/:name/recording`, ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      if (!state.set(String(params.name))) return err(404, "No such set");
      return recordingFiles(state, request, false);
    }),

    http.post(`${API}/measure/sets/:name/clip`, async ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const body = (await request.json()) as { video?: string; timestamps?: string; frame_rate?: number };
      const video = body.video ?? "";
      if (!video.startsWith("/") || video.split("/").includes("..")) return err(400, `video ${JSON.stringify(video)} must be an absolute path`);
      if (!state.node(video)) return err(404, `no video file ${video}`);
      const name = video.slice(video.lastIndexOf("/") + 1);
      if (set.videos.some((v) => v.video === video)) return err(400, `${name} is in predictions/${set.name} already`, { reason: "listed" });
      if (!!body.timestamps === !!body.frame_rate)
        return err(400, `${name}: give its timestamps file or its frames per second`, body.timestamps ? {} : { reason: "no_timestamps", videos: [name] });
      const job = state.startJob(`Reading the videos added to ${set.name}`, "annotate", `predictions/${set.name}/videos.toml --prepare`, {
        steps: 3,
        ms: 200,
        onDone: () => {
          set.videos.push({
            key: keyOf(video),
            stem: name.replace(/\.[^.]+$/, ""),
            video,
            placed: false,
            by: null,
            score: null,
            box: null,
            predicted: false,
            has_qc: false,
            ...rowTiming(!!body.frame_rate, 240),
            ...(body.frame_rate ? { frame_rate: body.frame_rate } : {}),
          } satisfies VideoRow);
          state.summarise(set);
        },
      });
      return HttpResponse.json({ job: job.job });
    }),

    http.get(`${API}/measure/sets/:name/list`, ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const text = textOf(set);
      return HttpResponse.json({ text, version: versionOf(text) });
    }),

    http.put(`${API}/measure/sets/:name/list`, async ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const body = (await request.json()) as { text: string; version: string; overwrite?: boolean };
      const shown = `predictions/${set.name}/videos.toml`;
      const parsed = parseList(body.text);
      if ("error" in parsed) return err(400, `${shown} is not saved: ${shown}: ${parsed.error}`, { reason: "invalid_list" });
      const current = versionOf(textOf(set));
      if (current !== body.version && !body.overwrite)
        return err(409, `${shown} changed on disk since it was read`, { reason: "list_changed", version: current });
      const old = new Map(set.videos.map((v) => [v.video, v]));
      const outdated: string[] = [];
      const fresh: string[] = [];
      set.videos = parsed.clips.map(({ video, box }) => {
        const path = video!;
        const was = old.get(path);
        const stem = path.slice(path.lastIndexOf("/") + 1).replace(/\.[^.]+$/, "");
        if (!was) fresh.push(path);
        const same = !!was && JSON.stringify(was.box) === JSON.stringify(box);
        if (was?.predicted && !same) outdated.push(stem);
        return {
          key: was?.key ?? keyOf(path),
          stem,
          video: path,
          placed: !!box,
          by: !box ? null : same ? was!.by : "user",
          score: same ? (was?.score ?? null) : null,
          box,
          predicted: was?.predicted ?? false,
          has_qc: was?.has_qc ?? false,
          ...(was ? { timestamps: was.timestamps, frame_rate: was.frame_rate, duration: was.duration, frame: was.frame, input_scale: was.input_scale } : rowTiming(false, null)),
        } satisfies VideoRow;
      });
      lists.set(set.name, body.text);
      state.summarise(set);
      state.addLog(
        "app",
        "info",
        `Saved ${shown} from the editor: ${set.videos.length} video(s)${body.overwrite ? " (over a change on disk)" : ""}${outdated.length ? `; changed since predicted: ${outdated.join(", ")}` : ""}`,
      );
      let job: Job | null = null;
      if (fresh.length)
        job = state.startJob(`Reading the videos added to ${set.name}`, "annotate", `${shown} --prepare`, { steps: 4, ms: 300 }).job;
      return HttpResponse.json({ text: body.text, version: versionOf(body.text), outdated: outdated.sort(), job } satisfies ListSaved);
    }),

    http.post(`${API}/measure/sets/:name/check`, ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const output = set.videos.map((v, i) =>
        i === 1
          ? `BAD ${v.stem}  [${v.stem}]  camera_hz 60.0  duration_s 300.2\n      - timestamps: no file ${v.stem}.parquet`
          : `ok  ${v.stem}  [${v.stem}]  camera_hz 60.0  timestamps 18012  duration_s 300.2`,
      );
      const bad = set.videos.length > 1 ? 1 : 0;
      output.push(`${set.videos.length - bad} of ${set.videos.length} clip(s) ok`);
      const lines = output.flatMap((l) => l.split("\n"));
      // As `clips check`: it exits 1 when a clip is bad.
      const job = state.startJob(`Checking the files of ${set.name}`, "clips", `check predictions/${set.name}/videos.toml`, {
        ms: 150,
        output: lines,
        steps: lines.length + (bad ? 1 : 0),
        failAt: bad ? lines.length + 1 : undefined,
      });
      return HttpResponse.json({ job: job.job });
    }),

    // Change network: a checkpoint whose path has "wide" in it trained on 800x600
    // frames and 200 px crops (no crop carries over); "broken" is not a checkpoint.
    http.post(`${API}/measure/sets/:name/copy/plan`, async ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const { checkpoint } = (await request.json()) as { checkpoint: string };
      const plan = copyPlanOf(set, checkpoint);
      return typeof plan === "string" ? err(400, plan, { reason: "bad_checkpoint" }) : HttpResponse.json(plan);
    }),

    http.post(`${API}/measure/sets/:name/copy`, async ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const body = (await request.json()) as { checkpoint: string; name: string };
      if (!/^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?$/.test(body.name))
        return err(400, `set name '${body.name}': 1 to 64 letters, digits, '.', '_' or '-', starting and ending with a letter or digit`);
      if (state.project?.sets.some((s) => s.name === body.name) || state.sets.has(body.name))
        return err(409, `predictions/${body.name} exists already: choose another name`, { reason: "set_exists" });
      const plan = copyPlanOf(set, body.checkpoint);
      if (typeof plan === "string") return err(400, plan, { reason: "bad_checkpoint" });
      const [, frame] = plan.frame;
      const copy: MeasureSet = {
        name: body.name,
        checkpoint: body.checkpoint,
        frame,
        box_size: plan.crop[1],
        videos: set.videos.map((v) => ({
          ...v,
          predicted: false,
          has_qc: false,
          ...(plan.carry ? {} : { placed: false, by: null, score: null, box: null, frame: null, input_scale: 1 }),
        })),
      };
      state.sets.set(copy.name, copy);
      state.summarise(copy);
      state.addLog(
        "app",
        "info",
        `Made the set ${copy.name} from ${set.name} for ${body.checkpoint}: ${plan.videos} video(s), ` +
          (plan.carry ? `${plan.placed} crop(s) kept` : `no crop kept (${plan.why})`),
      );
      const made: CopyMade = { ...plan, name: copy.name, carried: plan.carry, job: null };
      return HttpResponse.json(made);
    }),

    http.get(`${API}/measure/sets/:name/outputs`, ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set || !state.project) return err(404, `no set ${String(params.name)} in predictions/`);
      return HttpResponse.json(outputsOf(state.project.root, set, state.leftovers.get(set.name)));
    }),

    http.post(`${API}/measure/sets/:name/videos/remove`, async ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const { keys } = (await request.json()) as { keys: string[] };
      const gone = new Set(keys);
      const missing = keys.filter((k) => !set.videos.some((v) => v.key === k));
      if (missing.length) return err(404, `no video ${missing.join(", ")} in predictions/${set.name}`);
      if (set.videos.every((v) => gone.has(v.key)))
        return err(400, "the list is unchanged: 1 validation error for ClipList\nclip\n  List should have at least 1 item after validation, not 0");
      const names = set.videos.filter((v) => gone.has(v.key)).map((v) => `${v.stem}.mp4`);
      const kept = set.videos.filter((v) => gone.has(v.key) && v.predicted).map((v) => v.stem);
      state.leftovers.set(set.name, [...(state.leftovers.get(set.name) ?? []), ...kept]);
      set.videos = set.videos.filter((v) => !gone.has(v.key));
      state.summarise(set);
      state.addLog("app", "info", `Took ${names.join(", ")} out of ${set.name} (the files are kept)`);
      return HttpResponse.json(set);
    }),

    http.post(`${API}/measure/sets/:name/videos/settings`, async ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const body = (await request.json()) as { keys: string[]; input_scale?: number; frame_rate?: number | null };
      if (body.input_scale !== undefined && !(body.input_scale >= 0.05 && body.input_scale <= 16))
        return err(400, "input_scale: Input should be between 0.05 and 16");
      if (body.frame_rate !== undefined && body.frame_rate !== null && !(body.frame_rate > 0))
        return err(400, "frame_rate: Input should be greater than 0");
      const rows = body.keys.map((k) => set.videos.find((v) => v.key === k));
      if (rows.some((r) => !r)) return err(404, "no such video in this set");
      for (const v of rows as VideoRow[]) {
        if ("frame_rate" in body) {
          v.frame_rate = body.frame_rate ?? null;
          v.timestamps = body.frame_rate == null ? true : null;
        }
        if (body.input_scale !== undefined) {
          const s = body.input_scale;
          const own: [number, number] = [Math.round(set.frame[0] * s), Math.round(set.frame[1] * s)];
          const old = v.frame ?? set.frame;
          if (v.box) {
            const [x, y] = v.box;
            const cx = ((x + set.box_size / 2) * own[0]) / old[0];
            const cy = ((y + set.box_size / 2) * own[1]) / old[1];
            const bx = Math.round(Math.min(Math.max(cx - set.box_size / 2, 0), own[0] - set.box_size));
            const by = Math.round(Math.min(Math.max(cy - set.box_size / 2, 0), own[1] - set.box_size));
            v.box = [bx, by, set.box_size, set.box_size];
          }
          v.frame = s === 1 ? null : own;
          v.input_scale = s;
        }
      }
      state.addLog("app", "info", `Set ${"input_scale" in body ? `input scale ${body.input_scale}` : `frame rate ${body.frame_rate ?? "off"}`} for ${rows.length} video(s) of ${set.name}`);
      return HttpResponse.json(set);
    }),

    http.delete(`${API}/measure/sets/:name/videos/:key`, ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      const set = state.set(String(params.name));
      if (!set) return err(404, "No such set");
      const i = set.videos.findIndex((v) => v.key === params.key);
      if (i < 0) return err(404, "No such video");
      set.videos.splice(i, 1);
      state.summarise(set);
      return HttpResponse.json(set);
    }),
  ];
}
