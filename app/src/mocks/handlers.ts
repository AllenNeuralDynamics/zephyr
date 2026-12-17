// MSW handlers for every route of the API contract, on made-up in-memory state.
// Enabled in the browser by `VITE_MOCK=1` (`npm run dev:mock`); reused by the tests.
import { http, HttpResponse, type PathParams, sse } from "msw";
import type { FileEntry, Job, LogEntry, MeasureSet, ProjectInfo, Outside, Quality, Recent, Snippet, TourSettings, Trace, VideoRow, Windows } from "@/lib/types";
import { HOME, makeHistory, makeJob, makeProject, makeRecent, makeSession, makeSet, makeTree, type Node } from "./data";
import { measureHandlers } from "./measure";
import { trainHandlers } from "./train";
import { qualityOf, signalAt, traceOf, windowsOf } from "./signal";

const API = "*/api";

/** Writes one entry of the app's log (`LogEntry` without `seq` and `time`). */
type Logger = (source: LogEntry["source"], level: LogEntry["level"], text: string, job?: string | null) => void;

type JobListener = { log: (line: string) => void; progress: (p: number | null) => void; state: (job: Job) => void; snippets?: (s: Snippet) => void };

class MockJob {
  job: Job;
  lines: string[] = [];
  /** Validation snippets a `run` sent (the last 50), replayed to a new watcher. */
  snippets: Snippet[] = [];
  listeners = new Set<JobListener>();
  timer: ReturnType<typeof setInterval> | undefined;
  log: Logger;
  started = 0;

  constructor(job: Job, log: Logger = () => undefined) {
    this.job = job;
    this.log = log;
  }

  /** A line the command printed: in the job's log and the app's (as the server). */
  emitLog(line: string, level: LogEntry["level"] = /warning/i.test(line) ? "warning" : "info") {
    this.lines.push(line);
    for (const l of this.listeners) l.log(line);
    this.log("output", level, line, this.job.id);
  }

  /** Snippets a `run` printed after scoring: to the job's watchers as `event: snippets`. */
  emitSnippets(s: Snippet) {
    this.snippets.push(s);
    if (this.snippets.length > 50) this.snippets.shift();
    for (const l of this.listeners) l.snippets?.(s);
  }

  set(patch: Partial<Job>) {
    this.job = { ...this.job, ...patch };
    if ("progress" in patch) for (const l of this.listeners) l.progress(this.job.progress);
    if ("state" in patch) for (const l of this.listeners) l.state(this.job);
    const took = () => `${((Date.now() - this.started) / 1000).toFixed(1)} s`;
    if (patch.state === "done") this.log("app", "info", `Finished: ${this.job.label} (${took()})`, this.job.id);
    if (patch.state === "failed")
      this.log("app", "error", `Failed: ${this.job.label} (exit ${this.job.returncode}, ${took()})`, this.job.id);
    if (patch.state === "cancelled") this.log("app", "info", `Stopped: ${this.job.label}`, this.job.id);
  }

  /** Run for `steps` ticks of `ms`, printing progress (or `output`, a line a tick); fail at `failAt` when given. */
  run(steps: number, ms: number, failAt?: number, onDone?: () => void, output?: string[]) {
    let i = 0;
    this.started = Date.now();
    this.log("app", "info", `Queued: ${this.job.label}`, this.job.id);
    this.set({ state: "running" });
    this.log("app", "info", `Started: ${this.job.label}`, this.job.id);
    this.lines.push(`$ ${this.job.command_line}`);
    for (const l of this.listeners) l.log(`$ ${this.job.command_line}`);
    this.log("command", "info", this.job.command_line, this.job.id);
    this.timer = setInterval(() => {
      i += 1;
      if (failAt !== undefined && i >= failAt) {
        if (!output) {
          this.emitLog("Traceback (most recent call last):");
          this.emitLog('  File "zephyr/predict.py", line 212, in main');
          this.emitLog("RuntimeError: CUDA out of memory. Tried to allocate 1.20 GiB", "error");
        }
        clearInterval(this.timer);
        this.set({ state: "failed", returncode: 1 });
        return;
      }
      const p = Math.min(1, i / steps);
      if (output) {
        if (output[i - 1] !== undefined) this.emitLog(output[i - 1]!);
      } else {
        this.emitLog(`${this.job.label.replace(/…$/, "")} ${Math.round(p * 100)}%`);
        if (i === Math.ceil(steps / 2)) this.emitLog("WARNING 808728_span1: 12 frames dropped in the timestamps");
      }
      this.set({ progress: p });
      if (i >= steps) {
        clearInterval(this.timer);
        this.set({ state: "done", returncode: 0 });
        onDone?.();
      }
    }, ms);
  }

  cancel() {
    clearInterval(this.timer);
    if (this.job.state === "running" || this.job.state === "queued") {
      this.emitLog("Stopped");
      this.set({ state: "cancelled", returncode: -15 });
    }
  }
}

const err = (status: number, detail: string, extra: Record<string, unknown> = {}) =>
  HttpResponse.json({ detail, ...extra }, { status });

function badPath(path: string | null): string | null {
  if (path === null) return null;
  if (!path.startsWith("/") && !/^[A-Za-z]:\//.test(path)) return "Paths must be absolute";
  if (path.split("/").includes("..")) return "Paths cannot contain ..";
  return null;
}

/** The mock's whole state; `createHandlers` closes over one. */
/**
 * `GET …/recording?path=` (Add data's probe): what an NTSC camera's stream states
 * (60000/1001), and the timestamps (`{stem}.parquet`, then `{stem}.csv`) and, with
 * *sensor*, the sensor file (`thermistor_{group}_part_{part}.parquet` when the name
 * fits `video_*_{group}_part_{part}`) that are there: the default naming only.
 */
export function recordingFiles(state: MockState, request: Request, sensor: boolean): Response {
  const path = new URL(request.url).searchParams.get("path") ?? "";
  const bad = badPath(path) ?? (path ? null : "path: give a video");
  if (bad) return err(400, bad);
  const node = state.node(path);
  if (!node || node.kind === "dir") return err(404, `no video file ${path}`);
  const folder = path.slice(0, path.lastIndexOf("/"));
  const stem = path.slice(folder.length + 1).replace(/\.[^.]+$/, "");
  const there = (name: string) => (state.node(`${folder}/${name}`)?.kind === "file" ? `${folder}/${name}` : null);
  const named = /video_.+_(\d+)_part_(\d+)$/.exec(stem);
  return HttpResponse.json({
    frame_rate: node.kind === "video" ? 60000 / 1001 : null,
    timestamps: there(`${stem}.parquet`) ?? there(`${stem}.csv`),
    thermistor: sensor && named ? there(`thermistor_${named[1]}_part_${named[2]}.parquet`) : null,
  });
}

export class MockState {
  token = "mock";
  tree = makeTree();
  projects = new Map<string, ProjectInfo>([
    [`${HOME}/projects/df-side-camera`, makeProject(`${HOME}/projects/df-side-camera`, "df-side-camera", true)],
    [`${HOME}/projects/mouse-breathing`, makeProject(`${HOME}/projects/mouse-breathing`, "mouse-breathing", false)],
    [`${HOME}/stage/front-camera-pilot`, makeProject(`${HOME}/stage/front-camera-pilot`, "front-camera-pilot", false)],
    [`${HOME}/scratch/zephyr-app-scratch`, makeProject(`${HOME}/scratch/zephyr-app-scratch`, "zephyr-app-scratch", false)],
    [`${HOME}/old/side-camera-2024`, makeProject(`${HOME}/old/side-camera-2024`, "side-camera-2024", false)],
  ]);
  /** `Session.recent`, newest first (at most 5). */
  recent: Recent[] = makeRecent();
  /** The guided tours' state (`GET /settings/tours`): a first launch. */
  tours: TourSettings = { offered: false, auto: true, seen: [] };
  /** The app's log (the last 5000 entries, as the server) and who follows it. */
  log: LogEntry[] = [];
  logListeners = new Set<(entry: LogEntry) => void>();
  logSeq = 0;
  project: ProjectInfo | null = null;
  sets = new Map<string, MeasureSet>();
  jobs: MockJob[] = [];
  seq = 0;
  /** False: the checkpoint has no quality reference (videos against each other). */
  reference = true;
  /** By set: videos taken out of its list whose prediction files stay in its folder. */
  leftovers = new Map<string, string[]>([["2024-05", ["806527_span3"]]]);
  /** Stems whose frames were not kept: `/crop` answers 404. */
  uncached = new Set(["811302_span1"]);

  constructor() {
    for (const [ago, source, level, text] of makeHistory()) this.addLog(source, level, text, null, Date.now() - ago * 1000);
  }

  /** Write one entry of the app's log and send it to whoever follows the log. */
  addLog = (
    source: LogEntry["source"],
    level: LogEntry["level"],
    text: string,
    job: string | null = null,
    at = Date.now(),
  ): void => {
    const entry: LogEntry = { seq: ++this.logSeq, time: new Date(at).toISOString(), source, level, text, job };
    this.log.push(entry);
    if (this.log.length > 5000) this.log.splice(0, this.log.length - 5000);
    for (const l of this.logListeners) l(entry);
  };

  /** For checks of a long log: *n* lines of made-up command output at once. */
  flood(n: number) {
    for (let i = 0; i < n; i++) {
      const level = i % 97 === 0 ? "warning" : i % 331 === 0 ? "error" : "info";
      this.addLog("output", level, `decoding ${(((i + 1) / n) * 100).toFixed(1)}% (${(i + 1) * 180} of ${n * 180} frames)`, null);
    }
  }

  node(path: string): Node | null {
    let at: Node | undefined = this.tree;
    for (const part of path.split("/").filter(Boolean)) at = at?.children?.[part];
    return at ?? null;
  }

  mkdir(path: string) {
    let at = this.tree;
    for (const part of path.split("/").filter(Boolean)) {
      at.children ??= {};
      at = at.children[part] ??= { kind: "dir", children: {} };
    }
  }

  startJob(
    label: string,
    command: string,
    args: string,
    opts: { steps?: number; ms?: number; failAt?: number; onDone?: () => void; output?: string[] } = {},
  ) {
    const job = new MockJob(makeJob(`j${++this.seq}`, label, command, args), this.addLog);
    this.jobs.unshift(job);
    job.run(opts.steps ?? opts.output?.length ?? 20, opts.ms ?? 400, opts.failAt, opts.onDone, opts.output);
    return job;
  }

  set(name: string): MeasureSet | null {
    if (!this.project) return null;
    if (!this.sets.has(name) && this.project.sets.some((s) => s.name === name)) this.sets.set(name, makeSet(this.project, name));
    return this.sets.get(name) ?? null;
  }

  summarise(set: MeasureSet) {
    if (!this.project) return;
    const summary = {
      name: set.name,
      videos: set.videos.length,
      placed: set.videos.filter((v) => v.placed).length,
      predicted: set.videos.filter((v) => v.predicted).length,
      checkpoint: set.checkpoint,
    };
    const others = this.project.sets.filter((s) => s.name !== set.name);
    this.project = { ...this.project, sets: [...others, summary] };
    this.projects.set(this.project.root, this.project);
  }
}

/** A small gray PNG with a bright blob (frames); `pulse` (about -1..1) swells it (crops). */
export async function png(w: number, h: number, seed: number, pulse = 0): Promise<ArrayBuffer | null> {
  if (typeof OffscreenCanvas === "undefined") return null;
  const c = new OffscreenCanvas(w, h);
  const g = c.getContext("2d");
  if (!g) return null;
  const cx = w * (0.6 + 0.05 * (seed % 3));
  const grad = g.createRadialGradient(cx, h * 0.6, 0, w * 0.6, h * 0.6, Math.max(w, h) * (0.7 + 0.08 * pulse));
  grad.addColorStop(0, "#cfd4d5");
  grad.addColorStop(0.2, "#9aa2a4");
  grad.addColorStop(0.5, "#4a5355");
  grad.addColorStop(1, "#11181a");
  g.fillStyle = grad;
  g.fillRect(0, 0, w, h);
  return (await c.convertToBlob({ type: "image/png" })).arrayBuffer();
}

const notPredicted = (set: MeasureSet, stem: string) => {
  const v = set.videos.find((x) => x.stem === stem);
  return !v ? err(404, "No such video") : !v.predicted ? err(404, "Not predicted yet") : null;
};

export function createHandlers(state = new MockState()) {
  const authed = (request: Request) => {
    const url = new URL(request.url);
    const header = request.headers.get("authorization");
    return header === `Bearer ${state.token}` || url.searchParams.get("token") === state.token;
  };
  type Args = { request: Request; params: PathParams };
  const guard = (fn: (args: Args) => Response | Promise<Response>) => (args: Args) =>
    authed(args.request) ? fn(args) : err(401, "Open the link zephyr app printed");

  const needSet = (name: string) => state.set(name) ?? null;
  const row = (set: MeasureSet, key: string) => set.videos.find((v) => v.key === key) ?? null;

  const jobEventsHandler = () =>
    sse<{ log: string; progress: string; state: string; snippets: string }>(`${API}/jobs/:id/events`, ({ request, params, client }) => {
      if (!authed(request)) {
        client.error();
        return;
      }
      const job = state.jobs.find((j) => j.job.id === params.id);
      if (!job) {
        client.close();
        return;
      }
      const send = (event: "log" | "progress" | "state" | "snippets", data: unknown) => client.send({ event, data: JSON.stringify(data) });
      const finished = () => ["done", "failed", "cancelled"].includes(job.job.state);
      const listener: JobListener = {
        log: (line) => send("log", { line }),
        progress: (progress) => send("progress", { progress }),
        snippets: (s) => send("snippets", s),
        state: (j) => {
          send("state", j);
          if (finished()) {
            job.listeners.delete(listener);
            setTimeout(() => client.close(), 0);
          }
        },
      };
      // As the server: replay the log so far, then the current state.
      for (const line of job.lines) send("log", { line });
      for (const s of job.snippets) send("snippets", s);
      send("state", job.job);
      if (finished()) {
        setTimeout(() => client.close(), 0);
        return;
      }
      job.listeners.add(listener);
    });

  const logEventsHandler = () =>
    sse<{ entry: string }>(`${API}/log/events`, ({ request, client }) => {
      if (!authed(request)) {
        client.error();
        return;
      }
      const listener = (entry: LogEntry) => {
        try {
          client.send({ event: "entry", data: JSON.stringify(entry) });
        } catch {
          state.logListeners.delete(listener);
        }
      };
      // One app per mock: a new stream replaces the old one (MSW does not say when a
      // page closed its EventSource, and writing to a closed one logs an error).
      state.logListeners.clear();
      state.logListeners.add(listener);
      request.signal.addEventListener("abort", () => state.logListeners.delete(listener));
    });

  return [
    ...measureHandlers(state),
    ...trainHandlers(state),
    http.get(`${API}/session`, guard(() => HttpResponse.json(makeSession(state.project, state.recent)))),

    http.get(`${API}/settings/tours`, guard(() => HttpResponse.json(state.tours))),
    http.put(
      `${API}/settings/tours`,
      guard(async ({ request }) => {
        const body = (await request.json()) as Partial<TourSettings>;
        const seen = body.seen ?? [];
        if (!Array.isArray(seen) || seen.length > 100 || !seen.every((s) => typeof s === "string" && /^[a-z0-9][a-z0-9-]{0,39}$/.test(s)))
          return err(400, "seen: not a tour name");
        state.tours = { offered: !!body.offered, auto: body.auto ?? true, seen };
        return HttpResponse.json(state.tours);
      }),
    ),

    http.get(
      `${API}/log`,
      guard(({ request }) => {
        const after = Number(new URL(request.url).searchParams.get("after") ?? 0);
        return HttpResponse.json({ entries: state.log.filter((e) => e.seq > after), next: state.logSeq });
      }),
    ),

    // MSW can only build an SSE handler where EventSource exists (not in jsdom).
    ...(typeof EventSource === "undefined" ? [] : [logEventsHandler()]),

    http.get(
      `${API}/files`,
      guard(({ request }) => {
        const path = new URL(request.url).searchParams.get("path");
        const bad = badPath(path);
        if (bad) return err(400, bad);
        const at = (path ?? HOME).replace(/\/+$/, "") || "/";
        const node = state.node(at);
        if (!node || node.kind !== "dir") return err(404, `No folder ${at}`);
        const parentPath = at === "/" ? null : at.slice(0, at.lastIndexOf("/")) || "/";
        const collator = new Intl.Collator(undefined, { numeric: true });
        const entries: FileEntry[] = Object.entries(node.children ?? {})
          .filter(([name]) => !name.startsWith("."))
          .map(([name, n]) => ({ name, path: `${at === "/" ? "" : at}/${name}`, kind: n.kind, size: n.kind === "dir" ? null : (n.size ?? null) }))
          .sort((a, b) => (a.kind === "dir") !== (b.kind === "dir") ? (a.kind === "dir" ? -1 : 1) : collator.compare(a.name, b.name));
        return HttpResponse.json({ path: at, parent: parentPath, entries, roots: ["/"] });
      }),
    ),

    http.post(
      `${API}/project/open`,
      guard(async ({ request }) => {
        const body = (await request.json()) as { path: string; create?: boolean };
        const bad = badPath(body.path);
        if (bad) return err(400, bad);
        let project = state.projects.get(body.path);
        if (!project) {
          if (!body.create) return err(409, `${body.path} is not a zephyr project`, { reason: "not_a_project" });
          state.mkdir(`${body.path}/experiments`);
          project = makeProject(body.path, body.path.split("/").filter(Boolean).at(-1) ?? body.path, false);
          state.projects.set(body.path, project);
        }
        state.project = project;
        state.addLog("app", "info", `${body.create ? "Made" : "Opened"} project ${body.path}`);
        state.recent = [
          { path: body.path, name: project.name, opened: new Date().toISOString() },
          ...state.recent.filter((r) => r.path !== body.path),
        ].slice(0, 5);
        return HttpResponse.json(project);
      }),
    ),

    http.get(`${API}/jobs`, guard(() => HttpResponse.json(state.jobs.map((j) => j.job)))),

    http.get(
      `${API}/jobs/:id/log`,
      guard(({ request, params }) => {
        const job = state.jobs.find((j) => j.job.id === params.id);
        if (!job) return err(404, "No such job");
        const start = Number(new URL(request.url).searchParams.get("start") ?? 0);
        return HttpResponse.json({ lines: job.lines.slice(start), next: job.lines.length });
      }),
    ),

    // MSW can only build an SSE handler where EventSource exists (not in jsdom).
    ...(typeof EventSource === "undefined" ? [] : [jobEventsHandler()]),

    http.post(
      `${API}/jobs/:id/cancel`,
      guard(({ params }) => {
        const job = state.jobs.find((j) => j.job.id === params.id);
        if (!job) return err(404, "No such job");
        job.cancel();
        return HttpResponse.json(job.job);
      }),
    ),

    http.post(
      `${API}/measure/preview`,
      guard(async ({ request }) => {
        const { folder, glob = "*.mp4", timestamps } = (await request.json()) as { folder: string; glob?: string; timestamps?: string };
        const bad = badPath(folder);
        if (bad) return err(400, bad);
        const node = state.node(folder);
        if (!node?.children) return err(404, `No folder ${folder}`);
        const names = Object.keys(node.children);
        const present = new Set(names);
        const pattern = new RegExp(`^${glob.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".")}$`);
        const videos = names
          .filter((n) => pattern.test(n))
          .map((n) => {
            // The mock's videos keep their times in `<stem>_timestamps.csv`; another pattern names its own file.
            const stem = n.replace(/\.[^.]+$/, "");
            const times = timestamps ? timestamps.replaceAll("{stem}", stem).replaceAll("{group}", stem) : `${stem}_timestamps.csv`;
            return { path: `${folder}/${n}`, name: n, has_timestamps: present.has(times) };
          });
        return HttpResponse.json({ videos });
      }),
    ),

    http.post(
      `${API}/measure/sets`,
      guard(async ({ request }) => {
        const body = (await request.json()) as { name: string; replace?: boolean };
        if (!state.project) return err(400, "No project open");
        if (!/^[A-Za-z0-9._-]{1,64}$/.test(body.name)) return err(400, "Invalid set name");
        if (state.project.sets.some((s) => s.name === body.name) && !body.replace)
          return err(409, `Set ${body.name} exists`, { reason: "set_exists" });
        const project = state.project;
        state.addLog("app", "info", `Set "${body.name}" ${body.replace ? "replaced" : "made"}: 5 videos, 5 with timestamps`);
        const job = state.startJob("Reading videos…", "clips", `scan --checkpoint best.pt --out predictions/${body.name}`, {
          steps: 6,
          ms: 300,
          onDone: () => {
            const set = { ...makeSet(project), name: body.name };
            set.videos = set.videos.map((v) => ({ ...v, placed: false, by: null, score: null, box: null }));
            state.sets.set(body.name, set);
            state.summarise(set);
          },
        });
        return HttpResponse.json({ job: job.job });
      }),
    ),

    http.get(
      `${API}/measure/sets/:name`,
      guard(({ params }) => {
        const set = needSet(String(params.name));
        return set ? HttpResponse.json(set) : err(404, "No such set");
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/frames/:file`,
      guard(async ({ params }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const i = set.videos.findIndex((v) => `${v.key}.png` === params.file);
        if (i < 0) return err(404, "No such video");
        const [fw, fh] = set.videos[i]!.frame ?? set.frame; // a video on its own frame is drawn at its size
        const body = await png(fw, fh, i);
        return body ? HttpResponse.arrayBuffer(body, { headers: { "Content-Type": "image/png" } }) : err(404, "No canvas");
      }),
    ),

    http.put(
      `${API}/measure/sets/:name/boxes/:key`,
      guard(async ({ params, request }) => {
        const set = needSet(String(params.name));
        const v = set && row(set, String(params.key));
        if (!set || !v) return err(404, "No such video");
        const { cx, cy } = (await request.json()) as { cx: number; cy: number };
        const s = set.box_size;
        const x = Math.round(Math.min(Math.max(cx - s / 2, 0), set.frame[0] - s));
        const y = Math.round(Math.min(Math.max(cy - s / 2, 0), set.frame[1] - s));
        Object.assign(v, { placed: true, by: "user", score: null, box: [x, y, s, s] } satisfies Partial<VideoRow>);
        state.addLog("app", "info", `Crop placed on ${v.stem} at ${x + s / 2}, ${y + s / 2}`);
        state.summarise(set);
        return HttpResponse.json(v);
      }),
    ),

    http.delete(
      `${API}/measure/sets/:name/boxes/:key`,
      guard(({ params }) => {
        const set = needSet(String(params.name));
        const v = set && row(set, String(params.key));
        if (!set || !v) return err(404, "No such video");
        Object.assign(v, { placed: false, by: null, score: null, box: null } satisfies Partial<VideoRow>);
        state.addLog("app", "info", `Crop removed from ${v.stem}`);
        state.summarise(set);
        return HttpResponse.json(v);
      }),
    ),

    http.post(
      `${API}/measure/sets/:name/boxes/auto`,
      guard(({ params }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const ref = set.videos.find((v) => v.placed)?.box;
        if (!ref) return err(400, "Place at least one crop first");
        let placed = 0;
        let lowest = 1;
        for (const v of set.videos) {
          if (v.placed) continue;
          const score = 0.7 + Math.random() * 0.25;
          Object.assign(v, { placed: true, by: "auto", score, box: [...ref] });
          placed += 1;
          lowest = Math.min(lowest, score);
        }
        state.addLog("app", lowest < 0.8 ? "warning" : "info", `Auto placed ${placed} crops, lowest match ${lowest.toFixed(2)}`);
        state.summarise(set);
        return HttpResponse.json(set);
      }),
    ),

    http.post(
      `${API}/measure/sets/:name/predict`,
      guard(async ({ params, request }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const body = (await request.json().catch(() => ({}))) as {
          keep_frames?: boolean;
          restart?: boolean;
          confirm_cache?: boolean;
          head_threshold?: number;
          device?: string;
        };
        if (body.head_threshold !== undefined && !(body.head_threshold > 0 && body.head_threshold < 1))
          return err(400, "head_threshold: Input should be greater than 0 and less than 1");
        if (set.videos.some((v) => v.predicted) && body.restart === undefined)
          return err(409, "This set already has predictions", { reason: "predictions_exist" });
        if ((body.keep_frames ?? true) && !body.confirm_cache)
          return err(409, "Keeping frames needs space", { reason: "cache_space", need_bytes: 1.2e9, free_bytes: 212e9 });
        state.addLog(
          "app",
          "info",
          `Prediction asked for ${set.name}${body.restart === undefined ? "" : body.restart ? ", all again" : ", only the new ones"}${body.confirm_cache ? ", keeping frames (1.2 GB)" : ""}`,
        );
        const flags = `${body.head_threshold !== undefined ? ` --head-threshold ${body.head_threshold}` : ""}${body.device ? ` --device ${body.device}` : ""}`;
        const job = state.startJob(`Predicting ${set.videos.length} videos…`, "predict", `--out predictions/${set.name} --keep-frames${flags}`, {
          steps: 25,
          ms: 400,
          onDone: () => {
            for (const v of set.videos) Object.assign(v, { predicted: true, has_qc: true });
            state.summarise(set);
          },
        });
        return HttpResponse.json({ job: job.job });
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/videos/:stem/trace`,
      guard(({ params, request }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const stem = String(params.stem);
        const missing = notPredicted(set, stem);
        if (missing) return missing;
        const q = new URL(request.url).searchParams;
        const num = (k: string) => (q.get(k) === null || q.get(k) === "" ? null : Number(q.get(k)));
        return HttpResponse.json(traceOf(stem, num("t0"), num("t1"), num("px")) satisfies Trace);
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/videos/:stem/crop`,
      guard(async ({ params, request }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const stem = String(params.stem);
        if (notPredicted(set, stem) || state.uncached.has(stem)) return err(404, "Frames not kept");
        const t = Number(new URL(request.url).searchParams.get("t") ?? 0);
        const body = await png(96, 96, stem.length, signalAt(stem, t));
        return body ? HttpResponse.arrayBuffer(body, { headers: { "Content-Type": "image/png" } }) : err(404, "Not cached");
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/quality`,
      guard(({ params, request }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const stems = set.videos.filter((v) => v.has_qc).map((v) => v.stem);
        if (!stems.length) return err(404, "No quality reports in this set");
        const g = new URL(request.url).searchParams.get("good_f1");
        return HttpResponse.json(qualityOf(stems, g ? Number(g) : 0.8, state.reference) satisfies Quality);
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/videos/:stem/windows`,
      guard(({ params, request }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const stem = String(params.stem);
        const missing = notPredicted(set, stem);
        if (missing) return missing;
        const measure = new URL(request.url).searchParams.get("measure") ?? "";
        return HttpResponse.json(windowsOf(stem, measure, state.reference) satisfies Windows);
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/outside`,
      guard(({ params, request }) => {
        const set = needSet(String(params.name));
        if (!set) return err(404, "No such set");
        const measure = new URL(request.url).searchParams.get("measure") ?? "";
        const counts: Record<string, number> = {};
        let good: Windows["good_range"] = null;
        for (const v of set.videos.filter((x) => x.predicted && x.has_qc)) {
          const w = windowsOf(v.stem, measure, state.reference);
          good = w.good_range;
          counts[v.stem] = w.windows.filter((x) => x.outside).length;
        }
        return HttpResponse.json({ good_range: good, counts } satisfies Outside);
      }),
    ),

    http.get(
      `${API}/measure/sets/:name/export.zip`,
      guard(() => new HttpResponse(new Uint8Array([0x50, 0x4b, 0x05, 0x06, ...new Array(18).fill(0)]), { headers: { "Content-Type": "application/zip" } })),
    ),
  ];
}
