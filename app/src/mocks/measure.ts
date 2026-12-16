// Mock routes of round 2's Measure additions: the original video (`media`, with `Range`),
// its `clock`, and adding or removing videos of a set. Spread into `createHandlers`.
import { http, HttpResponse } from "msw";
import type { Clock, MeasureSet, VideoRow } from "@/lib/types";
import type { MockState } from "./handlers";
import faceUrl from "./face.mp4?url";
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
};

declare global {
  interface Window {
    zephyrMeasure?: typeof measureMock;
  }
}
if (typeof window !== "undefined") window.zephyrMeasure = measureMock;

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

export function measureHandlers(state: MockState) {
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
            set.videos.push({ key: keyOf(path), stem, video: path, placed: false, by: null, score: null, box: null, predicted: false, has_qc: false } satisfies VideoRow);
          }
          state.summarise(set);
        },
      });
      return HttpResponse.json({ job: job.job });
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
