import { useEffect, useRef, useState } from "react";
import { ApiError, getClock, getFragments, mediaUrl } from "@/lib/api";
import { clockProblem, seekTime, traceTime, videoTime } from "@/lib/clock";
import { canFeed, FragmentFeed } from "@/lib/fragments";
import type { TraceModel } from "@/lib/trace";
import type { Clock, Fragments, VideoRow } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Chips } from "./Chips";
import { CropView } from "./CropView";

export type View = "frame" | "crop";
/** Seconds of video fetched ahead of the playhead while playing a fragmented video. */
const PLAY_AHEAD = 4;
/** Milliseconds a seek or a stall lasts before the frame says it is loading. */
const SLOW_MS = 300;
const VIEW_KEY = "zephyr.player";

function loadView(): View {
  try {
    return localStorage.getItem(VIEW_KEY) === "crop" ? "crop" : "frame";
  } catch {
    return "frame";
  }
}

type VideoFrameCallback = (now: number, meta: { mediaTime: number }) => void;
type FrameVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: VideoFrameCallback) => number;
  cancelVideoFrameCallback?: (id: number) => void;
};

export type PlayerProps = {
  model: TraceModel;
  setName: string;
  video: VideoRow;
  /** The set's frame size, which the crop box is given on. */
  frame: [number, number];
  playing: boolean;
  setPlaying: (playing: boolean) => void;
  /** Whether the video element is the clock while playing (else the screen keeps time). */
  onDrive: (driving: boolean) => void;
};

/**
 * The video at the playhead. *Frame*: the original video (`/media`) with the crop drawn
 * over it, sought through the server's `Clock` (never a frame rate) and, while playing,
 * the clock itself: the playhead follows the frames it shows, so the trace never drifts
 * from the picture (a stalled video holds the playhead). A fragmented MP4 is fed by
 * `FragmentFeed` (only the fragments near the playhead cross the link); any other
 * video is read whole by the browser. *Crop*: the cropped frames from the feature cache. A video the browser cannot decode, or one without a clock,
 * falls back to *Crop* and says why on the *Frame* chip.
 */
export function Player({ model, setName, video, frame, playing, setPlaying, onDrive }: PlayerProps) {
  const stem = video.stem;
  const el = useRef<FrameVideo>(null);
  const [view, setView] = useState<View>(loadView);
  const [clock, setClock] = useState<Clock | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const [slow, setSlow] = useState(false);
  // How the video reaches the browser: undefined until the server said, null for a file read whole.
  const [pieces, setPieces] = useState<Fragments | null | undefined>(undefined);
  const feed = useRef<FragmentFeed | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    getFragments(setName, stem, ctrl.signal)
      .then((f) => setPieces(f && canFeed(f) ? f : null))
      .catch(() => !ctrl.signal.aborted && setPieces(null));
    return () => ctrl.abort();
  }, [setName, stem]);

  // A fragmented video: fed fragment by fragment (the clock's duration spans the timeline).
  useEffect(() => {
    const v = el.current;
    if (!v || !pieces || !clock) return;
    const f = new FragmentFeed(v, mediaUrl(setName, stem), pieces, clock.duration, (why) => setProblem(why));
    feed.current = f;
    return () => {
      feed.current = null;
      f.close();
    };
  }, [pieces, clock, setName, stem]);

  // A seek or a stall that lasts: say so on the frame (a slow link).
  useEffect(() => {
    const v = el.current;
    if (!v) return;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const wait = () => {
      timer ??= setTimeout(() => setSlow(true), SLOW_MS);
    };
    const go = () => {
      if (timer !== null) clearTimeout(timer);
      timer = null;
      setSlow(false);
    };
    const on: [string, () => void][] = [
      ["seeking", wait],
      ["waiting", wait],
      ["seeked", go],
      ["playing", go],
      ["canplay", go],
      ["emptied", go],
    ];
    for (const [name, fn] of on) v.addEventListener(name, fn);
    return () => {
      go();
      for (const [name, fn] of on) v.removeEventListener(name, fn);
    };
  }, [pieces]);

  useEffect(() => {
    const ctrl = new AbortController();
    getClock(setName, stem, ctrl.signal)
      .then((c) => {
        const why = clockProblem(c);
        if (why) setProblem(why);
        else setClock(c);
      })
      .catch((e) => {
        if (ctrl.signal.aborted) return;
        setProblem(e instanceof ApiError && e.status === 404 ? "This video has no frame times yet" : "Could not read the video's frame times");
      });
    return () => ctrl.abort();
  }, [setName, stem]);

  const frameOk = !problem && !!clock;
  const shown: View = problem ? "crop" : view;
  const driving = shown === "frame" && frameOk && ready;
  useEffect(() => {
    onDrive(driving);
  }, [driving, onDrive]);
  useEffect(() => () => onDrive(false), [onDrive]);

  // Paused: the frame follows the playhead, one seek at a time (the latest wins). A fed
  // video seeks at once: a seek waiting for a fragment the feed no longer fetches would
  // otherwise never end.
  useEffect(() => {
    const v = el.current;
    if (!v || !clock || !driving || playing) return;
    let want: number | null = null;
    const seek = () => {
      if (want === null) return;
      const s = want;
      want = null;
      if (Math.abs(v.currentTime - s) > 1e-4) v.currentTime = s;
    };
    const onSeeked = () => seek();
    const follow = () => {
      want = seekTime(clock, model.playhead);
      feed.current?.want(want);
      if (!v.seeking || feed.current) seek();
    };
    v.addEventListener("seeked", onSeeked);
    follow();
    const off = model.subscribe((c) => c === "playhead" && follow());
    return () => {
      off();
      v.removeEventListener("seeked", onSeeked);
    };
  }, [model, clock, driving, playing]);

  // Playing: the video is the clock. Each frame it shows moves the playhead to that
  // frame's trace time; a playhead moved by the user (a click, the seek bar) moves the video.
  useEffect(() => {
    const v = el.current;
    if (!v || !clock || !driving || !playing) return;
    let mine = false;
    let stopped = false;
    let vfc = 0;
    let raf = 0;
    const start = model.playhead >= model.duration - 0.01 ? 0 : model.playhead;
    v.currentTime = videoTime(clock, start);
    feed.current?.want(v.currentTime, PLAY_AHEAD);
    const tick = (mediaTime: number) => {
      // A frame shown before a seek (the user moved the playhead) must not move it back.
      if (stopped || v.seeking) return;
      feed.current?.want(mediaTime, PLAY_AHEAD);
      const t = traceTime(clock, mediaTime);
      mine = true;
      model.setPlayhead(t, true);
      mine = false;
      if (t >= model.duration) {
        v.pause();
        setPlaying(false);
      }
    };
    const loop = () => {
      if (stopped) return;
      if (v.requestVideoFrameCallback) {
        vfc = v.requestVideoFrameCallback((_now, meta) => {
          tick(meta.mediaTime);
          loop();
        });
      } else {
        raf = requestAnimationFrame(() => {
          if (!v.paused) tick(v.currentTime);
          loop();
        });
      }
    };
    const off = model.subscribe((c) => {
      if (c !== "playhead" || mine) return;
      v.currentTime = videoTime(clock, model.playhead);
      feed.current?.want(v.currentTime, PLAY_AHEAD);
    });
    const onEnded = () => setPlaying(false);
    v.addEventListener("ended", onEnded);
    loop();
    v.play().catch(() => !stopped && setPlaying(false));
    return () => {
      stopped = true;
      off();
      v.removeEventListener("ended", onEnded);
      if (vfc && v.cancelVideoFrameCallback) v.cancelVideoFrameCallback(vfc);
      if (raf) cancelAnimationFrame(raf);
      v.pause();
    };
  }, [model, clock, driving, playing, setPlaying]);

  const choose = (id: string) => {
    const next = id === "crop" ? "crop" : "frame";
    setView(next);
    try {
      localStorage.setItem(VIEW_KEY, next);
    } catch {
      // The choice then lasts until the page closes.
    }
  };

  const [fw, fh] = frame;
  const box = video.box;
  return (
    <div className="grid gap-2 p-2.5">
      <div className="relative overflow-hidden rounded-[4px] bg-stage" style={{ aspectRatio: `${fw} / ${fh}` }}>
        {!problem && (
          <video
            ref={el}
            src={pieces === null ? mediaUrl(setName, stem) : undefined}
            muted
            playsInline
            preload="metadata"
            disablePictureInPicture
            className={cn("absolute inset-0 h-full w-full object-fill", shown !== "frame" && "invisible")}
            onLoadedMetadata={(e) => {
              if (e.currentTarget.videoWidth > 0) setReady(true);
              else setProblem("The browser cannot show this video's frames");
            }}
            onError={() => setProblem("The browser cannot decode this video")}
          />
        )}
        {shown === "frame" && box && (
          <i
            className="pointer-events-none absolute border-[1.5px] border-accent"
            style={{
              left: `${(box[0] / fw) * 100}%`,
              top: `${(box[1] / fh) * 100}%`,
              width: `${(box[2] / fw) * 100}%`,
              height: `${(box[3] / fh) * 100}%`,
            }}
          />
        )}
        {shown === "frame" && slow && (
          <span className="mono pointer-events-none absolute bottom-1 left-1.5 text-[11px] text-dim">Loading…</span>
        )}
        {shown === "crop" && <CropView model={model} setName={setName} stem={stem} className="absolute inset-0" />}
      </div>
      <Chips
        label="Player"
        radio
        className="justify-self-start"
        onToggle={choose}
        chips={[
          { id: "frame", label: "Frame", on: shown === "frame", disabled: !!problem, tip: problem ? `${problem}: showing the crop` : "The video, with the crop" },
          { id: "crop", label: "Crop", on: shown === "crop", tip: "What the network saw" },
        ]}
      />
    </div>
  );
}
