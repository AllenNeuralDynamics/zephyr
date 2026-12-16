import { useEffect, useRef, useState } from "react";
import { ApiError, measurePreview } from "./api";
import type { PreviewVideo } from "./types";

export const DEFAULT_GLOB = "*.mp4";
/** Each video's timestamps file unless another pattern is given (zephyr's `Derive().timestamps`). */
export const DEFAULT_TIMESTAMPS = "{stem}.parquet";
/** Above this many videos, using them all is asked first (making a set or adding to one). */
export const ASK_ABOVE = 50;

type Found = { key: string; videos: PreviewVideo[] } | { key: string; error: string };

/**
 * What `/measure/preview` finds in a folder for the Files pattern (and the Timestamps
 * pattern, which says which videos have their file). A pattern applies after a 250 ms
 * pause in typing; until then `pending` is true and the videos are the old pattern's (so a
 * count shown is never taken for the new one). A new folder starts from the default Files
 * pattern: the last one named another folder's files, and a pattern still waiting to
 * apply is dropped.
 */
export function usePreview(initialGlob = DEFAULT_GLOB, initialTimes = DEFAULT_TIMESTAMPS) {
  const [folder, setFolder] = useState<string | null>(null);
  const [glob, setGlobState] = useState(initialGlob);
  const [pattern, setPattern] = useState(initialGlob);
  const [times, setTimes] = useState(initialTimes);
  const [timesPattern, setTimesPattern] = useState(initialTimes);
  const [found, setFound] = useState<Found | null>(null);
  const seq = useRef(0);
  const lastFolder = useRef<string | null>(null);
  // The Files text as last set, ahead of React's render and effects: a pause that ends
  // after a new folder reset the text (before the effect cleanup cancelled it) is dropped.
  const latestGlob = useRef(initialGlob);
  const setGlob = (text: string) => {
    latestGlob.current = text;
    setGlobState(text);
  };

  useEffect(() => {
    const t = setTimeout(() => {
      if (latestGlob.current === glob) setPattern(glob.trim() || DEFAULT_GLOB);
    }, 250);
    return () => clearTimeout(t);
  }, [glob]);

  useEffect(() => {
    const t = setTimeout(() => setTimesPattern(times.trim() || DEFAULT_TIMESTAMPS), 250);
    return () => clearTimeout(t);
  }, [times]);

  useEffect(() => {
    if (!folder) return;
    const n = ++seq.current;
    const key = `${folder}\n${pattern}\n${timesPattern}`;
    measurePreview(folder, pattern, timesPattern === DEFAULT_TIMESTAMPS ? undefined : timesPattern)
      .then((p) => n === seq.current && setFound({ key, videos: p.videos }))
      .catch(
        (e) => n === seq.current && setFound({ key, error: e instanceof ApiError ? e.detail : "Could not read this folder" }),
      );
  }, [folder, pattern, timesPattern]);

  const showFolder = (path: string) => {
    if (lastFolder.current !== null && lastFolder.current !== path) {
      setGlob(DEFAULT_GLOB);
      setPattern(DEFAULT_GLOB);
    }
    lastFolder.current = path;
    setFolder(path);
  };

  const shown = `${folder}\n${pattern}\n${timesPattern}`;
  const current = found && found.key === shown ? found : null;
  return {
    folder,
    showFolder,
    glob,
    setGlob,
    pattern,
    times,
    setTimes,
    timesPattern,
    pending: (glob.trim() || DEFAULT_GLOB) !== pattern || (times.trim() || DEFAULT_TIMESTAMPS) !== timesPattern,
    videos: current && "videos" in current ? current.videos : null,
    error: current && "error" in current ? current.error : null,
  };
}

/** Whether a "frames per second" text is a usable rate. */
export function rateOk(text: string): boolean {
  const rate = Number(text);
  return text.trim() !== "" && Number.isFinite(rate) && rate > 0;
}
