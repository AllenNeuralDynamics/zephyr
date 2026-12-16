import { useEffect, useRef, useState } from "react";
import { ApiError, measurePreview } from "./api";
import type { PreviewVideo } from "./types";

export const DEFAULT_GLOB = "*.mp4";
/** Above this many videos, using them all is asked first (making a set or adding to one). */
export const ASK_ABOVE = 50;

type Found = { key: string; videos: PreviewVideo[] } | { key: string; error: string };

/**
 * What `/measure/preview` finds in a folder for the Files pattern. The pattern applies
 * after a 250 ms pause in typing; until then `pending` is true and the videos are the
 * old pattern's (so a count shown is never taken for the new one). A new folder starts
 * from the default pattern: the last one named another folder's files.
 */
export function usePreview(initialGlob = DEFAULT_GLOB) {
  const [folder, setFolder] = useState<string | null>(null);
  const [glob, setGlob] = useState(initialGlob);
  const [pattern, setPattern] = useState(initialGlob);
  const [found, setFound] = useState<Found | null>(null);
  const seq = useRef(0);
  const lastFolder = useRef<string | null>(null);

  useEffect(() => {
    const t = setTimeout(() => setPattern(glob.trim() || DEFAULT_GLOB), 250);
    return () => clearTimeout(t);
  }, [glob]);

  useEffect(() => {
    if (!folder) return;
    const n = ++seq.current;
    const key = `${folder}\n${pattern}`;
    measurePreview(folder, pattern)
      .then((p) => n === seq.current && setFound({ key, videos: p.videos }))
      .catch(
        (e) => n === seq.current && setFound({ key, error: e instanceof ApiError ? e.detail : "Could not read this folder" }),
      );
  }, [folder, pattern]);

  const showFolder = (path: string) => {
    if (lastFolder.current !== null && lastFolder.current !== path) {
      setGlob(DEFAULT_GLOB);
      setPattern(DEFAULT_GLOB);
    }
    lastFolder.current = path;
    setFolder(path);
  };

  const shown = `${folder}\n${pattern}`;
  const current = found && found.key === shown ? found : null;
  return {
    folder,
    showFolder,
    glob,
    setGlob,
    pattern,
    pending: (glob.trim() || DEFAULT_GLOB) !== pattern,
    videos: current && "videos" in current ? current.videos : null,
    error: current && "error" in current ? current.error : null,
  };
}

/** Whether a "frames per second" text is a usable rate. */
export function rateOk(text: string): boolean {
  const rate = Number(text);
  return text.trim() !== "" && Number.isFinite(rate) && rate > 0;
}
