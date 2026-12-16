import { useEffect, useRef, useState } from "react";
import { ApiError } from "@/lib/api";
import { type Naming, previewList } from "@/lib/api/lists";
import type { TrainPreview } from "@/lib/types";
import { DEFAULT_GLOB } from "@/lib/usePreview";

export type NamingText = { pattern: string; timestamps: string; thermistor: string };
export const NO_NAMING: NamingText = { pattern: "", timestamps: "", thermistor: "" };

/** The naming fields filled in (empty ones are the server's defaults). */
export function namingBody(n: NamingText): Naming {
  const out: Naming = {};
  for (const k of ["pattern", "timestamps", "thermistor"] as const) if (n[k].trim()) out[k] = n[k].trim();
  return out;
}

type Found = { key: string; preview: TrainPreview } | { key: string; error: string; reason?: string };

/**
 * What `/train/preview` finds in a folder for the Files pattern and the naming (each
 * video's session, timestamps and breathing file). Typing applies after a 250 ms pause;
 * until then `pending` is true and the old result is not shown as the new one's. A new
 * folder starts from the default Files pattern.
 */
export function useTrainPreview(initial: NamingText = NO_NAMING) {
  const [folder, setFolder] = useState<string | null>(null);
  const [glob, setGlobText] = useState(DEFAULT_GLOB);
  const [naming, setNaming] = useState<NamingText>(initial);
  const [applied, setApplied] = useState({ glob: DEFAULT_GLOB, naming: initial });
  const [found, setFound] = useState<Found | null>(null);
  const seq = useRef(0);
  const lastFolder = useRef<string | null>(null);

  useEffect(() => {
    const t = setTimeout(() => setApplied({ glob: glob.trim() || DEFAULT_GLOB, naming }), 250);
    return () => clearTimeout(t);
  }, [glob, naming]);

  const keyOf = (f: string | null, a: typeof applied) => JSON.stringify([f, a.glob, namingBody(a.naming)]);

  useEffect(() => {
    if (!folder) return;
    const n = ++seq.current;
    const key = keyOf(folder, applied);
    previewList({ folder, ...(applied.glob !== DEFAULT_GLOB ? { glob: applied.glob } : {}), ...namingBody(applied.naming) })
      .then((preview) => n === seq.current && setFound({ key, preview }))
      .catch(
        (e) =>
          n === seq.current &&
          setFound({ key, error: e instanceof ApiError ? e.detail : "Could not read this folder", reason: e instanceof ApiError ? e.reason : undefined }),
      );
  }, [folder, applied]);

  const showFolder = (path: string) => {
    if (lastFolder.current !== null && lastFolder.current !== path) {
      setGlobText(DEFAULT_GLOB);
      setApplied((a) => ({ ...a, glob: DEFAULT_GLOB }));
    }
    lastFolder.current = path;
    setFolder(path);
  };

  const pending = (glob.trim() || DEFAULT_GLOB) !== applied.glob || JSON.stringify(namingBody(naming)) !== JSON.stringify(namingBody(applied.naming));
  const current = found && found.key === keyOf(folder, applied) ? found : null;
  return {
    folder,
    showFolder,
    glob,
    setGlob: setGlobText,
    /** The Files pattern applied (what a request names). */
    pattern: applied.glob,
    naming,
    setNaming,
    pending,
    preview: current && "preview" in current ? current.preview : null,
    error: current && "error" in current ? current.error : null,
    badNaming: !!current && "reason" in current && current.reason === "bad_naming",
  };
}
