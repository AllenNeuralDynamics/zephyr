import { useEffect, useRef, useState } from "react";
import { cropUrl } from "@/lib/api";
import { CropQueue } from "@/lib/crops";
import type { TraceModel } from "@/lib/trace";
import { cn } from "@/lib/utils";

/**
 * The cropped frame at the playhead (from the feature cache), filling its box.
 * `CropQueue` says which frames to ask for: the latest only while the playhead jumps,
 * several ahead of it while playing. Without a cached frame (`404`) it says so.
 */
export function CropView({
  model,
  setName,
  stem,
  className,
}: {
  model: TraceModel;
  setName: string;
  stem: string;
  className?: string;
}) {
  const img = useRef<HTMLImageElement>(null);
  const [missing, setMissing] = useState(false);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    let gone = false;
    const queue = new CropQueue(model.duration);
    const loaders = new Set<HTMLImageElement>();
    const pump = () => {
      if (gone) return;
      const t = queue.next(model.playhead, performance.now());
      if (t === null) return;
      const loader = new Image();
      loaders.add(loader);
      loader.onload = () => {
        loaders.delete(loader);
        if (gone) return;
        if (queue.loaded(t, model.playhead, performance.now()) && img.current) {
          img.current.src = loader.src;
          setShown(true);
        }
        pump();
      };
      loader.onerror = () => {
        loaders.delete(loader);
        queue.failed(t);
        gone = true;
        setMissing(true);
      };
      loader.src = cropUrl(setName, stem, t);
    };
    pump();
    const off = model.subscribe((c) => c === "playhead" && pump());
    return () => {
      gone = true;
      off();
      for (const loader of loaders) {
        loader.onload = loader.onerror = null;
        loader.src = "";
      }
    };
  }, [model, setName, stem]);

  return (
    <div className={cn("relative grid place-items-center overflow-hidden bg-stage", className)}>
      {missing ? (
        <span className="px-3 text-center text-[11.5px] text-faint">Frames were not kept for this video</span>
      ) : (
        <img
          ref={img}
          alt={`${stem} at the playhead`}
          draggable={false}
          className={cn("absolute inset-0 h-full w-full object-contain", !shown && "invisible")}
        />
      )}
    </div>
  );
}
