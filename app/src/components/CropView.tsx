import { useEffect, useRef, useState } from "react";
import { cropUrl } from "@/lib/api";
import { CropQueue } from "@/lib/crops";
import { formatHz } from "@/lib/format";
import { rateAt, type TraceModel } from "@/lib/trace";
import { cn } from "@/lib/utils";

/**
 * The cropped frame at the playhead (from the feature cache) and the breathing rate
 * there. `CropQueue` says which frames to ask for: the latest only while the playhead
 * jumps, several ahead of it while playing. Without a cached frame (`404`) only the
 * rate shows.
 */
export function CropView({ model, setName, stem }: { model: TraceModel; setName: string; stem: string }) {
  const img = useRef<HTMLImageElement>(null);
  const rate = useRef<HTMLSpanElement>(null);
  const [missing, setMissing] = useState(false);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    let gone = false;
    let lastRate = "";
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
    const update = () => {
      const text = formatHz(rateAt(model.inhales, model.playhead));
      if (text !== lastRate && rate.current) rate.current.textContent = lastRate = text;
      pump();
    };
    update();
    const off = model.subscribe((c) => c === "playhead" && update());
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
    <div
      className={cn(
        "chrome grid content-center justify-items-center gap-2 border-r border-line p-2.5",
        missing ? "w-[88px]" : "w-[150px]",
      )}
    >
      {!missing && (
        <img
          ref={img}
          alt={`${stem} at the playhead`}
          draggable={false}
          className={cn("block h-[118px] w-[118px] rounded-[4px] bg-raise object-cover", !shown && "invisible")}
        />
      )}
      <span ref={rate} className="mono text-dim" title="Breathing rate around the playhead" />
    </div>
  );
}
