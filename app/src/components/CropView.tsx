import { useEffect, useRef, useState } from "react";
import { cropUrl } from "@/lib/api";
import { formatHz } from "@/lib/format";
import { rateAt, type TraceModel } from "@/lib/trace";
import { cn } from "@/lib/utils";

/** Crop times are rounded to this (seconds); the server answers with the nearest cached frame. */
const STEP = 1 / 30;

/**
 * The cropped frame at the playhead (from the feature cache) and the breathing rate
 * there. One image request at a time: while one loads, newer playhead positions wait
 * and only the latest is asked for. Without a cached frame (`404`) only the rate shows.
 */
export function CropView({ model, setName, stem }: { model: TraceModel; setName: string; stem: string }) {
  const img = useRef<HTMLImageElement>(null);
  const rate = useRef<HTMLSpanElement>(null);
  const [missing, setMissing] = useState(false);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    let gone = false;
    let loading = false;
    let wanted = Number.NaN;
    let have = Number.NaN;
    let lastRate = "";
    const loader = new Image();
    const pump = () => {
      if (loading || gone) return;
      const t = Math.round(model.playhead / STEP) * STEP;
      if (t === have) return;
      loading = true;
      wanted = t;
      loader.src = cropUrl(setName, stem, +t.toFixed(3));
    };
    loader.onload = () => {
      loading = false;
      have = wanted;
      if (img.current) img.current.src = loader.src;
      setShown(true);
      pump();
    };
    loader.onerror = () => {
      loading = false;
      gone = true;
      setMissing(true);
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
      loader.onload = loader.onerror = null;
      loader.src = "";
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
