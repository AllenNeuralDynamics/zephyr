import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ApiError, setVideoSettings } from "@/lib/api";
import { selectedIn, useSelection } from "@/lib/selection";
import type { MeasureSet, VideoRow } from "@/lib/types";
import { useApp } from "@/store";

export const SCALE_MIN = 0.05;
export const SCALE_MAX = 16;

/** The keys a change on *row* applies to: the Videos step's selection when it holds *row* and more. */
export function settingsTargets(set: MeasureSet, row: VideoRow): string[] {
  const chosen = selectedIn(
    useSelection.getState(),
    set.name,
    set.videos.map((v) => v.key),
  );
  return chosen.length > 1 && chosen.includes(row.key) ? chosen : [row.key];
}

export function scaleOk(text: string): boolean {
  const n = Number(text);
  return text.trim() !== "" && Number.isFinite(n) && n >= SCALE_MIN && n <= SCALE_MAX;
}

export function rateOk(text: string): boolean {
  const n = Number(text);
  return text.trim() !== "" && Number.isFinite(n) && n > 0;
}

const size = ([w, h]: readonly [number, number]) => `${w} × ${h}`;

/**
 * What a video has of its own, in the Snout step's side panel: input scale and frame rate,
 * set for the current video or the selected ones. The crop and the frame are shown, not
 * set: the network fixes them.
 */
export function VideoSettings({
  set,
  row,
  onChanged,
}: {
  set: MeasureSet;
  row: VideoRow;
  onChanged: (next: MeasureSet) => void;
}) {
  const [scale, setScale] = useState(String(row.input_scale));
  const [rate, setRate] = useState(row.frame_rate === null ? "" : String(row.frame_rate));
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setScale(String(row.input_scale));
    setRate(row.frame_rate === null ? "" : String(row.frame_rate));
  }, [row.key, row.input_scale, row.frame_rate]);

  const keys = settingsTargets(set, row);
  const many = keys.length > 1;

  const apply = async (body: { input_scale?: number; frame_rate?: number | null }, what: string) => {
    setBusy(true);
    try {
      const next = await setVideoSettings(set.name, { keys, ...body });
      onChanged(next);
      const predicted = next.videos.filter((v) => keys.includes(v.key) && v.predicted).length;
      useApp
        .getState()
        .setNotice(
          predicted
            ? `${what} set; ${predicted === 1 ? "its prediction was" : `${predicted} predictions were`} made before: predict again to use it`
            : `${what} set`,
        );
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not save the setting");
    } finally {
      setBusy(false);
    }
  };

  const label = "text-[11.5px] text-dim";
  return (
    <div className="grid gap-4">
      <div className="grid gap-0.5">
        <h3 className="m-0 text-[12.5px] font-semibold">Video settings</h3>
        <span className="text-[11.5px] text-dim">
          {many ? `For the ${keys.length} selected videos` : <span title={row.video}>{row.stem}</span>}
        </span>
      </div>

      <form
        className="grid gap-1"
        onSubmit={(e) => {
          e.preventDefault();
          if (scaleOk(scale)) void apply({ input_scale: Number(scale) }, `Input scale ${Number(scale)}`);
        }}
      >
        <label htmlFor="video-scale" className={label}>
          Input scale
        </label>
        <div className="flex gap-2">
          <Input
            id="video-scale"
            inputMode="decimal"
            value={scale}
            onChange={(e) => setScale(e.target.value)}
            aria-invalid={!scaleOk(scale)}
            className="w-20"
          />
          <Button type="submit" disabled={busy || !scaleOk(scale)}>
            Set
          </Button>
        </div>
        <span className="text-[11.5px] text-faint">
          {scaleOk(scale) ? "Above 1 the video is enlarged first, so the crop covers less of it." : `Between ${SCALE_MIN} and ${SCALE_MAX}`}
        </span>
      </form>

      <form
        className="grid gap-1"
        onSubmit={(e) => {
          e.preventDefault();
          if (rateOk(rate)) void apply({ frame_rate: Number(rate) }, `Frame rate ${Number(rate)}`);
        }}
      >
        <label htmlFor="video-rate" className={label}>
          Frame rate
        </label>
        <div className="flex gap-2">
          <Input
            id="video-rate"
            inputMode="decimal"
            placeholder={row.timestamps ? "timestamps" : "fps"}
            value={rate}
            onChange={(e) => setRate(e.target.value)}
            className="w-20"
          />
          <Button type="submit" disabled={busy || !rateOk(rate)}>
            Set
          </Button>
          {row.frame_rate !== null && (
            <Button type="button" variant="ghost" disabled={busy} onClick={() => void apply({ frame_rate: null }, "Timestamps")}>
              Use timestamps
            </Button>
          )}
        </div>
        <span className="text-[11.5px] text-faint">
          {row.frame_rate !== null
            ? "Frame times are taken as evenly spaced."
            : row.timestamps === false
              ? "This video's timestamps are missing."
              : "Frame times come from the timestamps file."}
        </span>
      </form>

      <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[11.5px]">
        <dt className="text-dim">Crop</dt>
        <dd className="mono m-0">{size([set.box_size, set.box_size])}</dd>
        <dt className="text-dim">Frame</dt>
        <dd className="mono m-0">{size(set.frame)}</dd>
        {row.frame && (
          <>
            <dt className="text-dim">This video</dt>
            <dd className="mono m-0">{size(row.frame)}</dd>
          </>
        )}
      </dl>
      <span className="-mt-2 text-[11.5px] text-faint">The network fixes the crop and the frame.</span>
    </div>
  );
}
