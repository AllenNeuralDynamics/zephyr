import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { rateOk, SCALE_MAX, SCALE_MIN, scaleOk } from "@/components/VideoSettings";
import { ApiError } from "@/lib/api";
import { setTrainVideoSettings } from "@/lib/api/lists";
import { selectedIn, useSelection } from "@/lib/selection";
import type { BoxSet, TrainVideoRow } from "@/lib/types";
import { useApp } from "@/store";
import { selectionKey } from "@/stores/lists";
import { sizeText } from "./naming";

/** The keys a change on *row* applies to: the Videos step's selection when it holds *row* and more. */
export function trainTargets(set: BoxSet, row: TrainVideoRow): string[] {
  const chosen = selectedIn(
    useSelection.getState(),
    selectionKey(set.name),
    set.videos.map((v) => v.key),
  );
  return chosen.length > 1 && chosen.includes(row.key) ? chosen : [row.key];
}

/**
 * What a recording has of its own, in Snout's side panel (as Measure's, but settable
 * here): input scale (of the part on screen) and frame rate, for the video on screen
 * or the selected ones.
 */
export function TrainVideoSettings({
  set,
  row,
  part,
  onChanged,
}: {
  set: BoxSet;
  row: TrainVideoRow;
  part: number;
  onChanged: (next: BoxSet) => void;
}) {
  const shown = row.parts[part] ?? row.parts[0];
  const scaleNow = shown ? Math.round((shown.frame[0] / set.frame[0]) * 1000) / 1000 : row.input_scale;
  const [scale, setScale] = useState(String(scaleNow));
  const [rate, setRate] = useState(row.frame_rate === null ? "" : String(row.frame_rate));
  const [busy, setBusy] = useState(false);
  // What was set last, said here: the status bar's notice is for problems.
  const [saved, setSaved] = useState<string | null>(null);
  useEffect(() => {
    setSaved(null);
    setScale(String(scaleNow));
    setRate(row.frame_rate === null ? "" : String(row.frame_rate));
  }, [row.key, part, scaleNow, row.frame_rate]);

  const keys = trainTargets(set, row);
  const many = keys.length > 1;

  const apply = async (body: { input_scale?: number; frame_rate?: number | null }, what: string) => {
    setBusy(true);
    try {
      onChanged(await setTrainVideoSettings(set.name, { keys, part, ...body }));
      useApp.getState().setNotice(null);
      setSaved(`${what} set${many ? ` for ${keys.length} videos` : ""}`);
    } catch (e) {
      setSaved(null);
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
          {many ? (
            `For the ${keys.length} selected videos`
          ) : (
            <span title={shown?.video ?? row.video}>{row.parts.length > 1 ? `${shown?.stem} (part ${part + 1})` : row.stem}</span>
          )}
        </span>
      </div>

      <form
        className="grid gap-1"
        onSubmit={(e) => {
          e.preventDefault();
          if (scaleOk(scale)) void apply({ input_scale: Number(scale) }, `Input scale ${Number(scale)}`);
        }}
      >
        <label htmlFor="train-video-scale" className={label}>
          Input scale
        </label>
        <div className="flex gap-2">
          <Input
            id="train-video-scale"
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
          {scaleOk(scale) ? "The video on this many times the list's frame: 2 crops half as much of it." : `Between ${SCALE_MIN} and ${SCALE_MAX}`}
        </span>
      </form>

      <form
        className="grid gap-1"
        onSubmit={(e) => {
          e.preventDefault();
          if (rateOk(rate)) void apply({ frame_rate: Number(rate) }, `Frame rate ${Number(rate)}`);
        }}
      >
        <label htmlFor="train-video-rate" className={label}>
          Frame rate
        </label>
        <div className="flex gap-2">
          <Input
            id="train-video-rate"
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

      {saved && (
        <span role="status" className="text-[11.5px] text-dim">
          {saved}
        </span>
      )}

      <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[11.5px]">
        <dt className="text-dim">Crop</dt>
        <dd className="mono m-0">{sizeText([set.box_size, set.box_size])}</dd>
        <dt className="text-dim">Frame</dt>
        <dd className="mono m-0">{sizeText(set.frame)}</dd>
        {shown && (shown.frame[0] !== set.frame[0] || shown.frame[1] !== set.frame[1]) && (
          <>
            <dt className="text-dim">This video</dt>
            <dd className="mono m-0">{sizeText(shown.frame)}</dd>
          </>
        )}
        <dt className="text-dim">Native</dt>
        <dd className="mono m-0">{sizeText(set.native)}</dd>
        <dt className="text-dim">Session</dt>
        <dd className="mono m-0 truncate" title={row.group}>
          {row.group}
        </dd>
      </dl>
    </div>
  );
}
