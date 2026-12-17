import { type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { errorText, setVideoSettings } from "@/lib/api";
import { sizeText } from "@/lib/format";
import { selectedIn, useSelection } from "@/lib/selection";
import type { MeasureSet, VideoRow } from "@/lib/types";
import { rateOk } from "@/lib/usePreview";
import { useApp } from "@/store";

export const SCALE_MIN = 0.05;
export const SCALE_MAX = 16;

/** The keys a change on *row* applies to: the Videos step's selection when it holds *row* and more. */
export function settingsTargets(selectionKey: string, keys: string[], row: string): string[] {
  const chosen = selectedIn(useSelection.getState(), selectionKey, keys);
  return chosen.length > 1 && chosen.includes(row) ? chosen : [row];
}

export function scaleOk(text: string): boolean {
  const n = Number(text);
  return text.trim() !== "" && Number.isFinite(n) && n >= SCALE_MIN && n <= SCALE_MAX;
}

export type SettingsChange = { input_scale?: number; frame_rate?: number | null };

/**
 * The "Video settings" panel both paths' Snout step show: its heading, then the input
 * scale and frame rate, each set on its own (`onApply`), then *children*. The texts
 * start from *scale* and *frameRate*, again when either or *resetKey* changes.
 */
export function SettingsForms({
  id,
  subtitle,
  scale: scaleNow,
  scaleHint,
  frameRate,
  timestamps,
  resetKey,
  busy,
  onApply,
  children,
}: {
  /** The inputs' id prefix. */
  id: string;
  subtitle: ReactNode;
  scale: number;
  scaleHint: string;
  frameRate: number | null;
  timestamps: boolean | null;
  resetKey: string;
  busy: boolean;
  onApply: (body: SettingsChange, what: string) => void;
  children?: ReactNode;
}) {
  const [scale, setScale] = useState(String(scaleNow));
  const [rate, setRate] = useState(frameRate === null ? "" : String(frameRate));
  useEffect(() => {
    setScale(String(scaleNow));
    setRate(frameRate === null ? "" : String(frameRate));
  }, [resetKey, scaleNow, frameRate]);

  const label = "text-[11.5px] text-dim";
  return (
    <div className="grid gap-4">
      <div className="grid gap-0.5">
        <h3 className="m-0 text-[12.5px] font-semibold">Video settings</h3>
        <span className="text-[11.5px] text-dim">{subtitle}</span>
      </div>

      <form
        className="grid gap-1"
        onSubmit={(e) => {
          e.preventDefault();
          if (scaleOk(scale)) onApply({ input_scale: Number(scale) }, `Input scale ${Number(scale)}`);
        }}
      >
        <label htmlFor={`${id}-scale`} className={label}>
          Input scale
        </label>
        <div className="flex gap-2">
          <Input
            id={`${id}-scale`}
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
        <span className="text-[11.5px] text-faint">{scaleOk(scale) ? scaleHint : `Between ${SCALE_MIN} and ${SCALE_MAX}`}</span>
      </form>

      <form
        className="grid gap-1"
        onSubmit={(e) => {
          e.preventDefault();
          if (rateOk(rate)) onApply({ frame_rate: Number(rate) }, `Frame rate ${Number(rate)}`);
        }}
      >
        <label htmlFor={`${id}-rate`} className={label}>
          Frame rate
        </label>
        <div className="flex gap-2">
          <Input
            id={`${id}-rate`}
            inputMode="decimal"
            placeholder={timestamps ? "timestamps" : "fps"}
            value={rate}
            onChange={(e) => setRate(e.target.value)}
            className="w-20"
          />
          <Button type="submit" disabled={busy || !rateOk(rate)}>
            Set
          </Button>
          {frameRate !== null && (
            <Button type="button" variant="ghost" disabled={busy} onClick={() => onApply({ frame_rate: null }, "Timestamps")}>
              Use timestamps
            </Button>
          )}
        </div>
        <span className="text-[11.5px] text-faint">
          {frameRate !== null
            ? "Frame times are taken as evenly spaced."
            : timestamps === false
              ? "This video's timestamps are missing."
              : "Frame times come from the timestamps file."}
        </span>
      </form>

      {children}
    </div>
  );
}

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
  const [busy, setBusy] = useState(false);
  const keys = settingsTargets(
    set.name,
    set.videos.map((v) => v.key),
    row.key,
  );

  const apply = async (body: SettingsChange, what: string) => {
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
      useApp.getState().setNotice(errorText(e, "Could not save the setting"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <SettingsForms
      id="video"
      subtitle={keys.length > 1 ? `For the ${keys.length} selected videos` : <span title={row.video}>{row.stem}</span>}
      scale={row.input_scale}
      scaleHint="Above 1 the video is enlarged first, so the crop covers less of it."
      frameRate={row.frame_rate}
      timestamps={row.timestamps}
      resetKey={row.key}
      busy={busy}
      onApply={(body, what) => void apply(body, what)}
    >
      <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[11.5px]">
        <dt className="text-dim">Crop</dt>
        <dd className="mono m-0">{sizeText([set.box_size, set.box_size])}</dd>
        <dt className="text-dim">Frame</dt>
        <dd className="mono m-0">{sizeText(set.frame)}</dd>
        {row.frame && (
          <>
            <dt className="text-dim">This video</dt>
            <dd className="mono m-0">{sizeText(row.frame)}</dd>
          </>
        )}
      </dl>
      <span className="-mt-2 text-[11.5px] text-faint">The network fixes the crop and the frame.</span>
    </SettingsForms>
  );
}
