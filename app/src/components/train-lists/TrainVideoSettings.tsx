import { useEffect, useState } from "react";
import { type SettingsChange, SettingsForms, settingsTargets } from "@/components/VideoSettings";
import { errorText } from "@/lib/api";
import { setTrainVideoSettings } from "@/lib/api/lists";
import { sizeText } from "@/lib/format";
import type { BoxSet, TrainVideoRow } from "@/lib/types";
import { useApp } from "@/store";
import { selectionKey } from "@/stores/lists";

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
  const [busy, setBusy] = useState(false);
  // What was set last, said here: the status bar's notice is for problems.
  const [saved, setSaved] = useState<string | null>(null);
  useEffect(() => {
    setSaved(null);
  }, [row.key, part, scaleNow, row.frame_rate]);

  const keys = settingsTargets(
    selectionKey(set.name),
    set.videos.map((v) => v.key),
    row.key,
  );
  const many = keys.length > 1;

  const apply = async (body: SettingsChange, what: string) => {
    setBusy(true);
    try {
      onChanged(await setTrainVideoSettings(set.name, { keys, part, ...body }));
      useApp.getState().setNotice(null);
      setSaved(`${what} set${many ? ` for ${keys.length} videos` : ""}`);
    } catch (e) {
      setSaved(null);
      useApp.getState().setNotice(errorText(e, "Could not save the setting"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <SettingsForms
      id="train-video"
      subtitle={
        many ? (
          `For the ${keys.length} selected videos`
        ) : (
          <span title={shown?.video ?? row.video}>{row.parts.length > 1 ? `${shown?.stem} (part ${part + 1})` : row.stem}</span>
        )
      }
      scale={scaleNow}
      scaleHint="The video on this many times the list's frame: 2 crops half as much of it."
      frameRate={row.frame_rate}
      timestamps={row.timestamps}
      resetKey={`${row.key}\n${part}`}
      busy={busy}
      onApply={(body, what) => void apply(body, what)}
    >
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
    </SettingsForms>
  );
}
