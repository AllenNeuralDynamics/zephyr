// A Train list's crops on the client: where a click puts one (as `BoxState.place` does on
// the server), shown at once while the request is on its way.
import type { BoxSet, TrainVideoRow } from "@/lib/types";

export type Box = [number, number, number, number];

/** A crop of *size* centred at (cx, cy), kept inside *frame* (`annotate.centre_box`). */
export function centreBox(cx: number, cy: number, size: number, [w, h]: readonly [number, number]): Box {
  const x = Math.round(Math.min(Math.max(cx - size / 2, 0), Math.max(0, w - size)));
  const y = Math.round(Math.min(Math.max(cy - size / 2, 0), Math.max(0, h - size)));
  return [x, y, size, size];
}

/** The part on screen of a recording: its frame and its crop (its own, or the recording's). */
export function partOf(set: BoxSet, row: TrainVideoRow, part: number) {
  const p = row.parts[part] ?? row.parts[0];
  return { frame: (p?.frame ?? row.frame ?? set.frame) as [number, number], box: (p?.box ?? null) as Box | null, own: !!p?.own, stem: p?.stem ?? row.stem };
}

/** *row* with a crop placed by hand on *part* (its own crop moves when it has one). */
export function placed(set: BoxSet, row: TrainVideoRow, part: number, cx: number, cy: number): TrainVideoRow {
  const { frame, own } = partOf(set, row, part);
  const box = centreBox(cx, cy, set.box_size, frame);
  const parts = row.parts.map((p, i) => (i === part ? { ...p, box } : own || p.own ? p : { ...p, box }));
  return { ...row, placed: true, by: "user", score: null, excluded: false, box: own ? row.box : box, parts };
}

export function withRow(set: BoxSet, row: TrainVideoRow): BoxSet {
  return { ...set, videos: set.videos.map((v) => (v.key === row.key ? row : v)) };
}
