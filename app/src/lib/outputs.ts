// The set's output folder as "See output folder" lists it.
import type { OutputFile } from "./types";

/** The predictions, then every other file, each in the server's order. */
export function splitOutputs(files: readonly OutputFile[]): { predictions: OutputFile[]; others: OutputFile[] } {
  return {
    predictions: files.filter((f) => f.kind === "prediction"),
    others: files.filter((f) => f.kind !== "prediction"),
  };
}

/** "2026-12-16 14:05" on this computer's clock; "" for a time not understood. */
export function formatStamp(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
