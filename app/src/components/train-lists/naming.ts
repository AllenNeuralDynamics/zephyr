// How a Train list's files are named (`[derive]`), its name, and its sizes in words.
import type { Naming } from "@/lib/api/lists";
import { uniqueSetName } from "@/lib/format";

/** zephyr's `Derive()` defaults, shown as placeholders (the server's when a field is left empty). */
export const DERIVE_DEFAULTS = {
  pattern: String.raw`video_.+_(?P<group>\d+)_part_(?P<part>\d+)$`,
  timestamps: "{stem}.parquet",
  thermistor: "thermistor_{group}_part_{part}.parquet",
} as const;

/** A list name the server takes, from a folder's name, apart from the project's lists. */
export function listNameFor(folderName: string, taken: readonly string[]): string {
  return uniqueSetName(folderName, taken).replace(/[._-]+$/, "") || "clips";
}

/** The server's rule for a list's name (`app/lists.py`'s `NAME`). */
export function isListName(name: string): boolean {
  return /^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?$/.test(name);
}

function unquote(raw: string): string | null {
  const s = raw.trim();
  if (s.startsWith("'''") || s.startsWith('"""')) return null;
  if (s.startsWith("'")) {
    const end = s.indexOf("'", 1);
    return end > 0 ? s.slice(1, end) : null;
  }
  if (!s.startsWith('"')) return null;
  let out = "";
  for (let i = 1; i < s.length; i++) {
    const c = s[i]!;
    if (c === '"') return out;
    if (c !== "\\") {
      out += c;
      continue;
    }
    const n = s[++i];
    if (n === "u" || n === "U") {
      const len = n === "u" ? 4 : 8;
      out += String.fromCodePoint(parseInt(s.slice(i + 1, i + 1 + len), 16));
      i += len;
    } else out += ({ n: "\n", t: "\t", r: "\r", b: "\b", f: "\f" } as Record<string, string>)[n ?? ""] ?? n ?? "";
  }
  return null;
}

/**
 * The `[derive]` of a list's text: its one-line string keys (the rest, and a list
 * without the table, give the defaults). Only to preview videos to add; the server
 * names them with the list's own.
 */
export function deriveOf(text: string): Naming {
  const out: Naming = {};
  let inDerive = false;
  for (const line of text.split(/\r?\n/)) {
    const header = /^\s*\[\s*([^\]]+?)\s*\]\s*(#.*)?$/.exec(line);
    if (header || /^\s*\[\[/.test(line)) {
      inDerive = !!header && header[1] === "derive";
      continue;
    }
    if (!inDerive) continue;
    const kv = /^\s*(pattern|timestamps|thermistor)\s*=\s*(.+)$/.exec(line);
    if (!kv) continue;
    const value = unquote(kv[2]!);
    if (value !== null) out[kv[1] as keyof Naming] = value;
  }
  return out;
}

export const sizeText = ([w, h]: readonly [number, number]) => `${w} × ${h}`;
