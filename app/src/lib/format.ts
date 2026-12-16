// Short value texts for the Measure screens. Numbers are shown in IBM Plex Mono.

/** "1:12", "1:02:03"; seconds are floored. Negative or non-finite values read "0:00". */
export function formatTime(seconds: number): string {
  const s = Number.isFinite(seconds) && seconds > 0 ? Math.floor(seconds) : 0;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

/**
 * A time-axis tick: "1:12" when ticks are a second or more apart, else with as many
 * decimals as the spacing needs ("1:12.25").
 */
export function formatTick(seconds: number, step: number): string {
  if (step >= 1 || !Number.isFinite(step) || step <= 0) return formatTime(Math.round(seconds));
  const decimals = Math.min(3, Math.max(1, Math.ceil(-Math.log10(step) - 1e-9)));
  const whole = Math.floor(seconds + 1e-9);
  const frac = (seconds - whole).toFixed(decimals).slice(1); // ".25"
  return `${formatTime(whole)}${frac.startsWith(".") ? frac : ""}`;
}

/** A value with about three significant digits: 0.96, 0.142, 12.3, 1,234. */
export function formatValue(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 100) return formatCount(v);
  if (a >= 10) return v.toFixed(1);
  if (a >= 0.1) return v.toFixed(2);
  return v.toPrecision(2);
}

/** "5.2 Hz", or "– Hz" when unknown. */
export function formatHz(rate: number | null): string {
  return rate === null || !Number.isFinite(rate) ? "– Hz" : `${rate.toFixed(1)} Hz`;
}

/** 3312 → "3,312" */
export function formatCount(n: number): string {
  return Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "–";
}

/**
 * A name split for cutting in the middle: the head (ellipsised by CSS when too long)
 * and the last `keep` characters without the extension, plus the extension, always
 * shown. "806527_..._span1_FaceCamera.mp4" keeps "span1_FaceCamera.mp4".
 */
export function splitTail(name: string, keep = 16): [string, string] {
  const dot = name.lastIndexOf(".");
  const ext = dot > 0 ? name.length - dot : 0;
  const cut = Math.max(0, name.length - ext - keep);
  return [name.slice(0, cut), name.slice(cut)];
}

/**
 * How much of each name's end `Name` keeps so that names of one list stay told apart:
 * from the first character where they differ (real names often share a long start,
 * a subject and a date, and a long end, a camera). At least `min`; one name: `min`.
 */
export function distinctKeep(names: readonly string[], min = 14): number {
  if (names.length < 2) return min;
  let prefix = names[0]!.length;
  for (const n of names) {
    let i = 0;
    while (i < prefix && i < n.length && n[i] === names[0]![i]) i++;
    prefix = i;
  }
  // Keep the character before the first difference too, for context.
  const longest = Math.max(...names.map((n) => n.length));
  return Math.max(min, longest - Math.max(0, prefix - 1));
}

const keeps = new WeakMap<readonly object[], Map<string, number>>();

/** `distinctKeep` of one field of a list's rows, worked out once per list (rows come as one array per answer). */
export function keepFor<T extends object, K extends keyof T & string>(rows: readonly T[], field: K): number {
  let byField = keeps.get(rows);
  if (!byField) keeps.set(rows, (byField = new Map()));
  let k = byField.get(field);
  if (k === undefined) byField.set(field, (k = distinctKeep(rows.map((r) => String(r[field])))));
  return k;
}

/** 0.9 → "90%" */
export function formatPercent(p: number): string {
  return `${Math.round(p * 100)}%`;
}

const SET_NAME = /^[A-Za-z0-9._-]{1,64}$/;

/** True when the server accepts this as a set name. */
export function isSetName(name: string): boolean {
  return SET_NAME.test(name) && name !== "." && name !== "..";
}

/**
 * A set name from a folder's name: characters the server refuses become "-", and a
 * suffix ("-2", "-3"…) keeps it apart from the names already taken.
 */
export function uniqueSetName(base: string, taken: readonly string[]): string {
  let clean = base
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/^[-.]+|-+$/g, "")
    .slice(0, 60);
  if (!clean) clean = "videos";
  const used = new Set(taken);
  if (!used.has(clean)) return clean;
  for (let i = 2; ; i++) {
    const name = `${clean}-${i}`;
    if (!used.has(name)) return name;
  }
}
