// Short texts for when something happened, and where a project lives.

const DAY = 86_400_000;

/** Whole calendar days from *then* to *now*, on this computer's clock. */
function daysBetween(then: Date, now: Date): number {
  const a = Date.UTC(then.getFullYear(), then.getMonth(), then.getDate());
  const b = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate());
  return Math.round((b - a) / DAY);
}

/**
 * "today", "yesterday", "3 days ago", "last week", "2 weeks ago", "last month",
 * "5 months ago", "last year", "2 years ago"; "" for no time (or a time not understood).
 * A time in the future (another clock) reads "today".
 */
export function relativeDay(iso: string | null, now: Date = new Date()): string {
  if (!iso) return "";
  const then = new Date(iso);
  if (Number.isNaN(then.getTime())) return "";
  const days = daysBetween(then, now);
  if (days <= 0) return "today";
  if (days === 1) return "yesterday";
  if (days < 7) return `${days} days ago`;
  if (days < 14) return "last week";
  if (days < 30) return `${Math.floor(days / 7)} weeks ago`;
  if (days < 60) return "last month";
  if (days < 365) return `${Math.floor(days / 30)} months ago`;
  if (days < 730) return "last year";
  return `${Math.floor(days / 365)} years ago`;
}

/** The folder holding *path*: "D:/projects" for "D:/projects/df", "D:/" for "D:/df", "/" for "/df". */
export function parentFolder(path: string): string {
  const trimmed = path.replace(/\/+$/, "");
  const cut = trimmed.lastIndexOf("/");
  if (cut < 0) return "";
  const parent = trimmed.slice(0, cut);
  if (parent === "") return "/";
  return /^[A-Za-z]:$/.test(parent) ? `${parent}/` : parent;
}
