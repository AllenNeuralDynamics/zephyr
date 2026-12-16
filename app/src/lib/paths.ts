// Server paths are absolute strings with forward slashes ("/home/a" or "C:/Users/a").

export type Crumb = { label: string; path: string };

/** The breadcrumb of a server path: its root, then each folder. */
export function crumbs(path: string): Crumb[] {
  const clean = path.replace(/\\/g, "/");
  const drive = /^([A-Za-z]:)(\/|$)/.exec(clean);
  const root = drive ? `${drive[1]}/` : clean.startsWith("/") ? "/" : "";
  const parts = clean.slice(root.length).split("/").filter(Boolean);
  const out: Crumb[] = root ? [{ label: drive ? drive[1]! : "/", path: root }] : [];
  let at = root;
  for (const part of parts) {
    at = at && !at.endsWith("/") ? `${at}/${part}` : `${at}${part}`;
    out.push({ label: part, path: at });
  }
  return out;
}

/** The last part of a path. */
export function baseName(path: string): string {
  const parts = path.replace(/\\/g, "/").split("/").filter(Boolean);
  return parts[parts.length - 1] ?? path;
}

/** "1.2 GB" */
export function formatBytes(n: number | null): string {
  if (n === null) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = n;
  let u = 0;
  while (v >= 1000 && u < units.length - 1) {
    v /= 1000;
    u += 1;
  }
  return `${u === 0 ? v : v.toFixed(v < 10 ? 1 : 0)} ${units[u]}`;
}
