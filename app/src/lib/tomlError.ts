// Where a clip list's loader message points, for the list editor to mark.

/**
 * The 1-based line a TOML parser's message names: Python's tomllib ("… (at line 3,
 * column 12)") or tomlkit ("… at line 3 col 12"). Null when it names none (a field
 * error from the clip list's checks names a field, not a line): no line is guessed.
 */
export function errorLine(detail: string | null | undefined): number | null {
  if (!detail) return null;
  const m = /\(at line (\d+), column \d+\)/.exec(detail) ?? /\bat line (\d+) col \d+\b/.exec(detail);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isInteger(n) && n >= 1 ? n : null;
}
