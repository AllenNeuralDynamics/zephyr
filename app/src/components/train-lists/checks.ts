// "Check files" on a Train list: `zephyr clips check` prints one line per clip in use
// (`ok  <folder>/<stem>  [<session>]  <facts>` or `BAD …`) and a `- <problem>` line per
// problem under it (`clips.print_checks`). The Videos step reads them from the job's
// log and shows each recording's result.
import { jobLog } from "@/lib/api";
import type { TrainVideoRow } from "@/lib/types";

export type ClipCheck = { name: string; group: string; ok: boolean; problems: string[]; facts: string };
export type CheckResult = { clips: ClipCheck[]; summary: string | null; at: number };

/** What the check said of one recording (all its parts). */
export type RowCheck = {
  /** Its problems, each part's named when it has several. */
  problems: string[];
  /** Those about its files (all but "no crop box", which Snout fixes). */
  files: string[];
  facts: string;
};

const HEAD = /^(ok |BAD) (.+?) {2}\[([^\]]*)\]\s*(.*)$/;
const PROBLEM = /^\s+- (.*)$/;
const SUMMARY = /^\d+ of \d+ clip\(s\) ok$/;
/** `check_clip`'s problem for a clip without a crop: Snout's to fix, not a file's. */
const NO_CROP = /^no crop box/;

export function parseCheck(lines: readonly string[]): Omit<CheckResult, "at"> {
  const clips: ClipCheck[] = [];
  let summary: string | null = null;
  let last: ClipCheck | null = null;
  for (const raw of lines) {
    const line = raw.replace(/\s+$/, "");
    const head = HEAD.exec(line);
    if (head) {
      last = { ok: head[1] === "ok ", name: head[2]!, group: head[3]!, facts: head[4]!, problems: [] };
      clips.push(last);
      continue;
    }
    const problem = PROBLEM.exec(line);
    if (problem && last) last.problems.push(problem[1]!);
    else if (SUMMARY.test(line.trim())) summary = line.trim();
  }
  return { clips, summary };
}

/** `ResolvedClip.name`: the source's folder and stem ("data/video_face_1_part_1"). */
export function clipName(video: string): string {
  const parts = video.replace(/\\/g, "/").split("/").filter(Boolean);
  const file = parts.at(-1) ?? "";
  const dot = file.lastIndexOf(".");
  return `${parts.at(-2) ?? ""}/${dot > 0 ? file.slice(0, dot) : file}`;
}

/** A recording's result, or null when none of its parts was checked (excluded, or added since). */
export function rowCheck(result: CheckResult | undefined, row: TrainVideoRow): RowCheck | null {
  if (!result) return null;
  const byName = new Map(result.clips.map((c) => [c.name, c]));
  const found = row.parts.map((p) => [p, byName.get(clipName(p.video))] as const).filter(([, c]) => c);
  if (!found.length) return null;
  const many = row.parts.length > 1;
  const problems = found.flatMap(([p, c]) => c!.problems.map((x) => (many ? `${p.stem}: ${x}` : x)));
  const files = found.flatMap(([p, c]) => c!.problems.filter((x) => !NO_CROP.test(x)).map((x) => (many ? `${p.stem}: ${x}` : x)));
  return { problems, files, facts: found[0]![1]!.facts };
}

/** Every line of a finished job's log. */
export async function readJobLog(id: string): Promise<string[]> {
  const lines: string[] = [];
  for (let start = 0, i = 0; i < 50; i++) {
    const chunk = await jobLog(id, start);
    if (!chunk.lines.length) break;
    lines.push(...chunk.lines);
    if (chunk.next <= start) break;
    start = chunk.next;
  }
  return lines;
}
