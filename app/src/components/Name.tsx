import { splitTail } from "@/lib/format";
import { cn } from "@/lib/utils";

/**
 * A name cut in the middle when too long, so its differing end stays readable. The
 * start gives way first; a kept end longer than the room is cut at its own end.
 */
export function Name({ text, keep, className }: { text: string; keep?: number; className?: string }) {
  const [head, tail] = splitTail(text, keep);
  return (
    <span className={cn("flex min-w-0", className)}>
      {head && <span className="min-w-[1.5ch] shrink-[1000] truncate">{head}</span>}
      <span className="min-w-0 truncate whitespace-pre">{tail}</span>
    </span>
  );
}
