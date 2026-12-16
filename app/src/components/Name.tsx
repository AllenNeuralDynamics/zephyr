import { splitTail } from "@/lib/format";
import { cn } from "@/lib/utils";

/** A name cut in the middle when too long, so its differing end stays readable. */
export function Name({ text, keep, className }: { text: string; keep?: number; className?: string }) {
  const [head, tail] = splitTail(text, keep);
  return (
    <span className={cn("flex min-w-0", className)}>
      <span className="truncate">{head}</span>
      <span className="flex-none whitespace-pre">{tail}</span>
    </span>
  );
}
