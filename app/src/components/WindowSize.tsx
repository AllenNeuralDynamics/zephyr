import { ChevronDown } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { formatSpan, parseSpan, SPAN_PRESETS, spanView, type TraceModel } from "@/lib/trace";
import { cn } from "@/lib/utils";
import { Button } from "./ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "./ui/dropdown-menu";

/**
 * The visible window's length in seconds, always the current one however the window
 * changed; type a length and press Enter (kept about its centre, inside the video), or
 * choose one of a few. Escape puts back the current length.
 */
export function WindowSize({ model }: { model: TraceModel }) {
  const field = useRef<HTMLInputElement>(null);
  const editing = useRef(false);
  const [bad, setBad] = useState(false);

  // The field follows the window without re-rendering, except while being typed in.
  useEffect(() => {
    const show = () => {
      if (!editing.current && field.current) field.current.value = formatSpan(model.view.t1 - model.view.t0);
    };
    show();
    return model.subscribe((c) => c === "view" && show());
  }, [model]);

  const apply = (span: number) => {
    if (Number.isFinite(span)) model.setView(spanView(model.view, span, model.duration));
    else model.reset();
  };
  const revert = () => {
    editing.current = false;
    setBad(false);
    if (field.current) field.current.value = formatSpan(model.view.t1 - model.view.t0);
  };

  return (
    <div className="flex items-center" title="Length of the window shown, in seconds">
      <input
        ref={field}
        aria-label="Window length in seconds"
        inputMode="decimal"
        spellCheck={false}
        className={cn(
          "mono h-[24px] w-[54px] rounded-l-md border border-r-0 border-line bg-bg px-1.5 text-right text-[11.5px] text-text outline-none focus:border-accent",
          bad && "border-poor focus:border-poor",
        )}
        onFocus={(e) => {
          editing.current = true;
          e.currentTarget.select();
        }}
        onChange={() => {
          editing.current = true;
          setBad(false);
        }}
        onBlur={revert}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            const span = parseSpan(e.currentTarget.value);
            if (span === null) {
              setBad(true);
              return;
            }
            editing.current = false;
            setBad(false);
            apply(span);
            e.currentTarget.value = formatSpan(model.view.t1 - model.view.t0); // as clamped
            e.currentTarget.select();
          } else if (e.key === "Escape") {
            revert();
            e.currentTarget.blur();
          } else return;
          e.preventDefault();
        }}
      />
      <span className="mono flex h-[24px] items-center border-y border-line bg-bg pr-1 text-[11.5px] text-faint">s</span>
      <DropdownMenu modal={false}>
        <DropdownMenuTrigger asChild>
          <Button variant="default" size="none" className="h-[24px] w-[20px] rounded-l-none" aria-label="Window length presets" title="Choose a length">
            <ChevronDown size={12} />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="min-w-[90px]">
          {SPAN_PRESETS.map((p) => (
            <DropdownMenuItem
              key={p.label}
              disabled={Number.isFinite(p.span) && p.span > model.duration}
              onSelect={() => apply(p.span)}
            >
              <span className="mono">{p.label}</span>
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
