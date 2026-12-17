// Snout's two list-wide controls on the Train path, always in its bar: the crop size
// (- / +, the size shown) and the frame ("Downsample to": a size, or native, 1/2, 1/3, 1/4).
import { ChevronDown, Minus, Plus } from "lucide-react";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import type { BoxSet } from "@/lib/types";
import { cn } from "@/lib/utils";
import { sizeText } from "@/lib/format";

/** How many native pixels the list's crop covers ("96 px = 192 native px"). */
export function nativeText(set: BoxSet): string {
  const scale = set.native[0] / Math.max(1, set.frame[0]);
  return `${set.box_size} px = ${Math.round(set.box_size * scale)} native px`;
}

export function CropSize({
  set,
  disabled,
  onStep,
}: {
  set: BoxSet;
  disabled?: boolean;
  onStep: (delta: number) => void;
}) {
  const max = Math.min(set.frame[0], set.frame[1]);
  return (
    <div role="group" aria-label="Crop size" className="flex items-center gap-1" title={`Crop: ${nativeText(set)} ( [ and ] )`}>
      <span className="text-dim">Crop</span>
      <Button size="icon" className="h-[24px] w-[24px]" aria-label="Smaller crop" disabled={disabled || set.box_size <= set.min_box} onClick={() => onStep(-set.step)}>
        <Minus size={13} />
      </Button>
      <span className="mono w-[34px] text-center" aria-label="Crop size in pixels">
        {set.box_size}
      </span>
      <Button size="icon" className="h-[24px] w-[24px]" aria-label="Larger crop" disabled={disabled || set.box_size >= max} onClick={() => onStep(set.step)}>
        <Plus size={13} />
      </Button>
    </div>
  );
}

/** "Downsample to": the list's frame, typed or a fraction of the videos' own. */
export function FrameMenu({
  set,
  disabled,
  onSize,
  onDivisor,
}: {
  set: BoxSet;
  disabled?: boolean;
  onSize: (size: [number, number]) => void;
  onDivisor: (divisor: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const [w, setW] = useState(String(set.frame[0]));
  const [h, setH] = useState(String(set.frame[1]));
  useEffect(() => {
    setW(String(set.frame[0]));
    setH(String(set.frame[1]));
  }, [set.frame, open]);
  const ok = (t: string, max: number) => /^\d+$/.test(t.trim()) && Number(t) >= set.min_box && Number(t) <= max;
  const good = ok(w, set.native[0]) && ok(h, set.native[1]);
  const same = Number(w) === set.frame[0] && Number(h) === set.frame[1];
  const apply = () => {
    if (!good || same) return;
    setOpen(false);
    onSize([Number(w), Number(h)]);
  };
  const ratio = set.native[0] / Math.max(1, set.frame[0]);
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button disabled={disabled} aria-label="Downsample to" title="Downsample to: the frame every video is shrunk to before the crop">
          <span className="text-dim">Frame</span>
          <span className="mono">{sizeText(set.frame)}</span>
          <ChevronDown size={13} className="text-dim" />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="grid w-[290px] gap-3" aria-label="Downsample to">
        <form
          className="grid gap-1.5"
          onSubmit={(e) => {
            e.preventDefault();
            apply();
          }}
        >
          <span className="text-[11.5px] text-dim">Downsample to</span>
          <div className="flex items-center gap-1.5">
            <Input className="mono w-[64px]" aria-label="Width" inputMode="numeric" value={w} aria-invalid={!ok(w, set.native[0])} onChange={(e) => setW(e.target.value)} />
            <span className="text-dim">×</span>
            <Input className="mono w-[64px]" aria-label="Height" inputMode="numeric" value={h} aria-invalid={!ok(h, set.native[1])} onChange={(e) => setH(e.target.value)} />
            <Button type="submit" variant="primary" disabled={!good || same}>
              Apply
            </Button>
          </div>
        </form>
        <div role="group" aria-label="Fraction of the videos' own" className="grid grid-cols-4 gap-1">
          {set.divisors.map((d) => {
            const on = !!d.size && d.size[0] === set.frame[0] && d.size[1] === set.frame[1];
            return (
              <Button
                key={d.divisor}
                size="sm"
                aria-pressed={on}
                className={cn("h-auto flex-col gap-0 py-1")}
                title={d.size ? sizeText(d.size) : undefined}
                onClick={() => {
                  if (on) return;
                  setOpen(false);
                  onDivisor(d.divisor);
                }}
              >
                <span>{d.label}</span>
                {d.size && <span className="mono text-[10.5px] text-dim">{sizeText(d.size)}</span>}
              </Button>
            );
          })}
        </div>
        <span className="text-[11.5px] text-faint">
          Videos {sizeText(set.native)}; this frame is {ratio.toFixed(2)}× smaller. Crops keep their {set.box_size} px.
        </span>
      </PopoverContent>
    </Popover>
  );
}
