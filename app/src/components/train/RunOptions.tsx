// Train's "Advanced": the validation snippets (on or off, clips × seconds) and
// the device and precision for this run only (the experiment's own otherwise).
import { ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { DEFAULT_OPTIONS, type RunOptions as Options, useTrain } from "@/stores/train";
import { NumberInput, Select } from "./Field";

const clamp = (v: number | null, lo: number, hi: number, fallback: number) =>
  v === null || !Number.isFinite(v) ? fallback : Math.min(hi, Math.max(lo, Math.round(v)));

export function RunOptions() {
  const o = useTrain((s) => s.options);
  const set = (patch: Partial<Options>) => useTrain.setState((s) => ({ options: { ...s.options, ...patch } }));
  const changed = JSON.stringify(o) !== JSON.stringify(DEFAULT_OPTIONS);
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" className={cn("gap-1", changed && "text-accent")} title="Snippets, device and precision of the next run" data-tour="run-advanced">
          Advanced
          {changed && <i className="h-[6px] w-[6px] rounded-full bg-accent" />}
          <ChevronDown size={13} />
        </Button>
      </PopoverTrigger>
      <PopoverContent aria-label="Advanced" className="grid w-[260px] gap-3">
        <div className="grid gap-1">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={o.snippets} onChange={(e) => set({ snippets: e.target.checked })} />
            Validation snippets
          </label>
          <div className={cn("flex items-center gap-1.5 text-dim", !o.snippets && "opacity-45")}>
            <NumberInput
              label="Snippet clips"
              className="w-[56px]"
              min={1}
              max={12}
              value={o.clips}
              onChange={(v) => set({ clips: clamp(v, 1, 12, 4) })}
            />
            clips ×
            <NumberInput
              label="Snippet seconds"
              className="w-[60px]"
              min={2}
              max={120}
              value={o.seconds}
              onChange={(v) => set({ seconds: clamp(v, 2, 120, 20) })}
            />
            s
          </div>
          <span className="text-[11px] text-faint">Shown while it trains, never saved</span>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <label className="grid gap-1">
            <span className="text-dim">Device</span>
            <Select
              label="Run device"
              value={o.device}
              onChange={(v) => set({ device: v as Options["device"] })}
              options={[
                { value: "", label: "experiment's" },
                { value: "cuda", label: "cuda" },
                { value: "cpu", label: "cpu" },
              ]}
            />
          </label>
          <label className="grid gap-1">
            <span className="text-dim">Precision</span>
            <Select
              label="Run precision"
              value={o.amp}
              onChange={(v) => set({ amp: v as Options["amp"] })}
              options={[
                { value: "", label: "experiment's" },
                { value: "bf16", label: "bf16" },
                { value: "fp16", label: "fp16" },
                { value: "off", label: "off" },
              ]}
            />
          </label>
        </div>
      </PopoverContent>
    </Popover>
  );
}
