import { ChevronDown } from "lucide-react";
import { DEFAULT_SETTINGS, type Device, isChanged, thresholdOk, usePredictSettings } from "@/lib/predictSettings";
import { cn } from "@/lib/utils";
import { useApp } from "@/store";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "./ui/popover";
import { Tooltip } from "./ui/tooltip";

const DEVICES: { id: Device; label: string }[] = [
  { id: "", label: "Auto" },
  { id: "cpu", label: "CPU" },
  { id: "cuda", label: "GPU" },
];

/** "Advanced", beside Predict: the onset threshold and the device, for this session only. */
export function PredictAdvanced() {
  const s = usePredictSettings();
  const cuda = useApp((a) => a.session?.cuda ?? false);
  const changed = isChanged(s);
  const bad = !thresholdOk(s.threshold);
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" className={cn("gap-1", (changed || bad) && "text-accent")} title="Prediction settings" data-tour="snout-advanced">
          Advanced
          {(changed || bad) && <i className={cn("h-[6px] w-[6px] rounded-full", bad ? "bg-poor" : "bg-accent")} />}
          <ChevronDown size={13} />
        </Button>
      </PopoverTrigger>
      <PopoverContent aria-label="Advanced" className="grid w-[248px] gap-3">
        <label className="grid gap-1">
          <Tooltip content="An onset above this probability is an inhale; empty: the network's own" side="left">
            <span className="w-fit text-dim">Onset threshold</span>
          </Tooltip>
          <Input
            className="mono w-[110px]"
            inputMode="decimal"
            aria-label="Onset threshold"
            aria-invalid={bad}
            placeholder="network's"
            value={s.threshold}
            onChange={(e) => usePredictSettings.setState({ threshold: e.target.value })}
          />
          {bad && <span className="text-[11.5px] text-poor">Between 0 and 1</span>}
        </label>
        <div className="grid gap-1">
          <span className="text-dim">Device</span>
          <div role="radiogroup" aria-label="Device" className="flex gap-1">
            {DEVICES.map((d) => {
              const off = d.id === "cuda" && !cuda;
              return (
                <Tooltip key={d.id} content={off ? "The server has no GPU" : null} side="bottom">
                  <span tabIndex={off ? 0 : undefined}>
                    <Button
                      size="sm"
                      role="radio"
                      aria-checked={s.device === d.id}
                      aria-pressed={s.device === d.id}
                      disabled={off}
                      onClick={() => usePredictSettings.setState({ device: d.id })}
                    >
                      {d.label}
                    </Button>
                  </span>
                </Tooltip>
              );
            })}
          </div>
        </div>
        {changed && (
          <Button variant="link" className="w-fit text-[11.5px]" onClick={() => usePredictSettings.setState({ ...DEFAULT_SETTINGS })}>
            Back to the defaults
          </Button>
        )}
      </PopoverContent>
    </Popover>
  );
}
