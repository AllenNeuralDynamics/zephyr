import { Activity } from "lucide-react";
import { cn } from "@/lib/utils";

export const SENSOR_TIP = "Has a breathing sensor file: it can teach the network";
export const NO_SENSOR_TIP = "No breathing sensor file: it cannot teach the network";

/** A video's breathing sensor file at a glance: a pulse when it has one, a dash when not. */
export function SensorMark({ sensor, className, label = false }: { sensor: boolean; className?: string; label?: boolean }) {
  return (
    <span
      className={cn("inline-flex flex-none items-center gap-1", sensor ? "text-good" : "text-faint", className)}
      title={sensor ? SENSOR_TIP : NO_SENSOR_TIP}
      aria-label={sensor ? "sensor" : "no sensor"}
      role="img"
    >
      {sensor ? <Activity size={12} strokeWidth={2.25} /> : <span className="inline-block w-3 text-center leading-none">–</span>}
      {label && <span className="text-[11.5px]">{sensor ? "sensor" : "no sensor"}</span>}
    </span>
  );
}
