// A small labelled control for the Train screens' forms: the label above, a problem below.
import { cn } from "@/lib/utils";

export function Field({
  label,
  problem,
  className,
  title,
  children,
}: {
  label: string;
  problem?: string | null;
  className?: string;
  title?: string;
  children: React.ReactNode;
}) {
  return (
    <label className={cn("grid min-w-0 content-start gap-0.5", className)} title={title}>
      <span className="text-[11.5px] whitespace-nowrap text-dim">{label}</span>
      {children}
      {problem && <span className="text-[11px] leading-tight text-poor">{problem}</span>}
    </label>
  );
}

/** A native select in the app's look. */
export function Select({
  value,
  onChange,
  options,
  label,
  className,
  disabled,
}: {
  value: string;
  onChange: (value: string) => void;
  options: { value: string; label: string }[];
  label: string;
  className?: string;
  disabled?: boolean;
}) {
  return (
    <select
      aria-label={label}
      value={value}
      disabled={disabled}
      onChange={(e) => onChange(e.target.value)}
      className={cn(
        "h-[28px] w-full min-w-0 rounded-md border border-line bg-bg px-1.5 text-[12.5px] text-text outline-none focus:border-accent disabled:opacity-45",
        className,
      )}
    >
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  );
}

/** A whole-number input; *value* null shows empty (the default). */
export function NumberInput({
  value,
  onChange,
  label,
  min,
  max,
  placeholder,
  className,
  invalid,
}: {
  value: number | null;
  onChange: (value: number | null) => void;
  label: string;
  min?: number;
  max?: number;
  placeholder?: string;
  className?: string;
  invalid?: boolean;
}) {
  return (
    <input
      type="number"
      inputMode="numeric"
      aria-label={label}
      aria-invalid={invalid || undefined}
      min={min}
      max={max}
      step={1}
      placeholder={placeholder}
      value={value ?? ""}
      onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}
      className={cn(
        "mono h-[28px] w-full min-w-0 rounded-md border border-line bg-bg px-2 text-[12.5px] text-text outline-none placeholder:text-faint focus:border-accent aria-invalid:border-poor",
        className,
      )}
    />
  );
}
