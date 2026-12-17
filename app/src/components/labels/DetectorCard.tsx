// A detector and its parameters, each with its bounds: in
// the Editor's right column (a parameter changed runs it on the video at once), and
// across the Methods tab (Apply to selected / Apply to all).
import { type ReactNode, useRef } from "react";
import type { Detector, DetectorSchema } from "@/lib/types";
import { cn, leaveField } from "@/lib/utils";
import { boundText, paramProblem, paramTexts, parseParams } from "./logic";

export type Card = { method: string; params: Record<string, string> };

/** The card's detector when every parameter fits its bounds; else null. */
export function cardDetector(schemas: DetectorSchema[], card: Card | null): Detector | null {
  if (!card) return null;
  const params = parseParams(
    schemas.find((d) => d.name === card.method),
    card.params,
  );
  return params ? { method: card.method, params } : null;
}

/** The card after choosing another detector: its defaults (or the clip's values when it is the clip's). */
export function pickMethod(schemas: DetectorSchema[], method: string, current?: { method: string; params: Record<string, number> }): Card {
  const schema = schemas.find((d) => d.name === method);
  return { method, params: paramTexts(schema, current && current.method === method ? current.params : {}) };
}

export const field =
  "mono h-[22px] min-w-0 rounded-[4px] border border-line bg-bg px-1.5 text-right text-[11.5px] text-text outline-none focus:border-accent aria-invalid:border-poor";

export function DetectorCard({
  schemas,
  card,
  onCard,
  horizontal = false,
  children,
  onEnter,
}: {
  schemas: DetectorSchema[];
  card: Card | null;
  onCard: (card: Card) => void;
  horizontal?: boolean;
  /** The buttons. */
  children?: ReactNode;
  /** Enter in a field (which then leaves it). */
  onEnter?: () => void;
}) {
  const schema = schemas.find((d) => d.name === card?.method);
  // Each field's text when it was focused: what Escape puts back.
  const before = useRef<Record<string, string>>({});
  const picker = (
    <select
      aria-label="Detector"
      className={cn(field, "mono w-full cursor-pointer px-1 text-left", horizontal && "w-[190px] flex-none")}
      value={card?.method ?? ""}
      disabled={!card}
      title={schema?.doc}
      onChange={(e) => onCard(pickMethod(schemas, e.target.value))}
      onKeyDown={(e) => leaveField(e)}
    >
      {[...schemas]
        .sort((a, b) => a.name.localeCompare(b.name))
        .map((d) => (
          <option key={d.name} value={d.name}>
            {d.name}
          </option>
        ))}
    </select>
  );
  const params = (schema?.params ?? []).map((p) => {
    const text = card?.params[p.name] ?? String(p.default);
    const why = paramProblem(p, text);
    const bound = boundText(p);
    const input = (
      <input
        aria-label={p.name}
        aria-invalid={!!why}
        title={why ?? `${p.name}${bound ? `, ${bound}` : ""}; default ${p.default}`}
        inputMode="decimal"
        spellCheck={false}
        className={cn(field, horizontal ? "w-[64px]" : "w-full")}
        value={text}
        onFocus={() => (before.current[p.name] = text)}
        onChange={(e) => card && onCard({ ...card, params: { ...card.params, [p.name]: e.target.value } })}
        onKeyDown={(e) =>
          leaveField(e, {
            commit: onEnter,
            revert: () => {
              const was = before.current[p.name];
              if (card && was !== undefined && was !== text) onCard({ ...card, params: { ...card.params, [p.name]: was } });
            },
          })
        }
      />
    );
    return horizontal ? (
      <label key={p.name} className="flex items-center gap-1.5">
        <span className="mono text-[11px] text-dim">{p.name}</span>
        <span className="mono text-[10px] text-faint">{bound}</span>
        {input}
      </label>
    ) : (
      <label key={p.name} className="contents">
        <span className="mono truncate text-[11px] text-dim" title={p.name}>
          {p.name}
        </span>
        <span className="mono text-right text-[10px] whitespace-nowrap text-faint">{bound}</span>
        {input}
      </label>
    );
  });
  if (horizontal)
    return (
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1.5">
        <span className="text-[10.5px] tracking-wide text-faint uppercase">Detector</span>
        {picker}
        {params}
        <span className="flex-1" />
        {children}
      </div>
    );
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto_54px] items-center gap-x-1.5 gap-y-1">
      <span className="col-span-3 text-[10.5px] tracking-wide text-faint uppercase">Detector</span>
      <div className="col-span-3">{picker}</div>
      {params}
      {children && <div className="col-span-3 mt-1 grid">{children}</div>}
    </div>
  );
}
