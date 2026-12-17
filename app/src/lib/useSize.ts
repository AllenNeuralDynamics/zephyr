import { type DependencyList, type RefObject, useLayoutEffect, useState } from "react";

/**
 * The element's client size, kept as it resizes. *deps* name what puts a different element
 * in the ref (one rendered only once something has loaded).
 */
export function useSize(ref: RefObject<HTMLElement | null>, deps: DependencyList = []): { w: number; h: number } {
  const [size, setSize] = useState({ w: 0, h: 0 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setSize((s) => (s.w === el.clientWidth && s.h === el.clientHeight ? s : { w: el.clientWidth, h: el.clientHeight }));
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return size;
}
