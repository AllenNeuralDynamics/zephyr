import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "@/lib/api";
import { getBoxes } from "@/lib/api/lists";
import { refreshProject } from "@/lib/project";
import type { BoxSet } from "@/lib/types";

let timer: ReturnType<typeof setTimeout> | undefined;

/**
 * Read the project again a moment after the last change of a list (its summary drives
 * the step rail), not after every click.
 */
export function refreshSoon(ms = 600): void {
  clearTimeout(timer);
  timer = setTimeout(() => void refreshProject(), ms);
}

export type BoxSetLoad = {
  set: BoxSet | null;
  /** Why it could not be read, and the server's reason (`not_prepared`, `invalid_list`). */
  failed: { detail: string; reason?: string } | null;
  loading: boolean;
  reload: () => Promise<void>;
  adopt: (next: BoxSet) => void;
};

/** A Train list's crops and videos (`GET /train/lists/{name}/boxes`). */
export function useBoxSet(name: string | null): BoxSetLoad {
  const [set, setSet] = useState<BoxSet | null>(null);
  const [failed, setFailed] = useState<BoxSetLoad["failed"]>(null);
  const [loading, setLoading] = useState(false);
  const seq = useRef(0);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const reload = useCallback(async () => {
    if (!name) return;
    const n = ++seq.current;
    setLoading(true);
    try {
      const next = await getBoxes(name);
      if (n !== seq.current || !alive.current) return;
      setSet(next);
      setFailed(null);
    } catch (e) {
      if (n !== seq.current || !alive.current) return;
      setSet(null);
      setFailed(e instanceof ApiError ? { detail: e.detail, reason: e.reason } : { detail: "Could not read the list" });
    } finally {
      if (n === seq.current && alive.current) setLoading(false);
    }
  }, [name]);

  useEffect(() => {
    setSet(null);
    setFailed(null);
    void reload();
  }, [reload]);

  const adopt = useCallback((next: BoxSet) => {
    if (!alive.current) return;
    seq.current++;
    setSet(next);
    setFailed(null);
    setLoading(false);
  }, []);

  return { set, failed, loading, reload, adopt };
}
