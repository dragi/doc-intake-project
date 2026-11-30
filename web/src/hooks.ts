import { useCallback, useEffect, useRef, useState } from "react";

/** Fetch on mount and whenever deps change; optionally poll while `pollMs` is set. */
export function useLoad<T>(
  load: () => Promise<T>,
  deps: unknown[],
  pollMs?: number | null,
): { data: T | undefined; error: string | null; reload: () => void } {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<string | null>(null);
  const loadRef = useRef(load);
  loadRef.current = load;

  const reload = useCallback(() => {
    loadRef
      .current()
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  useEffect(() => reload(), deps);

  useEffect(() => {
    if (!pollMs) return;
    const t = setInterval(reload, pollMs);
    return () => clearInterval(t);
  }, [pollMs, reload]);

  return { data, error, reload };
}

/** The current location hash split into parts: "#/review/12" -> ["review", "12"]. */
export function useHashRoute(): string[] {
  const parse = () => window.location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const [parts, setParts] = useState(parse);
  useEffect(() => {
    const onChange = () => setParts(parse());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return parts;
}

export function navigate(...parts: (string | number)[]): void {
  window.location.hash = "/" + parts.join("/");
}
