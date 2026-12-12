"use client";

import { useEffect, useState } from "react";

type State<T> =
  | { status: "loading"; data: null; error: null }
  | { status: "success"; data: T; error: null }
  | { status: "error"; data: null; error: Error };

/**
 * Client-side fetch of a file in `public/data/` (runtime, not build time).
 * Prefer `loadData` in a Server Component; use this only for large files that
 * should be loaded lazily (e.g. after the user picks a model).
 */
export function useJsonData<T>(file: string): State<T> {
  const [state, setState] = useState<State<T>>({
    status: "loading",
    data: null,
    error: null,
  });

  useEffect(() => {
    const controller = new AbortController();
    fetch(`/data/${file}`, { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} for /data/${file}`);
        return r.json() as Promise<T>;
      })
      .then((data) => setState({ status: "success", data, error: null }))
      .catch((error: Error) => {
        if (error.name !== "AbortError") setState({ status: "error", data: null, error });
      });
    return () => controller.abort();
  }, [file]);

  return state;
}
