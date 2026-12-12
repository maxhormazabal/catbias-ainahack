import "server-only";

import { loadData, loadDataOptional } from "@/lib/data";
import { unwrap } from "@/lib/catbias";
import type { DataFile } from "@/lib/data-types";

/** Build-time: read `public/data/<path>`, check `meta.schema`, return `data`. */
export async function loadCatbias<T>(path: string, schema: string): Promise<T> {
  return unwrap(await loadData<DataFile<T>>(path), schema);
}

/** Like `loadCatbias` but returns `null` when the file does not exist. */
export async function loadCatbiasOptional<T>(path: string, schema: string): Promise<T | null> {
  const f = await loadDataOptional<DataFile<T>>(path);
  return f ? unwrap(f, schema) : null;
}

/** Same, but keeps the envelope (for `<DataProvenance meta=...>`). */
export async function loadCatbiasFile<T>(path: string, schema: string): Promise<DataFile<T>> {
  const f = await loadData<DataFile<T>>(path);
  unwrap(f, schema);
  return f;
}
