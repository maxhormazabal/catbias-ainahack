import "server-only";

import { promises as fs } from "node:fs";
import path from "node:path";

/**
 * Build-time data loader for Server Components.
 *
 * All data consumed by the app lives in `public/data/` as JSON files written by
 * the Python exporters (see `public/data/README.md`). Because the site is a
 * static export, Server Components read these files at build time and the
 * result is baked into the HTML. Pass the (typed) data as props to Client
 * Components such as charts.
 *
 * @param file path relative to `public/data/`, e.g. "sample.json" or "results/forest.json"
 */
export async function loadData<T>(file: string): Promise<T> {
  const full = path.join(process.cwd(), "public", "data", file);
  const raw = await fs.readFile(full, "utf8");
  return JSON.parse(raw) as T;
}

/** Like `loadData`, but returns `null` when the file does not exist yet. */
export async function loadDataOptional<T>(file: string): Promise<T | null> {
  try {
    return await loadData<T>(file);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw err;
  }
}
