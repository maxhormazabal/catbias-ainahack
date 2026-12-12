import "server-only";

import { loadCatbiasOptional } from "@/lib/catbias-server";
import { SCHEMAS } from "@/lib/data-types";
import type { BundleEntry, ManifestData, ResultsIndexData } from "@/lib/data-types";
import { loadDataOptional } from "@/lib/data";
import type { DataFile } from "@/lib/data-types";

const loadRawIndex = () =>
  loadCatbiasOptional<ResultsIndexData>("results/index.json", SCHEMAS.results_index);

/**
 * Pipeline-1 results index: bundles of kind "marked" (pipeline 2) are removed and
 * `default` is re-pointed at a pipeline-1 bundle if needed. Every pipeline-1 page,
 * `generateStaticParams` and picker reads the index through this function.
 */
export async function loadResultsIndex(): Promise<ResultsIndexData | null> {
  const raw = await loadRawIndex();
  if (!raw) return null;
  const bundles = raw.bundles.filter((b) => b.kind !== "marked");
  const def = bundles.some((b) => b.bundle_id === raw.default)
    ? raw.default
    : (bundles[0]?.bundle_id ?? "");
  return { default: def, bundles };
}

/** Pipeline-2 (marked) bundles only. */
export async function loadMarkedIndex(): Promise<BundleEntry[]> {
  const raw = await loadRawIndex();
  return (raw?.bundles ?? []).filter((b) => b.kind === "marked");
}

export function loadManifestOptional(bundle: string): Promise<ManifestData | null> {
  return loadCatbiasOptional<ManifestData>(`results/${bundle}/manifest.json`, SCHEMAS.manifest);
}

/** Manifest envelope (for provenance) or null. */
export function loadManifestFileOptional(bundle: string): Promise<DataFile<ManifestData> | null> {
  return loadDataOptional<DataFile<ManifestData>>(`results/${bundle}/manifest.json`);
}

/** Model tags of a bundle: from its manifest when present, else from the index entry. */
export async function bundleModelTags(bundle: string, fallback: string[]): Promise<string[]> {
  const m = await loadManifestOptional(bundle);
  return m ? m.models.map((x) => x.model_tag) : fallback;
}
