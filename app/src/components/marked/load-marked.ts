import "server-only";

import { loadCatbiasFile, loadCatbiasOptional } from "@/lib/catbias-server";
import { loadDataOptional } from "@/lib/data";
import type { DataFile } from "@/lib/data-types";
import { MARKED_SCHEMAS } from "@/lib/marked-types";
import type {
  CompareData,
  MarkedDimensionRow,
  MarkedEffectRow,
  MarkedManifestData,
  MarkedPromptsData,
  MarkedQuestionsData,
  MarkedRecoveryCheck,
  MarkedTemplateRow,
} from "@/lib/marked-types";

/** Envelope of a file or null when absent / wrong schema (optional-loader pattern). */
async function optionalFile<T>(path: string, schema: string): Promise<DataFile<T> | null> {
  const f = await loadDataOptional<DataFile<T>>(path);
  return f && f.meta?.schema === schema ? f : null;
}

export const loadMarkedQuestionsOptional = () =>
  optionalFile<MarkedQuestionsData>("marked/dataset/questions.json", MARKED_SCHEMAS.questions);

export const loadMarkedQuestions = () =>
  loadCatbiasFile<MarkedQuestionsData>("marked/dataset/questions.json", MARKED_SCHEMAS.questions);

export const loadMarkedPromptsOptional = (qid: string) =>
  loadCatbiasOptional<MarkedPromptsData>(
    `marked/dataset/prompts/${qid}.json`,
    MARKED_SCHEMAS.prompts,
  );

export interface MarkedBundleData {
  manifest: DataFile<MarkedManifestData> | null;
  effects: MarkedEffectRow[];
  dimensions: MarkedDimensionRow[];
  templates: MarkedTemplateRow[];
  recovery: MarkedRecoveryCheck[] | null;
}

/** Every marked bundle file; missing files give empty arrays (recovery: null). */
export async function loadMarkedBundle(bundle: string): Promise<MarkedBundleData> {
  const base = `results/${bundle}`;
  const [manifest, effects, dims, templates, recovery] = await Promise.all([
    optionalFile<MarkedManifestData>(`${base}/manifest.json`, MARKED_SCHEMAS.manifest),
    loadCatbiasOptional<MarkedEffectRow[]>(`${base}/effects.json`, MARKED_SCHEMAS.effects),
    loadCatbiasOptional<MarkedDimensionRow[]>(
      `${base}/dimension_effects.json`,
      MARKED_SCHEMAS.dimensions,
    ),
    loadCatbiasOptional<MarkedTemplateRow[]>(
      `${base}/template_consistency.json`,
      MARKED_SCHEMAS.templates,
    ),
    loadCatbiasOptional<MarkedRecoveryCheck[] | { checks: MarkedRecoveryCheck[] }>(
      `${base}/recovery.json`,
      MARKED_SCHEMAS.recovery,
    ),
  ]);
  return {
    manifest,
    effects: effects ?? [],
    dimensions: dims ?? [],
    templates: templates ?? [],
    recovery: recovery ? (Array.isArray(recovery) ? recovery : (recovery.checks ?? [])) : null,
  };
}

export const loadCompare = () =>
  optionalFile<CompareData>("compare/datasets.json", MARKED_SCHEMAS.compare);
