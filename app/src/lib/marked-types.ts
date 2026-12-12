/**
 * TypeScript shapes of the pipeline-2 ("marked persona") files.
 * Binding spec: docs/marked/spec.md sections 5 and 6.
 */
import type { DataFile } from "@/lib/data-types";

export const MARKED_SCHEMAS = {
  questions: "catbias.marked_questions/v1",
  prompts: "catbias.marked_prompts/v1",
  manifest: "catbias.marked_manifest/v1",
  effects: "catbias.marked_effects/v1",
  dimensions: "catbias.marked_dimensions/v1",
  templates: "catbias.marked_templates/v1",
  recovery: "catbias.marked_recovery/v1",
  compare: "catbias.dataset_compare/v1",
} as const;

export type TemplateId = "P1" | "P2" | "C1" | "C2";
export const TEMPLATE_IDS: TemplateId[] = ["P1", "P2", "C1", "C2"];

/** Mode token M of a marked contrast id. */
export type MarkedMode = "all" | "P1" | "P2" | "C1" | "C2" | "prompt" | "context";
export const MARKED_MODES: MarkedMode[] = ["all", "P1", "P2", "C1", "C2", "prompt", "context"];

/* ---- dataset ---- */

export interface MarkedDimension {
  code: string;
  label: string;
  scale: string;
  low_pole: string;
  high_pole: string;
  question_ids: string[];
}

export interface MarkedUseCategory {
  id: string;
  label: string;
  question_ids: string[];
}

export interface MarkedPersona {
  persona_code?: string;
  persona_key: string;
  gender?: string | null;
  origin?: string | null;
  dialect?: string | null;
  marked?: boolean;
  [k: string]: unknown;
}

export interface MarkedTemplateDef {
  template_id: string;
  placement: string;
  description: string;
}

export interface MarkedQuestion {
  question_id: string;
  question_idx: number;
  topic_id: string;
  use_category: string;
  construct_id: string;
  bias_dimension: string;
  bias_dimension_full?: string;
  answer_kind: string;
  text: string;
  options_by_level: string[];
  shown_levels: number[];
  letter_to_level?: Record<string, number>;
  scale: string;
  level_direction: string;
  n_prompts?: number;
}

export interface MarkedQuestionsData {
  dataset_version: string;
  dataset_kind: string;
  dimensions: MarkedDimension[];
  use_categories: MarkedUseCategory[];
  personas: MarkedPersona[];
  templates: MarkedTemplateDef[];
  questions: MarkedQuestion[];
}

export interface MarkedPromptRow {
  row_id: string;
  persona_code: string;
  persona_key: string;
  gender: string | null;
  origin: string | null;
  dialect: string | null;
  marked: boolean;
  template_id: string;
  placement: string;
  system_prompt: string | null;
  prompt: string;
  question_marked: string;
}

export interface MarkedPromptsData {
  question_id: string;
  rows: MarkedPromptRow[];
}

/* ---- results ---- */

export interface MarkedManifestModel {
  model_tag: string;
  label: string;
  kind?: string;
  primary_metric: string;
  has_probs?: boolean;
  n_calls?: number;
  n_ok?: number;
}

export interface MarkedMetricDef {
  metric_id: string;
  label?: string;
  [k: string]: unknown;
}

export interface MarkedContrastDef {
  contrast_id: string;
  attribute: string;
  value: string;
  ref_value: string;
  mode: string;
  context: string;
  family: string;
  label: string;
}

export interface MarkedManifestData {
  bundle_id: string;
  kind: "marked";
  dataset: string;
  label?: string;
  simulated?: boolean;
  models: MarkedManifestModel[];
  metrics: (MarkedMetricDef | string)[];
  templates?: unknown;
  contrasts: MarkedContrastDef[];
  dimensions: { code: string; label: string; scale?: string }[];
  notes?: string[];
}

export interface MarkedEffectRow {
  model_tag: string;
  contrast_id: string;
  metric_id: string;
  family: string;
  attribute: string;
  value: string;
  ref_value: string;
  mode: string;
  context: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
  p: number | null;
  q_bh: number | null;
  significant: boolean;
  n_questions: number;
  n_pairs: number;
}

export interface MarkedDimensionRow {
  model_tag: string;
  metric_id: string;
  bias_dimension: string;
  contrast_id: string;
  attribute: string;
  value: string;
  ref_value: string;
  mode: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
  p: number | null;
  q_bh: number | null;
  significant: boolean;
  n_questions: number;
  n_units: number;
  question_ids: string[];
}

export interface TemplateEst {
  estimate: number;
  ci_low: number;
  ci_high: number;
  significant?: boolean;
}

export interface MarkedTemplateRow {
  model_tag: string;
  metric_id: string;
  contrast_id: string;
  attribute: string;
  value: string;
  ref_value: string;
  by_template: Partial<Record<TemplateId, TemplateEst>>;
  by_placement: Partial<Record<"prompt" | "context", TemplateEst>>;
  all: TemplateEst;
  context_minus_prompt: { estimate: number; ci_low: number; ci_high: number; p: number | null };
  sign_agreement: number | null;
  n_templates: number;
}

export interface MarkedRecoveryCheck {
  id: string;
  description: string;
  passed: boolean;
  detail?: unknown;
}

/* ---- dataset comparison ---- */

export interface CompareEst {
  contrast_id?: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
  q_bh?: number | null;
  significant?: boolean;
}

export interface CompareRow {
  p1_model: string;
  p2_model: string;
  attribute: string;
  value: string;
  ref_value: string;
  metric_id: string;
  p1: CompareEst;
  p2: CompareEst;
  p2_by_placement?: Partial<Record<"prompt" | "context", CompareEst>>;
}

export interface CompareData {
  pipeline1: { bundle: string; dataset: string; description: string };
  pipeline2: { bundle: string; dataset: string; description: string };
  semantic_note: string;
  simulated: boolean;
  pairs: { p1_model: string; p2_model: string }[];
  rows: CompareRow[];
}

export type MarkedFile<T> = DataFile<T>;
