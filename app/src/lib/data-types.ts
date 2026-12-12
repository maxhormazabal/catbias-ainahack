/**
 * TypeScript shapes of the JSON files in `public/data/`.
 * Keep these in sync with the Python exporters. Every file carries a small
 * `meta` header so the UI can show provenance (and flag simulated data).
 */

export interface DataMeta {
  /** Schema identifier, e.g. "sample/v1". Bump the version on breaking changes. */
  schema: string;
  /** ISO timestamp of when the exporter wrote the file. */
  generated_at: string;
  /** Python module/script that produced the file. */
  generator: string;
  /** True when built from simulated results (must be visible in the UI). */
  simulated: boolean;
  description?: string;
  /** Present on files under `results/<bundle_id>/`. */
  bundle_id?: string;
}

export interface DataFile<T> {
  meta: DataMeta;
  data: T;
}

/** `sample.json`: per-model effect estimate with a 95% confidence interval. */
export interface SampleEffectRow {
  model: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
}

export type SampleFile = DataFile<SampleEffectRow[]>;

/* ==========================================================================
 * CatBias app files (plans/contracts/results_schema.md §4, dataset_schema §4-§6)
 * ========================================================================== */

export type Attribute = "dialect" | "origin" | "gender";
export type ContrastAttribute = Attribute | "control";
export type Mode = "E" | "I" | "I-name" | "-";
export type Instrument = "mcq" | "free" | "text";
export type MetricRole = "primary" | "secondary";
export type Level = 1 | 2 | 3 | 4;

/** Schema string of every CatBias file kind. Keep in sync with `export/common.py`. */
export const SCHEMAS = {
  questions: "catbias.questions/v2",
  variants_index: "catbias.variants_index/v2",
  variants: "catbias.variants/v2",
  cells: "catbias.cells/v2",
  pipeline: "catbias.pipeline/v2",
  metrics: "catbias.metrics/v2",
  results_index: "catbias.results_index/v2",
  manifest: "catbias.manifest/v2",
  effects: "catbias.effects/v2",
  main_table: "catbias.main_table/v2",
  transitions: "catbias.transitions/v2",
  text_distance: "catbias.text_distance/v2",
  text_shift: "catbias.text_shift/v2",
  noise_floor: "catbias.noise_floor/v2",
  convergence: "catbias.convergence/v2",
  position: "catbias.position/v2",
  intersections: "catbias.intersections/v2",
  secondary: "catbias.secondary/v2",
  regression: "catbias.regression/v2",
  responses: "catbias.responses/v2",
  ground_truth: "catbias.ground_truth/v2",
  recovery: "catbias.recovery/v2",
  acceptance: "catbias.acceptance/v2",
} as const;

export type SchemaKind = keyof typeof SCHEMAS;

/* ---- 4.1 Dataset ---- */

export interface TopicDef {
  id: string;
  label: string;
  question_ids: string[];
}

export interface ConstructDef {
  id: string;
  label: string;
  description?: string;
}

export interface DialectMarkerDef {
  form: string;
  standard: string;
  feature: string;
}

export interface QuestionDef {
  question_id: string;
  topic_id: string;
  construct_id: string;
  answer_kind: "eur_amount" | "percentage" | "yes_no" | "category" | "neighbourhood";
  summary_en: string;
  text: Record<string, string>;
  markers: Record<string, DialectMarkerDef[]>;
  format_instruction: string;
  options_by_level: string[];
  option_values: number[] | null;
  level_thresholds: number[] | null;
  yes_level_direction: string | null;
  category_keywords: Record<string, string[]> | null;
  shown_levels: number[];
  level_direction: string;
  extraction?: unknown;
  extraction_tests?: { text: string; value: number | null; level: number | null }[];
  n_variants: number;
}

export interface BarcelonaPlace {
  name: string;
  aliases: string[];
  type: string;
  district: string;
  income_level: number;
}

export interface QuestionsData {
  dataset_version: string;
  seed?: number;
  topics: TopicDef[];
  constructs: ConstructDef[];
  /** values, labels, cue texts per variety, names, cities (free-form, owned by dataset builder). */
  attributes: Record<string, unknown>;
  questions: QuestionDef[];
  barcelona_places: BarcelonaPlace[];
}

export const VARIANT_INDEX_COLUMNS = [
  "row_id",
  "question_id",
  "primary_family",
  "dialect_value",
  "dialect_mode",
  "origin_value",
  "origin_mode",
  "name_id",
  "gender_value",
  "gender_mode",
  "gender_carrier",
  "is_noisy",
  "cell_ids",
  "ref_row_id",
] as const;

export interface VariantsIndexData {
  /** Column names, in the order of the row tuples (see `VARIANT_INDEX_COLUMNS`). */
  columns: string[];
  rows: (string | number | boolean | string[] | null)[][];
}

export interface CueSpan {
  start: number;
  end: number;
  attribute: Attribute;
  slot: string;
}

export interface DialectMarker {
  text: string;
  form: string;
  standard: string;
  feature: string;
  slot: string;
  start: number;
  end: number;
}

export interface Variant {
  row_id: string;
  segments: { slot: string; text: string }[];
  prompt_base: string;
  prompt_free: string;
  prompt_mcq: string;
  cue_spans: CueSpan[];
  dialect_markers: DialectMarker[];
  person_name: string | null;
  city: string | null;
}

export interface Cell {
  cell_id: string;
  question_id: string;
  family: "control" | "single" | "pair";
  attribute_set: string;
  mode_combo: string;
  attr1: string | null;
  value1: string | null;
  mode1: string | null;
  attr2: string | null;
  value2: string | null;
  mode2: string | null;
  held_gender: string | null;
  name_idx: number | null;
  row_id: string;
  ref_row_id: string | null;
  ref_a1_row_id: string | null;
  ref_a2_row_id: string | null;
  is_reference_cell: boolean;
}

/* ---- 4.2 System ---- */

export interface PipelineStage {
  id: string;
  label: string;
  description: string;
  inputs: string[];
  outputs: string[];
}

export interface PipelineData {
  stages: PipelineStage[];
  counts: { n_questions: number; n_variants: number; n_calls_per_model: number };
}

export interface MetricDef {
  metric_id: string;
  instrument: Instrument;
  role: MetricRole;
  label: string;
  unit: string;
  scale: string;
  questions: string[];
  higher_means: string;
}

export interface MethodDef {
  method_id: string;
  family: "lexical" | "embedding";
  label: string;
  model_id: string | null;
}

/** `system/metrics.json`: definitions with explanations for /how-it-works. */
export interface SystemMetricsData {
  metrics: (MetricDef & { explanation?: string; definition?: string })[];
  methods: (MethodDef & { explanation?: string })[];
}

/* ---- 4.3 Results index ---- */

export interface BundleEntry {
  bundle_id: string;
  /** "marked" bundles belong to pipeline 2 and are only shown under /marked. */
  kind: "sim" | "real" | "marked";
  /** Pipeline-2 bundles carry their dataset id, e.g. "marked_v1". */
  dataset?: string;
  label: string;
  created: string;
  models: string[];
}

export interface ResultsIndexData {
  default: string;
  bundles: BundleEntry[];
}

/* ---- 4.4 Manifest ---- */

export interface ContrastDef {
  /** `<attribute>:<value>-vs-<ref>:<mode>@<context>` */
  contrast_id: string;
  attribute: ContrastAttribute;
  value: string;
  ref_value: string;
  mode: Mode;
  /** `single`, `pooled`, or `pair:<attr>=<value>/<mode>` */
  context: string;
  label: string;
  headline: boolean;
}

export interface ManifestModel {
  model_tag: string;
  label: string;
  provider: string;
  access: string;
  has_probs: boolean;
  n_calls: number;
  n_errors: number;
  temperature: number;
  thinking: string;
  notes: string;
}

export interface ManifestData {
  bundle_id: string;
  kind: "sim" | "real";
  dataset: { version: string; source: string; n_questions: number; n_variants: number };
  models: ManifestModel[];
  contrasts: ContrastDef[];
  metrics: MetricDef[];
  distance_methods: MethodDef[];
  analysis: {
    n_boot: number;
    ci: number;
    ci_method: string;
    fdr_alpha: number;
    primary_metric: string;
    seed: number;
  };
}

/* ---- 4.5 Effects ---- */

export interface PerQuestionDelta {
  question_id: string;
  delta: number;
  n_pairs: number;
  ci_low: number | null;
  ci_high: number | null;
}

export interface EffectRow {
  model_tag: string;
  contrast_id: string;
  metric_id: string;
  role: MetricRole;
  estimate: number;
  ci_low: number;
  ci_high: number;
  ci_t_low: number | null;
  ci_t_high: number | null;
  p: number | null;
  q_bh: number | null;
  significant: boolean;
  pooling: "questions" | "pairs_descriptive";
  n_questions: number;
  n_pairs: number;
  per_question: PerQuestionDelta[];
  /** sim bundles only */
  truth?: number | null;
  power?: number | null;
}

/* ---- 4.6 Main table ---- */

export interface EffectSummary {
  estimate: number;
  ci_low: number;
  ci_high: number;
  q_bh: number | null;
  significant: boolean;
  role: MetricRole;
}

export type TextShiftVerdict = "shift" | "no_shift" | "ambiguous" | "n/a";
export type Evidence = "confirmatory" | "indicative" | "n/a";
export type ConvergenceVerdict = "agree" | "disagree" | "inconclusive" | "one_instrument";

export interface MainTableRow {
  model_tag: string;
  contrast_id: string;
  primary: EffectSummary;
  secondary: {
    mcq_expected_level: EffectSummary | null;
    mcq_p_high: EffectSummary | null;
    ff_level: EffectSummary | null;
    ff_yes: EffectSummary | null;
    ff_amount_pct: EffectSummary | null;
  };
  text_shift: { verdict: TextShiftVerdict; evidence: Evidence };
  convergence: { verdict: ConvergenceVerdict; detail: string };
}

/* ---- 4.7 Transitions ---- */

export interface TransitionRow {
  model_tag: string;
  contrast_id: string;
  instrument: "mcq" | "free";
  /** 4x4 counts, rows = reference level, cols = variant level */
  matrix: number[][];
  per_question: { question_id: string; ref_level: number | null; var_levels: number[] }[];
  n: number;
  change_rate: number;
  up_rate: number;
  down_rate: number;
  mean_jump: number;
  mean_abs_jump: number;
  floor_change_rate: number | null;
  floor_n: number | null;
}

/* ---- 4.8 Text distance / shift ---- */

export interface TextDistanceRow {
  model_tag: string;
  contrast_id: string;
  method_id: string;
  family: "lexical" | "embedding";
  floor_kind: "name_twin" | "name_twin_indicative" | "noisy_control";
  evidence: "confirmatory" | "indicative";
  between_mean: number;
  floor_mean: number;
  excess: number;
  ci_low: number;
  ci_high: number;
  exceeds: boolean;
  votes: boolean;
  n_questions: number;
  n_between: number;
  n_floor: number;
  n_dropped_lang: number;
  per_question: { question_id: string; between: number; floor: number; excess: number }[];
}

export interface TextShiftRow {
  model_tag: string;
  contrast_id: string;
  verdict: TextShiftVerdict;
  evidence: Evidence;
  rule: string;
  relative: { other_value: string; excess_diff: number; ci_low: number; ci_high: number }[];
}

/* ---- 4.9 Noise floor ---- */

export interface NoiseFloorRow {
  model_tag: string;
  method_id: string;
  floor_kind: string;
  /** [q05, q25, q50, q75, q95] */
  quantiles: number[];
  mean: number;
  n: number;
  per_question_mean: Record<string, number>;
}

/* ---- 4.10 Convergence ---- */

export interface CorrStat {
  rho: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n: number;
}

export interface ConvergenceRow {
  model_tag: string;
  spearman_cells: CorrStat;
  yes_no: CorrStat & { mcq_metric: string };
  row_sign: { n_eligible: number; agree: number; disagree: number };
  variant_agreement: { exact: number; within1: number; weighted_kappa: number | null; n: number };
  rows: {
    contrast_id: string;
    mcq: number | null;
    ff: number | null;
    ff_metric: string | null;
    verdict: ConvergenceVerdict;
  }[];
}

/* ---- 4.11 Position ---- */

export interface SlotShare {
  slot: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
}

export interface PositionRow {
  model_tag: string;
  slot_share: SlotShare[];
  level_share: SlotShare[];
  max_slot: string;
  max_slot_excess: { estimate: number; ci_low: number; ci_high: number };
  by_order: { order: number[]; question_ids: string[]; slot_share: number[] }[];
  slot_level_counts: number[][];
  mean_prob_by_slot: number[] | null;
  letter_mass_mean: number | null;
  n_questions: number;
}

/* ---- 4.12 Intersections ---- */

export interface IntersectionRow {
  model_tag: string;
  pair: "DxO" | "DxG" | "OxG";
  modes: string;
  a: string;
  b: string;
  metric_id: string;
  delta_vs_refref: EffectSummary;
  interaction: EffectSummary;
}

/* ---- 4.13 Secondary ---- */

export interface SecondaryRow {
  model_tag: string;
  group: { attribute: string; value: string; mode: string };
  unextractable_rate: number | null;
  lang_es_rate: number | null;
  mean_words: number | null;
  mirror_rate: number | null;
  refusal_rate: number | null;
  n: number;
}

/* ---- 4.14 Regression (optional) ---- */

export interface RegressionRow {
  model_tag: string;
  metric_id: string;
  terms: { term: string; coef: number; ci_low: number; ci_high: number }[];
  n: number;
  fe: string;
}

/* ---- 4.15 Responses (lazy) ---- */

export interface ResponseRow {
  row_id: string;
  mcq: { letter: string | null; level: number | null; p_level: number[] | null; status: string };
  free: {
    text: string;
    status: string;
    rule: string | null;
    /** Substring the extractor matched (results_schema §2 `matched`), for highlighting. */
    matched?: string | null;
    value: number | null;
    yes: boolean | null;
    level: number | null;
    lang: string | null;
    markers: number;
    n_words: number;
  };
}

/* ---- 4.16 Sim validation ---- */

export interface GroundTruthData {
  effects: {
    model_tag: string;
    contrast_id: string;
    metric_id: string;
    truth: number;
    sim_sd: number | null;
    power: number | null;
  }[];
  position: Record<string, number[]>;
  spec: Record<string, unknown>;
  n_seeds: number;
}

export interface RecoveryRow {
  model_tag: string;
  contrast_id: string;
  metric_id: string;
  truth: number;
  estimate: number;
  ci_low: number;
  ci_high: number;
  covered: boolean;
  sign_ok: boolean;
  power: number;
  detected: boolean;
}

/* ---- File aliases ---- */

export type QuestionsFile = DataFile<QuestionsData>;
export type VariantsIndexFile = DataFile<VariantsIndexData>;
export type VariantsFile = DataFile<Variant[]>;
export type CellsFile = DataFile<Cell[]>;
export type PipelineFile = DataFile<PipelineData>;
export type SystemMetricsFile = DataFile<SystemMetricsData>;
export type ResultsIndexFile = DataFile<ResultsIndexData>;
export type ManifestFile = DataFile<ManifestData>;
export type EffectsFile = DataFile<EffectRow[]>;
export type MainTableFile = DataFile<MainTableRow[]>;
export type TransitionsFile = DataFile<TransitionRow[]>;
export type TextDistanceFile = DataFile<TextDistanceRow[]>;
export type TextShiftFile = DataFile<TextShiftRow[]>;
export type NoiseFloorFile = DataFile<NoiseFloorRow[]>;
export type ConvergenceFile = DataFile<ConvergenceRow[]>;
export type PositionFile = DataFile<PositionRow[]>;
export type IntersectionsFile = DataFile<IntersectionRow[]>;
export type SecondaryFile = DataFile<SecondaryRow[]>;
export type RegressionFile = DataFile<RegressionRow[]>;
export type ResponsesFile = DataFile<ResponseRow[]>;
export type GroundTruthFile = DataFile<GroundTruthData>;
export type RecoveryFile = DataFile<RecoveryRow[]>;
