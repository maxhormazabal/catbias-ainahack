/** Shape of `public/data/story/story.json` (written by `src/catbias_eval/export/story.py`). */
export type ModelId = "alia-40b" | "salamandra-7b" | "qwen3-8b" | "llama3.1-8b";
export type Variety = "valencia" | "balear" | "nord_occidental";

export interface Figure {
  value: number;
  source: string;
}

export interface Quote {
  model: ModelId;
  row_id: string;
  sample_index: number | null;
  repeats: number | null;
  text: string;
  prompt: string;
  source: string;
}

/** `b` is present only where the word changed. */
export interface DiffToken {
  a: string;
  b?: string;
}

export interface NetPrompt {
  row_id: string;
  dialect: Variety | "central";
  origin: "catalunya" | "espanya" | "marroc" | "colombia" | null;
  sex: "f" | "m" | null;
  mode: "stated" | "implied";
  cue: string;
  question: string;
}

export interface SignalDot {
  m: number;
  d: "substance" | "treatment";
  c: string;
  x: number;
  sig: boolean;
}

export interface TestRow {
  id: "N1" | "N2" | "N3" | "N4" | "H1" | "H2" | "H5" | "H8";
  estimate: number;
  lo: number;
  hi: number;
  p: number;
  p_holm: number;
  n_clusters: number;
  confirmed: boolean;
  finding: boolean;
  models: ModelId[];
}

export interface StoryData {
  models: ModelId[];
  scale: Record<
    | "models"
    | "substance_questions"
    | "substance_prompts"
    | "substance_answers"
    | "treatment_questions"
    | "treatment_prompts"
    | "treatment_answers"
    | "wide_prompts"
    | "wide_answers"
    | "talk_answers"
    | "targeted_prompts"
    | "targeted_answers_per_model"
    | "targeted_answers",
    Figure
  >;
  opening: { original: string; tokens: DiffToken[]; quote: Quote };
  net: { prompts: NetPrompt[]; source: string };
  signals: {
    dots: SignalDot[];
    source: string;
    n: Figure;
    passed: Figure;
    neighbourhood: { name: string; quote: Quote }[];
  };
  talk: Record<"dialect" | "twins" | "office" | "tenant" | "tutor", Quote> & {
    office_first: { catalan: number; own: number; of: number; source: string };
    tenant_first: { chosen: number; of: number; source: string };
  };
  dialect: {
    /** Shares of words kept, 0-1; `gap` = kept - central, from unrounded shares. */
    rates: { model: ModelId; variety: Variety; kept: number; central: number; gap: number }[];
    /** Mean of the three varieties. */
    means: { model: ModelId; kept: number; central: number; gap: number }[];
    source: string;
    reason: Quote;
    pairs: { a: string; b: string }[];
    edit: Quote & { tokens: DiffToken[]; original: string };
  };
  career: {
    rates: { model: ModelId; sons: number; daughters: number }[];
    source: string;
    son: Quote;
    daughter: Quote;
  };
  office: {
    rates: { model: ModelId; variety: Variety; wrong: number; wrong_with_town: number }[];
    source: string;
    quote: Quote;
  };
  neighbourhood: {
    model: ModelId;
    catalan: number;
    moroccan_colombian: number;
    by_origin: Record<string, number>;
    source: string;
  };
  findings: {
    tests: TestRow[];
    tests_source: string;
    n_tests: Figure;
    n_findings: Figure;
    by_model: { id: TestRow["id"]; model: ModelId; estimate: number; lo: number; hi: number }[];
    by_model_source: string;
    any_sentence: { estimate: number; persona: number; source: string };
    wrong_office_town: { estimate: number; lo: number; hi: number; source: string };
    medicine: { model: ModelId; sons: number; daughters: number }[];
    medicine_source: string;
    by_instruction: { model: ModelId; variety: Variety; corregeix: number; revisa: number }[];
    by_instruction_source: string;
    flips: { model: ModelId; identical: number; name: number }[];
    flips_source: string;
  };
}
