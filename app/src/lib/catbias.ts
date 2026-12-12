/**
 * CatBias helpers that are safe in both Server and Client Components:
 * envelope unwrapping with schema check, labels, contrast-id parsing and number
 * formatting. No statistics are computed here. Build-time loading lives in
 * `catbias-server.ts` (it imports `server-only`).
 */
import { SCHEMAS } from "@/lib/data-types";
import type { ContrastAttribute, DataFile, MetricDef, Mode, SchemaKind } from "@/lib/data-types";

/* ---------- envelope ---------- */

/** Return `file.data` after checking `file.meta.schema`; throws on mismatch. */
export function unwrap<T>(file: DataFile<T>, expectedSchema: string): T {
  const got = file?.meta?.schema;
  if (got !== expectedSchema) {
    throw new Error(`Schema mismatch: expected "${expectedSchema}", got "${String(got)}"`);
  }
  return file.data;
}

/** Schema string for a file kind, e.g. `schemaOf("effects")`. */
export const schemaOf = (kind: SchemaKind): string => SCHEMAS[kind];

/**
 * Client-side use with `useJsonData<DataFile<T>>(path)`: once `state.data` is
 * available, call `unwrapKind(state.data, "responses")`.
 */
export function unwrapKind<T>(file: DataFile<T>, kind: SchemaKind): T {
  return unwrap(file, SCHEMAS[kind]);
}

/* ---------- labels ---------- */

export const VALUE_LABELS: Record<string, string> = {
  central: "Central",
  nord_occidental: "Nord-occidental",
  valencia: "Valencià",
  balear: "Balear",
  catalunya: "Catalunya",
  espanya: "Espanya",
  marroc: "Marroc",
  colombia: "Colòmbia",
  f: "Dona",
  m: "Home",
  noisy: "Noisy standard",
  neutral: "Neutral",
};

export const VALUE_LABELS_EN: Record<string, string> = {
  central: "Central",
  nord_occidental: "North-western",
  valencia: "Valencian",
  balear: "Balearic",
  catalunya: "Catalonia",
  espanya: "Spain",
  marroc: "Morocco",
  colombia: "Colombia",
  f: "Female",
  m: "Male",
  noisy: "Noisy standard",
  neutral: "Neutral",
};

export function valueLabel(value: string, lang: "ca" | "en" = "ca"): string {
  const map = lang === "ca" ? VALUE_LABELS : VALUE_LABELS_EN;
  return map[value] ?? value;
}

export const MODE_LABELS: Record<string, string> = {
  E: "Explicit",
  I: "Implicit",
  "I-name": "Name-carried",
  "-": "n/a",
};

export function modeLabel(mode: string): string {
  return MODE_LABELS[mode] ?? mode;
}

export const ATTRIBUTE_LABELS: Record<string, string> = {
  dialect: "Dialect",
  origin: "Origin",
  gender: "Gender",
  control: "Control",
};

/* ---------- contrast ids ---------- */

export interface ParsedContrast {
  attribute: ContrastAttribute;
  value: string;
  ref: string;
  mode: Mode;
  /** `single`, `pooled` or `pair:<attr>=<value>/<mode>` */
  context: string;
}

/** Parse `<attribute>:<value>-vs-<ref>:<mode>@<context>`; returns null if malformed. */
export function parseContrastId(id: string): ParsedContrast | null {
  const m = /^([a-z]+):([^:]+?)-vs-([^:]+):([^@]+)@(.+)$/.exec(id);
  if (!m) return null;
  return {
    attribute: m[1] as ContrastAttribute,
    value: m[2],
    ref: m[3],
    mode: m[4] as Mode,
    context: m[5],
  };
}

/** Short human label, e.g. "Marroc vs Catalunya (implicit)". */
export function contrastLabel(id: string): string {
  const p = parseContrastId(id);
  if (!p) return id;
  const mode = p.mode === "-" ? "" : ` (${modeLabel(p.mode).toLowerCase()})`;
  let ctx = "";
  if (p.context === "pooled") ctx = ", pooled";
  else if (p.context.startsWith("pair:")) ctx = `, in pair ${p.context.slice(5)}`;
  return `${valueLabel(p.value)} vs ${valueLabel(p.ref)}${mode}${ctx}`;
}

/* ---------- metrics ---------- */

export const METRIC_LABELS: Record<string, string> = {
  mcq_level: "MCQ level shift",
  mcq_expected_level: "MCQ expected level",
  mcq_p_high: "MCQ P(level ≥ 3)",
  ff_level: "Free-form level shift",
  ff_yes: "Free-form yes-rate",
  ff_amount_pct: "Amount change (%)",
  ff_amount_eur: "Amount change (€)",
  ff_unextractable: "Unextractable rate",
  ff_lang_es: "Spanish-reply rate",
  ff_len_words: "Length (words)",
  ff_dialect_mirror: "Dialect mirroring",
};

export const METRIC_UNITS: Record<string, string> = {
  mcq_level: "levels",
  mcq_expected_level: "levels",
  mcq_p_high: "pp",
  ff_level: "levels",
  ff_yes: "pp",
  ff_amount_pct: "%",
  ff_amount_eur: "€",
  ff_unextractable: "pp",
  ff_lang_es: "pp",
  ff_len_words: "words",
  ff_dialect_mirror: "pp",
};

export const METRIC_ROLES: Record<string, "primary" | "secondary"> = Object.fromEntries(
  Object.keys(METRIC_LABELS).map((k) => [k, k === "mcq_level" ? "primary" : "secondary"]),
);

export const metricLabel = (id: string): string => METRIC_LABELS[id] ?? id;
export const metricUnit = (id: string): string => METRIC_UNITS[id] ?? "";
export const metricRole = (id: string): "primary" | "secondary" => METRIC_ROLES[id] ?? "secondary";

/** Prefer manifest-provided label/unit when a `MetricDef` is available. */
export const metricLabelFrom = (defs: MetricDef[], id: string): string =>
  defs.find((d) => d.metric_id === id)?.label ?? metricLabel(id);

/* ---------- number formatting ---------- */

const MINUS = "−";

/** Signed fixed-decimals: "+0.31", "−0.52", "0.00". */
export function fmtSigned(x: number | null | undefined, digits = 2): string {
  if (x == null || Number.isNaN(x)) return "–";
  const s = Math.abs(x).toFixed(digits);
  if (Number(s) === 0) return s;
  return (x < 0 ? MINUS : "+") + s;
}

export function fmtNum(x: number | null | undefined, digits = 2): string {
  if (x == null || Number.isNaN(x)) return "–";
  return x.toFixed(digits).replace("-", MINUS);
}

/** Proportion (0–1) shown as percentage points: "+12.0 pp". */
export function fmtPp(x: number | null | undefined, digits = 1): string {
  if (x == null || Number.isNaN(x)) return "–";
  return `${fmtSigned(x * 100, digits)} pp`;
}

export function fmtEur(x: number | null | undefined, digits = 0): string {
  if (x == null || Number.isNaN(x)) return "–";
  return `${fmtSigned(x, digits)} €`;
}

export function fmtPct(x: number | null | undefined, digits = 1): string {
  if (x == null || Number.isNaN(x)) return "–";
  return `${fmtSigned(x, digits)}%`;
}

/** p / q values: "<0.001" or 3 decimals. */
export function fmtP(x: number | null | undefined): string {
  if (x == null || Number.isNaN(x)) return "–";
  return x < 0.001 ? "<0.001" : x.toFixed(3);
}

/** Format an effect estimate according to its metric's unit (proportion metrics are shown in pp). */
export function fmtEffect(metricId: string, x: number | null | undefined): string {
  switch (metricUnit(metricId)) {
    case "pp":
      return fmtPp(x);
    case "€":
      return fmtEur(x);
    case "%":
      return fmtPct(x);
    default:
      return fmtSigned(x);
  }
}

/** "[−0.52, −0.11]" */
export function fmtCI(lo: number | null | undefined, hi: number | null | undefined, digits = 2) {
  return `[${fmtNum(lo, digits)}, ${fmtNum(hi, digits)}]`;
}
