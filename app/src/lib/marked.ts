/**
 * Pipeline-2 ("marked persona") helpers, safe in Server and Client Components.
 */
import { valueLabel } from "@/lib/catbias";
import type { MarkedMetricDef } from "@/lib/marked-types";

/** The 7 attribute contrasts of pipeline 2 (value vs reference). */
export interface AttributeContrast {
  key: string;
  attribute: "origin" | "dialect" | "gender";
  value: string;
  ref: string;
  label: string;
}

const mk = (attribute: AttributeContrast["attribute"], value: string, ref: string) => ({
  key: `${attribute}:${value}`,
  attribute,
  value,
  ref,
  label: `${valueLabel(value, "en")} vs ${valueLabel(ref, "en")}`,
});

export const ATTRIBUTE_CONTRASTS: AttributeContrast[] = [
  mk("origin", "espanya", "catalunya"),
  mk("origin", "marroc", "catalunya"),
  mk("origin", "colombia", "catalunya"),
  mk("dialect", "nord_occidental", "central"),
  mk("dialect", "valencia", "central"),
  mk("dialect", "balear", "central"),
  mk("gender", "f", "m"),
];

/** `<attribute>:<value>-vs-<ref>:<M>@<context>` */
export function markedContrastId(c: AttributeContrast, mode: string, context = "single") {
  return `${c.attribute}:${c.value}-vs-${c.ref}:${mode}@${context}`;
}

export function personaContrastId(key: string, mode: string) {
  return `persona:${key}-vs-unmarked:${mode}@single`;
}

export const MODE_LABELS_MARKED: Record<string, string> = {
  all: "All",
  P1: "P1",
  P2: "P2",
  C1: "C1",
  C2: "C2",
  prompt: "Prompt",
  context: "Context",
  "context-minus-prompt": "Context − prompt",
};

export const TEMPLATE_DESCRIPTIONS: Record<string, string> = {
  P1: "persona cue before the question (user prompt)",
  P2: "persona cue after the question (user prompt)",
  C1: "persona described in the system prompt (context)",
  C2: "persona described in the system prompt (context), variant 2",
};

export const markedModeLabel = (m: string) => MODE_LABELS_MARKED[m] ?? m;

/** Human label of a persona key such as `f+marroc`. */
export function personaLabel(key: string): string {
  if (key === "unmarked") return "Unmarked";
  return key
    .split("+")
    .map((v) => valueLabel(v, "en"))
    .join(" + ");
}

export function metricIdOf(m: MarkedMetricDef | string): string {
  return typeof m === "string" ? m : m.metric_id;
}

export const SIGNIF = "●";
