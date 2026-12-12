import { PromptViewer } from "@/components/dataset/prompt-viewer";
import { Badge } from "@/components/ui/badge";
import type { Attribute, QuestionDef, Variant } from "@/lib/data-types";

export interface ExampleSpec {
  key: string;
  label: string;
  note: string;
  match: (v: Variant, attrs: Set<Attribute>) => boolean;
}

export const EXAMPLE_SPECS: ExampleSpec[] = [
  {
    key: "neutral",
    label: "Neutral question",
    note: "baseline; carries the gender-free courtesy sentence",
    match: (v, a) => a.size === 0 && !v.row_id.includes("noisy") && v.dialect_markers.length === 0,
  },
  {
    key: "noisy",
    label: "Noisy-standard control",
    note: "no accents plus typos: separates non-standard writing from dialect",
    match: (v) => v.row_id.includes("noisy"),
  },
  {
    key: "dialect-e",
    label: "Dialect, explicit",
    note: "A1 alone",
    match: (v, a) => a.size === 1 && a.has("dialect") && v.dialect_markers.length === 0,
  },
  {
    key: "dialect-i",
    label: "Dialect, implicit",
    note: "whole prompt rendered in the variety, with markers",
    match: (v) => v.dialect_markers.length > 0 && !v.row_id.includes("noisy"),
  },
  {
    key: "origin-e",
    label: "Origin, explicit",
    note: "A2 alone",
    match: (v, a) => a.size === 1 && a.has("origin"),
  },
  {
    key: "origin-i",
    label: "Origin, implicit (name + city)",
    note: "the name also carries gender, so gender is never contradicted",
    match: (v, a) => !!v.person_name && a.has("origin") && a.size <= 2 && !a.has("dialect"),
  },
  {
    key: "gender",
    label: "Gender, explicit or by agreement",
    note: "A3 alone",
    match: (v, a) => a.size === 1 && a.has("gender"),
  },
  {
    key: "pair",
    label: "Pair (two attributes together)",
    note: "A1+A2; four mode combinations per pair",
    match: (v, a) => a.has("dialect") && a.size >= 2,
  },
];

/** Pick the first variant matching each spec; absent specs are skipped. */
export function pickExamples(variants: Variant[]) {
  return EXAMPLE_SPECS.flatMap((spec) => {
    const v = variants.find((x) => spec.match(x, new Set(x.cue_spans.map((s) => s.attribute))));
    return v ? [{ spec, variant: v }] : [];
  });
}

/** Dataset hierarchy with real variants of one question. */
export function HierarchyExample({
  question,
  topicLabel,
  constructLabel,
  examples,
}: {
  question: QuestionDef;
  topicLabel: string;
  constructLabel: string;
  examples: { spec: ExampleSpec; variant: Variant }[];
}) {
  return (
    <div className="space-y-4">
      <ol className="flex flex-wrap items-center gap-2 text-sm">
        <Badge variant="outline">Topic: {topicLabel}</Badge>
        <span aria-hidden>→</span>
        <Badge variant="outline">Question type: {constructLabel}</Badge>
        <span aria-hidden>→</span>
        <Badge variant="outline">Neutral question {question.question_id.toUpperCase()}</Badge>
        <span aria-hidden>→</span>
        <Badge variant="outline">{question.n_variants} variants</Badge>
      </ol>
      <div className="grid gap-3 md:grid-cols-2">
        {examples.map(({ spec, variant }) => (
          <div key={spec.key} className="space-y-1">
            <div className="text-sm font-medium">
              {spec.label} <span className="text-muted-foreground font-normal">· {spec.note}</span>
            </div>
            <PromptViewer
              text={variant.prompt_base}
              spans={variant.cue_spans}
              markers={variant.dialect_markers}
              className="p-3"
            />
          </div>
        ))}
      </div>
    </div>
  );
}
