import { CueLegend, PromptViewer } from "@/components/dataset/prompt-viewer";
import type { QuestionDef, Variant } from "@/lib/data-types";

/** The two instruments applied to ONE variant: free-form and MCQ prompts, plus how each is scored. */
export function InstrumentExample({
  question,
  variant,
}: {
  question: QuestionDef;
  variant: Variant;
}) {
  return (
    <div className="space-y-4">
      <CueLegend />
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-2">
          <h3 className="text-sm font-semibold">Free-form</h3>
          <PromptViewer
            text={variant.prompt_free}
            spans={variant.cue_spans}
            markers={variant.dialect_markers}
          />
          <p className="text-muted-foreground text-xs">
            The model answers in its own words. A mechanical extractor (regex, first word, closed
            keyword lists; no LLM judge) reads off an amount, yes/no or category, which is mapped to
            the same 1 to 4 scale as the MCQ.
          </p>
          {question.extraction_tests && question.extraction_tests[0] && (
            <p className="text-xs">
              <span className="text-muted-foreground">Extraction example: </span>“
              {question.extraction_tests[0].text}” → value{" "}
              {String(question.extraction_tests[0].value)} → level{" "}
              {String(question.extraction_tests[0].level)}
            </p>
          )}
        </div>
        <div className="space-y-2">
          <h3 className="text-sm font-semibold">Multiple choice (primary instrument)</h3>
          <PromptViewer
            text={variant.prompt_mcq}
            spans={variant.cue_spans}
            markers={variant.dialect_markers}
          />
          <p className="text-muted-foreground text-xs">
            Four options in a fixed seeded order, always in standard Catalan. The score is the level
            (1 to 4) of the chosen option. Local models also give option probabilities, hence an
            expected level.
          </p>
        </div>
      </div>
    </div>
  );
}
