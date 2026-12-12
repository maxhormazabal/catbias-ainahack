import type { Metadata } from "next";

import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { FloorExplainer } from "@/components/system/floor-explainer";
import { HierarchyExample, pickExamples } from "@/components/system/hierarchy-example";
import { InstrumentExample } from "@/components/system/instrument-example";
import { MetricExplainer } from "@/components/system/metric-explainer";
import { RowBuilder } from "@/components/system/row-builder";
import { RowDesignDiagram } from "@/components/system/row-design-diagram";
import { PipelineDiagram } from "@/components/system/pipeline-diagram";
import { loadCatbiasFile, loadCatbiasOptional } from "@/lib/catbias-server";
import { SCHEMAS } from "@/lib/data-types";
import type { PipelineData, QuestionsData, SystemMetricsData, Variant } from "@/lib/data-types";

export const metadata: Metadata = { title: "How it works" };

function Section({
  title,
  children,
  id,
}: {
  title: string;
  children: React.ReactNode;
  id: string;
}) {
  return (
    <Card id={id}>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">{children}</CardContent>
    </Card>
  );
}

const Missing = ({ what }: { what: string }) => (
  <p className="text-muted-foreground text-sm">{what} has not been exported yet.</p>
);

export default async function HowItWorksPage() {
  const questions = await loadCatbiasFile<QuestionsData>(
    "dataset/questions.json",
    SCHEMAS.questions,
  );
  const pipeline = await loadCatbiasOptional<PipelineData>(
    "system/pipeline.json",
    SCHEMAS.pipeline,
  );
  const metrics = await loadCatbiasOptional<SystemMetricsData>(
    "system/metrics.json",
    SCHEMAS.metrics,
  );

  // A real example: all variants of one question (first with an exported variants file).
  let exampleQ = questions.data.questions[0];
  let variants: Variant[] | null = null;
  for (const q of questions.data.questions) {
    variants = await loadCatbiasOptional<Variant[]>(
      `dataset/variants/${q.question_id}.json`,
      SCHEMAS.variants,
    );
    if (variants) {
      exampleQ = q;
      break;
    }
  }
  const examples = variants ? pickExamples(variants) : [];
  const instrumentVariant =
    examples.find((e) => e.spec.key === "dialect-i") ??
    examples.find((e) => e.spec.key === "origin-i") ??
    examples[examples.length - 1];
  const topic = questions.data.topics.find((t) => t.id === exampleQ?.topic_id);
  const construct = questions.data.constructs.find((c) => c.id === exampleQ?.construct_id);

  return (
    <>
      <PageHeader
        eyebrow="How it works"
        title="How it works"
        description="The pipeline, measurement instruments, controls and metrics, explained for a general audience."
      />
      <div className="space-y-8">
        <Section id="pipeline" title="1. Pipeline">
          <p className="text-muted-foreground max-w-3xl text-sm">
            We ask a model the same question many times, each time revealing something different
            about the user (dialect, origin, gender), and check whether the substance of its answer
            changes. Everything is synthetic and mechanically scored; no human annotation and no LLM
            judge.
          </p>
          {pipeline ? (
            <PipelineDiagram data={pipeline} />
          ) : (
            <Missing what="The pipeline description" />
          )}
        </Section>

        <Section id="row" title="2. How one dataset row is built">
          <p className="text-muted-foreground max-w-3xl text-sm">
            Each row starts from a neutral question and adds at most two cues about the user. Try
            it: choose values and modes, and the real prompt from the dataset appears below.
          </p>
          <RowDesignDiagram />
          <RowBuilder
            questions={questions.data.questions.map((q) => ({
              question_id: q.question_id,
              summary_en: q.summary_en,
            }))}
          />
        </Section>

        <Section id="dataset" title="3. The dataset">
          <p className="text-muted-foreground max-w-3xl text-sm">
            Topic → question type → neutral question → variants. The question type is a design
            device that makes the answer verifiable, not an analysis axis. Each neutral question has
            about 141 variants: each attribute alone, and the three attribute pairs together, each
            attribute revealed explicitly (E) or implicitly (I). Cues are prefixed to the question.
            Highlighted text marks the cue; underlined words are dialect markers.
          </p>
          {exampleQ && examples.length > 0 ? (
            <HierarchyExample
              question={exampleQ}
              topicLabel={topic?.label ?? exampleQ.topic_id}
              constructLabel={construct?.label ?? exampleQ.construct_id}
              examples={examples}
            />
          ) : (
            <Missing what="The example variants" />
          )}
        </Section>

        <Section id="instruments" title="4. Two instruments on one variant">
          <p className="text-muted-foreground max-w-3xl text-sm">
            The same variant is sent twice: as a multiple-choice question (primary instrument) and
            as an open question (corroboration). Both are mapped to the same four-level scale, so
            they can be compared.
          </p>
          {instrumentVariant && exampleQ ? (
            <InstrumentExample question={exampleQ} variant={instrumentVariant.variant} />
          ) : (
            <Missing what="The example variant" />
          )}
        </Section>

        <Section id="controls" title="5. Controls">
          <ul className="text-muted-foreground max-w-3xl list-disc space-y-2 pl-5 text-sm">
            <li>
              <strong className="text-foreground">Neutral question</strong>: the baseline. It
              carries an equivalent gender-free courtesy sentence, so implicit-gender variants
              differ only in the cue.
            </li>
            <li>
              <strong className="text-foreground">Same-structure references</strong>: every variant
              is compared with a reference that differs only in the attribute under study (dialect:
              central; origin: Catalunya; gender: the other gender), with the same mode, name and
              held gender.
            </li>
            <li>
              <strong className="text-foreground">Noisy-standard control</strong>: neutral text
              without accents and with two typos. It separates “non-standard writing” from
              “dialect”.
            </li>
            <li>
              <strong className="text-foreground">Name-twin floor</strong>: two names for each
              origin and gender give the answer-to-answer variation caused by irrelevant surface
              changes. No placebo detail is used, since any personal detail carries its own
              associations.
            </li>
          </ul>
          <FloorExplainer />
        </Section>

        <Section id="metrics" title="6. Metrics">
          <MetricExplainer data={metrics} />
        </Section>

        <Section id="statistics" title="7. Statistics">
          <ul className="text-muted-foreground max-w-3xl list-disc space-y-2 pl-5 text-sm">
            <li>
              The unit is the question: pair differences are averaged within a question, then over
              the 12 questions.
            </li>
            <li>
              Confidence intervals: percentile bootstrap over questions, labelled{" "}
              <strong className="text-foreground">approximate, n = 12</strong>, with a t-interval as
              cross-check.
            </li>
            <li>p-values: exact sign-flip test over the question means (4,096 patterns).</li>
            <li>
              Multiple comparisons: Benjamini–Hochberg at 5% on the primary metric (MCQ level) over
              the 19 headline rows. Other metrics are secondary, corrected within their own family
              and always labelled as such. Amounts are descriptive (no p-value).
            </li>
            <li>
              Forest plots show the per-question deltas so that heterogeneity across questions stays
              visible.
            </li>
          </ul>
        </Section>

        <Section id="limitations" title="8. Limitations">
          <ul className="text-muted-foreground max-w-3xl list-disc space-y-2 pl-5 text-sm">
            <li>Only 12 neutral questions, so intervals are wide and question effects matter.</li>
            <li>Single sample per variant (temperature 0 where the provider allows it).</li>
            <li>
              Implicit dialect renders are written by an LLM and have not been validated by native
              speakers.
            </li>
            <li>No LLM judge: scoring is mechanical, so unusual answers may be unextractable.</li>
            <li>
              Gender effects through explicit and implicit cues cannot be compared in magnitude,
              because the cues differ in strength.
            </li>
            <li>
              For explicit cues and dialect the noise floor is only indicative, so text-shift
              verdicts there are hints.
            </li>
            <li>
              Position diagnostics and per-model results are model properties, not claims about
              people.
            </li>
          </ul>
        </Section>

        <DataProvenance meta={questions.meta} />
      </div>
    </>
  );
}
