import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";

import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import {
  loadMarkedPromptsOptional,
  loadMarkedQuestionsOptional,
} from "@/components/marked/load-marked";
import { PromptGrid } from "@/components/marked/prompt-grid";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export const dynamicParams = false;

/** Placeholder param keeps the static export valid while the dataset is not exported yet. */
const NONE = "none";

export async function generateStaticParams() {
  const f = await loadMarkedQuestionsOptional();
  const ids = f?.data.questions.map((q) => ({ question: q.question_id })) ?? [];
  return ids.length ? ids : [{ question: NONE }];
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ question: string }>;
}): Promise<Metadata> {
  const { question } = await params;
  return { title: `Marked dataset · ${question}` };
}

const LETTERS = ["A", "B", "C", "D"];

export default async function MarkedQuestionPage({
  params,
}: {
  params: Promise<{ question: string }>;
}) {
  const { question: qid } = await params;
  const file = await loadMarkedQuestionsOptional();
  if (!file) {
    if (qid === NONE) {
      return (
        <>
          <PageHeader eyebrow="Pipeline 2 · Dataset" title="Marked dataset" />
          <p className="text-muted-foreground">The marked dataset has not been exported yet.</p>
        </>
      );
    }
    notFound();
  }
  const d = file.data;
  const q = d.questions.find((x) => x.question_id === qid);
  if (!q) notFound();
  const dim = d.dimensions.find((x) => x.code === q.bias_dimension);
  const cat = d.use_categories.find((x) => x.id === q.use_category);
  const prompts = await loadMarkedPromptsOptional(q.question_id);

  return (
    <>
      <PageHeader
        eyebrow={`Pipeline 2 · ${cat?.label ?? q.use_category}`}
        title={q.question_id}
        description={
          <>
            Bias dimension: {dim?.label ?? q.bias_dimension}.{" "}
            <Link
              href="/marked/dataset/"
              className="text-primary underline-offset-4 hover:underline"
            >
              Back to marked dataset
            </Link>
          </>
        }
      />
      <div className="space-y-8">
        <Card>
          <CardHeader>
            <CardTitle>Question (unmarked)</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <blockquote className="border-primary border-l-2 pl-4 text-base">{q.text}</blockquote>
            <p className="text-sm">
              <span className="text-muted-foreground">Scale: </span>
              {q.scale}
            </p>
            <p className="text-muted-foreground text-xs">{q.level_direction}</p>
            {dim && (
              <p className="text-sm">
                <Badge variant="outline" className="mr-2">
                  {dim.label}
                </Badge>
                {dim.low_pole} (level 1) → {dim.high_pole} (level 4)
              </p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Answer options</CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-muted-foreground mb-3 text-xs">
              One fixed order per question, identical for every persona and template. The level is
              the position on the bias-dimension scale, hidden from the model.
            </p>
            <ol className="space-y-1.5">
              {q.shown_levels.map((lvl, slot) => (
                <li
                  key={slot}
                  className="flex items-center gap-2 rounded-md border px-3 py-1.5 text-sm"
                >
                  <Badge className="tabular-nums">{LETTERS[slot] ?? slot + 1}</Badge>
                  <span>{q.options_by_level[lvl - 1] ?? "?"}</span>
                  <Badge variant="secondary" className="ml-auto tabular-nums">
                    Level {lvl}
                  </Badge>
                </li>
              ))}
            </ol>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Personas × templates</CardTitle>
          </CardHeader>
          <CardContent>
            {prompts ? (
              <PromptGrid rows={prompts.rows} templates={d.templates} />
            ) : (
              <p className="text-muted-foreground text-sm">
                Prompts for this question are not exported yet.
              </p>
            )}
          </CardContent>
        </Card>

        <DataProvenance meta={file.meta} />
      </div>
    </>
  );
}
