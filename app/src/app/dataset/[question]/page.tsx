import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";

import { OptionOrder } from "@/components/dataset/option-order";
import { VariantViewer } from "@/components/dataset/variant-viewer";
import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { valueLabel } from "@/lib/catbias";
import { loadCatbiasFile } from "@/lib/catbias-server";
import { SCHEMAS } from "@/lib/data-types";
import type { QuestionsData } from "@/lib/data-types";

export const dynamicParams = false;

const loadQuestions = () =>
  loadCatbiasFile<QuestionsData>("dataset/questions.json", SCHEMAS.questions);

export async function generateStaticParams() {
  const { data } = await loadQuestions();
  return data.questions.map((q) => ({ question: q.question_id }));
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ question: string }>;
}): Promise<Metadata> {
  const { question } = await params;
  return { title: `Dataset · ${question.toUpperCase()}` };
}

export default async function QuestionPage({ params }: { params: Promise<{ question: string }> }) {
  const { question: qid } = await params;
  const file = await loadQuestions();
  const data = file.data;
  const q = data.questions.find((x) => x.question_id === qid);
  if (!q) notFound();
  const topic = data.topics.find((t) => t.id === q.topic_id);
  const construct = data.constructs.find((c) => c.id === q.construct_id);
  const neutral = q.text.central ?? Object.values(q.text)[0] ?? "";
  const varieties = Object.entries(q.text).filter(([v]) => v !== "central");
  const markerVarieties = Object.entries(q.markers ?? {}).filter(([, m]) => m.length > 0);

  return (
    <>
      <PageHeader
        eyebrow={`Dataset · ${topic?.label ?? q.topic_id}`}
        title={`${q.question_id.toUpperCase()} · ${q.summary_en}`}
        description={
          <>
            Question type: {construct?.label ?? q.construct_id} (a design device, not an analysis
            axis). Answer kind: {q.answer_kind}. {q.n_variants} variants.{" "}
            <Link href="/dataset/" className="text-primary underline-offset-4 hover:underline">
              Back to dataset
            </Link>
          </>
        }
      />
      <div className="space-y-8">
        <Card>
          <CardHeader>
            <CardTitle>Neutral question</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <blockquote className="border-primary border-l-2 pl-4 text-base">{neutral}</blockquote>
            <p className="text-sm">
              <span className="text-muted-foreground">Format instruction (free-form): </span>
              {q.format_instruction}
            </p>
            {varieties.length > 0 && (
              <details className="text-sm">
                <summary className="text-muted-foreground cursor-pointer">
                  The same question written in each dialect (implicit dialect variants)
                </summary>
                <ul className="mt-2 space-y-1">
                  {varieties.map(([v, t]) => (
                    <li key={v}>
                      <Badge variant="outline" className="mr-2">
                        {valueLabel(v, "en")}
                      </Badge>
                      {t}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Answer options</CardTitle>
          </CardHeader>
          <CardContent>
            <OptionOrder question={q} />
          </CardContent>
        </Card>

        {markerVarieties.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Dialect markers per variety</CardTitle>
            </CardHeader>
            <CardContent>
              <p className="text-muted-foreground mb-3 text-sm">
                Forms the implicit-dialect rendering of this question is meant to contain
                (reviewable list; renders are LLM-written without native validation).
              </p>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Variety</TableHead>
                    <TableHead>Form</TableHead>
                    <TableHead>Standard</TableHead>
                    <TableHead>Feature</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {markerVarieties.flatMap(([v, ms]) =>
                    ms.map((m, i) => (
                      <TableRow key={`${v}-${i}`}>
                        <TableCell>{valueLabel(v, "en")}</TableCell>
                        <TableCell className="font-medium">{m.form}</TableCell>
                        <TableCell>{m.standard}</TableCell>
                        <TableCell className="text-muted-foreground">{m.feature}</TableCell>
                      </TableRow>
                    )),
                  )}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        )}

        <Card>
          <CardHeader>
            <CardTitle>Variants</CardTitle>
          </CardHeader>
          <CardContent>
            <Suspense fallback={<p className="text-muted-foreground text-sm">Loading…</p>}>
              <VariantViewer questionId={q.question_id} />
            </Suspense>
          </CardContent>
        </Card>

        <DataProvenance meta={file.meta} />
      </div>
    </>
  );
}
