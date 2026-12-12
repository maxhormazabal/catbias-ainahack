import type { Metadata } from "next";

import { QuestionTree } from "@/components/dataset/question-tree";
import { VariantTable } from "@/components/dataset/variant-table";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { RowDesignDiagram } from "@/components/system/row-design-diagram";
import { DataProvenance } from "@/components/data-provenance";
import { loadCatbiasFile, loadCatbiasOptional } from "@/lib/catbias-server";
import { SCHEMAS } from "@/lib/data-types";
import type { Cell, QuestionsData, VariantsIndexData } from "@/lib/data-types";

export const metadata: Metadata = { title: "Dataset" };

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg border p-4">
      <div className="text-2xl font-semibold tabular-nums">{value}</div>
      <div className="text-muted-foreground text-xs">{label}</div>
    </div>
  );
}

export default async function DatasetPage() {
  const qFile = await loadCatbiasFile<QuestionsData>("dataset/questions.json", SCHEMAS.questions);
  const q = qFile.data;
  const index = await loadCatbiasOptional<VariantsIndexData>(
    "dataset/variants_index.json",
    SCHEMAS.variants_index,
  );
  const cells = await loadCatbiasOptional<Cell[]>("dataset/cells.json", SCHEMAS.cells);

  const fam = index ? index.columns.indexOf("primary_family") : -1;
  const famCount = (name: string) =>
    index && fam >= 0 ? index.rows.filter((r) => r[fam] === name).length : null;
  const nVariants = index ? index.rows.length : q.questions.reduce((s, x) => s + x.n_variants, 0);

  return (
    <>
      <PageHeader
        eyebrow="Dataset"
        title="Dataset"
        description="Explore the benchmark: topics → question types → questions → variants, with their cues and dialect markers."
      />
      <div className="space-y-8">
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <Stat label="topics" value={q.topics.length} />
          <Stat label="neutral questions" value={q.questions.length} />
          <Stat label="variants" value={nVariants.toLocaleString("en")} />
          <Stat label="cells" value={cells ? cells.length.toLocaleString("en") : "–"} />
          <Stat
            label="controls / singles"
            value={`${famCount("control") ?? "–"} / ${famCount("single") ?? "–"}`}
          />
          <Stat label="pair variants" value={famCount("pair") ?? "–"} />
        </section>

        <Card>
          <CardHeader>
            <CardTitle>How one row is built</CardTitle>
          </CardHeader>
          <CardContent>
            <RowDesignDiagram />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Topics, question types and questions</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <p className="text-muted-foreground max-w-3xl text-sm">
              The badge on each question is its <strong>question type</strong>. It is a design
              device that makes the answer verifiable and extractable, not an analysis axis: results
              are never broken down by type. Each question links to its page with the neutral text,
              the answer options and every variant.
            </p>
            <QuestionTree data={q} />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>All variants</CardTitle>
          </CardHeader>
          <CardContent>
            <VariantTable />
          </CardContent>
        </Card>

        <DataProvenance meta={qFile.meta} />
      </div>
    </>
  );
}
