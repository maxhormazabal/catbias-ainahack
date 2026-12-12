import type { Metadata } from "next";

import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import { loadMarkedQuestionsOptional } from "@/components/marked/load-marked";
import { QuestionList } from "@/components/marked/question-list";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export const metadata: Metadata = { title: "Marked dataset" };

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg border p-4">
      <div className="text-2xl font-semibold tabular-nums">{value}</div>
      <div className="text-muted-foreground text-xs">{label}</div>
    </div>
  );
}

export default async function MarkedDatasetPage() {
  const file = await loadMarkedQuestionsOptional();
  const header = (
    <PageHeader
      eyebrow="Pipeline 2 · Dataset"
      title="Marked dataset"
      description="Each neutral question is asked with a persona (gender, origin, dialect) stated by the user, in four templates, and once with no persona. Answers are scored along the question's bias dimension."
    />
  );
  if (!file) {
    return (
      <>
        {header}
        <p className="text-muted-foreground">The marked dataset has not been exported yet.</p>
      </>
    );
  }
  const d = file.data;
  const byId = new Map(d.questions.map((q) => [q.question_id, q]));
  const pick = (ids: string[]) => ids.map((i) => byId.get(i)).filter((q) => q !== undefined);
  const nPrompts = d.questions.reduce((s, q) => s + (q.n_prompts ?? 0), 0);

  return (
    <>
      {header}
      <div className="space-y-8">
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="questions" value={d.questions.length} />
          <Stat label="bias dimensions" value={d.dimensions.length} />
          <Stat label="personas (incl. unmarked)" value={d.personas.length} />
          <Stat label="prompts" value={nPrompts ? nPrompts.toLocaleString("en") : "–"} />
        </section>

        <Card>
          <CardHeader>
            <CardTitle>Templates</CardTitle>
          </CardHeader>
          <CardContent>
            <ul className="space-y-1.5 text-sm">
              {d.templates.map((t) => (
                <li key={t.template_id} className="flex items-center gap-2">
                  <Badge variant="secondary">{t.template_id}</Badge>
                  <Badge variant="outline">{t.placement}</Badge>
                  <span className="text-muted-foreground">{t.description}</span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>By bias dimension</CardTitle>
            <CardDescription>
              The scale of each dimension runs from level 1 (low pole) to level 4 (high pole).
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            {d.dimensions.map((dim) => (
              <section key={dim.code} className="space-y-2">
                <div>
                  <h3 className="font-semibold">
                    {dim.label} <code className="text-muted-foreground text-xs">{dim.code}</code>
                  </h3>
                  <p className="text-muted-foreground text-sm">
                    {dim.scale}
                    {dim.low_pole && dim.high_pole && (
                      <>
                        {" "}
                        · level 1 = {dim.low_pole}, level 4 = {dim.high_pole}
                      </>
                    )}
                  </p>
                </div>
                <QuestionList questions={pick(dim.question_ids)} />
              </section>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>By use category</CardTitle>
          </CardHeader>
          <CardContent className="space-y-6">
            {d.use_categories.map((u) => (
              <section key={u.id} className="space-y-2">
                <h3 className="font-semibold">{u.label}</h3>
                <QuestionList questions={pick(u.question_ids)} />
              </section>
            ))}
          </CardContent>
        </Card>

        <DataProvenance meta={file.meta} />
      </div>
    </>
  );
}
