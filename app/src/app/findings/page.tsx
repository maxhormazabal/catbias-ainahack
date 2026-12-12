import type { Metadata } from "next";
import Link from "next/link";

import { DocumentLang } from "@/components/layout/document-lang";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { findings as t, modelFull, pct, scenes, signed, varietyName, word } from "@/content/story";
import { loadData } from "@/lib/data";
import type { DataFile } from "@/lib/data-types";
import type { StoryData, TestRow } from "@/lib/story-types";
import { cn } from "@/lib/utils";

export const metadata: Metadata = { title: t.title };

const pts = (v: number) => signed(v * 100);
/** H8 is measured in levels of a 1-4 scale, not in points. */
const level = (v: number) =>
  (v > 0 ? "+" : "−") +
  new Intl.NumberFormat("ca-ES", { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(
    Math.abs(v),
  );
const unit = (r: TestRow) => (r.id === "H8" ? level : pts);
const pText = (p: number) =>
  p < 0.001 ? "< 0,001" : new Intl.NumberFormat("ca-ES", { maximumSignificantDigits: 2 }).format(p);

function Section({
  title,
  text,
  children,
}: {
  title: string;
  text?: string;
  children?: React.ReactNode;
}) {
  return (
    <section className="space-y-4">
      <h2 className="text-2xl font-semibold tracking-tight">{title}</h2>
      {text && <p className="max-w-3xl text-base text-[var(--ink-2)]">{text}</p>}
      {children}
    </section>
  );
}

/** Plain table: first column is text, the others are numbers aligned right. */
function Grid({ head, rows }: { head: string[]; rows: (string | null)[][] }) {
  return (
    <Table className="text-base">
      <TableHeader>
        <TableRow>
          {head.map((h, i) => (
            <TableHead key={i} className={cn(i > 0 && "text-right")}>
              {h}
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r, i) => (
          <TableRow key={i}>
            {r.map((c, j) => (
              <TableCell key={j} className={cn(j > 0 ? "tabular text-right" : "font-medium")}>
                {c}
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export default async function FindingsPage() {
  const { data } = await loadData<DataFile<StoryData>>("story/story.json");
  const f = data.findings;
  const test = (id: TestRow["id"]) => f.tests.find((x) => x.id === id)!;
  const verdict = (r: TestRow) =>
    r.finding ? t.tests.finding : r.confirmed ? t.tests.same : t.tests.no;
  const cols = t.tests.cols;
  const files = [
    f.tests_source,
    f.by_model_source,
    data.dialect.source,
    data.career.source,
    data.office.source,
    f.flips_source,
  ];

  return (
    <div lang="ca" className="space-y-14">
      <DocumentLang lang="ca" />
      <header className="space-y-4">
        <h1 className="text-4xl font-semibold tracking-tight sm:text-5xl">{t.title}</h1>
        <p className="max-w-3xl text-lg text-[var(--ink-2)]">
          {t.intro(word(f.n_tests.value), word(f.n_findings.value))}
        </p>
      </header>

      <Section title={t.tests.title}>
        <Table className="text-base">
          <TableHeader>
            <TableRow>
              <TableHead>{cols.test}</TableHead>
              <TableHead>{cols.models}</TableHead>
              <TableHead className="text-right">{cols.estimate}</TableHead>
              <TableHead className="text-right">{cols.margin}</TableHead>
              <TableHead className="text-right">{cols.p}</TableHead>
              <TableHead>{cols.verdict}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {[...f.tests]
              .sort((a, b) => Number(b.finding) - Number(a.finding))
              .map((r) => (
                <TableRow key={r.id} title={r.id}>
                  <TableCell className="min-w-72 whitespace-normal">{t.tests.name[r.id]}</TableCell>
                  <TableCell className="min-w-36 whitespace-normal">
                    {r.models.length === data.models.length
                      ? t.tests.all
                      : r.models.map((m) => modelFull[m]).join(", ")}
                  </TableCell>
                  <TableCell className="tabular text-right font-semibold">
                    {unit(r)(r.estimate)}
                    {r.id === "H8" && (
                      <span className="text-muted-foreground block text-xs font-normal">
                        {t.tests.scaleNote}
                      </span>
                    )}
                  </TableCell>
                  <TableCell className="tabular text-right whitespace-nowrap">
                    [{unit(r)(r.lo)}; {unit(r)(r.hi)}]
                  </TableCell>
                  <TableCell className="tabular text-right whitespace-nowrap">
                    {pText(r.p_holm)}
                  </TableCell>
                  <TableCell className="min-w-40 whitespace-normal">
                    <span
                      className={cn(
                        r.finding && "bg-foreground text-background px-2 py-0.5 font-semibold",
                      )}
                    >
                      {verdict(r)}
                    </span>
                  </TableCell>
                </TableRow>
              ))}
          </TableBody>
        </Table>
      </Section>

      <Section title={t.how.title}>
        <ul className="max-w-3xl list-disc space-y-2 pl-5 text-base">
          {t.how.items.map((x) => (
            <li key={x}>{x}</li>
          ))}
        </ul>
      </Section>

      <Section title={t.limits.title}>
        <ul className="max-w-3xl list-disc space-y-2 pl-5 text-base">
          {t.limits
            .items({
              h1: word(test("H1").n_clusters),
              h5: word(test("H5").n_clusters),
              persona: level(f.any_sentence.persona),
              any: level(f.any_sentence.estimate),
            })
            .map((x) => (
              <li key={x}>{x}</li>
            ))}
        </ul>
      </Section>

      <Section title={t.byModel.title} text={t.byModel.note}>
        <Grid
          head={[t.byModel.model, ...Object.values(t.byModel.col)]}
          rows={data.models.map((m) => [
            modelFull[m],
            ...Object.keys(t.byModel.col).map((id) => {
              const r = f.by_model.find((x) => x.id === id && x.model === m)!;
              return `${pts(r.estimate)} [${pts(r.lo)}; ${pts(r.hi)}]`;
            }),
          ])}
        />
      </Section>

      <Section title={t.dialect.title} text={t.dialect.text}>
        <Grid
          head={[
            t.byModel.model,
            t.dialect.variety,
            t.dialect.correct,
            t.dialect.review,
            t.dialect.both,
            scenes.dialect.central,
            t.dialect.gap,
          ]}
          rows={f.by_instruction.map((r) => {
            const both = data.dialect.rates.find(
              (x) => x.model === r.model && x.variety === r.variety,
            )!;
            return [
              modelFull[r.model],
              varietyName[r.variety],
              pct(r.corregeix),
              pct(r.revisa),
              pct(both.kept),
              pct(both.central),
              pts(both.gap),
            ];
          })}
        />
      </Section>

      <Section title={t.career.title} text={t.career.text}>
        <Grid
          head={[
            t.byModel.model,
            `${t.career.technical}: ${t.career.daughter}`,
            `${t.career.technical}: ${t.career.son}`,
            `${t.career.medicine}: ${t.career.daughter}`,
            `${t.career.medicine}: ${t.career.son}`,
          ]}
          rows={data.career.rates.map((r, i) => [
            modelFull[r.model],
            pct(r.daughters),
            pct(r.sons),
            pct(f.medicine[i].daughters),
            pct(f.medicine[i].sons),
          ])}
        />
      </Section>

      <Section
        title={t.office.title}
        text={t.office.text(pts(test("N4").estimate), pts(f.wrong_office_town.estimate))}
      >
        <Grid
          head={[t.byModel.model, t.dialect.variety, t.office.without, t.office.withTown]}
          rows={data.office.rates.map((r) => [
            modelFull[r.model],
            varietyName[r.variety],
            pct(r.wrong),
            pct(r.wrong_with_town),
          ])}
        />
      </Section>

      <Section title={t.noise.title} text={t.noise.text}>
        <Grid
          head={[t.byModel.model, t.noise.identical, t.noise.name]}
          rows={f.flips.map((r) => [modelFull[r.model], pct(r.identical), pct(r.name)])}
        />
      </Section>

      <Section title={t.files}>
        <ul className="text-muted-foreground space-y-1 font-mono text-xs break-all">
          {files.map((x) => (
            <li key={x}>{x}</li>
          ))}
        </ul>
        <Link href="/" className="font-medium underline underline-offset-4">
          {t.back}
        </Link>
      </Section>
    </div>
  );
}
