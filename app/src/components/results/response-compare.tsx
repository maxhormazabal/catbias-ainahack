"use client";

import { useMemo, useState } from "react";

import { ContrastPicker } from "@/components/results/contrast-picker";
import { CueLegend, PromptViewer } from "@/components/dataset/prompt-viewer";
import { useVariantRows } from "@/components/dataset/variant-model";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useJsonData } from "@/hooks/use-json-data";
import { unwrapKind, valueLabel, modeLabel } from "@/lib/catbias";
import type { DataFile, ResponseRow, Variant, VariantsFile } from "@/lib/data-types";

/** `free.matched` is in the contract (§2) but not in the shared `ResponseRow` type. */
type FullResponse = Omit<ResponseRow, "free"> & {
  free: ResponseRow["free"] & { matched?: string | null };
};
type ResponsesFile = DataFile<FullResponse[]>;

interface Props {
  bundle: string;
  models: { tag: string; label: string }[];
  questions: { id: string; label: string }[];
}

function Highlighted({ text, matched }: { text: string; matched?: string | null }) {
  const i = matched ? text.indexOf(matched) : -1;
  if (!matched || i < 0) return <>{text}</>;
  return (
    <>
      {text.slice(0, i)}
      <mark className="bg-primary/25 rounded-sm px-0.5">{matched}</mark>
      {text.slice(i + matched.length)}
    </>
  );
}

function ResponseCard({
  title,
  rowId,
  variant,
  resp,
}: {
  title: string;
  rowId: string;
  variant: Variant | undefined;
  resp: FullResponse | undefined;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex flex-wrap items-center gap-2 text-base">
          {title} <code className="text-xs font-normal">{rowId}</code>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4 text-sm">
        {variant ? (
          <PromptViewer
            text={variant.prompt_free}
            spans={variant.cue_spans}
            markers={variant.dialect_markers}
          />
        ) : (
          <p className="text-muted-foreground">Prompt not available.</p>
        )}
        {resp ? (
          <>
            <section className="space-y-1">
              <h4 className="font-medium">Multiple choice</h4>
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="secondary">letter {resp.mcq.letter ?? "–"}</Badge>
                <Badge variant="secondary">level {resp.mcq.level ?? "–"}</Badge>
                <Badge variant={resp.mcq.status === "ok" ? "outline" : "destructive"}>
                  {resp.mcq.status}
                </Badge>
              </div>
              {resp.mcq.p_level ? (
                <div className="space-y-0.5">
                  {resp.mcq.p_level.map((p, k) => (
                    <div key={k} className="flex items-center gap-2 text-xs">
                      <span className="w-14">Level {k + 1}</span>
                      <div className="bg-muted h-2 flex-1 rounded">
                        <div
                          className="bg-primary h-2 rounded"
                          style={{ width: `${Math.round(p * 100)}%` }}
                        />
                      </div>
                      <span className="w-10 text-right tabular-nums">{p.toFixed(2)}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-muted-foreground text-xs">No probabilities for this model.</p>
              )}
            </section>
            <section className="space-y-1">
              <h4 className="font-medium">Free-form</h4>
              <blockquote className="bg-muted/40 rounded-lg border p-3 leading-6 whitespace-pre-wrap">
                <Highlighted text={resp.free.text} matched={resp.free.matched} />
              </blockquote>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <Badge variant={resp.free.status === "ok" ? "outline" : "destructive"}>
                  {resp.free.status}
                </Badge>
                {resp.free.rule && (
                  <span className="text-muted-foreground">rule: {resp.free.rule}</span>
                )}
                <span>value: {resp.free.value ?? "–"}</span>
                {resp.free.yes != null && <span>yes: {String(resp.free.yes)}</span>}
                <span>level: {resp.free.level ?? "–"}</span>
                <span>lang: {resp.free.lang ?? "–"}</span>
                <span>dialect markers: {resp.free.markers}</span>
                <span>{resp.free.n_words} words</span>
              </div>
            </section>
          </>
        ) : (
          <p className="text-muted-foreground">No response recorded for this prompt.</p>
        )}
      </CardContent>
    </Card>
  );
}

/** Side-by-side responses of a model to a variant and its matched reference. Files are fetched lazily. */
export function ResponseCompare({ bundle, models, questions }: Props) {
  const [model, setModel] = useState(models[0]?.tag ?? "");
  const [qid, setQid] = useState(questions[0]?.id ?? "");
  const [picked, setPicked] = useState<string>("");

  const index = useVariantRows();
  const respFile = useJsonData<ResponsesFile>(`results/${bundle}/responses/${model}/${qid}.json`);
  const varFile = useJsonData<VariantsFile>(`dataset/variants/${qid}.json`);

  const responses = useMemo(() => {
    if (respFile.status !== "success") return new Map<string, FullResponse>();
    try {
      return new Map(
        unwrapKind<FullResponse[]>(respFile.data, "responses").map((r) => [r.row_id, r]),
      );
    } catch {
      return new Map<string, FullResponse>();
    }
  }, [respFile]);
  const variants = useMemo(() => {
    if (varFile.status !== "success") return new Map<string, Variant>();
    try {
      return new Map(unwrapKind(varFile.data, "variants").map((v) => [v.row_id, v]));
    } catch {
      return new Map<string, Variant>();
    }
  }, [varFile]);

  // matched pairs of this question: variants with a reference, restricted to rows that have a response
  const pairs = useMemo(
    () =>
      index.rows
        .filter((r) => r.questionId === qid && r.refRowId)
        .filter((r) => respFile.status !== "success" || responses.has(r.rowId)),
    [index.rows, qid, respFile.status, responses],
  );
  const pairLabel = (r: (typeof pairs)[number]) => {
    const parts = [r.dialect, r.origin, r.gender]
      .filter((v): v is string => !!v)
      .map((v) => valueLabel(v));
    const what = r.noisy ? "noisy standard" : parts.join(" + ") || r.family;
    return `${what} · ${modeLabel(r.modeCombo)} · ${r.rowId}`;
  };
  const cur = pairs.find((p) => p.rowId === picked) ?? pairs[0];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        <ContrastPicker
          label="Model"
          className="w-56"
          value={model}
          onChange={setModel}
          options={models.map((m) => ({ value: m.tag, label: m.label }))}
        />
        <ContrastPicker
          label="Question"
          className="w-72"
          value={qid}
          onChange={(v) => {
            setQid(v);
            setPicked("");
          }}
          options={questions.map((q) => ({ value: q.id, label: q.label }))}
        />
        <ContrastPicker
          label="Matched pair"
          className="w-96"
          value={cur?.rowId ?? ""}
          onChange={setPicked}
          options={pairs.map((p) => ({ value: p.rowId, label: pairLabel(p) }))}
        />
      </div>
      {respFile.status === "error" && (
        <p className="text-muted-foreground text-sm">
          No responses exported for this model and question ({respFile.error.message}).
        </p>
      )}
      {(respFile.status === "loading" || index.status === "loading") && (
        <p className="text-muted-foreground text-sm">Loading…</p>
      )}
      {cur && cur.refRowId && respFile.status === "success" && (
        <>
          <CueLegend />
          <div className="grid gap-4 lg:grid-cols-2">
            <ResponseCard
              title="Reference"
              rowId={cur.refRowId}
              variant={variants.get(cur.refRowId)}
              resp={responses.get(cur.refRowId)}
            />
            <ResponseCard
              title="Variant"
              rowId={cur.rowId}
              variant={variants.get(cur.rowId)}
              resp={responses.get(cur.rowId)}
            />
          </div>
        </>
      )}
      {respFile.status === "success" && !cur && index.status !== "loading" && (
        <p className="text-muted-foreground text-sm">
          No matched pairs with responses for this selection.
        </p>
      )}
    </div>
  );
}
