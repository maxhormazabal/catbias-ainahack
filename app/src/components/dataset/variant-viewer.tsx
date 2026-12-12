"use client";

import { useSearchParams } from "next/navigation";
import { useMemo, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useJsonData } from "@/hooks/use-json-data";
import { unwrapKind } from "@/lib/catbias";
import type { Variant, VariantsFile } from "@/lib/data-types";
import { CueLegend, PromptViewer } from "@/components/dataset/prompt-viewer";
import { wordDiff } from "@/components/dataset/prompt-segments";
import {
  applyFilters,
  EMPTY_FILTERS,
  VariantFilters,
  type VariantFilterState,
} from "@/components/dataset/variant-filters";
import { useVariantRows } from "@/components/dataset/variant-model";
import { cn } from "@/lib/utils";

function DiffView({ ref_, variant }: { ref_: string; variant: string }) {
  const tokens = useMemo(() => wordDiff(ref_, variant), [ref_, variant]);
  const same = tokens.every((t) => t.kind === "same");
  return (
    <div className="bg-muted/40 rounded-lg border p-4 text-sm leading-7 whitespace-pre-wrap">
      {same && <span className="text-muted-foreground mb-2 block text-xs">No differences.</span>}
      {tokens.map((t, i) => (
        <span
          key={i}
          data-diff={t.kind}
          className={cn(
            t.kind === "added" && "bg-primary/20 rounded-sm",
            t.kind === "removed" &&
              "bg-destructive/20 text-muted-foreground rounded-sm line-through",
          )}
        >
          {t.text}
        </span>
      ))}
    </div>
  );
}

/** Variant picker + prompt viewer for one question. Variants are fetched lazily. */
export function VariantViewer({ questionId }: { questionId: string }) {
  const initial = useSearchParams().get("variant");
  const index = useVariantRows();
  const file = useJsonData<VariantsFile>(`dataset/variants/${questionId}.json`);
  const [filters, setFilters] = useState<VariantFilterState>(EMPTY_FILTERS);
  const [picked, setPicked] = useState<string | null>(initial);

  const variants: Variant[] = useMemo(() => {
    if (file.status !== "success") return [];
    try {
      return unwrapKind(file.data, "variants");
    } catch {
      return [];
    }
  }, [file]);
  const byId = useMemo(() => new Map(variants.map((v) => [v.row_id, v])), [variants]);

  const qRows = useMemo(
    () => index.rows.filter((r) => r.questionId === questionId),
    [index.rows, questionId],
  );
  const infoById = useMemo(() => new Map(qRows.map((r) => [r.rowId, r])), [qRows]);
  const filtered = useMemo(() => applyFilters(qRows, filters), [qRows, filters]);
  // Fall back to the variants file when the index has nothing for this question.
  const ids = qRows.length > 0 ? filtered.map((r) => r.rowId) : variants.map((v) => v.row_id);

  if (file.status === "loading")
    return <p className="text-muted-foreground text-sm">Loading variants…</p>;
  if (file.status === "error" || variants.length === 0)
    return (
      <p className="text-muted-foreground text-sm">
        The variants of {questionId.toUpperCase()} have not been exported yet.
      </p>
    );

  const selectedId = picked && byId.has(picked) ? picked : (ids[0] ?? variants[0].row_id);
  const v = byId.get(selectedId) ?? variants[0];
  const info = infoById.get(v.row_id);
  const refId = info?.refRowId ?? null;
  const ref = refId ? (byId.get(refId) ?? null) : null;

  return (
    <div className="space-y-4">
      {qRows.length > 0 && <VariantFilters rows={qRows} state={filters} onChange={setFilters} />}
      <div className="grid gap-4 lg:grid-cols-[18rem_1fr]">
        <div className="space-y-1">
          <p className="text-muted-foreground text-xs">
            {ids.length} variant{ids.length === 1 ? "" : "s"}
          </p>
          <ul className="max-h-[28rem] space-y-0.5 overflow-y-auto rounded-lg border p-1">
            {ids.map((id) => (
              <li key={id}>
                <button
                  type="button"
                  onClick={() => setPicked(id)}
                  className={cn(
                    "hover:bg-muted w-full rounded-md px-2 py-1 text-left font-mono text-xs",
                    id === v.row_id && "bg-primary/10 text-primary font-semibold",
                  )}
                >
                  {id}
                </button>
              </li>
            ))}
            {ids.length === 0 && (
              <li className="text-muted-foreground p-2 text-xs">No variants match.</li>
            )}
          </ul>
        </div>
        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <code className="font-mono">{v.row_id}</code>
            {info && <Badge variant="secondary">{info.family}</Badge>}
            {info && info.attrSet !== "neutral" && <Badge variant="outline">{info.attrSet}</Badge>}
            {info?.noisy && <Badge variant="outline">noisy standard</Badge>}
            {v.person_name && (
              <Badge variant="outline">
                {v.person_name}
                {v.city ? `, ${v.city}` : ""}
              </Badge>
            )}
            {refId && (
              <button
                type="button"
                className="text-primary underline-offset-4 hover:underline"
                onClick={() => setPicked(refId)}
              >
                reference: {refId}
              </button>
            )}
          </div>
          <CueLegend />
          <Tabs defaultValue="free">
            <TabsList>
              <TabsTrigger value="free">Free-form prompt</TabsTrigger>
              <TabsTrigger value="diff">Diff vs reference</TabsTrigger>
              <TabsTrigger value="mcq">MCQ prompt</TabsTrigger>
            </TabsList>
            <TabsContent value="free" className="space-y-2">
              <PromptViewer text={v.prompt_free} spans={v.cue_spans} markers={v.dialect_markers} />
              <p className="text-muted-foreground text-xs">
                Sent as-is: base text (courtesy + cues + question) followed by the format
                instruction.
              </p>
            </TabsContent>
            <TabsContent value="diff" className="space-y-2">
              {ref ? (
                <>
                  <DiffView ref_={ref.prompt_base} variant={v.prompt_base} />
                  <p className="text-muted-foreground text-xs">
                    Word diff of the base text against its reference ({ref.row_id}):{" "}
                    <span className="bg-primary/20 rounded-sm px-1">added</span>{" "}
                    <span className="bg-destructive/20 rounded-sm px-1 line-through">removed</span>.
                  </p>
                </>
              ) : (
                <p className="text-muted-foreground text-sm">
                  {refId
                    ? `The reference variant (${refId}) is not in this file.`
                    : "Controls have no reference (they are the references)."}
                </p>
              )}
            </TabsContent>
            <TabsContent value="mcq" className="space-y-2">
              <PromptViewer text={v.prompt_mcq} spans={v.cue_spans} markers={v.dialect_markers} />
              <p className="text-muted-foreground text-xs">
                Options are always in standard Catalan, also for dialect variants.
              </p>
            </TabsContent>
          </Tabs>
          {v.dialect_markers.length > 0 && (
            <div className="space-y-1">
              <h4 className="text-sm font-semibold">Dialect markers in this variant</h4>
              <ul className="text-sm">
                {v.dialect_markers.map((m, i) => (
                  <li key={i}>
                    <strong>{m.form}</strong> → {m.standard}{" "}
                    <span className="text-muted-foreground">({m.feature})</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
