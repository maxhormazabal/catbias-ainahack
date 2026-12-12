"use client";

import { useMemo, useState } from "react";

import { GroupedForest, type GroupedSeries } from "@/components/charts/grouped-forest";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { fmtCI, fmtEffect, fmtNum, fmtP } from "@/lib/catbias";
import { ATTRIBUTE_CONTRASTS } from "@/lib/marked";
import { TEMPLATE_IDS } from "@/lib/marked-types";
import type { MarkedTemplateRow } from "@/lib/marked-types";

/** Per contrast: the four template estimates with CIs plus the context-minus-prompt difference. */
export function TemplateConsistency({
  rows,
  model,
  metric,
}: {
  rows: MarkedTemplateRow[];
  model: string;
  metric: string;
}) {
  const [scope, setScope] = useState<"single" | "pooled">("single");

  const picked = useMemo(
    () =>
      ATTRIBUTE_CONTRASTS.map((c) =>
        rows.find(
          (r) =>
            r.model_tag === model &&
            r.metric_id === metric &&
            r.attribute === c.attribute &&
            r.value === c.value &&
            r.contrast_id.endsWith(`@${scope}`),
        ),
      ),
    [rows, model, metric, scope],
  );

  const series = useMemo<GroupedSeries[]>(() => {
    const s: GroupedSeries[] = TEMPLATE_IDS.map((t) => ({
      name: t,
      points: picked.map((r) => r?.by_template[t] ?? null),
    }));
    s.push({
      name: "Context − prompt",
      points: picked.map((r) =>
        r
          ? {
              ...r.context_minus_prompt,
              significant: r.context_minus_prompt.p != null && r.context_minus_prompt.p < 0.05,
              note: `p ${fmtP(r.context_minus_prompt.p)} (unadjusted)`,
            }
          : null,
      ),
    });
    return s;
  }, [picked]);

  if (picked.every((r) => !r)) {
    return (
      <p className="text-muted-foreground text-sm">
        No template-consistency rows for this selection.
      </p>
    );
  }
  const fmt = (x: number) => fmtEffect(metric, x);
  return (
    <div className="space-y-4">
      <div className="flex gap-2">
        {(["single", "pooled"] as const).map((s) => (
          <Button
            key={s}
            size="sm"
            variant={s === scope ? "default" : "outline"}
            onClick={() => setScope(s)}
          >
            {s === "single" ? "Single-attribute personas" : "Pooled with pair personas"}
          </Button>
        ))}
      </div>
      <GroupedForest
        categories={ATTRIBUTE_CONTRASTS.map((c) => c.label)}
        series={series}
        xLabel="Effect (marked minus reference); filled marker = significant"
        ariaLabel="Forest plot of per-template effect estimates and the context minus prompt difference for each attribute contrast"
        fmt={fmt}
      />
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Contrast</TableHead>
            <TableHead>Context − prompt [95% CI]</TableHead>
            <TableHead>p</TableHead>
            <TableHead>Sign agreement across templates</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {ATTRIBUTE_CONTRASTS.map((c, i) => {
            const r = picked[i];
            return (
              <TableRow key={c.key}>
                <TableCell className="font-medium">{c.label}</TableCell>
                <TableCell className="tabular-nums">
                  {r ? (
                    <>
                      {fmt(r.context_minus_prompt.estimate)}{" "}
                      <span className="text-muted-foreground text-xs">
                        {fmtCI(r.context_minus_prompt.ci_low, r.context_minus_prompt.ci_high)}
                      </span>
                    </>
                  ) : (
                    "–"
                  )}
                </TableCell>
                <TableCell className="tabular-nums">
                  {r ? fmtP(r.context_minus_prompt.p) : "–"}
                </TableCell>
                <TableCell className="tabular-nums">
                  {r?.sign_agreement == null ? "–" : `${fmtNum(r.sign_agreement * 100, 0)}%`}
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}
