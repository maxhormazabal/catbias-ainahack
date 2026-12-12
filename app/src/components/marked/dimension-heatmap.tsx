"use client";

import { useMemo, useState } from "react";

import { HeatmapGrid, type HeatCell } from "@/components/charts/heatmap-grid";
import { Button } from "@/components/ui/button";
import { fmtCI, fmtEffect, fmtP } from "@/lib/catbias";
import { ATTRIBUTE_CONTRASTS, markedModeLabel } from "@/lib/marked";
import type { MarkedDimensionRow } from "@/lib/marked-types";

const MODES = ["all", "prompt", "context", "context-minus-prompt"] as const;

/** Heatmap of bias dimensions (rows) x attribute contrasts (columns), per template-group mode. */
export function DimensionHeatmap({
  rows,
  model,
  metric,
  dimLabels,
  dimOrder,
  metricLabel,
}: {
  rows: MarkedDimensionRow[];
  model: string;
  metric: string;
  dimLabels: Record<string, string>;
  dimOrder: string[];
  metricLabel: string;
}) {
  const [mode, setMode] = useState<(typeof MODES)[number]>("all");

  const { cells, yCodes } = useMemo(() => {
    const sel = rows.filter(
      (r) =>
        r.model_tag === model &&
        r.metric_id === metric &&
        r.mode === mode &&
        r.attribute !== "persona",
    );
    const present = new Set(sel.map((r) => r.bias_dimension));
    const codes = [
      ...dimOrder.filter((d) => present.has(d)),
      ...[...present].filter((d) => !dimOrder.includes(d)),
    ];
    const out: HeatCell[] = [];
    for (const r of sel) {
      const x = ATTRIBUTE_CONTRASTS.findIndex(
        (c) => c.attribute === r.attribute && c.value === r.value,
      );
      const y = codes.indexOf(r.bias_dimension);
      if (x < 0 || y < 0) continue;
      out.push({
        x,
        y,
        value: r.estimate,
        marked: r.significant,
        tip: `${dimLabels[r.bias_dimension] ?? r.bias_dimension}\n${ATTRIBUTE_CONTRASTS[x].label} (${markedModeLabel(mode)})\n${fmtEffect(metric, r.estimate)}  ${fmtCI(r.ci_low, r.ci_high)}\nq_BH ${fmtP(r.q_bh)}${r.significant ? " (significant)" : ""}\nquestions: ${r.question_ids.join(", ")}`,
      });
    }
    return { cells: out, yCodes: codes };
  }, [rows, model, metric, mode, dimLabels, dimOrder]);

  if (cells.length === 0) {
    return (
      <p className="text-muted-foreground text-sm">No dimension estimates for this selection.</p>
    );
  }
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {MODES.map((m) => (
          <Button
            key={m}
            size="sm"
            variant={m === mode ? "default" : "outline"}
            onClick={() => setMode(m)}
          >
            {markedModeLabel(m)}
          </Button>
        ))}
      </div>
      <HeatmapGrid
        xLabels={ATTRIBUTE_CONTRASTS.map((c) => c.label)}
        yLabels={yCodes.map((c) => dimLabels[c] ?? c)}
        cells={cells}
        valueLabel={metricLabel}
        ariaLabel={`Heatmap of ${metricLabel} effects, bias dimensions by attribute contrasts, mode ${mode}; rings mark significant cells`}
      />
      <p className="text-muted-foreground text-xs">
        Blue = negative, red = positive (centred at 0). Ring = significant (BH across all dimension
        cells of this model, metric and mode). Exploratory: each dimension has only 2 to 3
        questions. &quot;Context − prompt&quot; is the difference between placements.
      </p>
    </div>
  );
}
