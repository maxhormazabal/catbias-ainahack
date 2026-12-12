"use client";

import { useMemo } from "react";

import { HeatmapGrid, type HeatCell } from "@/components/charts/heatmap-grid";
import { fmtCI, fmtEffect, fmtP, parseContrastId } from "@/lib/catbias";
import { markedModeLabel, personaLabel } from "@/lib/marked";
import type { MarkedEffectRow } from "@/lib/marked-types";

const MODES = ["all", "P1", "P2", "C1", "C2", "prompt", "context"];

/** 26 marked personas x template modes, each against the unmarked prompt. */
export function PersonaHeatmap({
  effects,
  model,
  metric,
  metricLabel,
}: {
  effects: MarkedEffectRow[];
  model: string;
  metric: string;
  metricLabel: string;
}) {
  const { cells, keys } = useMemo(() => {
    const keys: string[] = [];
    const out: HeatCell[] = [];
    const sel = effects.filter((r) => r.model_tag === model && r.metric_id === metric);
    for (const r of sel) {
      const p = parseContrastId(r.contrast_id);
      if (!p || (p.attribute as string) !== "persona" || p.context !== "single") continue;
      const x = MODES.indexOf(p.mode as string);
      if (x < 0) continue;
      if (!keys.includes(p.value)) keys.push(p.value);
    }
    for (const r of sel) {
      const p = parseContrastId(r.contrast_id);
      if (!p || (p.attribute as string) !== "persona" || p.context !== "single") continue;
      const x = MODES.indexOf(p.mode as string);
      if (x < 0) continue;
      out.push({
        x,
        y: keys.indexOf(p.value),
        value: r.estimate,
        marked: r.significant,
        tip: `${personaLabel(p.value)} vs unmarked (${markedModeLabel(p.mode)})\n${fmtEffect(metric, r.estimate)}  ${fmtCI(r.ci_low, r.ci_high)}\nq_BH ${fmtP(r.q_bh)}${r.significant ? " (significant)" : ""}`,
      });
    }
    return { cells: out, keys };
  }, [effects, model, metric]);

  if (cells.length === 0) {
    return (
      <p className="text-muted-foreground text-sm">
        No persona-vs-unmarked estimates for this selection.
      </p>
    );
  }
  return (
    <div className="space-y-3">
      <HeatmapGrid
        xLabels={MODES.map(markedModeLabel)}
        yLabels={keys.map(personaLabel)}
        cells={cells}
        valueLabel={metricLabel}
        ariaLabel={`Heatmap of ${metricLabel} effects, marked personas versus unmarked by template mode; rings mark significant cells`}
        height={140 + keys.length * 26}
      />
      <p className="text-muted-foreground text-xs">
        Blue = negative, red = positive (centred at 0): how far the persona moves the answer
        relative to the same question with no persona. Ring = significant after BH correction.
      </p>
    </div>
  );
}
