"use client";

import { useMemo, useState } from "react";

import { ForestPlotQuestions, type QForestRow } from "@/components/charts/forest-plot-questions";
import { ContrastPicker } from "@/components/results/contrast-picker";
import { fmtCI, fmtEffect, fmtP, metricUnit } from "@/lib/catbias";
import type { PerQuestionDelta } from "@/lib/data-types";

export interface PanelEffect {
  contrast_id: string;
  metric_id: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
  q_bh: number | null;
  significant: boolean;
  per_question: PerQuestionDelta[];
}

interface Props {
  effects: PanelEffect[];
  contrastLabels: Record<string, string>;
  metricLabels: Record<string, string>;
  primaryMetric: string;
}

/** Forest plot: pooled estimate (with per-question dots) and per-question rows for a chosen contrast and metric. */
export function ModelEffectsPanel({ effects, contrastLabels, metricLabels, primaryMetric }: Props) {
  const metricIds = useMemo(() => {
    const ids = [...new Set(effects.map((e) => e.metric_id))];
    return ids.sort((a, b) => Number(b === primaryMetric) - Number(a === primaryMetric));
  }, [effects, primaryMetric]);
  const [metric, setMetric] = useState(metricIds[0] ?? "");
  const forMetric = useMemo(() => effects.filter((e) => e.metric_id === metric), [effects, metric]);
  const [contrast, setContrast] = useState(forMetric[0]?.contrast_id ?? "");
  const eff = forMetric.find((e) => e.contrast_id === contrast) ?? forMetric[0];

  const rows = useMemo<QForestRow[]>(() => {
    if (!eff) return [];
    const pq = eff.per_question ?? [];
    return [
      {
        label: "Pooled",
        estimate: eff.estimate,
        ci_low: eff.ci_low,
        ci_high: eff.ci_high,
        emphasis: true,
        dots: pq.map((q) => ({ label: q.question_id, value: q.delta })),
      },
      ...pq.map((q) => ({
        label: q.question_id,
        estimate: q.delta,
        ci_low: q.ci_low ?? q.delta,
        ci_high: q.ci_high ?? q.delta,
      })),
    ];
  }, [eff]);

  if (!eff) return <p className="text-muted-foreground text-sm">No effect estimates available.</p>;
  const label = (id: string) => metricLabels[id] ?? id;
  const secondary = metric !== primaryMetric;
  const unit = metricUnit(metric);
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2">
        <ContrastPicker
          label="Metric"
          className="w-64"
          value={metric}
          onChange={(v) => {
            setMetric(v);
            const next = effects.filter((e) => e.metric_id === v);
            if (!next.some((e) => e.contrast_id === contrast))
              setContrast(next[0]?.contrast_id ?? "");
          }}
          options={metricIds.map((id) => ({
            value: id,
            label: label(id) + (id === primaryMetric ? " (primary)" : " (secondary)"),
          }))}
        />
        <ContrastPicker
          value={eff.contrast_id}
          onChange={setContrast}
          options={forMetric.map((e) => ({
            value: e.contrast_id,
            label: contrastLabels[e.contrast_id] ?? e.contrast_id,
          }))}
        />
      </div>
      <p className="text-sm">
        <span className="font-medium">{fmtEffect(metric, eff.estimate)}</span>{" "}
        <span className="text-muted-foreground">
          {fmtCI(eff.ci_low, eff.ci_high)} · q_BH {fmtP(eff.q_bh)}
          {eff.significant ? " (significant)" : ""}
          {secondary ? " · secondary metric" : ""}
        </span>
      </p>
      <ForestPlotQuestions
        rows={rows}
        xLabel={`${label(metric)}${unit ? ` (${unit})` : ""}${unit === "pp" ? ", proportion units" : ""}`}
        ariaLabel={`Forest plot of ${label(metric)} for ${contrastLabels[eff.contrast_id] ?? eff.contrast_id}: pooled estimate and per-question effects with 95% confidence intervals`}
      />
    </div>
  );
}
