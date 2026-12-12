"use client";

import { useMemo, useState } from "react";

import { ForestPlot } from "@/components/charts/forest-plot";
import { ContrastPicker } from "@/components/results/contrast-picker";
import { Badge } from "@/components/ui/badge";
import { metricUnit } from "@/lib/catbias";
import type { Instrument } from "@/lib/data-types";

export interface CompareEffect {
  model_tag: string;
  contrast_id: string;
  metric_id: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
}

interface Props {
  models: { tag: string; label: string }[];
  contrasts: { value: string; label: string }[];
  metrics: { id: string; label: string; instrument: Instrument }[];
  effects: CompareEffect[];
  primaryMetric: string;
}

const INSTRUMENT: Record<string, string> = {
  mcq: "Multiple choice",
  free: "Free-form",
  text: "Text",
};

/** One contrast across models: a forest plot per metric, grouped by instrument. */
export function CompareView({ models, contrasts, metrics, effects, primaryMetric }: Props) {
  const available = useMemo(() => {
    const ids = new Set(effects.map((e) => e.contrast_id));
    return contrasts.filter((c) => ids.has(c.value));
  }, [effects, contrasts]);
  const [contrast, setContrast] = useState(available[0]?.value ?? "");
  const cur = available.find((c) => c.value === contrast) ?? available[0];
  if (!cur) return <p className="text-muted-foreground text-sm">No effect estimates available.</p>;

  const modelLabel = new Map(models.map((m) => [m.tag, m.label]));
  const groups = (["mcq", "free", "text"] as Instrument[])
    .map((ins) => ({
      ins,
      metrics: metrics
        .filter((m) => m.instrument === ins)
        .filter((m) => effects.some((e) => e.contrast_id === cur.value && e.metric_id === m.id))
        .sort((a, b) => Number(b.id === primaryMetric) - Number(a.id === primaryMetric)),
    }))
    .filter((g) => g.metrics.length > 0);

  return (
    <div className="space-y-6">
      <ContrastPicker options={available} value={cur.value} onChange={setContrast} />
      {groups.map((g) => (
        <section key={g.ins} className="space-y-4">
          <h2 className="text-lg font-semibold">{INSTRUMENT[g.ins] ?? g.ins}</h2>
          {g.metrics.map((m) => {
            const primary = m.id === primaryMetric;
            const pp = metricUnit(m.id) === "pp";
            const k = pp ? 100 : 1;
            const rows = effects
              .filter((e) => e.contrast_id === cur.value && e.metric_id === m.id)
              .map((e) => ({
                label: modelLabel.get(e.model_tag) ?? e.model_tag,
                estimate: e.estimate * k,
                ci_low: e.ci_low * k,
                ci_high: e.ci_high * k,
              }));
            return (
              <div
                key={m.id}
                className={primary ? "rounded-lg border-2 p-4" : "rounded-lg border p-4 opacity-90"}
              >
                <div className="mb-1 flex items-center gap-2">
                  <h3 className={primary ? "font-semibold" : "text-muted-foreground text-sm"}>
                    {m.label}
                  </h3>
                  <Badge variant={primary ? "default" : "outline"}>
                    {primary ? "primary" : "secondary"}
                  </Badge>
                </div>
                <ForestPlot
                  rows={rows}
                  xLabel={`Effect (${pp ? "percentage points" : metricUnit(m.id) || "difference"})`}
                  ariaLabel={`Forest plot of ${m.label} for ${cur.label} across models`}
                />
              </div>
            );
          })}
        </section>
      ))}
    </div>
  );
}
