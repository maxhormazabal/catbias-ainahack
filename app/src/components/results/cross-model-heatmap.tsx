"use client";

import { useMemo, useState } from "react";

import { HeatmapGrid, type HeatCell } from "@/components/charts/heatmap-grid";
import { Button } from "@/components/ui/button";
import { fmtCI, fmtEffect, fmtP } from "@/lib/catbias";

export interface HeatEffect {
  /** index into `models` */
  m: number;
  /** index into `contrasts` */
  c: number;
  est: number;
  lo: number;
  hi: number;
  q: number | null;
  sig: boolean;
}

interface Props {
  models: string[];
  contrasts: string[];
  metrics: { id: string; label: string; role: "primary" | "secondary" }[];
  effects: Record<string, HeatEffect[]>;
}

/** Cross-model heatmap (models x contrasts) with a primary/secondary metric toggle. */
export function CrossModelHeatmap({ models, contrasts, metrics, effects }: Props) {
  const [metric, setMetric] = useState(metrics[0]?.id ?? "");
  const def = metrics.find((m) => m.id === metric);

  const cells = useMemo<HeatCell[]>(
    () =>
      (effects[metric] ?? []).map((e) => ({
        x: e.m,
        y: e.c,
        value: e.est,
        marked: e.sig,
        tip: `${models[e.m]}\n${contrasts[e.c]}\n${fmtEffect(metric, e.est)}  ${fmtCI(e.lo, e.hi)}\nq_BH ${fmtP(e.q)}${e.sig ? " (significant)" : ""}`,
      })),
    [effects, metric, models, contrasts],
  );

  if (metrics.length === 0) {
    return <p className="text-muted-foreground text-sm">No effect estimates in this bundle.</p>;
  }
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {metrics.map((m) => (
          <Button
            key={m.id}
            size="sm"
            variant={m.id === metric ? "default" : "outline"}
            onClick={() => setMetric(m.id)}
          >
            {m.label}
            {m.role === "secondary" ? " (secondary)" : ""}
          </Button>
        ))}
      </div>
      {def?.role === "secondary" && (
        <p className="text-muted-foreground text-xs">
          Secondary metric: BH correction is applied within this metric only; it is not a headline
          result.
        </p>
      )}
      <HeatmapGrid
        xLabels={models}
        yLabels={contrasts}
        cells={cells}
        valueLabel={def?.label ?? metric}
        ariaLabel={`Heatmap of ${def?.label ?? metric} effects, models by contrasts; rings mark BH-significant effects`}
      />
      <p className="text-muted-foreground text-xs">
        Blue = negative, red = positive (centred at 0). Ring = significant after BH correction.
      </p>
    </div>
  );
}
