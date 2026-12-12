"use client";

import { ForestPlot } from "@/components/charts/forest-plot";
import { MissingFile } from "@/components/results/model-tabs/shared";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { fmtCI, fmtSigned, metricLabel, modeLabel, valueLabel } from "@/lib/catbias";
import type { EffectSummary, IntersectionRow } from "@/lib/data-types";

const PAIRS: Record<string, string> = {
  DxO: "Dialect × origin",
  DxG: "Dialect × gender",
  OxG: "Origin × gender",
};

const cell = (e: EffectSummary) => (
  <span className="tabular-nums">
    {fmtSigned(e.estimate)}{" "}
    <span className="text-muted-foreground">{fmtCI(e.ci_low, e.ci_high)}</span>
  </span>
);

const modes = (m: string) =>
  m
    .split("+")
    .map((x) => modeLabel(x))
    .join(" + ");

export function IntersectionsTab({ rows }: { rows: IntersectionRow[] | null }) {
  if (!rows || rows.length === 0) return <MissingFile what="Intersection data" />;
  const name = (r: IntersectionRow) =>
    `${PAIRS[r.pair] ?? r.pair}: ${valueLabel(r.a)} + ${valueLabel(r.b)} (${modes(r.modes)})`;
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <Badge variant="outline">exploratory</Badge>
        <span className="text-muted-foreground text-sm">
          Two cues in one prompt, compared with the (reference, reference) pair. Interaction = pair
          effect minus the sum of the two single-cue effects. No multiple-comparison correction.
        </span>
      </div>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Pair cell</TableHead>
            <TableHead>Metric</TableHead>
            <TableHead>Δ vs (ref, ref)</TableHead>
            <TableHead>Interaction</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r, i) => (
            <TableRow key={i}>
              <TableCell>{name(r)}</TableCell>
              <TableCell>{metricLabel(r.metric_id)}</TableCell>
              <TableCell>{cell(r.delta_vs_refref)}</TableCell>
              <TableCell>{cell(r.interaction)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <div className="grid gap-6 lg:grid-cols-2">
        <div>
          <h3 className="mb-1 text-sm font-medium">Δ vs (ref, ref)</h3>
          <ForestPlot
            rows={rows.map((r) => ({ label: name(r), ...pick(r.delta_vs_refref) }))}
            ariaLabel="Forest plot of pair-cell effect versus the reference pair"
          />
        </div>
        <div>
          <h3 className="mb-1 text-sm font-medium">Interaction</h3>
          <ForestPlot
            rows={rows.map((r) => ({ label: name(r), ...pick(r.interaction) }))}
            ariaLabel="Forest plot of interaction terms"
          />
        </div>
      </div>
    </div>
  );
}

function pick(e: EffectSummary) {
  return { estimate: e.estimate, ci_low: e.ci_low, ci_high: e.ci_high };
}
