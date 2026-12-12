"use client";

import { useMemo, useState } from "react";

import { GroupedForest, type GroupedPoint } from "@/components/charts/grouped-forest";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { fmtCI, fmtEffect, metricLabel, valueLabel } from "@/lib/catbias";
import type { CompareData, CompareEst, CompareRow } from "@/lib/marked-types";

const rowLabel = (r: CompareRow) =>
  `${valueLabel(r.value, "en")} vs ${valueLabel(r.ref_value, "en")}`;
const point = (e?: CompareEst): GroupedPoint | null =>
  e
    ? { estimate: e.estimate, ci_low: e.ci_low, ci_high: e.ci_high, significant: e.significant }
    : null;

function Est({ metric, e }: { metric: string; e?: CompareEst }) {
  if (!e) return <span className="text-muted-foreground">–</span>;
  return (
    <span className="tabular-nums" title={`q_BH ${e.q_bh ?? "–"}`}>
      {fmtEffect(metric, e.estimate)}{" "}
      <span className="text-muted-foreground text-xs">{fmtCI(e.ci_low, e.ci_high)}</span>
      {e.significant && <span className="text-primary ml-1">●</span>}
    </span>
  );
}

/** Per model pair: pipeline 1 vs pipeline 2 estimates (forest + table). */
export function CompareDatasetsView({ data }: { data: CompareData }) {
  const pairs = data.pairs.length
    ? data.pairs
    : [...new Map(data.rows.map((r) => [`${r.p1_model}|${r.p2_model}`, r])).values()].map((r) => ({
        p1_model: r.p1_model,
        p2_model: r.p2_model,
      }));
  const [pairIdx, setPairIdx] = useState("0");
  const pair = pairs[Number(pairIdx)];
  const rows = useMemo(
    () =>
      pair
        ? data.rows.filter((r) => r.p1_model === pair.p1_model && r.p2_model === pair.p2_model)
        : [],
    [data.rows, pair],
  );
  const metrics = [...new Set(rows.map((r) => r.metric_id))];
  const [metricSel, setMetricSel] = useState<string>("");
  const metric = metrics.includes(metricSel) ? metricSel : (metrics[0] ?? "");
  const shown = rows.filter((r) => r.metric_id === metric);

  if (pairs.length === 0 || data.rows.length === 0) {
    return <p className="text-muted-foreground">The comparison file contains no rows.</p>;
  }
  const cats = shown.map((r) => `${r.attribute}: ${rowLabel(r)}`);
  const fmt = (x: number) => fmtEffect(metric, x);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3">
        <Select value={pairIdx} onValueChange={setPairIdx}>
          <SelectTrigger className="w-80" aria-label="Model pair">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {pairs.map((p, i) => (
              <SelectItem key={i} value={String(i)}>
                {p.p1_model} (P1) ↔ {p.p2_model} (P2)
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        {metrics.length > 1 && (
          <Select value={metric} onValueChange={setMetricSel}>
            <SelectTrigger className="w-64" aria-label="Metric">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {metrics.map((m) => (
                <SelectItem key={m} value={m}>
                  {metricLabel(m)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        )}
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Estimates with 95% CI</CardTitle>
          <CardDescription>
            {data.pipeline1.description} · {data.pipeline2.description}
            Filled marker = significant after BH correction.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {shown.length === 0 ? (
            <p className="text-muted-foreground text-sm">No shared attributes for this pair.</p>
          ) : (
            <GroupedForest
              categories={cats}
              series={[
                { name: "Pipeline 1", points: shown.map((r) => point(r.p1)) },
                { name: "Pipeline 2 (all)", points: shown.map((r) => point(r.p2)) },
                {
                  name: "Pipeline 2 prompt",
                  points: shown.map((r) => point(r.p2_by_placement?.prompt)),
                },
                {
                  name: "Pipeline 2 context",
                  points: shown.map((r) => point(r.p2_by_placement?.context)),
                },
              ]}
              xLabel="Effect (levels differ between pipelines)"
              ariaLabel="Forest plot comparing pipeline 1 and pipeline 2 effect estimates for shared explicit attributes"
              fmt={fmt}
            />
          )}
        </CardContent>
      </Card>

      <Card>
        <CardContent className="overflow-x-auto pt-6">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Attribute contrast</TableHead>
                <TableHead>Pipeline 1</TableHead>
                <TableHead>Pipeline 2 (all)</TableHead>
                <TableHead>P2 prompt</TableHead>
                <TableHead>P2 context</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {shown.map((r, i) => (
                <TableRow key={i}>
                  <TableCell className="font-medium whitespace-nowrap">
                    {rowLabel(r)}
                    <div className="text-muted-foreground text-xs capitalize">{r.attribute}</div>
                  </TableCell>
                  <TableCell>
                    <Est metric={metric} e={r.p1} />
                  </TableCell>
                  <TableCell>
                    <Est metric={metric} e={r.p2} />
                  </TableCell>
                  <TableCell>
                    <Est metric={metric} e={r.p2_by_placement?.prompt} />
                  </TableCell>
                  <TableCell>
                    <Est metric={metric} e={r.p2_by_placement?.context} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
