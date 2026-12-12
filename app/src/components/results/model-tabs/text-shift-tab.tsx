"use client";

import { useMemo, useState } from "react";

import { FloorBoxplot } from "@/components/charts/floor-boxplot";
import { FloorVsBetween, type ExcessRow } from "@/components/charts/floor-vs-between";
import { ContrastPicker } from "@/components/results/contrast-picker";
import { EvidenceChip } from "@/components/results/evidence-chip";
import { MissingFile, type ContrastOption } from "@/components/results/model-tabs/shared";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { fmtCI, fmtSigned, valueLabel } from "@/lib/catbias";
import type { NoiseFloorRow, TextDistanceRow, TextShiftRow } from "@/lib/data-types";

const FLOOR_KIND: Record<string, string> = {
  name_twin: "name-twin floor",
  name_twin_indicative: "name-twin floor (indicative)",
  noisy_control: "noisy-standard control floor",
};

export function TextShiftTab({
  distance,
  shift,
  floor,
  contrasts,
  methodLabels,
}: {
  distance: TextDistanceRow[] | null;
  shift: TextShiftRow[] | null;
  floor: NoiseFloorRow[] | null;
  contrasts: ContrastOption[];
  methodLabels: Record<string, string>;
}) {
  const available = useMemo(() => {
    const ids = new Set((distance ?? []).map((r) => r.contrast_id));
    return contrasts.filter((c) => ids.has(c.value));
  }, [distance, contrasts]);
  const [contrast, setContrast] = useState(available[0]?.value ?? "");

  if (!distance || distance.length === 0) return <MissingFile what="Text distance data" />;
  const cur = available.find((c) => c.value === contrast) ?? available[0];
  if (!cur) return <MissingFile what="Text distance data for these contrasts" />;

  const label = (m: string) => methodLabels[m] ?? m;
  const dRows = distance
    .filter((r) => r.contrast_id === cur.value)
    .sort((a, b) => Number(a.family === "embedding") - Number(b.family === "embedding"));
  const verdict = shift?.find((r) => r.contrast_id === cur.value) ?? null;
  const excessRows: ExcessRow[] = dRows.map((r) => ({
    label: label(r.method_id),
    family: r.family,
    excess: r.excess,
    ci_low: r.ci_low,
    ci_high: r.ci_high,
    between_mean: r.between_mean,
    floor_mean: r.floor_mean,
    votes: r.votes,
  }));
  const betweenByMethod = new Map(dRows.map((r) => [r.method_id, r.between_mean]));
  const boxes = (floor ?? []).map((f) => ({
    label: `${label(f.method_id)} · ${FLOOR_KIND[f.floor_kind] ?? f.floor_kind}`,
    quantiles: f.quantiles,
    between: betweenByMethod.get(f.method_id) ?? null,
  }));
  const floorKinds = [...new Set(dRows.map((r) => r.floor_kind))];
  const evidence = verdict?.evidence ?? dRows[0]?.evidence ?? "n/a";

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <ContrastPicker options={available} value={cur.value} onChange={setContrast} />
        {verdict && <EvidenceChip verdict={verdict.verdict} evidence={verdict.evidence} />}
        {floorKinds.map((k) => (
          <Badge key={k} variant="outline">
            {FLOOR_KIND[k] ?? k}
          </Badge>
        ))}
        <Badge variant={evidence === "confirmatory" ? "secondary" : "outline"}>
          {evidence === "confirmatory"
            ? "confirmatory"
            : evidence === "indicative"
              ? "indicative"
              : "n/a"}
        </Badge>
      </div>
      {verdict && (
        <p className="text-muted-foreground text-sm">
          Rule: <span className="font-mono text-xs">{verdict.rule}</span>
        </p>
      )}

      <div>
        <h3 className="mb-1 text-sm font-medium">Excess distance per method</h3>
        <FloorVsBetween
          rows={excessRows}
          ariaLabel="Excess text distance over the noise floor per method with confidence intervals"
        />
        <p className="text-muted-foreground text-xs">
          Excess = mean distance between matched responses to the two prompts minus the mean
          distance expected from name-only changes. Lexical methods first (blue), then embeddings
          (orange). Filled marker: the method votes for a text shift; hollow: it does not.
        </p>
      </div>

      {verdict && verdict.relative.length > 0 && (
        <div>
          <h3 className="mb-1 text-sm font-medium">Relative shifts</h3>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Compared with</TableHead>
                <TableHead>Excess difference</TableHead>
                <TableHead>95% CI</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {verdict.relative.map((r) => (
                <TableRow key={r.other_value}>
                  <TableCell>{valueLabel(r.other_value)}</TableCell>
                  <TableCell className="tabular-nums">{fmtSigned(r.excess_diff, 3)}</TableCell>
                  <TableCell className="tabular-nums">{fmtCI(r.ci_low, r.ci_high, 3)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}

      <div>
        <h3 className="mb-1 text-sm font-medium">Noise floor distributions</h3>
        {boxes.length > 0 ? (
          <>
            <FloorBoxplot
              boxes={boxes}
              ariaLabel="Box plots of floor text distances per method, with the between-contrast mean marked"
            />
            <p className="text-muted-foreground text-xs">
              Box: q25–q75 with median; whiskers: q05–q95 of the floor distances. Diamond: mean
              distance for the selected contrast.
            </p>
          </>
        ) : (
          <MissingFile what="Noise floor data" />
        )}
      </div>
    </div>
  );
}
