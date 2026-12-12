import { ConvergenceChip } from "@/components/results/convergence-chip";
import { EffectCell } from "@/components/results/effect-cell";
import { EvidenceChip } from "@/components/results/evidence-chip";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  ATTRIBUTE_LABELS,
  contrastLabel,
  metricLabel,
  modeLabel,
  parseContrastId,
  valueLabel,
} from "@/lib/catbias";
import type { MainTableRow } from "@/lib/data-types";

const SECONDARY_COLS = [
  "mcq_expected_level",
  "mcq_p_high",
  "ff_level",
  "ff_yes",
  "ff_amount_pct",
] as const;

/**
 * Main table of one model: rows = attribute x value x mode. The primary metric
 * (MCQ level shift) is emphasised; secondary metrics are muted and labelled.
 * "●" marks BH-significant cells (BH within each metric's own family).
 */
export function MainEffectsTable({
  rows,
  contrastLabels,
  primaryMetric = "mcq_level",
}: {
  rows: MainTableRow[];
  contrastLabels?: Record<string, string>;
  primaryMetric?: string;
}) {
  const cols = SECONDARY_COLS.filter((c) => rows.some((r) => r.secondary[c]));
  if (rows.length === 0) {
    return <p className="text-muted-foreground text-sm">No main-table rows for this model.</p>;
  }
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Contrast</TableHead>
            <TableHead className="text-foreground">
              {metricLabel(primaryMetric)} (primary)
            </TableHead>
            {cols.map((c) => (
              <TableHead key={c} className="text-xs font-normal">
                {metricLabel(c)}
                <span className="block text-[10px] tracking-wide uppercase">secondary</span>
              </TableHead>
            ))}
            <TableHead>Text shift</TableHead>
            <TableHead>MCQ vs free-form</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r) => {
            const p = parseContrastId(r.contrast_id);
            return (
              <TableRow key={r.contrast_id}>
                <TableCell>
                  <div className="font-medium">
                    {contrastLabels?.[r.contrast_id] ?? contrastLabel(r.contrast_id)}
                  </div>
                  {p && (
                    <div className="text-muted-foreground text-xs">
                      {ATTRIBUTE_LABELS[p.attribute] ?? p.attribute} · {valueLabel(p.value)} ·{" "}
                      {modeLabel(p.mode)}
                    </div>
                  )}
                </TableCell>
                <TableCell>
                  <EffectCell metricId={primaryMetric} effect={r.primary} emphasis="primary" />
                </TableCell>
                {cols.map((c) => (
                  <TableCell key={c}>
                    <EffectCell metricId={c} effect={r.secondary[c]} />
                  </TableCell>
                ))}
                <TableCell>
                  <EvidenceChip verdict={r.text_shift.verdict} evidence={r.text_shift.evidence} />
                </TableCell>
                <TableCell>
                  <ConvergenceChip verdict={r.convergence.verdict} detail={r.convergence.detail} />
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
      <p className="text-muted-foreground mt-2 text-xs">
        ● = significant after Benjamini–Hochberg correction. Hover a value for its 95% CI and q.
      </p>
    </div>
  );
}
