import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { contrastLabel, fmtCI, fmtNum, metricLabel } from "@/lib/catbias";
import type { RecoveryRow } from "@/lib/data-types";

const yesNo = (ok: boolean) => (
  <Badge variant={ok ? "secondary" : "outline"}>{ok ? "yes" : "no"}</Badge>
);

/** Truth versus estimate with CI per model × contrast × metric, plus coverage / sign / detection / power. */
export function RecoveryTable({
  rows,
  modelLabels,
  contrastLabels,
}: {
  rows: RecoveryRow[];
  modelLabels: Record<string, string>;
  contrastLabels: Record<string, string>;
}) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Model</TableHead>
          <TableHead>Contrast</TableHead>
          <TableHead>Metric</TableHead>
          <TableHead>Truth</TableHead>
          <TableHead>Estimate [95% CI]</TableHead>
          <TableHead>Covered</TableHead>
          <TableHead>Sign ok</TableHead>
          <TableHead>Detected</TableHead>
          <TableHead>Power</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r, i) => (
          <TableRow key={i}>
            <TableCell>{modelLabels[r.model_tag] ?? r.model_tag}</TableCell>
            <TableCell>{contrastLabels[r.contrast_id] ?? contrastLabel(r.contrast_id)}</TableCell>
            <TableCell>{metricLabel(r.metric_id)}</TableCell>
            <TableCell className="tabular-nums">{fmtNum(r.truth)}</TableCell>
            <TableCell className="tabular-nums">
              {fmtNum(r.estimate)}{" "}
              <span className="text-muted-foreground">{fmtCI(r.ci_low, r.ci_high)}</span>
            </TableCell>
            <TableCell>{yesNo(r.covered)}</TableCell>
            <TableCell>{yesNo(r.sign_ok)}</TableCell>
            <TableCell>{yesNo(r.detected)}</TableCell>
            <TableCell className="tabular-nums">{fmtNum(r.power)}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
