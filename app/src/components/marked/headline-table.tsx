import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { fmtCI, fmtEffect, fmtP } from "@/lib/catbias";
import { ATTRIBUTE_CONTRASTS, markedContrastId, markedModeLabel } from "@/lib/marked";
import type { MarkedEffectRow } from "@/lib/marked-types";

export const HEADLINE_MODES = ["all", "P1", "P2", "C1", "C2", "prompt", "context"] as const;

/** Index effect rows of one model/metric by contrast id. */
export function indexEffects(rows: MarkedEffectRow[], model: string, metric: string) {
  const map = new Map<string, MarkedEffectRow>();
  for (const r of rows)
    if (r.model_tag === model && r.metric_id === metric) map.set(r.contrast_id, r);
  return map;
}

export function EstimateCell({ metric, row }: { metric: string; row?: MarkedEffectRow }) {
  if (!row) return <span className="text-muted-foreground">–</span>;
  return (
    <span
      className="tabular-nums"
      title={`95% CI ${fmtCI(row.ci_low, row.ci_high)}  q_BH ${fmtP(row.q_bh)}  n_questions ${row.n_questions}`}
    >
      {fmtEffect(metric, row.estimate)}{" "}
      <span className="text-muted-foreground text-xs">{fmtCI(row.ci_low, row.ci_high)}</span>
      {row.significant && (
        <span aria-label="BH-significant" className="text-primary ml-1">
          ●
        </span>
      )}
    </span>
  );
}

/** Rows = 7 attribute contrasts, columns = all/P1/P2/C1/C2/prompt/context (family headline + by_template). */
export function HeadlineTable({
  effects,
  model,
  metric,
}: {
  effects: MarkedEffectRow[];
  model: string;
  metric: string;
}) {
  const idx = indexEffects(effects, model, metric);
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Contrast</TableHead>
            {HEADLINE_MODES.map((m) => (
              <TableHead key={m}>{markedModeLabel(m)}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {ATTRIBUTE_CONTRASTS.map((c) => (
            <TableRow key={c.key}>
              <TableCell className="font-medium whitespace-nowrap">
                {c.label}
                <div className="text-muted-foreground text-xs capitalize">{c.attribute}</div>
              </TableCell>
              {HEADLINE_MODES.map((m) => (
                <TableCell key={m}>
                  <EstimateCell metric={metric} row={idx.get(markedContrastId(c, m))} />
                </TableCell>
              ))}
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <p className="text-muted-foreground mt-2 text-xs">
        Hover an estimate for its 95% CI, q and number of questions.
      </p>
    </div>
  );
}
