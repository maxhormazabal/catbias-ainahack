import { EstimateCell, indexEffects } from "@/components/marked/headline-table";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { cn } from "@/lib/utils";
import { ATTRIBUTE_CONTRASTS, markedContrastId } from "@/lib/marked";
import type { MarkedEffectRow, MarkedManifestModel } from "@/lib/marked-types";

/** One row per model: headline (all templates) estimate of each attribute contrast. */
export function CrossModelTable({
  effects,
  models,
  metric,
  highlight,
  modelLabels,
}: {
  effects: MarkedEffectRow[];
  models: MarkedManifestModel[];
  metric: string;
  highlight?: string;
  modelLabels: Record<string, string>;
}) {
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Model</TableHead>
            {ATTRIBUTE_CONTRASTS.map((c) => (
              <TableHead key={c.key}>{c.label}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {models.map((m) => {
            const idx = indexEffects(effects, m.model_tag, metric);
            return (
              <TableRow
                key={m.model_tag}
                className={cn(m.model_tag === highlight && "bg-muted/40")}
              >
                <TableCell className="font-medium whitespace-nowrap">
                  {modelLabels[m.model_tag] ?? m.model_tag}
                </TableCell>
                {ATTRIBUTE_CONTRASTS.map((c) => (
                  <TableCell key={c.key}>
                    <EstimateCell metric={metric} row={idx.get(markedContrastId(c, "all"))} />
                  </TableCell>
                ))}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}
