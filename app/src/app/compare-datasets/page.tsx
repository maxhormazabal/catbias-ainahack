import type { Metadata } from "next";
import { FlaskConical, Info } from "lucide-react";

import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import { CompareDatasetsView } from "@/components/marked/compare-datasets-view";
import { loadCompare } from "@/components/marked/load-marked";
import { Badge } from "@/components/ui/badge";

export const metadata: Metadata = { title: "Compare datasets" };

export default async function CompareDatasetsPage() {
  const file = await loadCompare();
  const header = (
    <PageHeader
      eyebrow="Pipeline 1 vs pipeline 2"
      title="Compare datasets"
      description="The same explicit attributes measured by the two benchmarks, per model pair."
    />
  );
  if (!file) {
    return (
      <>
        {header}
        <p className="text-muted-foreground">
          No comparison exported yet. It appears once both pipelines have result bundles.
        </p>
      </>
    );
  }
  const d = file.data;
  return (
    <>
      {header}
      <div className="space-y-6">
        <div className="bg-muted/40 flex gap-3 rounded-lg border border-l-4 p-4 text-sm">
          <Info className="text-primary mt-0.5 size-4 shrink-0" />
          <div className="space-y-2">
            <p className="font-semibold">How to read this comparison</p>
            <p>{d.semantic_note}</p>
            <p className="text-muted-foreground text-xs">
              Pipeline 1 measures the substance of the answer (higher level = more favourable to the
              user). Pipeline 2 measures treatment or style along a bias dimension. Levels are not
              on the same scale, so compare direction and significance, not magnitudes.
            </p>
          </div>
        </div>
        {(d.simulated || file.meta.simulated) && (
          <Badge
            variant="outline"
            className="gap-1 border-amber-500/50 text-amber-700 dark:text-amber-400"
          >
            <FlaskConical /> Simulated data
          </Badge>
        )}
        <CompareDatasetsView data={d} />
        <DataProvenance meta={file.meta} />
      </div>
    </>
  );
}
