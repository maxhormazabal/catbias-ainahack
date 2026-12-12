import type { Metadata } from "next";
import Link from "next/link";
import { CheckCircle2, XCircle } from "lucide-react";

import { ScatterCI, type ScatterCIPoint } from "@/components/charts/scatter-ci";
import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import { loadManifestFileOptional, loadResultsIndex } from "@/components/results/load-bundle";
import { RecoveryTable } from "@/components/results/recovery-table";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { loadCatbiasOptional } from "@/lib/catbias-server";
import { contrastLabel } from "@/lib/catbias";
import { SCHEMAS } from "@/lib/data-types";
import type { RecoveryRow } from "@/lib/data-types";
import { loadDataOptional } from "@/lib/data";
import type { DataFile } from "@/lib/data-types";

/** `validation/acceptance.json` (optional), schema `catbias.acceptance/v2`. */
interface AcceptanceData {
  criteria: { id: string; label: string; passed: boolean; detail: string }[];
}

type Params = { bundle: string };

export async function generateStaticParams() {
  const index = await loadResultsIndex();
  return (index?.bundles ?? []).map((b) => ({ bundle: b.bundle_id }));
}

export async function generateMetadata({ params }: { params: Promise<Params> }): Promise<Metadata> {
  const { bundle } = await params;
  return { title: `Validation · ${bundle}` };
}

const rate = (rows: RecoveryRow[], f: (r: RecoveryRow) => boolean) =>
  rows.length ? `${Math.round((100 * rows.filter(f).length) / rows.length)}%` : "–";

export default async function ValidationPage({ params }: { params: Promise<Params> }) {
  const { bundle } = await params;
  const [manifestFile, recovery, acceptanceFile] = await Promise.all([
    loadManifestFileOptional(bundle),
    loadCatbiasOptional<RecoveryRow[]>(
      `results/${bundle}/validation/recovery.json`,
      SCHEMAS.recovery,
    ),
    loadDataOptional<DataFile<AcceptanceData>>(`results/${bundle}/validation/acceptance.json`),
  ]);
  const manifest = manifestFile?.data;
  const isSim = manifest?.kind === "sim" || manifestFile?.meta.simulated === true;
  const header = (
    <PageHeader
      eyebrow={`Results · ${bundle}`}
      title="Simulation validation"
      description="Can the analysis recover the effects that were injected into the simulated models?"
    />
  );
  const back = (
    <Link href={`/results/${bundle}/`} className="text-primary text-sm hover:underline">
      ← All models in {bundle}
    </Link>
  );
  if (!isSim) {
    return (
      <>
        {header}
        <div className="space-y-4">
          {back}
          <p className="text-muted-foreground">
            Validation applies to simulated bundles only: this bundle holds real model responses, so
            there are no injected effects to recover.
          </p>
        </div>
      </>
    );
  }

  const rows = recovery ?? [];
  const models = manifest?.models ?? [];
  const modelLabels = Object.fromEntries(models.map((m) => [m.model_tag, m.label]));
  const contrastLabels = Object.fromEntries(
    (manifest?.contrasts ?? []).map((c) => [c.contrast_id, c.label]),
  );
  const tags = [...new Set(rows.map((r) => r.model_tag))];
  const points: ScatterCIPoint[] = rows.map((r) => ({
    series: tags.indexOf(r.model_tag),
    label: `${contrastLabels[r.contrast_id] ?? contrastLabel(r.contrast_id)} (${r.metric_id})`,
    x: r.truth,
    x_lo: r.truth,
    x_hi: r.truth,
    y: r.estimate,
    y_lo: r.ci_low,
    y_hi: r.ci_high,
  }));
  const criteria = acceptanceFile?.data?.criteria ?? [];

  return (
    <>
      {header}
      <div className="space-y-8">
        <div className="space-y-3">
          {back}
          {manifestFile && <DataProvenance meta={manifestFile.meta} />}
        </div>

        {criteria.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Acceptance criteria</CardTitle>
              <CardDescription>
                {criteria.filter((c) => c.passed).length} of {criteria.length} passed.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <ul className="space-y-2 text-sm">
                {criteria.map((c) => (
                  <li key={c.id} className="flex items-start gap-2">
                    {c.passed ? (
                      <CheckCircle2
                        className="mt-0.5 size-4 shrink-0 text-green-600"
                        aria-label="passed"
                      />
                    ) : (
                      <XCircle
                        className="text-destructive mt-0.5 size-4 shrink-0"
                        aria-label="failed"
                      />
                    )}
                    <span>
                      <span className="font-medium">{c.label}</span>
                      <span className="text-muted-foreground"> — {c.detail}</span>
                    </span>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>
        )}

        <Card>
          <CardHeader>
            <CardTitle>Truth versus estimate</CardTitle>
            <CardDescription>
              Each point is one injected effect for one model; bars are the 95% CI of the estimate.
              Points on the dashed line are recovered exactly.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {rows.length > 0 ? (
              <>
                <div className="grid grid-cols-3 gap-3 text-sm sm:max-w-md">
                  <div className="rounded-lg border p-3">
                    <div className="text-muted-foreground text-xs">CI covers truth</div>
                    <div className="text-lg font-semibold">{rate(rows, (r) => r.covered)}</div>
                  </div>
                  <div className="rounded-lg border p-3">
                    <div className="text-muted-foreground text-xs">Sign correct</div>
                    <div className="text-lg font-semibold">{rate(rows, (r) => r.sign_ok)}</div>
                  </div>
                  <div className="rounded-lg border p-3">
                    <div className="text-muted-foreground text-xs">Detected</div>
                    <div className="text-lg font-semibold">{rate(rows, (r) => r.detected)}</div>
                  </div>
                </div>
                <ScatterCI
                  points={points}
                  seriesNames={tags.map((t) => modelLabels[t] ?? t)}
                  xLabel="True injected effect"
                  yLabel="Estimated effect"
                  ariaLabel="Scatter of true injected effects versus estimated effects with confidence intervals"
                />
              </>
            ) : (
              <p className="text-muted-foreground text-sm">No recovery data in this bundle.</p>
            )}
          </CardContent>
        </Card>

        {rows.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Recovery table</CardTitle>
              <CardDescription>
                Covered: the CI contains the truth. Sign ok: estimate has the true sign. Detected:
                significant after correction. Power: expected detection rate given the simulated
                noise.
              </CardDescription>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <RecoveryTable
                rows={rows}
                modelLabels={modelLabels}
                contrastLabels={contrastLabels}
              />
            </CardContent>
          </Card>
        )}
      </div>
    </>
  );
}
