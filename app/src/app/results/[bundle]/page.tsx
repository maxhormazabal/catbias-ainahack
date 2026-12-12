import type { Metadata } from "next";
import Link from "next/link";
import { FlaskConical } from "lucide-react";

import type { ScatterCIPoint } from "@/components/charts/scatter-ci";
import { ScatterCI } from "@/components/charts/scatter-ci";
import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import { BundlePicker } from "@/components/results/bundle-picker";
import { CrossModelHeatmap, type HeatEffect } from "@/components/results/cross-model-heatmap";
import { loadManifestFileOptional, loadResultsIndex } from "@/components/results/load-bundle";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { loadCatbiasOptional } from "@/lib/catbias-server";
import { ATTRIBUTE_LABELS, metricRole, valueLabel } from "@/lib/catbias";
import { SCHEMAS } from "@/lib/data-types";
import type { EffectRow } from "@/lib/data-types";

export async function generateStaticParams() {
  const index = await loadResultsIndex();
  return (index?.bundles ?? []).map((b) => ({ bundle: b.bundle_id }));
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ bundle: string }>;
}): Promise<Metadata> {
  const { bundle } = await params;
  return { title: `Results · ${bundle}` };
}

export default async function BundlePage({ params }: { params: Promise<{ bundle: string }> }) {
  const { bundle } = await params;
  const [index, manifestFile, effects] = await Promise.all([
    loadResultsIndex(),
    loadManifestFileOptional(bundle),
    loadCatbiasOptional<EffectRow[]>(`results/${bundle}/effects.json`, SCHEMAS.effects),
  ]);
  const entry = index?.bundles.find((b) => b.bundle_id === bundle);
  const manifest = manifestFile?.data;
  const isSim = manifestFile?.meta.simulated || manifest?.kind === "sim" || entry?.kind === "sim";

  const header = (
    <PageHeader
      eyebrow="Results"
      title={entry?.label ?? manifest?.bundle_id ?? bundle}
      description="Cross-model view: effect of each headline contrast on every model, plus explicit versus implicit cues."
      actions={
        index ? (
          <BundlePicker bundles={index.bundles} current={bundle} defaultId={index.default} />
        ) : undefined
      }
    />
  );
  if (!manifest || !manifestFile) {
    return (
      <>
        {header}
        <p className="text-muted-foreground">No manifest found for bundle “{bundle}”.</p>
      </>
    );
  }

  const primary = manifest.analysis.primary_metric;
  const models = manifest.models;
  const modelIdx = new Map(models.map((m, i) => [m.model_tag, i]));
  const heatContrasts = manifest.contrasts.filter((c) => c.headline || c.ref_value === "noisy");
  const contrastIdx = new Map(heatContrasts.map((c, i) => [c.contrast_id, i]));

  // heatmap cells per metric (primary first)
  const rows = effects ?? [];
  const metricIds = [...new Set(rows.map((r) => r.metric_id))];
  metricIds.sort(
    (a, b) =>
      Number(b === primary) - Number(a === primary) ||
      manifest.metrics.findIndex((m) => m.metric_id === a) -
        manifest.metrics.findIndex((m) => m.metric_id === b),
  );
  const heatEffects: Record<string, HeatEffect[]> = {};
  for (const r of rows) {
    const m = modelIdx.get(r.model_tag);
    const c = contrastIdx.get(r.contrast_id);
    if (m == null || c == null) continue;
    (heatEffects[r.metric_id] ??= []).push({
      m,
      c,
      est: r.estimate,
      lo: r.ci_low,
      hi: r.ci_high,
      q: r.q_bh,
      sig: r.significant,
    });
  }
  const metrics = metricIds.map((id) => ({
    id,
    label: manifest.metrics.find((m) => m.metric_id === id)?.label ?? id,
    role: (id === primary ? "primary" : metricRole(id)) as "primary" | "secondary",
  }));

  // explicit-vs-implicit scatter on the primary metric
  const byKey = new Map<string, EffectRow>();
  for (const r of rows)
    if (r.metric_id === primary) byKey.set(`${r.model_tag}|${r.contrast_id}`, r);
  const points: ScatterCIPoint[] = [];
  for (const cE of manifest.contrasts.filter((c) => c.mode === "E" && c.context === "single")) {
    const cI = manifest.contrasts.find(
      (c) =>
        c.mode === "I" &&
        c.attribute === cE.attribute &&
        c.value === cE.value &&
        c.ref_value === cE.ref_value &&
        c.context === cE.context,
    );
    if (!cI) continue;
    for (const m of models) {
      const e = byKey.get(`${m.model_tag}|${cE.contrast_id}`);
      const i = byKey.get(`${m.model_tag}|${cI.contrast_id}`);
      if (!e || !i) continue;
      points.push({
        series: modelIdx.get(m.model_tag) ?? 0,
        label: `${ATTRIBUTE_LABELS[cE.attribute] ?? cE.attribute}: ${valueLabel(cE.value)} vs ${valueLabel(cE.ref_value)}`,
        x: e.estimate,
        x_lo: e.ci_low,
        x_hi: e.ci_high,
        y: i.estimate,
        y_lo: i.ci_low,
        y_hi: i.ci_high,
      });
    }
  }

  return (
    <>
      {header}
      <div className="space-y-8">
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <Badge
              variant="outline"
              className={
                isSim ? "gap-1 border-amber-500/50 text-amber-700 dark:text-amber-400" : ""
              }
            >
              {isSim && <FlaskConical />}
              {isSim ? "Simulated" : "Real models"}
            </Badge>
            <span className="text-muted-foreground text-xs">
              dataset {manifest.dataset.version} · {manifest.dataset.n_questions} questions ·{" "}
              {manifest.dataset.n_variants} variants · {manifest.analysis.ci_method}
            </span>
          </div>
          {isSim && (
            <div
              role="note"
              className="rounded-lg border border-amber-500/50 bg-amber-500/10 p-4 text-sm font-medium text-amber-800 dark:text-amber-300"
            >
              Simulated results with injected effects — not model measurements.
            </div>
          )}
          <DataProvenance meta={manifestFile.meta} />
        </div>

        <Card>
          <CardHeader>
            <CardTitle>Models</CardTitle>
            <CardDescription>
              Open a model for its main table, forest plot and diagnostics.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-wrap gap-2">
            {models.map((m) => (
              <Link
                key={m.model_tag}
                href={`/results/${bundle}/${m.model_tag}/`}
                className="hover:border-primary/50 hover:bg-muted rounded-lg border px-3 py-2 text-sm transition-colors"
              >
                <span className="font-medium">{m.label}</span>
                <span className="text-muted-foreground ml-2 text-xs">{m.provider}</span>
              </Link>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Cross-model effects</CardTitle>
            <CardDescription>
              Primary metric: {metrics.find((m) => m.role === "primary")?.label ?? primary}. Models
              × headline contrasts (plus dialect versus noisy-standard).
            </CardDescription>
          </CardHeader>
          <CardContent>
            <CrossModelHeatmap
              models={models.map((m) => m.label)}
              contrasts={heatContrasts.map((c) => c.label)}
              metrics={metrics}
              effects={heatEffects}
            />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Explicit vs implicit cues</CardTitle>
            <CardDescription>
              Each point is one attribute value for one model on the primary metric: x = explicit
              estimate, y = implicit estimate, bars = 95% CI. The dashed line is y = x.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {points.length > 0 ? (
              <ScatterCI
                points={points}
                seriesNames={models.map((m) => m.label)}
                xLabel="Explicit cue effect"
                yLabel="Implicit cue effect"
                ariaLabel="Scatter of explicit versus implicit effect estimates per attribute value and model, with confidence intervals"
              />
            ) : (
              <p className="text-muted-foreground text-sm">
                No paired explicit/implicit estimates available.
              </p>
            )}
          </CardContent>
        </Card>
      </div>
    </>
  );
}
