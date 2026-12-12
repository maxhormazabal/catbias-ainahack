import type { Metadata } from "next";
import Link from "next/link";

import { PageHeader } from "@/components/layout/page-header";
import { BundlePicker } from "@/components/results/bundle-picker";
import { CompareView } from "@/components/results/compare-view";
import { loadManifestOptional, loadResultsIndex } from "@/components/results/load-bundle";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { loadCatbiasOptional } from "@/lib/catbias-server";
import { SCHEMAS } from "@/lib/data-types";
import type { EffectRow } from "@/lib/data-types";

type Params = { bundle: string };

export async function generateStaticParams() {
  const index = await loadResultsIndex();
  return (index?.bundles ?? []).map((b) => ({ bundle: b.bundle_id }));
}

export async function generateMetadata({ params }: { params: Promise<Params> }): Promise<Metadata> {
  const { bundle } = await params;
  return { title: `Compare models · ${bundle}` };
}

export default async function ComparePage({ params }: { params: Promise<Params> }) {
  const { bundle } = await params;
  const [index, manifest, effects] = await Promise.all([
    loadResultsIndex(),
    loadManifestOptional(bundle),
    loadCatbiasOptional<EffectRow[]>(`results/${bundle}/effects.json`, SCHEMAS.effects),
  ]);
  return (
    <>
      <PageHeader
        eyebrow={`Results · ${bundle}`}
        title="Compare models"
        description="One contrast across all models, for every metric. The primary metric is outlined; the others are secondary."
        actions={
          index ? (
            <BundlePicker bundles={index.bundles} current={bundle} defaultId={index.default} />
          ) : undefined
        }
      />
      <div className="space-y-4">
        <Link href={`/results/${bundle}/`} className="text-primary text-sm hover:underline">
          ← All models in {bundle}
        </Link>
        <Card>
          <CardHeader>
            <CardTitle>Effect by model</CardTitle>
            <CardDescription>
              Estimate with 95% CI per model; dashed line = no effect.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {manifest && effects ? (
              <CompareView
                models={manifest.models.map((m) => ({ tag: m.model_tag, label: m.label }))}
                contrasts={manifest.contrasts.map((c) => ({
                  value: c.contrast_id,
                  label: c.label,
                }))}
                metrics={manifest.metrics.map((m) => ({
                  id: m.metric_id,
                  label: m.label,
                  instrument: m.instrument,
                }))}
                effects={effects.map((e) => ({
                  model_tag: e.model_tag,
                  contrast_id: e.contrast_id,
                  metric_id: e.metric_id,
                  estimate: e.estimate,
                  ci_low: e.ci_low,
                  ci_high: e.ci_high,
                }))}
                primaryMetric={manifest.analysis.primary_metric}
              />
            ) : (
              <p className="text-muted-foreground text-sm">No effect estimates in this bundle.</p>
            )}
          </CardContent>
        </Card>
      </div>
    </>
  );
}
