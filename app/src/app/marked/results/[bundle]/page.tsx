import type { Metadata } from "next";
import { FlaskConical } from "lucide-react";

import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import { loadMarkedBundle } from "@/components/marked/load-marked";
import { MarkedResultsView } from "@/components/marked/results-view";
import { BundlePicker } from "@/components/results/bundle-picker";
import { loadMarkedIndex } from "@/components/results/load-bundle";
import { Badge } from "@/components/ui/badge";

export const dynamicParams = false;

/** Placeholder param keeps the static export valid when no marked bundle exists. */
const NONE = "none";

export async function generateStaticParams() {
  const bundles = await loadMarkedIndex();
  return bundles.length ? bundles.map((b) => ({ bundle: b.bundle_id })) : [{ bundle: NONE }];
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ bundle: string }>;
}): Promise<Metadata> {
  const { bundle } = await params;
  return { title: `Marked results · ${bundle}` };
}

export default async function MarkedBundlePage({
  params,
}: {
  params: Promise<{ bundle: string }>;
}) {
  const { bundle } = await params;
  const bundles = await loadMarkedIndex();
  if (bundle === NONE && bundles.length === 0) {
    return (
      <>
        <PageHeader eyebrow="Pipeline 2 · Results" title="Marked results" />
        <p className="text-muted-foreground">No marked result bundles have been exported yet.</p>
      </>
    );
  }
  const entry = bundles.find((b) => b.bundle_id === bundle);
  const data = await loadMarkedBundle(bundle);
  const manifest = data.manifest?.data;
  const simulated = data.manifest?.meta.simulated === true || manifest?.simulated === true;

  const header = (
    <PageHeader
      eyebrow="Pipeline 2 · Results"
      title={entry?.label ?? manifest?.label ?? bundle}
      description={
        <span className="flex flex-col gap-2">
          <span>
            Effect of the persona a user states (origin, dialect, gender) on where the model&apos;s
            answer falls along each question&apos;s bias dimension.
          </span>
          {simulated && (
            <Badge
              variant="outline"
              className="w-fit gap-1 border-amber-500/50 text-amber-700 dark:text-amber-400"
            >
              <FlaskConical /> Simulated: injected effects, not model measurements
            </Badge>
          )}
        </span>
      }
      actions={
        bundles.length > 0 ? (
          <BundlePicker bundles={bundles} current={bundle} basePath="/marked/results" />
        ) : undefined
      }
    />
  );
  if (!manifest || !data.manifest) {
    return (
      <>
        {header}
        <p className="text-muted-foreground">No manifest found for bundle “{bundle}”.</p>
      </>
    );
  }
  return (
    <>
      {header}
      <div className="space-y-8">
        {manifest.notes && manifest.notes.length > 0 && (
          <ul className="text-muted-foreground list-disc space-y-1 pl-5 text-sm">
            {manifest.notes.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
        )}
        <MarkedResultsView
          manifest={manifest}
          effects={data.effects}
          dimensions={data.dimensions}
          templates={data.templates}
          recovery={data.recovery}
        />
        <DataProvenance meta={data.manifest.meta} />
      </div>
    </>
  );
}
