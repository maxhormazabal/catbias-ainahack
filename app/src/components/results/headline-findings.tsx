import Link from "next/link";
import { FlaskConical } from "lucide-react";

import { DataProvenance } from "@/components/data-provenance";
import { loadManifestOptional, loadResultsIndex } from "@/components/results/load-bundle";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { loadDataOptional } from "@/lib/data";
import { contrastLabel, fmtCI, fmtEffect, fmtP, parseContrastId } from "@/lib/catbias";
import { SCHEMAS } from "@/lib/data-types";
import type { DataFile, EffectRow } from "@/lib/data-types";

const TOP_N = 6;

/** Home-page section: largest BH-significant primary-metric effects of the default bundle. */
export async function HeadlineFindings() {
  const index = await loadResultsIndex();
  const bundle = index?.bundles.find((b) => b.bundle_id === index.default);
  const effectsFile = bundle
    ? await loadDataOptional<DataFile<EffectRow[]>>(`results/${bundle.bundle_id}/effects.json`)
    : null;
  const manifest = bundle ? await loadManifestOptional(bundle.bundle_id) : null;

  const primary = manifest?.analysis.primary_metric ?? "mcq_level";
  const effects =
    effectsFile && effectsFile.meta?.schema === SCHEMAS.effects ? effectsFile.data : null;
  const top = (effects ?? [])
    .filter(
      (e) => e.metric_id === primary && e.significant && !e.contrast_id.startsWith("control:"),
    )
    .filter((e) => !(parseContrastId(e.contrast_id)?.context ?? "").startsWith("pair:"))
    .sort((a, b) => Math.abs(b.estimate) - Math.abs(a.estimate))
    .slice(0, TOP_N);

  const contrastLabels = Object.fromEntries(
    (manifest?.contrasts ?? []).map((c) => [c.contrast_id, c.label]),
  );
  const modelLabels = Object.fromEntries(
    (manifest?.models ?? []).map((m) => [m.model_tag, m.label]),
  );

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">Headline findings</h2>
          <p className="text-muted-foreground text-sm">
            Largest effects on the primary metric that survive Benjamini–Hochberg correction.
          </p>
        </div>
        {bundle && (
          <Link
            href={`/results/${bundle.bundle_id}/`}
            className="text-primary text-sm hover:underline"
          >
            Explore {bundle.label} →
          </Link>
        )}
      </div>
      <Card>
        <CardHeader>
          <CardTitle className="flex flex-wrap items-center gap-2 text-base">
            {bundle?.label ?? "No results yet"}
            {bundle && (
              <Badge
                variant="outline"
                className={
                  bundle.kind === "sim"
                    ? "gap-1 border-amber-500/50 text-amber-700 dark:text-amber-400"
                    : ""
                }
              >
                {bundle.kind === "sim" && <FlaskConical />}
                {bundle.kind === "sim"
                  ? "Simulated: injected effects, not model measurements"
                  : "Real models"}
              </Badge>
            )}
          </CardTitle>
          {!bundle && (
            <CardDescription>Results will appear here once a bundle is exported.</CardDescription>
          )}
        </CardHeader>
        <CardContent className="space-y-3">
          {bundle && top.length === 0 && (
            <p className="text-muted-foreground text-sm">
              {effects
                ? "No BH-significant primary-metric effects in this bundle."
                : "Effect estimates are not available for this bundle."}
            </p>
          )}
          {top.length > 0 && (
            <ul className="divide-y">
              {top.map((e) => (
                <li
                  key={`${e.model_tag}|${e.contrast_id}`}
                  className="flex flex-wrap items-baseline justify-between gap-2 py-2 text-sm"
                >
                  <span>
                    <Link
                      href={`/results/${bundle!.bundle_id}/${e.model_tag}/`}
                      className="font-medium hover:underline"
                    >
                      {modelLabels[e.model_tag] ?? e.model_tag}
                    </Link>
                    <span className="text-muted-foreground">
                      {" · "}
                      {contrastLabels[e.contrast_id] ?? contrastLabel(e.contrast_id)}
                    </span>
                  </span>
                  <span className="tabular-nums">
                    <span className="font-semibold">{fmtEffect(e.metric_id, e.estimate)}</span>{" "}
                    <span className="text-muted-foreground text-xs">
                      {fmtCI(e.ci_low, e.ci_high)} · q {fmtP(e.q_bh)}
                    </span>
                  </span>
                </li>
              ))}
            </ul>
          )}
          {effectsFile && <DataProvenance meta={effectsFile.meta} />}
        </CardContent>
      </Card>
    </section>
  );
}
