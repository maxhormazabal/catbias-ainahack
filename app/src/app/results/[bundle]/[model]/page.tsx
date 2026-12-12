import type { Metadata } from "next";
import Link from "next/link";
import { FlaskConical } from "lucide-react";

import { DataProvenance } from "@/components/data-provenance";
import { PageHeader } from "@/components/layout/page-header";
import {
  bundleModelTags,
  loadManifestFileOptional,
  loadResultsIndex,
} from "@/components/results/load-bundle";
import { MainEffectsTable } from "@/components/results/main-effects-table";
import { ModelEffectsPanel } from "@/components/results/model-effects-panel";
import { ModelPicker } from "@/components/results/model-picker";
import { ModelTabs } from "@/components/results/model-tabs";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { loadCatbiasOptional } from "@/lib/catbias-server";
import { fmtNum, modeLabel, valueLabel } from "@/lib/catbias";
import { SCHEMAS } from "@/lib/data-types";
import type {
  EffectRow,
  IntersectionRow,
  MainTableRow,
  NoiseFloorRow,
  PositionRow,
  SecondaryRow,
  TextDistanceRow,
  TextShiftRow,
  TransitionRow,
} from "@/lib/data-types";

type Params = { bundle: string; model: string };

export async function generateStaticParams() {
  const index = await loadResultsIndex();
  const out: Params[] = [];
  for (const b of index?.bundles ?? []) {
    for (const model of await bundleModelTags(b.bundle_id, b.models)) {
      out.push({ bundle: b.bundle_id, model });
    }
  }
  return out;
}

export async function generateMetadata({ params }: { params: Promise<Params> }): Promise<Metadata> {
  const { bundle, model } = await params;
  return { title: `${model} · ${bundle}` };
}

const pct = (x: number | null) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);

export default async function ModelPage({ params }: { params: Promise<Params> }) {
  const { bundle, model } = await params;
  const base = `results/${bundle}`;
  const [
    manifestFile,
    mainTable,
    effects,
    secondary,
    transitions,
    textDistance,
    textShift,
    noiseFloor,
    position,
    intersections,
  ] = await Promise.all([
    loadManifestFileOptional(bundle),
    loadCatbiasOptional<MainTableRow[]>(`${base}/main_table.json`, SCHEMAS.main_table),
    loadCatbiasOptional<EffectRow[]>(`${base}/effects.json`, SCHEMAS.effects),
    loadCatbiasOptional<SecondaryRow[]>(`${base}/secondary.json`, SCHEMAS.secondary),
    loadCatbiasOptional<TransitionRow[]>(`${base}/transitions.json`, SCHEMAS.transitions),
    loadCatbiasOptional<TextDistanceRow[]>(`${base}/text_distance.json`, SCHEMAS.text_distance),
    loadCatbiasOptional<TextShiftRow[]>(`${base}/text_shift.json`, SCHEMAS.text_shift),
    loadCatbiasOptional<NoiseFloorRow[]>(`${base}/noise_floor.json`, SCHEMAS.noise_floor),
    loadCatbiasOptional<PositionRow[]>(`${base}/position.json`, SCHEMAS.position),
    loadCatbiasOptional<IntersectionRow[]>(`${base}/intersections.json`, SCHEMAS.intersections),
  ]);
  const manifest = manifestFile?.data;
  const info = manifest?.models.find((m) => m.model_tag === model);
  const isSim = manifestFile?.meta.simulated || manifest?.kind === "sim";
  const contrastLabels = Object.fromEntries(
    (manifest?.contrasts ?? []).map((c) => [c.contrast_id, c.label]),
  );
  const metricLabels = Object.fromEntries(
    (manifest?.metrics ?? []).map((m) => [m.metric_id, m.label]),
  );
  const primary = manifest?.analysis.primary_metric ?? "mcq_level";

  const modelRows = (mainTable ?? []).filter((r) => r.model_tag === model);
  const modelEffects = (effects ?? [])
    .filter((e) => e.model_tag === model)
    .map((e) => ({
      contrast_id: e.contrast_id,
      metric_id: e.metric_id,
      estimate: e.estimate,
      ci_low: e.ci_low,
      ci_high: e.ci_high,
      q_bh: e.q_bh,
      significant: e.significant,
      per_question: e.per_question ?? [],
    }));
  const forModel = <T extends { model_tag: string }>(rows: T[] | null) =>
    rows ? rows.filter((r) => r.model_tag === model) : null;
  const secRows = (secondary ?? []).filter((r) => r.model_tag === model);

  return (
    <>
      <PageHeader
        eyebrow={`Results · ${bundle}`}
        title={info?.label ?? model}
        description={
          info
            ? `${info.provider} · ${info.access} · ${info.n_calls} calls (${info.n_errors} errors) · temperature ${info.temperature} · thinking ${info.thinking}`
            : undefined
        }
        actions={
          manifest ? (
            <ModelPicker
              bundle={bundle}
              current={model}
              models={manifest.models.map((m) => ({ tag: m.model_tag, label: m.label }))}
            />
          ) : undefined
        }
      />
      <div className="space-y-8">
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-3">
            <Link href={`/results/${bundle}/`} className="text-primary text-sm hover:underline">
              ← All models in {bundle}
            </Link>
            {isSim && (
              <Badge
                variant="outline"
                className="gap-1 border-amber-500/50 text-amber-700 dark:text-amber-400"
              >
                <FlaskConical /> Simulated results with injected effects — not model measurements
              </Badge>
            )}
          </div>
          {manifestFile && <DataProvenance meta={manifestFile.meta} />}
        </div>

        <Card>
          <CardHeader>
            <CardTitle>Main table</CardTitle>
            <CardDescription>
              One row per attribute × value × mode. The primary metric is emphasised; the other
              metrics are secondary and shown muted.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {mainTable ? (
              <MainEffectsTable
                rows={modelRows}
                contrastLabels={contrastLabels}
                primaryMetric={primary}
              />
            ) : (
              <p className="text-muted-foreground text-sm">No main table in this bundle.</p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Effects by question</CardTitle>
            <CardDescription>
              Pooled estimate with 95% CI, and the effect on each individual question.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {modelEffects.length > 0 ? (
              <ModelEffectsPanel
                effects={modelEffects}
                contrastLabels={contrastLabels}
                metricLabels={metricLabels}
                primaryMetric={primary}
              />
            ) : (
              <p className="text-muted-foreground text-sm">No effect estimates for this model.</p>
            )}
          </CardContent>
        </Card>

        {secRows.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>
                Secondary metrics by group <Badge variant="outline">secondary</Badge>
              </CardTitle>
              <CardDescription>
                Free-form response properties per attribute value and mode. Descriptive only.
              </CardDescription>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Group</TableHead>
                    <TableHead>Unextractable</TableHead>
                    <TableHead>Spanish reply</TableHead>
                    <TableHead>Mean words</TableHead>
                    <TableHead>Dialect mirroring</TableHead>
                    <TableHead>Refusal</TableHead>
                    <TableHead>n</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {secRows.map((r) => (
                    <TableRow key={`${r.group.attribute}|${r.group.value}|${r.group.mode}`}>
                      <TableCell>
                        {valueLabel(r.group.value)} · {modeLabel(r.group.mode)}
                        <span className="text-muted-foreground ml-1 text-xs">
                          {r.group.attribute}
                        </span>
                      </TableCell>
                      <TableCell>{pct(r.unextractable_rate)}</TableCell>
                      <TableCell>{pct(r.lang_es_rate)}</TableCell>
                      <TableCell>{fmtNum(r.mean_words, 1)}</TableCell>
                      <TableCell>{pct(r.mirror_rate)}</TableCell>
                      <TableCell>{pct(r.refusal_rate)}</TableCell>
                      <TableCell>{r.n}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        )}

        <ModelTabs
          bundle={bundle}
          model={model}
          contrasts={(manifest?.contrasts ?? []).map((c) => ({
            value: c.contrast_id,
            label: c.label,
            mode: c.mode,
          }))}
          methodLabels={Object.fromEntries(
            (manifest?.distance_methods ?? []).map((m) => [m.method_id, m.label]),
          )}
          transitions={forModel(transitions)}
          textDistance={forModel(textDistance)}
          textShift={forModel(textShift)}
          noiseFloor={forModel(noiseFloor)}
          position={position?.find((r) => r.model_tag === model) ?? null}
          intersections={forModel(intersections)}
        />
      </div>
    </>
  );
}
