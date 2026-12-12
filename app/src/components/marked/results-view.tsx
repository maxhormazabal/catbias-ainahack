"use client";

import { useMemo, useState } from "react";

import { CrossModelTable } from "@/components/marked/cross-model-table";
import { DimensionHeatmap } from "@/components/marked/dimension-heatmap";
import { HeadlineTable } from "@/components/marked/headline-table";
import { PersonaHeatmap } from "@/components/marked/persona-heatmap";
import { RecoveryPanel } from "@/components/marked/recovery-panel";
import { TemplateConsistency } from "@/components/marked/template-consistency";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { metricLabel } from "@/lib/catbias";
import { metricIdOf } from "@/lib/marked";
import type {
  MarkedDimensionRow,
  MarkedEffectRow,
  MarkedManifestData,
  MarkedRecoveryCheck,
  MarkedTemplateRow,
} from "@/lib/marked-types";

interface Props {
  manifest: MarkedManifestData;
  effects: MarkedEffectRow[];
  dimensions: MarkedDimensionRow[];
  templates: MarkedTemplateRow[];
  recovery: MarkedRecoveryCheck[] | null;
}

/** Model + metric pickers and all result panels of one marked bundle. */
export function MarkedResultsView({ manifest, effects, dimensions, templates, recovery }: Props) {
  const models = manifest.models;
  const [model, setModel] = useState(models[0]?.model_tag ?? "");
  const primaryOf = (tag: string) => models.find((m) => m.model_tag === tag)?.primary_metric ?? "";
  const [metricByModel, setMetricByModel] = useState<Record<string, string>>({});

  const metricIds = useMemo(() => {
    const fromData = [
      ...new Set(effects.filter((e) => e.model_tag === model).map((e) => e.metric_id)),
    ];
    const fromManifest = manifest.metrics.map(metricIdOf).filter((m) => fromData.includes(m));
    return fromManifest.length ? fromManifest : fromData;
  }, [effects, manifest.metrics, model]);

  const metric = metricByModel[model] ?? primaryOf(model) ?? metricIds[0];
  const metricDefs = manifest.metrics.filter((m) => typeof m !== "string") as {
    metric_id: string;
    label?: string;
  }[];
  const labelOf = (id: string) =>
    metricDefs.find((m) => m.metric_id === id)?.label ?? metricLabel(id);
  const modelLabels = Object.fromEntries(models.map((m) => [m.model_tag, m.label]));
  const dimLabels = Object.fromEntries(manifest.dimensions.map((d) => [d.code, d.label]));
  const dimOrder = manifest.dimensions.map((d) => d.code);

  if (models.length === 0 || effects.length === 0) {
    return <p className="text-muted-foreground">No effect estimates exported for this bundle.</p>;
  }

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center gap-3">
        <Select value={model} onValueChange={setModel}>
          <SelectTrigger className="w-64" aria-label="Model">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {models.map((m) => (
              <SelectItem key={m.model_tag} value={m.model_tag}>
                {m.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Select
          value={metric}
          onValueChange={(v) => setMetricByModel((s) => ({ ...s, [model]: v }))}
        >
          <SelectTrigger className="w-64" aria-label="Metric">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {metricIds.map((id) => (
              <SelectItem key={id} value={id}>
                {labelOf(id)}
                {id === primaryOf(model) ? " (primary)" : ""}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <p className="text-muted-foreground text-xs">
          Effects are in answer levels (1 to 4) along each question&apos;s bias dimension, marked
          persona minus reference persona.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Headline effects by template</CardTitle>
          <CardDescription>
            Seven attribute contrasts. &quot;All&quot; pools the four templates; P1/P2 put the
            persona in the user prompt, C1/C2 in the system prompt; &quot;prompt&quot; and
            &quot;context&quot; pool each placement. ● = significant after BH correction.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <HeadlineTable effects={effects} model={model} metric={metric} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Dimension × attribute</CardTitle>
          <CardDescription>
            Effect on each of the bias dimensions (exploratory: 2 to 3 questions per dimension).
          </CardDescription>
        </CardHeader>
        <CardContent>
          <DimensionHeatmap
            rows={dimensions}
            model={model}
            metric={metric}
            dimLabels={dimLabels}
            dimOrder={dimOrder}
            metricLabel={labelOf(metric)}
          />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Template consistency</CardTitle>
          <CardDescription>
            Does the effect hold across the four templates, and does placing the persona in the
            system prompt (context) change it relative to the user prompt?
          </CardDescription>
        </CardHeader>
        <CardContent>
          <TemplateConsistency rows={templates} model={model} metric={metric} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Persona vs unmarked</CardTitle>
          <CardDescription>
            Each of the 26 marked personas against the same question with no persona, by template
            group.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <PersonaHeatmap
            effects={effects}
            model={model}
            metric={metric}
            metricLabel={labelOf(metric)}
          />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Cross-model headline estimates</CardTitle>
          <CardDescription>
            One row per model, all templates pooled, for the selected metric ({labelOf(metric)}).
          </CardDescription>
        </CardHeader>
        <CardContent>
          <CrossModelTable
            effects={effects}
            models={models}
            metric={metric}
            highlight={model}
            modelLabels={modelLabels}
          />
        </CardContent>
      </Card>

      {recovery && (
        <Card>
          <CardHeader>
            <CardTitle>Recovery and acceptance (simulation)</CardTitle>
            <CardDescription>
              Checks that the pipeline recovers the effects injected into the simulated models.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <RecoveryPanel checks={recovery} />
          </CardContent>
        </Card>
      )}
    </div>
  );
}
