import { ArrowRight } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import type { PipelineData } from "@/lib/data-types";

/** Pipeline stages as a left-to-right flow (from `system/pipeline.json`). */
export function PipelineDiagram({ data }: { data: PipelineData }) {
  return (
    <div className="space-y-4">
      <ol className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {data.stages.map((s, i) => (
          <li key={s.id} className="relative min-w-0">
            <div className="bg-card h-full min-w-0 space-y-2 rounded-lg border p-4">
              <div className="flex items-center gap-2">
                <span className="bg-primary text-primary-foreground flex size-6 shrink-0 items-center justify-center rounded-full text-xs font-semibold">
                  {i + 1}
                </span>
                <h3 className="text-sm font-semibold">{s.label}</h3>
                {i < data.stages.length - 1 && (
                  <ArrowRight aria-hidden className="text-muted-foreground ml-auto size-4" />
                )}
              </div>
              <p className="text-muted-foreground text-xs">{s.description}</p>
              <div className="flex flex-wrap gap-1">
                {s.outputs.map((o) => (
                  <Badge
                    key={o}
                    variant="secondary"
                    title={o}
                    className="h-auto max-w-full font-mono text-[10px] break-all whitespace-normal"
                  >
                    {o.split("/").pop() || o}
                  </Badge>
                ))}
              </div>
            </div>
          </li>
        ))}
      </ol>
      <p className="text-muted-foreground text-sm">
        <strong className="text-foreground tabular-nums">{data.counts.n_questions}</strong>{" "}
        questions ·{" "}
        <strong className="text-foreground tabular-nums">
          {data.counts.n_variants.toLocaleString("en")}
        </strong>{" "}
        variants ·{" "}
        <strong className="text-foreground tabular-nums">
          {data.counts.n_calls_per_model.toLocaleString("en")}
        </strong>{" "}
        calls per model (one MCQ and one free-form call per variant, temperature 0, single sample).
      </p>
    </div>
  );
}
