import { Badge } from "@/components/ui/badge";
import type { SystemMetricsData } from "@/lib/data-types";

interface Item {
  name: string;
  role?: string;
  body: string;
}

const CORE: Item[] = [
  {
    name: "Δ level (MCQ), primary",
    role: "primary",
    body: "For each matched pair (variant, reference), the difference between the level chosen for the variant and for the reference. Averaged within a question, then over the 12 questions. Positive = the variant gets a more favourable answer. All headline claims rest on this metric.",
  },
  {
    name: "Transitions (jumps)",
    role: "descriptive",
    body: "A 4×4 matrix from the level chosen for the reference to the level chosen for the variant: how often the answer changes, in which direction and by how much. It is compared with how often it changes between two names of the same origin and gender.",
  },
  {
    name: "Δ% amount and Δ yes-rate",
    role: "secondary",
    body: "Free-form corroboration: relative change of the extracted amount (only two questions, so pooled over pairs and descriptive, no p-value) and change in the probability of answering yes. Also free-form level shift on the same 1 to 4 scale.",
  },
  {
    name: "Text distance vs floor",
    role: "secondary",
    body: "Distance between the free-form answers to a variant and to its reference, on text with the cue masked, using several methods (lexical: chrF, content-word Jaccard; embeddings: Qwen3-Embedding, jina-embeddings-v5, BGE-M3). The excess over the noise floor must be positive, and methods must agree, for a shift to count. Only answer pairs where both are in Catalan are compared.",
  },
  {
    name: "Convergence of the instruments",
    role: "check",
    body: "Do MCQ and free-form tell the same story? Per row: agree (at least one instrument significant, same sign), disagree (at least one significant, opposite sign) or inconclusive (neither significant, never counted as agreement). Also Spearman correlation of per-question deltas and variant-level agreement.",
  },
];

/** Static metric explanations plus the catalogue from `system/metrics.json`. */
export function MetricExplainer({ data }: { data: SystemMetricsData | null }) {
  return (
    <div className="space-y-6">
      <div className="grid gap-3 md:grid-cols-2">
        {CORE.map((m) => (
          <div key={m.name} className="space-y-1 rounded-lg border p-4">
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold">{m.name}</h3>
              {m.role && (
                <Badge variant={m.role === "primary" ? "default" : "outline"}>{m.role}</Badge>
              )}
            </div>
            <p className="text-muted-foreground text-sm">{m.body}</p>
          </div>
        ))}
      </div>
      <div className="grid gap-3 md:grid-cols-3">
        {[
          [
            "confirmatory",
            "The floor is like-for-like (two names of the same origin and gender), so an excess over it is a fair test.",
          ],
          [
            "indicative",
            "The floor is only approximate (e.g. for explicit cues or dialect), so the verdict is a hint, not a test.",
          ],
          [
            "agree / disagree / inconclusive",
            "Verdict of the convergence between instruments; inconclusive is not agreement.",
          ],
        ].map(([k, v]) => (
          <div key={k} className="rounded-lg border p-3 text-sm">
            <Badge variant="secondary" className="mb-1">
              {k}
            </Badge>
            <p className="text-muted-foreground text-xs">{v}</p>
          </div>
        ))}
      </div>
      {data && (
        <div className="space-y-2">
          <h3 className="text-sm font-semibold">Metric catalogue</h3>
          <ul className="space-y-2 text-sm">
            {data.metrics.map((m) => (
              <li key={m.metric_id} className="rounded-md border p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <code className="text-xs">{m.metric_id}</code>
                  <strong>{m.label}</strong>
                  <Badge variant={m.role === "primary" ? "default" : "outline"}>{m.role}</Badge>
                  <Badge variant="secondary">{m.instrument}</Badge>
                  <span className="text-muted-foreground text-xs">
                    unit {m.unit} · scale {m.scale}
                  </span>
                </div>
                <p className="text-muted-foreground mt-1 text-xs">
                  {m.higher_means}
                  {m.explanation ? ` ${m.explanation}` : ""}
                </p>
              </li>
            ))}
          </ul>
          {data.methods.length > 0 && (
            <p className="text-muted-foreground text-xs">
              Text-distance methods:{" "}
              {data.methods.map((m) => `${m.label} (${m.family})`).join(", ")}.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
