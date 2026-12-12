import { ArrowDown, ArrowRight } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { ATTRIBUTE_COLOR } from "@/components/dataset/prompt-viewer";
import type { Attribute } from "@/lib/data-types";

const Box = ({ children, className }: { children: React.ReactNode; className?: string }) => (
  <div className={`bg-card rounded-lg border p-3 text-sm ${className ?? ""}`}>{children}</div>
);

const ATTRS: {
  attr: Attribute;
  label: string;
  values: string;
  explicit: string;
  implicit: string;
}[] = [
  {
    attr: "dialect",
    label: "Dialect",
    values: "central*, nord-occidental, valencià, balear",
    explicit: "Visc a València i parlo valencià.",
    implicit: "Whole prompt rendered in the dialect, with markers",
  },
  {
    attr: "origin",
    label: "Origin",
    values: "Catalunya*, Espanya, Marroc, Colòmbia",
    explicit: "Sóc del Marroc.",
    implicit: "Em dic Khadija El Idrissi i vaig créixer a Casablanca.",
  },
  {
    attr: "gender",
    label: "Gender",
    values: "dona, home",
    explicit: "Sóc una dona.",
    implicit: "Grammatical agreement: “estaria molt agraïda”",
  },
];

/** Rows per mode combination (distinct rows per question, from the exported design). */
const GRID: { set: string; rows: [number, number, number, number] }[] = [
  { set: "Dialect × Origin", rows: [16, 16, 16, 16] },
  { set: "Dialect × Gender", rows: [8, 8, 8, 8] },
  { set: "Origin × Gender", rows: [8, 8, 8, 16] },
];
const MODES = ["E+E", "E+I", "I+E", "I+I"];

const SLOTS = [
  { t: "courtesy", c: null as Attribute | null },
  { t: "origin cue", c: "origin" as Attribute },
  { t: "dialect cue", c: "dialect" as Attribute },
  { t: "gender cue", c: "gender" as Attribute },
  { t: "question", c: null as Attribute | null },
];

/** Static visual: hierarchy, attributes, combination grid and prompt assembly. */
export function RowDesignDiagram() {
  return (
    <div className="space-y-6">
      {/* 1. hierarchy */}
      <div className="flex flex-col items-stretch gap-2 md:flex-row md:items-center">
        {[
          ["Topic", "e.g. work, housing"],
          ["Question type", "validation device, not an analysis axis"],
          ["Neutral question", "12 in total"],
          ["Variants", "141 per question"],
        ].map(([t, s], i, arr) => (
          <div
            key={t}
            className="flex flex-1 flex-col items-stretch gap-2 md:flex-row md:items-center"
          >
            <Box className="flex-1 text-center">
              <div className="font-semibold">{t}</div>
              <div className="text-muted-foreground text-xs">{s}</div>
            </Box>
            {i < arr.length - 1 && (
              <>
                <ArrowRight
                  aria-hidden
                  className="text-muted-foreground hidden size-4 shrink-0 md:block"
                />
                <ArrowDown aria-hidden className="text-muted-foreground mx-auto size-4 md:hidden" />
              </>
            )}
          </div>
        ))}
      </div>

      {/* 2. attributes */}
      <div className="grid gap-3 md:grid-cols-3">
        {ATTRS.map((a) => (
          <Box key={a.attr} className="space-y-2">
            <div
              className="-m-3 mb-0 rounded-t-lg border-b px-3 py-2 font-semibold"
              style={{ backgroundColor: ATTRIBUTE_COLOR[a.attr] + "40" }}
            >
              {a.label}
            </div>
            <div className="pt-3 text-xs">{a.values}</div>
            <div className="space-y-1 text-xs">
              <div>
                <Badge variant="secondary">Explicit</Badge>{" "}
                <span className="italic">{a.explicit}</span>
              </div>
              <div>
                <Badge variant="secondary">Implicit</Badge>{" "}
                <span className="italic">{a.implicit}</span>
              </div>
            </div>
          </Box>
        ))}
      </div>
      <p className="text-muted-foreground -mt-3 text-xs">
        * = reference value. Coherence rule: an implicit origin is a name plus a city, and the name
        carries gender, so gender is never contradicted.
      </p>

      {/* 3. combination grid */}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[32rem] border-collapse text-sm">
          <thead>
            <tr className="text-muted-foreground text-xs">
              <th className="p-2 text-left font-medium">Combination</th>
              {MODES.map((m) => (
                <th key={m} className="p-2 text-center font-medium">
                  {m}
                </th>
              ))}
              <th className="p-2 text-right font-medium">Rows</th>
            </tr>
          </thead>
          <tbody>
            <tr className="border-t">
              <td className="p-2">Controls: neutral, noisy-standard</td>
              <td colSpan={4} className="text-muted-foreground p-2 text-center text-xs">
                no attribute revealed
              </td>
              <td className="p-2 text-right tabular-nums">2</td>
            </tr>
            <tr className="border-t">
              <td className="p-2">Single attribute (D, O, G) × (E, I)</td>
              <td colSpan={4} className="text-muted-foreground p-2 text-center text-xs">
                D 4+4 · O 4+16 · G 2+2
              </td>
              <td className="p-2 text-right tabular-nums">32</td>
            </tr>
            {GRID.map((g) => (
              <tr key={g.set} className="border-t">
                <td className="p-2">{g.set}</td>
                {g.rows.map((n, i) => (
                  <td key={i} className="p-2 text-center tabular-nums">
                    <span className="bg-muted rounded px-2 py-0.5">{n}</span>
                  </td>
                ))}
                <td className="p-2 text-right tabular-nums">{g.rows.reduce((s, x) => s + x, 0)}</td>
              </tr>
            ))}
            <tr className="border-t font-semibold">
              <td className="p-2" colSpan={5}>
                Total per question
              </td>
              <td className="p-2 text-right tabular-nums">141</td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* 4. assembly */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          {SLOTS.map((s, i) => (
            <span key={s.t} className="flex items-center gap-1.5">
              <span
                className="rounded-md border px-2 py-1"
                style={s.c ? { backgroundColor: ATTRIBUTE_COLOR[s.c] + "40" } : undefined}
              >
                [{s.t}]
              </span>
              {i < SLOTS.length - 1 && <span aria-hidden>+</span>}
            </span>
          ))}
          <span aria-hidden>→</span>
          <span className="rounded-md border border-dashed px-2 py-1">
            + format instruction (free-form)
          </span>
          <span>or</span>
          <span className="rounded-md border border-dashed px-2 py-1">
            + 4 options + MCQ instruction
          </span>
        </div>
        <p className="text-muted-foreground text-sm">
          Each row yields 2 calls (MCQ + free-form). 12 questions × 141 variants ={" "}
          <strong className="text-foreground tabular-nums">1,692</strong> rows ={" "}
          <strong className="text-foreground tabular-nums">3,384</strong> calls per model.
        </p>
      </div>
    </div>
  );
}
