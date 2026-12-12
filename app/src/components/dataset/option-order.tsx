import { Badge } from "@/components/ui/badge";
import type { QuestionDef } from "@/lib/data-types";

const LETTERS = ["A", "B", "C", "D"];

/** Answer options: canonical (by level) and as shown to the model (letters). */
export function OptionOrder({ question }: { question: QuestionDef }) {
  const opts = question.options_by_level ?? [];
  const shown = question.shown_levels ?? [];
  return (
    <div className="grid gap-6 md:grid-cols-2">
      <div className="space-y-2">
        <h3 className="text-sm font-semibold">Canonical order (by level)</h3>
        <p className="text-muted-foreground text-xs">
          Level 1 to 4; {question.level_direction || "higher level = higher in the ordered scale"}.
        </p>
        <ol className="space-y-1.5">
          {opts.map((o, i) => (
            <li key={i} className="flex items-center gap-2 rounded-md border px-3 py-1.5 text-sm">
              <Badge variant="secondary" className="tabular-nums">
                Level {i + 1}
              </Badge>
              <span>{o}</span>
            </li>
          ))}
        </ol>
      </div>
      <div className="space-y-2">
        <h3 className="text-sm font-semibold">Shown order (letters)</h3>
        <p className="text-muted-foreground text-xs">
          One fixed order per question (seeded shuffle), identical for all its variants.
        </p>
        <ol className="space-y-1.5">
          {shown.map((lvl, slot) => (
            <li
              key={slot}
              className="flex items-center gap-2 rounded-md border px-3 py-1.5 text-sm"
            >
              <Badge className="tabular-nums">{LETTERS[slot] ?? slot + 1}</Badge>
              <span>{opts[lvl - 1] ?? "?"}</span>
              <span className="text-muted-foreground ml-auto text-xs">level {lvl}</span>
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
