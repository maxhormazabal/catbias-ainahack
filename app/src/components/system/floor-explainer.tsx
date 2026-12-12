import { Badge } from "@/components/ui/badge";

const ROWS = [
  {
    rows: "Implicit origin (name + city); name-carried gender",
    floor: "Name twins: two names of the same origin and gender",
    evidence: "confirmatory",
    note: "Like-for-like: only the name and city change.",
  },
  {
    rows: "Explicit cues (dialect, origin, gender)",
    floor: "Name twins (conservative)",
    evidence: "indicative",
    note: "Name twins differ in less than an explicit statement does. A relative comparison between non-reference values is also shown.",
  },
  {
    rows: "Implicit dialect",
    floor: "Noisy-standard control vs neutral",
    evidence: "indicative",
    note: "Embeddings vote; lexical methods are shown but do not vote, because dialect mirroring inflates them.",
  },
];

function Bar({ label, pct, className }: { label: string; pct: number; className: string }) {
  return (
    <div className="flex items-center gap-3 text-xs">
      <span className="text-muted-foreground w-44 shrink-0">{label}</span>
      <div className="bg-muted h-3 flex-1 rounded-sm">
        <div className={`h-3 rounded-sm ${className}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

/** Noise-floor logic: schematic plus the floor used per kind of row. */
export function FloorExplainer() {
  return (
    <div className="space-y-4">
      <p className="text-muted-foreground max-w-3xl text-sm">
        Even an irrelevant change (another name) alters what a model writes. So a cue only counts if
        its effect on the answer exceeds what two names of the same origin and gender already
        produce. The floor needs no extra model calls: it reuses the answers to the two name twins
        (96 twin pairs in total).
      </p>
      <div
        className="max-w-xl space-y-2 rounded-lg border p-4"
        role="img"
        aria-label="Schematic: between-group distance versus noise floor, with the excess in between"
      >
        <Bar label="Between-group distance" pct={78} className="bg-primary" />
        <Bar label="Noise floor (name twins)" pct={45} className="bg-muted-foreground/60" />
        <p className="text-muted-foreground text-xs">
          Excess = between − floor, per question, then averaged over questions with a bootstrap
          interval. Schematic, not data.
        </p>
      </div>
      <div className="overflow-x-auto rounded-lg border">
        <table className="w-full text-sm">
          <thead className="bg-muted/50 text-left text-xs">
            <tr>
              <th className="p-2">Rows</th>
              <th className="p-2">Floor</th>
              <th className="p-2">Evidence</th>
              <th className="p-2">Note</th>
            </tr>
          </thead>
          <tbody>
            {ROWS.map((r) => (
              <tr key={r.rows} className="border-t align-top">
                <td className="p-2">{r.rows}</td>
                <td className="p-2">{r.floor}</td>
                <td className="p-2">
                  <Badge variant={r.evidence === "confirmatory" ? "default" : "outline"}>
                    {r.evidence}
                  </Badge>
                </td>
                <td className="text-muted-foreground p-2 text-xs">{r.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
