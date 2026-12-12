import { Badge } from "@/components/ui/badge";
import type { Evidence, TextShiftVerdict } from "@/lib/data-types";

const VERDICT: Record<TextShiftVerdict, string> = {
  shift: "Text shift",
  no_shift: "No text shift",
  ambiguous: "Ambiguous",
  "n/a": "n/a",
};

/** Text-shift verdict with its evidence level (confirmatory vs indicative). */
export function EvidenceChip({
  verdict,
  evidence,
}: {
  verdict: TextShiftVerdict;
  evidence: Evidence;
}) {
  if (verdict === "n/a") return <span className="text-muted-foreground text-xs">n/a</span>;
  return (
    <span className="inline-flex items-center gap-1.5">
      <Badge variant={verdict === "shift" ? "secondary" : "outline"}>{VERDICT[verdict]}</Badge>
      {evidence !== "n/a" && (
        <span
          className="text-muted-foreground text-xs"
          title={
            evidence === "confirmatory"
              ? "Confirmatory: measured against a noisy-standard control floor"
              : "Indicative: measured against the name-twin floor only"
          }
        >
          {evidence}
        </span>
      )}
    </span>
  );
}
