import { cn } from "@/lib/utils";
import { fmtCI, fmtEffect, fmtP } from "@/lib/catbias";
import type { EffectSummary } from "@/lib/data-types";

/**
 * One effect estimate with a CI/q tooltip and a BH-significance marker.
 * `emphasis="primary"` is the headline cell; secondary cells are muted.
 */
export function EffectCell({
  metricId,
  effect,
  emphasis = "secondary",
}: {
  metricId: string;
  effect: EffectSummary | null | undefined;
  emphasis?: "primary" | "secondary";
}) {
  if (!effect) return <span className="text-muted-foreground">–</span>;
  const primary = emphasis === "primary";
  const title = `${fmtEffect(metricId, effect.estimate)}  95% CI ${fmtCI(effect.ci_low, effect.ci_high)}  q_BH ${fmtP(effect.q_bh)}${primary ? "" : "  (secondary metric)"}`;
  return (
    <span
      title={title}
      className={cn(
        "inline-flex items-baseline gap-1 tabular-nums",
        primary ? "text-foreground font-semibold" : "text-muted-foreground text-xs",
      )}
    >
      {fmtEffect(metricId, effect.estimate)}
      {effect.significant && (
        <span aria-label="BH-significant" className={primary ? "text-primary" : ""}>
          ●
        </span>
      )}
    </span>
  );
}
