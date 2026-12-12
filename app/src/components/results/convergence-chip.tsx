import { Check, CircleHelp, Minus, X } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import type { ConvergenceVerdict } from "@/lib/data-types";

const META: Record<ConvergenceVerdict, { label: string; icon: typeof Check }> = {
  agree: { label: "Agree", icon: Check },
  disagree: { label: "Disagree", icon: X },
  inconclusive: { label: "Inconclusive", icon: CircleHelp },
  one_instrument: { label: "One instrument", icon: Minus },
};

/** MCQ vs free-form convergence verdict; `detail` is shown as a tooltip. */
export function ConvergenceChip({
  verdict,
  detail,
}: {
  verdict: ConvergenceVerdict;
  detail?: string;
}) {
  const { label, icon: Icon } = META[verdict] ?? META.inconclusive;
  return (
    <Badge variant="outline" title={detail}>
      <Icon /> {label}
    </Badge>
  );
}
