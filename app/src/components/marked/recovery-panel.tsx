import { CheckCircle2, XCircle } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import type { MarkedRecoveryCheck } from "@/lib/marked-types";

/** Pass/fail list of the simulation acceptance checks. */
export function RecoveryPanel({ checks }: { checks: MarkedRecoveryCheck[] }) {
  if (checks.length === 0)
    return <p className="text-muted-foreground text-sm">No checks recorded.</p>;
  const passed = checks.filter((c) => c.passed).length;
  return (
    <div className="space-y-3">
      <Badge variant={passed === checks.length ? "secondary" : "destructive"}>
        {passed} / {checks.length} checks passed
      </Badge>
      <ul className="space-y-2">
        {checks.map((c) => (
          <li key={c.id} className="flex items-start gap-2 rounded-md border px-3 py-2 text-sm">
            {c.passed ? (
              <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-green-600" aria-label="passed" />
            ) : (
              <XCircle className="text-destructive mt-0.5 size-4 shrink-0" aria-label="failed" />
            )}
            <div>
              <div className="font-medium">{c.description}</div>
              <div className="text-muted-foreground text-xs">
                <code>{c.id}</code>
                {c.detail != null && c.detail !== "" && (
                  <>
                    {" · "}
                    {typeof c.detail === "string" ? c.detail : JSON.stringify(c.detail)}
                  </>
                )}
              </div>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
