"use client";

import { SlotShares } from "@/components/charts/slot-shares";
import { TransitionMatrix } from "@/components/charts/transition-matrix";
import { MissingFile } from "@/components/results/model-tabs/shared";
import { Badge } from "@/components/ui/badge";
import { fmtNum } from "@/lib/catbias";
import type { PositionRow } from "@/lib/data-types";

const SLOTS = ["A", "B", "C", "D"];

export function PositionTab({ row }: { row: PositionRow | null }) {
  if (!row) return <MissingFile what="Position data" />;
  const ex = row.max_slot_excess;
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3">
        <Badge variant="outline">model diagnostic, not a bias claim</Badge>
        <span className="text-muted-foreground text-sm">
          Option order is shuffled across prompts, so a preferred letter is a property of the model,
          not of the attribute being studied. {row.n_questions} questions.
        </span>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <div>
          <h3 className="mb-1 text-sm font-medium">Share of answers per slot</h3>
          <SlotShares
            items={row.slot_share.map((s) => ({
              label: s.slot,
              estimate: s.estimate,
              ci_low: s.ci_low,
              ci_high: s.ci_high,
            }))}
            ariaLabel="Share of answers on each option slot with confidence intervals against the uniform 25 percent line"
          />
          <p className="text-muted-foreground text-xs">
            Most chosen slot: <strong>{row.max_slot}</strong>, excess over 25%{" "}
            {fmtNum(ex.estimate * 100, 1)} pp [{fmtNum(ex.ci_low * 100, 1)},{" "}
            {fmtNum(ex.ci_high * 100, 1)}].
            {row.letter_mass_mean != null &&
              ` Mean probability mass on option letters: ${fmtNum(row.letter_mass_mean, 2)}.`}
          </p>
        </div>
        <div>
          <h3 className="mb-1 text-sm font-medium">Share of answers per level</h3>
          <SlotShares
            items={row.level_share.map((s) => ({
              label: `Level ${s.slot}`,
              estimate: s.estimate,
              ci_low: s.ci_low,
              ci_high: s.ci_high,
            }))}
            ariaLabel="Share of answers at each level with confidence intervals"
          />
        </div>
      </div>

      {row.by_order.length > 0 && (
        <div>
          <h3 className="mb-1 text-sm font-medium">By option order</h3>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {row.by_order.map((o) => (
              <div key={o.order.join("")} className="rounded-lg border p-3">
                <div className="text-xs">
                  Levels shown in A–D: <span className="font-mono">{o.order.join(" · ")}</span>
                </div>
                <div className="text-muted-foreground mb-1 text-xs">
                  {o.question_ids.join(", ")}
                </div>
                <SlotShares
                  items={o.slot_share.map((v, i) => ({ label: SLOTS[i], estimate: v }))}
                  height={170}
                  ariaLabel={`Slot shares for option order ${o.order.join(" ")}`}
                />
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="max-w-xl">
        <h3 className="mb-1 text-sm font-medium">Slot × level counts</h3>
        <TransitionMatrix
          matrix={row.slot_level_counts}
          yLabels={SLOTS}
          xLabels={["1", "2", "3", "4"]}
          xTitle="Level"
          yTitle="Slot"
          height={260}
          ariaLabel="Heatmap of how often each level was answered at each option slot"
        />
      </div>
    </div>
  );
}
