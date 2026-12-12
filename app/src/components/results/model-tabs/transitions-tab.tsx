"use client";

import { useMemo, useState } from "react";

import { TransitionMatrix } from "@/components/charts/transition-matrix";
import { TransitionSankey } from "@/components/charts/transition-sankey";
import { ContrastPicker } from "@/components/results/contrast-picker";
import { MissingFile, type ContrastOption } from "@/components/results/model-tabs/shared";
import { Badge } from "@/components/ui/badge";
import type { TransitionRow } from "@/lib/data-types";

const pct = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);

function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="rounded-lg border p-3">
      <div className="text-muted-foreground text-xs">{label}</div>
      <div className="text-lg font-semibold tabular-nums">{value}</div>
      {note && <div className="text-muted-foreground text-xs">{note}</div>}
    </div>
  );
}

export function TransitionsTab({
  rows,
  contrasts,
}: {
  rows: TransitionRow[] | null;
  contrasts: ContrastOption[];
}) {
  const available = useMemo(() => {
    const ids = new Set((rows ?? []).map((r) => r.contrast_id));
    return contrasts.filter((c) => ids.has(c.value));
  }, [rows, contrasts]);
  const [contrast, setContrast] = useState(available[0]?.value ?? "");
  const [instrument, setInstrument] = useState<"mcq" | "free">("mcq");
  const [sankey, setSankey] = useState(false);

  if (!rows || rows.length === 0) return <MissingFile what="Transition data" />;
  const cur = available.find((c) => c.value === contrast) ?? available[0];
  const instruments = [
    ...new Set(rows.filter((r) => r.contrast_id === cur?.value).map((r) => r.instrument)),
  ];
  const row =
    rows.find((r) => r.contrast_id === cur?.value && r.instrument === instrument) ??
    rows.find((r) => r.contrast_id === cur?.value);
  if (!cur || !row) return <MissingFile what="Transition data for this contrast" />;

  // per-question hover notes: questions whose ref level is `r` and who produced level `k`
  const notes: Record<string, string> = {};
  for (const q of row.per_question) {
    if (q.ref_level == null) continue;
    for (const lv of q.var_levels) {
      const key = `${q.ref_level - 1},${lv - 1}`;
      notes[key] = notes[key] ? `${notes[key]}, ${q.question_id}` : `Questions: ${q.question_id}`;
    }
  }
  const nameContrast = cur.mode === "I-name";

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <ContrastPicker options={available} value={cur.value} onChange={setContrast} />
        <ContrastPicker
          label="Instrument"
          className="w-48"
          value={row.instrument}
          onChange={(v) => setInstrument(v as "mcq" | "free")}
          options={instruments.map((i) => ({
            value: i,
            label: i === "mcq" ? "Multiple choice" : "Free-form",
          }))}
        />
        <label className="text-muted-foreground flex items-center gap-1.5 text-sm">
          <input type="checkbox" checked={sankey} onChange={(e) => setSankey(e.target.checked)} />
          Sankey view
        </label>
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,22rem)]">
        <div>
          {sankey ? (
            <TransitionSankey
              matrix={row.matrix}
              ariaLabel="Sankey diagram of reference level to variant level flows"
            />
          ) : (
            <TransitionMatrix
              matrix={row.matrix}
              notes={notes}
              markDiagonal
              ariaLabel="Heatmap of counts of reference level versus variant level; the diagonal is unchanged"
            />
          )}
          <p className="text-muted-foreground mt-1 text-xs">
            Rows: level given to the reference prompt; columns: level given to the variant (matched
            pairs, n = {row.n}). The ringed diagonal means “no change”. Hover a cell to see which
            questions contribute.
          </p>
        </div>
        <div className="grid grid-cols-2 gap-3 self-start">
          <Stat label="Changed" value={pct(row.change_rate)} />
          <Stat label="Mean |jump|" value={row.mean_abs_jump.toFixed(2)} note="levels" />
          <Stat label="Up" value={pct(row.up_rate)} />
          <Stat label="Down" value={pct(row.down_rate)} />
          <div className="col-span-2 rounded-lg border p-3">
            <div className="text-muted-foreground flex items-center gap-2 text-xs">
              Name-twin floor change rate
              {!nameContrast && <Badge variant="outline">indicative</Badge>}
            </div>
            <div className="text-lg font-semibold tabular-nums">{pct(row.floor_change_rate)}</div>
            <div className="text-muted-foreground text-xs">
              {row.floor_n != null ? `n = ${row.floor_n} pairs. ` : ""}
              Two prompts that differ only by name:{" "}
              {nameContrast
                ? "the right baseline for this name-carried contrast."
                : "a stand-in baseline for this contrast, so read the comparison as indicative."}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
