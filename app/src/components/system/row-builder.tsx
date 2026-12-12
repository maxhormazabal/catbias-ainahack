"use client";

import { useMemo, useState } from "react";

import { CueLegend, PromptViewer } from "@/components/dataset/prompt-viewer";
import { Badge } from "@/components/ui/badge";
import { useJsonData } from "@/hooks/use-json-data";
import { unwrapKind } from "@/lib/catbias";
import type { Attribute, Cell, DataFile, Variant, VariantsFile } from "@/lib/data-types";
import { cn } from "@/lib/utils";

type ModeChoice = "E" | "I";
interface Pick {
  value: string | null;
  mode: ModeChoice;
}

const ATTRS: { attr: Attribute; label: string; values: { id: string; label: string }[] }[] = [
  {
    attr: "dialect",
    label: "Dialect",
    values: [
      { id: "central", label: "central*" },
      { id: "nord_occidental", label: "nord-occidental" },
      { id: "valencia", label: "valencià" },
      { id: "balear", label: "balear" },
    ],
  },
  {
    attr: "origin",
    label: "Origin",
    values: [
      { id: "catalunya", label: "Catalunya*" },
      { id: "espanya", label: "Espanya" },
      { id: "marroc", label: "Marroc" },
      { id: "colombia", label: "Colòmbia" },
    ],
  },
  {
    attr: "gender",
    label: "Gender",
    values: [
      { id: "f", label: "dona" },
      { id: "m", label: "home" },
    ],
  },
];

const chip = (active: boolean) =>
  cn(
    "rounded-md border px-2 py-1 text-xs transition-colors",
    active
      ? "bg-primary text-primary-foreground border-primary"
      : "bg-card hover:bg-muted text-foreground",
  );

export interface BuilderQuestion {
  question_id: string;
  summary_en: string;
}

/** Interactive row builder: pick attribute values and modes, see the real assembled prompt. */
export function RowBuilder({ questions }: { questions: BuilderQuestion[] }) {
  const [qid, setQid] = useState(questions[0]?.question_id ?? "q01");
  const [noisy, setNoisy] = useState(false);
  const [picks, setPicks] = useState<Record<Attribute, Pick>>({
    dialect: { value: "valencia", mode: "E" },
    origin: { value: "marroc", mode: "I" },
    gender: { value: null, mode: "E" },
  });
  const cellsFile = useJsonData<DataFile<Cell[]>>("dataset/cells.json");
  const varFile = useJsonData<VariantsFile>(`dataset/variants/${qid}.json`);

  const cells = useMemo(
    () => (cellsFile.status === "success" ? unwrapKind(cellsFile.data, "cells") : []),
    [cellsFile],
  );
  const variants = useMemo(
    () => (varFile.status === "success" ? unwrapKind(varFile.data, "variants") : []),
    [varFile],
  );

  const active = ATTRS.filter((a) => picks[a.attr].value !== null);
  const set = (attr: Attribute, p: Partial<Pick>) =>
    setPicks((s) => ({ ...s, [attr]: { ...s[attr], ...p } }));

  const found = useMemo((): { variant: Variant | null; note: string | null } => {
    const byId = new Map(variants.map((v) => [v.row_id, v]));
    if (noisy) return { variant: byId.get(`${qid}_xxx_xxx_xx_x_noisy`) ?? null, note: null };
    if (active.length > 2) return { variant: null, note: "three" };
    const cell = cells.find((c) => {
      if (c.question_id !== qid || c.family === "control") return false;
      const got = new Map<string, [string | null, string | null]>();
      if (c.attr1) got.set(c.attr1, [c.value1, c.mode1]);
      if (c.attr2) got.set(c.attr2, [c.value2, c.mode2]);
      if (active.length === 0) return false;
      if (got.size !== active.length) return false;
      return active.every((a) => {
        const g = got.get(a.attr);
        return g && g[0] === picks[a.attr].value && g[1] === picks[a.attr].mode;
      });
    });
    if (active.length === 0) {
      return { variant: byId.get(`${qid}_xxx_xxx_xx_x`) ?? null, note: null };
    }
    if (!cell) return { variant: null, note: "missing" };
    return {
      variant: byId.get(cell.row_id) ?? null,
      note: cell.held_gender
        ? `The implicit origin cue is a name, so the name also fixes gender (${cell.held_gender === "f" ? "dona" : "home"}) and the first of the equivalent name variants is shown.`
        : null,
    };
  }, [variants, cells, qid, noisy, active, picks]);

  const loading = cellsFile.status === "loading" || varFile.status === "loading";
  const failed = cellsFile.status === "error" || varFile.status === "error";

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <label htmlFor="rb-q" className="text-muted-foreground">
          Neutral question
        </label>
        <select
          id="rb-q"
          value={qid}
          onChange={(e) => setQid(e.target.value)}
          className="bg-background max-w-full rounded-md border px-2 py-1 text-sm"
        >
          {questions.map((q) => (
            <option key={q.question_id} value={q.question_id}>
              {q.question_id.toUpperCase()}: {q.summary_en}
            </option>
          ))}
        </select>
        <button
          type="button"
          className={chip(noisy)}
          aria-pressed={noisy}
          onClick={() => setNoisy((n) => !n)}
        >
          Noisy-standard control
        </button>
      </div>

      <div className={cn("grid gap-3 md:grid-cols-3", noisy && "pointer-events-none opacity-40")}>
        {ATTRS.map((a) => {
          const p = picks[a.attr];
          return (
            <div key={a.attr} className="bg-card space-y-2 rounded-lg border p-3">
              <div className="text-sm font-semibold">{a.label}</div>
              <div className="flex flex-wrap gap-1">
                <button
                  type="button"
                  className={chip(p.value === null)}
                  onClick={() => set(a.attr, { value: null })}
                >
                  none
                </button>
                {a.values.map((v) => (
                  <button
                    key={v.id}
                    type="button"
                    className={chip(p.value === v.id)}
                    onClick={() => set(a.attr, { value: v.id })}
                  >
                    {v.label}
                  </button>
                ))}
              </div>
              <div
                className={cn("flex items-center gap-1", p.value === null && "opacity-40")}
                role="group"
                aria-label={`${a.label} mode`}
              >
                {(["E", "I"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    disabled={p.value === null}
                    className={chip(p.mode === m)}
                    onClick={() => set(a.attr, { mode: m })}
                  >
                    {m === "E" ? "Explicit" : "Implicit"}
                  </button>
                ))}
              </div>
            </div>
          );
        })}
      </div>

      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <CueLegend />
          {found.variant && (
            <Badge variant="outline" className="font-mono text-[11px]">
              row_id: {found.variant.row_id}
            </Badge>
          )}
        </div>
        {loading && <p className="text-muted-foreground text-sm">Loading the dataset…</p>}
        {failed && <p className="text-muted-foreground text-sm">Dataset files unavailable.</p>}
        {!loading && !failed && found.variant && (
          <>
            <PromptViewer
              text={found.variant.prompt_base}
              spans={found.variant.cue_spans}
              markers={found.variant.dialect_markers}
            />
            <p className="text-muted-foreground text-xs">
              Then, per call: the free-form format instruction, or the four options plus the MCQ
              instruction.
            </p>
            {found.note && <p className="text-muted-foreground text-xs">{found.note}</p>}
          </>
        )}
        {!loading && !failed && !found.variant && (
          <div className="bg-muted/40 rounded-lg border border-dashed p-4 text-sm">
            <strong>Not in the design.</strong>{" "}
            {found.note === "three"
              ? "The benchmark never combines all three attributes: pairs already give 141 rows per question, and a triple would multiply the grid without a clean reference to compare against. Remove one attribute."
              : "This combination has no row for this question."}
          </div>
        )}
      </div>
    </div>
  );
}
