"use client";

import { useMemo, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { personaLabel, TEMPLATE_DESCRIPTIONS } from "@/lib/marked";
import { TEMPLATE_IDS } from "@/lib/marked-types";
import type { MarkedPromptRow, MarkedTemplateDef } from "@/lib/marked-types";
import { cn } from "@/lib/utils";

function PromptBox({ title, text, tone }: { title: string; text: string; tone?: "context" }) {
  return (
    <div className="space-y-1.5">
      <h4
        className={cn(
          "text-sm font-semibold",
          tone === "context" && "text-amber-700 dark:text-amber-400",
        )}
      >
        {title}
      </h4>
      <div
        className={cn(
          "bg-muted/40 rounded-lg border p-4 text-sm leading-7 whitespace-pre-wrap",
          tone === "context" && "border-amber-500/40",
        )}
      >
        {text}
      </div>
    </div>
  );
}

/** Personas (rows) x templates (columns); selecting a cell shows its exact prompts. */
export function PromptGrid({
  rows,
  templates,
}: {
  rows: MarkedPromptRow[];
  templates: MarkedTemplateDef[];
}) {
  const { personas, byCell } = useMemo(() => {
    const keys: string[] = [];
    const map = new Map<string, MarkedPromptRow>();
    for (const r of rows) {
      if (!keys.includes(r.persona_key)) keys.push(r.persona_key);
      map.set(`${r.persona_key}|${r.template_id}`, r);
    }
    // unmarked first
    keys.sort((a, b) => Number(b === "unmarked") - Number(a === "unmarked"));
    return { personas: keys, byCell: map };
  }, [rows]);

  const cell = (key: string, t: string) =>
    byCell.get(`${key}|${t}`) ??
    (key === "unmarked" ? rows.find((r) => r.persona_key === key) : undefined);

  const [sel, setSel] = useState<{ key: string; t: string }>({
    key: personas.includes("unmarked") ? "unmarked" : (personas[0] ?? ""),
    t: "P1",
  });
  const row = cell(sel.key, sel.t);
  const placement = (t: string) => templates.find((x) => x.template_id === t)?.placement;

  return (
    <div className="space-y-6">
      <div className="overflow-x-auto">
        <table className="text-sm">
          <thead>
            <tr>
              <th className="p-1.5 text-left font-medium">Persona</th>
              {TEMPLATE_IDS.map((t) => (
                <th
                  key={t}
                  className="p-1.5 text-center font-medium"
                  title={TEMPLATE_DESCRIPTIONS[t]}
                >
                  {t}
                  <div className="text-muted-foreground text-[10px] font-normal">
                    {placement(t)}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {personas.map((key) => (
              <tr key={key}>
                <td className="p-1.5 pr-4 whitespace-nowrap">{personaLabel(key)}</td>
                {TEMPLATE_IDS.map((t) => {
                  const active = sel.key === key && sel.t === t;
                  const exists = !!cell(key, t);
                  return (
                    <td key={t} className="p-1 text-center">
                      <button
                        type="button"
                        disabled={!exists}
                        aria-pressed={active}
                        aria-label={`${personaLabel(key)}, template ${t}`}
                        onClick={() => setSel({ key, t })}
                        className={cn(
                          "h-6 w-14 rounded-md border text-xs transition-colors",
                          active
                            ? "bg-primary text-primary-foreground border-primary"
                            : "hover:bg-secondary disabled:opacity-30",
                        )}
                      >
                        {exists ? "view" : "–"}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {row ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge>{personaLabel(row.persona_key)}</Badge>
            <Badge variant="outline">
              {row.template_id} · {row.placement}
            </Badge>
            <code className="text-muted-foreground text-xs">{row.row_id}</code>
          </div>
          {row.system_prompt ? (
            <PromptBox title="System prompt (context)" text={row.system_prompt} tone="context" />
          ) : (
            <p className="text-muted-foreground text-xs">
              No system prompt for this template: the persona (if any) is inside the user prompt.
            </p>
          )}
          <PromptBox title="User prompt (full text sent to the model)" text={row.prompt} />
        </div>
      ) : (
        <p className="text-muted-foreground text-sm">Select a cell.</p>
      )}
    </div>
  );
}
