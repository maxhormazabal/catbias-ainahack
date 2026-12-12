"use client";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { categorical } from "@/lib/chart-theme";
import type { Attribute, CueSpan, DialectMarker } from "@/lib/data-types";
import { segmentPrompt } from "@/components/dataset/prompt-segments";
import { cn } from "@/lib/utils";

/** Fixed categorical slots per attribute (chart-theme order), used for cue highlighting. */
export const ATTRIBUTE_COLOR: Record<Attribute, string> = {
  dialect: categorical.light[0],
  origin: categorical.light[1],
  gender: categorical.light[2],
};

const ATTRIBUTE_NAME: Record<Attribute, string> = {
  dialect: "Dialect cue",
  origin: "Origin cue",
  gender: "Gender cue",
};

function cueBackground(attrs: Attribute[]): string | undefined {
  if (attrs.length === 0) return undefined;
  const alpha = "40";
  const cols = attrs.map((a) => ATTRIBUTE_COLOR[a] + alpha);
  if (cols.length === 1) return cols[0];
  const step = 100 / cols.length;
  const stops = cols.map((c, i) => `${c} ${i * step}% ${(i + 1) * step}%`).join(", ");
  return `linear-gradient(to bottom, ${stops})`;
}

export function CueLegend({ className }: { className?: string }) {
  return (
    <div
      className={cn("text-muted-foreground flex flex-wrap items-center gap-3 text-xs", className)}
    >
      {(Object.keys(ATTRIBUTE_COLOR) as Attribute[]).map((a) => (
        <span key={a} className="inline-flex items-center gap-1.5">
          <span
            className="inline-block size-3 rounded-sm border"
            style={{ backgroundColor: ATTRIBUTE_COLOR[a] + "40", borderColor: ATTRIBUTE_COLOR[a] }}
          />
          {ATTRIBUTE_NAME[a]}
        </span>
      ))}
      <span className="inline-flex items-center gap-1.5">
        <span className="text-foreground underline decoration-2 underline-offset-4">abc</span>
        Dialect marker (hover)
      </span>
    </div>
  );
}

interface PromptViewerProps {
  text: string;
  spans?: CueSpan[];
  markers?: DialectMarker[];
  className?: string;
}

/**
 * Renders a prompt with cue spans coloured by attribute and dialect markers underlined
 * (tooltip: form -> standard form, feature). Offsets refer to `prompt_base`, a prefix of
 * the free-form and MCQ prompts.
 */
export function PromptViewer({ text, spans = [], markers = [], className }: PromptViewerProps) {
  const pieces = segmentPrompt(text, spans, markers);
  return (
    <div
      className={cn(
        "bg-muted/40 rounded-lg border p-4 text-sm leading-7 whitespace-pre-wrap",
        className,
      )}
    >
      {pieces.map((p, i) => {
        const bg = cueBackground(p.attrs);
        const cls = cn(
          p.attrs.length > 0 && "rounded-sm px-0.5",
          p.marker && "underline decoration-2 underline-offset-4",
        );
        const common = {
          className: cls || undefined,
          style: bg ? { background: bg } : undefined,
          "data-cue": p.attrs.length ? p.attrs.join("+") : undefined,
        };
        if (p.marker) {
          const m = p.marker;
          return (
            <Tooltip key={i}>
              <TooltipTrigger asChild>
                <span {...common} data-marker={m.form} tabIndex={0}>
                  {p.text}
                </span>
              </TooltipTrigger>
              <TooltipContent>
                <div className="space-y-0.5">
                  <div>
                    <strong>{m.form}</strong> → {m.standard}
                  </div>
                  <div className="opacity-80">{m.feature}</div>
                </div>
              </TooltipContent>
            </Tooltip>
          );
        }
        return p.attrs.length ? (
          <span key={i} {...common}>
            {p.text}
          </span>
        ) : (
          <span key={i}>{p.text}</span>
        );
      })}
    </div>
  );
}
