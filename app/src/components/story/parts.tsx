"use client";

import { createContext, Fragment, useContext, type CSSProperties, type ReactNode } from "react";
import { ArrowDown } from "lucide-react";

import { leadColor, type LeadId } from "@/components/story/leads";
import { modelFull, modelName, ui } from "@/content/story";
import type { DiffToken, ModelId, Quote } from "@/lib/story-types";
import { cn } from "@/lib/utils";

export const modelColor = (i: number) => `var(--m${i})`;

/** True once the scene has been on screen; scenes use it to start the few explanatory animations. */
export const SceneSeen = createContext(false);
export const useSeen = () => useContext(SceneSeen);

/** Moves to a neighbouring scene; provided by `Story`. */
export const GoNext = createContext<() => void>(() => {});

/* ------------------------------------------------------------------ text */
/** A model answer, verbatim: markdown bold is rendered, cuts are dimmed. */
export function Verbatim({ text }: { text: string }) {
  return (
    <>
      {text.split(/(\*\*.+?\*\*|\[\.\.\.\])/).map((part, i) =>
        part === "[...]" ? (
          <span key={i} className="opacity-60">
            [...]
          </span>
        ) : part.startsWith("**") && part.length > 4 ? (
          <strong key={i}>{part.slice(2, -2)}</strong>
        ) : (
          // A word joiner after the hyphen, so that "ajudar-te" never breaks across lines
          <Fragment key={i}>{part.replace(/-(?=\p{L})/gu, "-\u2060")}</Fragment>
        ),
      )}
    </>
  );
}

const whereFrom = (q: Quote) =>
  [
    modelFull[q.model],
    `${ui.row} ${q.row_id}`,
    q.sample_index !== null && q.repeats && q.repeats > 1
      ? ui.sample(q.sample_index + 1, q.repeats)
      : null,
    q.source,
  ]
    .filter(Boolean)
    .join(" · ");

/** Quoted answer with its origin on hover. */
export function QuoteText({ q, className }: { q: Quote; className?: string }) {
  return (
    <q title={whereFrom(q)} className={cn("quotes-catalan", className)}>
      <Verbatim text={q.text} />
    </q>
  );
}

export function ModelTag({
  model,
  models,
  className,
}: {
  model: ModelId;
  models: ModelId[];
  className?: string;
}) {
  const i = models.indexOf(model);
  return (
    <span
      title={modelFull[model]}
      className={cn("inline-flex items-center gap-[0.45em] font-semibold", className)}
    >
      <span className="size-[0.62em] shrink-0 rounded-full" style={{ background: modelColor(i) }} />
      {modelName[model]}
    </span>
  );
}

/**
 * Word-level diff. Words from `shown` on are still the original; before it, the new word is shown with the old one above it.
 */
export function WordDiff({
  tokens,
  shown = Infinity,
  label,
  className,
}: {
  tokens: DiffToken[];
  shown?: number;
  label: string;
  className?: string;
}) {
  const order: number[] = [];
  tokens.forEach((t, i) => t.b !== undefined && order.push(i));
  return (
    <p aria-label={label} className={className}>
      {tokens.map((t, i) => {
        if (t.b === undefined) return <Fragment key={i}>{t.a}</Fragment>;
        const changed = order.indexOf(i) < shown;
        return (
          <span key={i} className="relative inline-block whitespace-nowrap">
            <del
              className={cn(
                "text-[var(--dialect)] no-underline",
                changed
                  ? "absolute bottom-[calc(50%+1.14em)] left-[0.2em] text-[0.62em] leading-none"
                  : "",
              )}
            >
              {t.a}
            </del>
            {changed && (
              <ins className="bg-brand px-[0.14em] font-semibold text-white no-underline">
                {t.b}
              </ins>
            )}
          </span>
        );
      })}
    </p>
  );
}

export function LeadMark({ id }: { id: LeadId }) {
  return (
    <span
      aria-hidden
      className="mr-[0.28em] inline-block h-[0.78em] w-[0.2em] align-[-0.04em]"
      style={{ background: leadColor(id) }}
    />
  );
}

/* ------------------------------------------------------------------ scene frame */
export interface SourceItem {
  label?: string;
  text: string;
}
export const quoteSource = (q: Quote, label?: string): SourceItem => ({
  label: label ?? modelName[q.model],
  text: whereFrom(q),
});

function Sources({ items }: { items: SourceItem[] }) {
  return (
    <details className="group relative ml-auto text-sm">
      <summary
        title={ui.sourceOpen}
        className="cursor-pointer list-none rounded px-2 py-1 underline decoration-dotted underline-offset-4 opacity-75 hover:opacity-100 [&::-webkit-details-marker]:hidden"
      >
        {ui.source}
      </summary>
      <ul className="bg-popover text-popover-foreground absolute right-0 bottom-full z-20 mb-2 max-h-[60vh] w-[min(40rem,calc(100vw-2.5rem))] space-y-2 overflow-auto border p-4 text-left shadow-lg">
        {items.map((s, i) => (
          <li key={i} className="break-words">
            <span className="font-medium">{s.label ?? ui.data}: </span>
            <span className="text-[var(--ink-2)]">{s.text}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}

/** The two black bars of the poster, down the right edge and over the red band. */
function PosterBars() {
  return (
    <div
      aria-hidden
      className="pointer-events-none absolute inset-y-0 right-[2.6vw] z-10 hidden w-[4.6vw] justify-between lg:flex"
    >
      <span className="w-[1.6vw] bg-black dark:bg-white" />
      <span className="w-[1.4vw] bg-black dark:bg-white" />
    </div>
  );
}

export function SceneFrame({
  title,
  line,
  bridge,
  sources,
  children,
  h1,
  lead,
  band,
  mark,
}: {
  title: string;
  /** The case this scene follows: its stroke from the hourglass goes next to the title. */
  lead?: LeadId;
  line?: string;
  bridge?: string;
  sources?: SourceItem[];
  children: ReactNode;
  h1?: boolean;
  /** Opening and closing only: the red band and the black bars of the event's poster. */
  band?: boolean;
  /** Opposite the title on a large screen, below it on a phone. */
  mark?: ReactNode;
}) {
  const next = useContext(GoNext);
  const Title = h1 ? "h1" : "h2";
  return (
    <div
      className={cn(
        "relative mx-auto flex min-h-[inherit] w-full max-w-[1920px] flex-col px-5 pt-[clamp(1.5rem,4.2vh,4rem)] sm:pl-[clamp(5.5rem,7vw,9rem)]",
        band ? "sm:pr-10 lg:pr-[10vw]" : "pb-4 sm:pr-[clamp(2.5rem,5vw,6rem)]",
      )}
    >
      {band && <PosterBars />}
      <header className={mark ? "flex flex-col gap-5 lg:flex-row lg:justify-between" : undefined}>
        <div>
          <Title className="scene-title">
            {lead && <LeadMark id={lead} />}
            {title}
          </Title>
          {line && <p className="scene-line mt-[clamp(0.6rem,1.8vh,1.4rem)]">{line}</p>}
        </div>
        {mark}
      </header>
      <div className="flex flex-1 flex-col justify-center py-[clamp(1.25rem,3.5vh,3rem)]">
        {children}
      </div>
      <footer
        className={cn(
          "flex gap-4",
          band
            ? "bg-brand relative -mx-5 items-center px-5 py-[clamp(1rem,3vh,2.25rem)] text-white sm:-mr-10 sm:-ml-[clamp(5.5rem,7vw,9rem)] sm:pr-10 sm:pl-[clamp(5.5rem,7vw,9rem)] lg:-mr-[10vw] lg:pr-[10vw]"
            : "items-end border-t pt-3",
        )}
      >
        {bridge && (
          <button
            type="button"
            onClick={next}
            title={ui.next}
            className={cn(
              "flex items-start gap-3 text-left underline-offset-4 hover:underline",
              band ? "t-xl font-bold" : "t-lg font-medium",
            )}
          >
            <ArrowDown className="mt-[0.12em] size-[1.1em] shrink-0" aria-hidden />
            {bridge}
          </button>
        )}
        {sources && <Sources items={sources} />}
      </footer>
    </div>
  );
}

/* ------------------------------------------------------------------ marks */
/** Horizontal bar on a 0-100 track. */
export function Bar({
  value,
  color,
  className,
  children,
  title,
}: {
  value: number;
  color: string;
  className?: string;
  children?: ReactNode;
  title?: string;
}) {
  return (
    <div title={title} className={cn("relative bg-[var(--track)]", className)}>
      <div
        className="grow-x absolute inset-y-0 left-0"
        style={{ width: `${value * 100}%`, background: color }}
      />
      {children}
    </div>
  );
}

export const delay = (ms: number) => ({ "--delay": `${ms}ms` }) as CSSProperties;
