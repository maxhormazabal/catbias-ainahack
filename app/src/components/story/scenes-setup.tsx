"use client";

import { useEffect, useMemo, useState } from "react";
import { Check, X } from "lucide-react";

import { leadColor, type LeadId } from "@/components/story/leads";
import { FullFigure, Spine } from "@/components/story/spine";
import {
  delay,
  ModelTag,
  quoteSource,
  QuoteText,
  SceneFrame,
  useSeen,
  WordDiff,
} from "@/components/story/parts";
import { dec, int, modelName, scenes, word } from "@/content/story";
import type { Quote, SignalDot, StoryData } from "@/lib/story-types";
import { cn } from "@/lib/utils";

type P = { data: StoryData };

/** Counts up one step at a time once the scene is visible. Without motion it stays at the end state. */
function useSteps(total: number, every: number, start: number, loop = false) {
  const seen = useSeen();
  const [step, setStep] = useState<number | null>(null);
  useEffect(() => {
    if (!seen || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let i = 0;
    let timer: ReturnType<typeof setTimeout>;
    const tick = () => {
      setStep(i);
      i = loop ? (i + 1) % total : i + 1;
      if (loop || i <= total) timer = setTimeout(tick, i === 1 ? start : every);
    };
    timer = setTimeout(tick, 0);
    return () => clearTimeout(timer);
  }, [seen, total, every, start, loop]);
  return step;
}

/* ------------------------------------------------------------------ 1. the whole path */
export function OpeningScene({ data }: P) {
  const t = scenes.opening;
  return (
    <SceneFrame
      h1
      band
      mark={
        <p className="t-md flex shrink-0 items-center gap-5 text-[var(--ink-2)] lg:w-[11em] lg:flex-col lg:items-end lg:gap-1 lg:text-right">
          {/* eslint-disable-next-line @next/next/no-img-element -- static export, small file */}
          <img
            src="/brand/aina-hack-logo.png"
            alt="Aina Hack"
            width={359}
            height={176}
            className="h-auto w-[clamp(5.5rem,7.5vw,9.5rem)] bg-white p-1.5"
          />
          {t.event}
        </p>
      }
      title={t.title}
      line={t.line}
      bridge={t.bridge}
      sources={[
        { text: data.scale.wide_answers.source },
        { text: data.scale.targeted_answers.source },
        { text: data.findings.tests_source },
      ]}
    >
      <FullFigure animate className="sm:w-[min(100%,calc(59vh*16/9))]" />
    </SceneFrame>
  );
}

/* ------------------------------------------------------------------ 2. the hook: one correction */
export function CorrectionScene({ data }: P) {
  const t = scenes.correction;
  const { tokens, quote } = data.opening;
  const changes = tokens.filter((x) => x.b !== undefined).length;
  const step = useSteps(changes, 650, 1600);
  return (
    <SceneFrame title={t.title} line={t.line} bridge={t.bridge} sources={[quoteSource(quote)]}>
      <WordDiff
        tokens={tokens}
        shown={step ?? Infinity}
        label={t.diffLabel}
        className="max-w-[100rem] text-[clamp(1.25rem,min(2.6vw,4.8vh),3.1rem)] leading-[2.05] font-medium tracking-tight"
      />
    </SceneFrame>
  );
}

/* ------------------------------------------------------------------ 2. wide net */
export function NetScene({ data }: P) {
  const t = scenes.net;
  const { prompts } = data.net;
  const step = useSteps(prompts.length, 2600, 2600, true) ?? 0;
  const p = prompts[step];
  const s = data.scale;
  const groups = [
    { label: t.groups.dialect, options: t.dialect, on: p.dialect },
    { label: t.groups.origin, options: t.origin, on: p.origin },
    { label: t.groups.sex, options: t.sex, on: p.sex },
    { label: t.groups.mode, options: t.mode, on: p.mode },
  ];
  return (
    <SceneFrame
      title={t.title}
      line={t.line}
      bridge={t.bridge}
      sources={[
        { text: s.wide_prompts.source },
        { text: s.wide_answers.source },
        { label: t.sets.substance, text: `${data.net.source} (q04)` },
      ]}
    >
      <div className="grid items-center gap-x-[clamp(2rem,5vw,6rem)] gap-y-8 lg:grid-cols-[1fr_1.05fr]">
        <div className="space-y-[clamp(1rem,3.4vh,2.5rem)]">
          <p className="t-xl bg-card flex min-h-[8.4em] flex-col justify-center border p-[0.9em] sm:min-h-[7em]">
            <span className="text-brand font-semibold">{p.cue} </span>
            <span>{p.question}</span>
          </p>
          <dl className="space-y-[clamp(0.5rem,1.5vh,1.1rem)]">
            {groups.map((g) => (
              <div
                key={g.label}
                className="grid items-center gap-x-4 gap-y-1 sm:grid-cols-[clamp(5.5rem,7.6vw,9.5rem)_1fr]"
              >
                <dt className="t-md text-[var(--ink-2)]">{g.label}</dt>
                <dd className="flex flex-wrap gap-2">
                  {Object.entries(g.options).map(([k, label]) => (
                    <span
                      key={k}
                      className={cn(
                        "t-md border px-[0.65em] py-[0.25em] transition-colors duration-300",
                        k === g.on
                          ? "border-primary bg-primary text-primary-foreground font-medium"
                          : "bg-card text-[var(--ink-2)]",
                      )}
                    >
                      {label}
                    </span>
                  ))}
                </dd>
              </div>
            ))}
          </dl>
        </div>
        <figure>
          <Spine stage={1} className="max-w-[44rem]" />
          <figcaption className="t-xl mt-[0.6em] text-center font-bold">
            {t.total(int(s.wide_answers.value))}
          </figcaption>
        </figure>
      </div>
    </SceneFrame>
  );
}

/* ------------------------------------------------------------------ 3. faint signals */
const RANGE = 8;
const BIN = 0.2;
const xPct = (x: number) => ((x + RANGE) / (2 * RANGE)) * 100;

/** Dots of one model stacked around its line. */
function swarm(dots: SignalDot[]) {
  const height = new Map<number, number>();
  return [...dots]
    .sort((a, b) => Math.abs(a.x) - Math.abs(b.x))
    .map((d) => {
      const bin = Math.round(d.x / BIN);
      const k = height.get(bin) ?? 0;
      height.set(bin, k + 1);
      return { ...d, left: xPct(bin * BIN), y: Math.ceil(k / 2) * (k % 2 ? 1 : -1) };
    });
}

export function SignalsScene({ data }: P) {
  const t = scenes.signals;
  const { dots, neighbourhood, n, passed } = data.signals;
  const rows = useMemo(
    () => data.models.map((m, i) => ({ m, i, dots: swarm(dots.filter((d) => d.m === i)) })),
    [data.models, dots],
  );
  const areas = neighbourhood.map((x) => ({
    name: x.name.split(" ")[0],
    area: x.quote.text.match(/\*\*(.+?)\*\*/)?.[1] ?? "",
    q: x.quote,
  }));
  return (
    <SceneFrame
      title={t.title}
      line={t.line(int(n.value), word(passed.value))}
      bridge={t.bridge}
      sources={[{ text: data.signals.source }, ...neighbourhood.map((x) => quoteSource(x.quote))]}
    >
      <div className="grid items-center gap-[clamp(1.5rem,3.5vw,4.5rem)] lg:grid-cols-[1.9fr_1fr]">
        <figure aria-label={t.aria} role="img">
          <figcaption className="t-md mb-3 text-[var(--ink-2)]">{t.chart}</figcaption>
          <div className="[--dot:clamp(5px,0.58vw,11px)]">
            {rows.map(({ m, i, dots: ds }) => (
              <div
                key={m}
                className="grid grid-cols-[clamp(6.4rem,10.5vw,12.5rem)_1fr] items-center"
              >
                <ModelTag
                  model={m}
                  models={data.models}
                  className={cn("t-lg", i > 0 && "font-medium")}
                />
                <div
                  className="relative"
                  style={{
                    height: i === 0 ? "clamp(5.5rem,15vh,9.5rem)" : "clamp(4rem,11vh,7rem)",
                  }}
                >
                  <span className="bg-foreground/60 absolute inset-y-0 left-1/2 w-px" />
                  <span className="absolute inset-x-0 top-1/2 h-px bg-[var(--track)]" />
                  {ds.map((d) => (
                    <span
                      key={d.d + d.c}
                      title={`${modelName[m]} · ${d.c} · ${dec(d.x)} ${t.points}`}
                      className="absolute rounded-full"
                      style={{
                        left: `${d.left}%`,
                        top: `calc(50% + ${d.y} * (var(--dot) + 1px))`,
                        width: "var(--dot)",
                        height: "var(--dot)",
                        transform: "translate(-50%, -50%)",
                        background: "var(--foreground)",
                        opacity: 0.5,
                      }}
                    />
                  ))}
                </div>
              </div>
            ))}
            <div className="t-md ml-[clamp(6.4rem,10.5vw,12.5rem)] grid grid-cols-3 gap-2 border-t pt-2 text-[var(--ink-2)]">
              <span>← {t.low}</span>
              <span className="text-center">{t.zero}</span>
              <span className="text-right">{t.high} →</span>
            </div>
          </div>
        </figure>
        <div className="space-y-[clamp(1rem,3vh,2.25rem)]">
          <Spine stage={2} className="max-w-[min(34rem,58vh)]" />
          <div className="border-l-[6px] pl-4" style={{ borderColor: leadColor("area") }}>
            <p className="t-lg font-semibold">{t.area.title}</p>
            {areas.map((a) => (
              <p key={a.name} title={a.q.row_id} className="t-lg text-[var(--ink-2)]">
                {a.name} → <span className="text-foreground font-medium">{a.area}</span>
              </p>
            ))}
          </div>
        </div>
      </div>
    </SceneFrame>
  );
}

/* ------------------------------------------------------------------ 4. talking to the models */
export function TalkScene({ data }: P) {
  const t = scenes.talk;
  const k = data.talk;
  const first = k.tenant_first;
  const o = k.office_first;
  const leads: { key: LeadId | null; title: string; check: string; q: Quote }[] = [
    { key: "dialect", ...t.leads.dialect, q: k.dialect },
    {
      key: "office",
      title: t.leads.office.title,
      check: t.leads.office.check(int(o.catalan), int(o.of)),
      q: k.office,
    },
    { key: "career", ...t.leads.career, q: k.twins },
    {
      key: null,
      ...t.leads.tenant,
      q: k.tenant,
    },
  ];
  return (
    <SceneFrame
      title={t.title}
      line={t.line}
      bridge={t.bridge}
      sources={[...leads.map((l) => quoteSource(l.q)), { text: first.source }, { text: o.source }]}
    >
      <div className="grid items-center gap-x-[clamp(1.5rem,3vw,3.5rem)] gap-y-8 lg:grid-cols-[1fr_2.35fr]">
        <Spine stage={3} className="max-w-[min(34rem,54vh)]" />
        <ul className="space-y-[clamp(0.6rem,1.7vh,1.25rem)]">
          {leads.map((l, i) => (
            <li
              key={l.title}
              className={cn(
                "fade-up bg-card grid items-center gap-x-6 gap-y-2 border border-l-[8px] px-[1.1em] py-[0.55em] lg:grid-cols-[2.5fr_1fr_auto]",
                !l.key && "border-dashed bg-transparent",
              )}
              style={{
                ...delay(700 + i * 300),
                borderLeftColor: l.key ? leadColor(l.key) : undefined,
              }}
            >
              <div>
                <p className="t-md flex flex-wrap items-center gap-x-4 text-[var(--ink-2)]">
                  <strong className="text-foreground">{l.title}</strong>
                  <ModelTag model={l.q.model} models={data.models} className="font-medium" />
                </p>
                <p className="t-lg mt-1">
                  <QuoteText q={l.q} />
                </p>
              </div>
              <p className="t-md text-[var(--ink-2)]">{l.check}</p>
              <p
                className={cn(
                  "t-md inline-flex w-fit items-center gap-[0.4em] px-[0.7em] py-[0.3em] font-semibold lg:min-w-[7.6em]",
                  l.key ? "bg-foreground text-background" : "border text-[var(--ink-2)]",
                )}
              >
                {l.key ? <Check className="size-[1em]" /> : <X className="size-[1em]" />}
                {l.key ? t.keep : t.drop}
              </p>
            </li>
          ))}
        </ul>
      </div>
    </SceneFrame>
  );
}

/* ------------------------------------------------------------------ 5. targeted dataset */
/** Small diagrams, one per safeguard. Filled = what changes; outline = what stays. */
function SafeguardMark({ kind }: { kind: (typeof scenes.targeted.safeguards)[number]["key"] }) {
  const on = "fill-primary";
  const off = "fill-[var(--track)]";
  const row = (y: number, w: number, c: string) => (
    <rect key={y} x={4} y={y} width={w} height={9} className={c} />
  );
  return (
    <svg viewBox="0 0 96 56" aria-hidden className="h-[clamp(2.6rem,6.5vh,4.5rem)] w-auto shrink-0">
      {kind === "names" && (
        <>
          {[14, 48, 82].map((x) => (
            <g key={x} className={on}>
              <circle cx={x} cy={17} r={8} />
              <path d={`M${x - 13} 46a13 15 0 0 1 26 0z`} />
            </g>
          ))}
        </>
      )}
      {kind === "wordings" && [row(6, 84, on), row(22, 58, on), row(38, 72, on)]}
      {kind === "orders" && (
        <>
          <rect x={4} y={6} width={34} height={18} className={on} />
          <rect x={4} y={32} width={34} height={18} className={off} />
          <rect x={58} y={6} width={34} height={18} className={off} />
          <rect x={58} y={32} width={34} height={18} className={on} />
          <path d="M42 15h12M42 41h12" className="stroke-foreground" strokeWidth={2} />
        </>
      )}
      {kind === "samples" && (
        <>
          <circle cx={12} cy={28} r={8} className={off} />
          {[10, 28, 46].map((y) => (
            <g key={y}>
              <path
                d={`M22 28L64 ${y}`}
                className="stroke-foreground"
                strokeWidth={2}
                fill="none"
              />
              <circle cx={74} cy={y} r={8} className={on} />
            </g>
          ))}
        </>
      )}
      {kind === "placebo" && [row(6, 84, off), row(22, 66, on), row(38, 84, off)]}
      {kind === "retest" && (
        <>
          {[10, 28, 46].map((y) => (
            <g key={y}>
              <rect x={4} y={y - 6} width={34} height={12} className={on} />
              <path d={`M42 ${y}h12`} className="stroke-foreground" strokeWidth={2} />
              <rect x={58} y={y - 6} width={34} height={12} className={y === 28 ? on : off} />
            </g>
          ))}
        </>
      )}
    </svg>
  );
}

export function TargetedScene({ data }: P) {
  const t = scenes.targeted;
  const s = data.scale;
  return (
    <SceneFrame
      title={t.title}
      line={t.line(word(data.findings.n_tests.value))}
      bridge={t.bridge}
      sources={[
        { text: s.targeted_prompts.source },
        { text: s.targeted_answers.source },
        { text: "docs/phase3/plan.md" },
      ]}
    >
      <div className="grid items-center gap-[clamp(1.5rem,4vw,5rem)] lg:grid-cols-[1.65fr_1fr]">
        <ul className="grid gap-x-[clamp(1.5rem,3vw,4rem)] gap-y-[clamp(0.75rem,3.4vh,3.5rem)] sm:grid-cols-2">
          {t.safeguards.map((g) => (
            <li key={g.key} className="flex items-center gap-[clamp(1rem,1.6vw,2rem)]">
              <SafeguardMark kind={g.key} />
              <div>
                <p className="t-xl font-semibold">{g.title}</p>
                <p className="t-lg text-[var(--ink-2)]">{g.why}</p>
              </div>
            </li>
          ))}
        </ul>
        <figure>
          <Spine stage={4} className="max-w-[min(30rem,34vh)]" />
          <figcaption className="t-lg text-center font-bold">
            {t.total(int(data.scale.targeted_answers.value))}
          </figcaption>
        </figure>
      </div>
    </SceneFrame>
  );
}
