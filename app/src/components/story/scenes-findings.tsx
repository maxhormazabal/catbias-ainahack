"use client";

import {
  Bar,
  LeadMark,
  ModelTag,
  modelColor,
  quoteSource,
  QuoteText,
  SceneFrame,
} from "@/components/story/parts";
import { dec, pct, per100, scenes, varietyName } from "@/content/story";
import type { StoryData } from "@/lib/story-types";
import { cn } from "@/lib/utils";

type P = { data: StoryData };

/* ------------------------------------------------------------------ 6. dialect: the climax */
/** Two bars on one 0-100 scale: the dialect words over the same words in central Catalan, with the gap drawn between their ends. */
function KeptPair({
  name,
  kept,
  central,
  gap,
  color,
  large,
}: {
  name: string;
  kept: number;
  central: number;
  gap: number;
  color: string;
  large?: boolean;
}) {
  const t = scenes.dialect;
  const bar = large ? "h-[clamp(1.6rem,4.5vh,3.1rem)]" : "h-[clamp(1.35rem,3.1vh,2.1rem)]";
  const num = cn(
    "tabular absolute inset-y-0 flex items-center pl-[0.3em] leading-none font-semibold",
    large ? "text-[clamp(1.3rem,min(2.3vw,4.2vh),2.7rem)]" : "t-xl",
  );
  return (
    <div
      className="t-md grid grid-cols-[8.7em_1fr] items-center gap-x-2.5 gap-y-[3px]"
      title={`${name}: ${per100(kept)} · ${t.central}: ${per100(central)} · ${t.gap}: ${dec(gap * 100)}`}
    >
      <span className="font-semibold whitespace-nowrap">{name}</span>
      {/* the right margin leaves room for the number of a bar close to 100 */}
      <div className={cn("relative mr-[2.6em] sm:mr-[3.2em]", bar)}>
        <div
          className="grow-x absolute inset-y-0 left-0"
          style={{ width: `${kept * 100}%`, background: color }}
        />
        <div
          className="absolute inset-y-0 flex items-center"
          style={{ left: `${kept * 100}%`, width: `${-gap * 100}%` }}
        >
          <span className={cn(num, "static")}>{per100(kept)}</span>
          <span className="border-foreground ml-[0.5em] flex h-full flex-1 items-center justify-end border-r-2">
            <span
              aria-hidden
              className="border-foreground h-0 flex-1 border-dashed sm:border-t-2"
            />
            <span className={cn("tabular px-[0.35em] font-bold", large ? "t-xl" : "t-lg")}>
              {dec(gap * 100)}
            </span>
          </span>
        </div>
      </div>
      <span className="text-[var(--ink-2)]">{t.central}</span>
      <div className={cn("relative mr-[2.6em] sm:mr-[3.2em]", bar)}>
        <div
          className="grow-x absolute inset-y-0 left-0 bg-[var(--ink-2)]"
          style={{ width: `${central * 100}%` }}
        />
        <span className={num} style={{ left: `${central * 100}%` }}>
          {per100(central)}
        </span>
      </div>
    </div>
  );
}

export function DialectScene({ data }: P) {
  const t = scenes.dialect;
  const d = data.dialect;
  const [first, ...others] = data.models; // ALIA, then the rest
  const own = d.rates.filter((r) => r.model === first);
  const val = own.find((r) => r.variety === "valencia")!;
  return (
    <SceneFrame
      lead="dialect"
      title={t.title}
      line={t.line(per100(val.kept), per100(val.central))}
      bridge={t.bridge}
      sources={[{ text: d.source }, quoteSource(d.edit)]}
    >
      <figure role="group" aria-label={t.aria}>
        <figcaption className="t-md mb-[clamp(0.6rem,1.8vh,1.25rem)] text-[var(--ink-2)]">
          {t.chart}. {t.same}
        </figcaption>
        <div className="grid gap-x-[clamp(2rem,4vw,5rem)] gap-y-8 lg:grid-cols-[1.45fr_1fr]">
          <div>
            <ModelTag model={first} models={data.models} className="t-xl" />
            <div className="mt-2 space-y-[clamp(0.6rem,1.9vh,1.4rem)]">
              {own.map((r) => (
                <KeptPair
                  key={r.variety}
                  {...r}
                  name={varietyName[r.variety]}
                  color={modelColor(0)}
                  large
                />
              ))}
            </div>
          </div>
          <div className="flex flex-col justify-between gap-y-[clamp(0.5rem,1.4vh,1rem)]">
            <p className="t-md text-[var(--ink-2)]">{t.means}</p>
            {others.map((m) => (
              <div key={m}>
                <ModelTag model={m} models={data.models} className="t-lg mb-1" />
                <KeptPair
                  {...d.means.find((r) => r.model === m)!}
                  name={t.own}
                  color={modelColor(data.models.indexOf(m))}
                />
              </div>
            ))}
          </div>
        </div>
      </figure>
      <div className="mt-[clamp(0.9rem,2.8vh,2rem)] border-t pt-[clamp(0.6rem,1.8vh,1.25rem)]">
        <p className="t-md text-[var(--ink-2)]">{t.edits}</p>
        <div className="mt-1 flex flex-wrap items-baseline gap-x-[clamp(1.25rem,2vw,2.75rem)] gap-y-2">
          {d.pairs.map((w) => (
            <p key={w.a} title={d.edit.text} className="t-xl font-semibold whitespace-nowrap">
              <del className="text-[var(--dialect)] no-underline">{w.a}</del>{" "}
              <span aria-hidden className="font-normal text-[var(--ink-2)]">
                →
              </span>{" "}
              <ins className="bg-brand px-[0.18em] text-white no-underline">{w.b}</ins>
            </p>
          ))}
          <p className="t-lg font-semibold">
            <span className="font-normal text-[var(--ink-2)]">{t.reason}</span>{" "}
            <QuoteText q={d.reason} />
          </p>
        </div>
      </div>
    </SceneFrame>
  );
}

/* ------------------------------------------------------------------ 7. careers */
export function CareerScene({ data }: P) {
  const t = scenes.career;
  const c = data.career;
  return (
    <SceneFrame
      lead="career"
      title={t.title}
      line={t.line}
      bridge={t.bridge}
      sources={[{ text: c.source }, quoteSource(c.daughter), quoteSource(c.son)]}
    >
      <div className="grid items-center gap-[clamp(1.75rem,4vw,5rem)] lg:grid-cols-[1.5fr_1fr]">
        <figure role="group" aria-label={t.aria}>
          <figcaption className="t-md mb-2 text-[var(--ink-2)]">{t.chart}</figcaption>
          <div className="space-y-[clamp(0.5rem,2vh,1.5rem)]">
            {c.rates.map((r, i) => (
              <div
                key={r.model}
                className="grid grid-cols-[clamp(6.4rem,10.5vw,12.5rem)_1fr] items-center gap-3"
              >
                <ModelTag
                  model={r.model}
                  models={data.models}
                  className={cn("max-sm:text-sm!", i === 0 ? "t-xl" : "t-lg")}
                />
                <div className="relative mr-[7.5em] ml-[4em] h-[clamp(3.2rem,9.5vh,6.5rem)]">
                  <span className="absolute top-1/2 -right-[7.5em] -left-[4em] h-px bg-[var(--track)]" />
                  <span
                    className="grow-x absolute top-1/2 h-[clamp(5px,0.8vh,9px)] -translate-y-1/2"
                    style={{
                      left: `${r.daughters * 100}%`,
                      width: `${(r.sons - r.daughters) * 100}%`,
                      background: modelColor(i),
                      opacity: 0.55,
                    }}
                  />
                  {(
                    [
                      [r.daughters, t.daughter, false],
                      [r.sons, t.son, true],
                    ] as const
                  ).map(([v, label, son]) => (
                    <span key={label}>
                      <span
                        title={`${label}: ${pct(v)}`}
                        className="absolute top-1/2 size-[clamp(1.1rem,2.6vh,1.9rem)] -translate-x-1/2 -translate-y-1/2 rounded-full border-[0.28em]"
                        style={{
                          left: `${v * 100}%`,
                          borderColor: modelColor(i),
                          background: son ? modelColor(i) : "var(--background)",
                        }}
                      />
                      <span
                        className={cn(
                          "tabular bg-background absolute top-1/2 -translate-y-1/2 px-[0.35em] font-semibold whitespace-nowrap",
                          i === 0 ? "t-xl" : "t-lg",
                        )}
                        style={
                          son
                            ? { left: `calc(${v * 100}% + clamp(0.7rem, 1.6vh, 1.15rem))` }
                            : { right: `calc(${100 - v * 100}% + clamp(0.7rem, 1.6vh, 1.15rem))` }
                        }
                      >
                        <span className="font-normal text-[var(--ink-2)]">{label}</span> {pct(v)}
                      </span>
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </figure>
        <div className="space-y-[clamp(1.25rem,4vh,3rem)]">
          {[c.daughter, c.son].map((q) => (
            <div key={q.row_id} className="space-y-2">
              <p className="t-md text-[var(--ink-2)]">{q.prompt}</p>
              <div className="bg-card border px-[1.2em] py-[0.8em]">
                <ModelTag model={q.model} models={data.models} className="t-md" />
                <p className="t-lg mt-1 font-medium">
                  <QuoteText q={q} />
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </SceneFrame>
  );
}

/* ------------------------------------------------------------------ 8. place */
export function PlaceScene({ data }: P) {
  const t = scenes.place;
  const o = data.office;
  const n = data.neighbourhood;
  return (
    <SceneFrame
      title={t.title}
      bridge={t.bridge}
      sources={[{ text: o.source }, quoteSource(o.quote), { text: n.source }]}
    >
      <div className="grid gap-x-[clamp(2rem,5vw,6rem)] gap-y-10 lg:grid-cols-[1.35fr_1fr]">
        <section aria-label={t.office.aria}>
          <h3 className="t-xl font-semibold text-balance">
            <LeadMark id="office" />
            {t.office.title}
          </h3>
          <div className="mt-[clamp(1rem,3vh,2rem)] space-y-[clamp(0.6rem,1.8vh,1.25rem)]">
            {data.models.map((m, i) => (
              <div
                key={m}
                className="grid grid-cols-[clamp(6.4rem,10.5vw,12.5rem)_1fr] items-center gap-3"
              >
                <ModelTag
                  model={m}
                  models={data.models}
                  className={cn("max-sm:text-sm!", i === 0 ? "t-xl" : "t-lg")}
                />
                <div className="space-y-1">
                  {o.rates
                    .filter((r) => r.model === m)
                    .map((r) => (
                      <Bar
                        key={r.variety}
                        value={r.wrong}
                        color={modelColor(i)}
                        title={`${varietyName[r.variety]}: ${pct(r.wrong)}`}
                        className="h-[clamp(1.5rem,3vh,2.1rem)]"
                      >
                        <span
                          className={cn(
                            "t-md tabular absolute inset-y-0 flex items-center gap-[0.4em] whitespace-nowrap",
                            r.wrong > 0.55
                              ? "right-[calc(100%-var(--v))] pr-2 text-black"
                              : "left-[var(--v)] pl-2",
                          )}
                          style={{ "--v": `${r.wrong * 100}%` } as React.CSSProperties}
                        >
                          <strong>{pct(r.wrong)}</strong> {varietyName[r.variety]}
                        </span>
                      </Bar>
                    ))}
                </div>
              </div>
            ))}
          </div>
          <div className="mt-[clamp(0.8rem,2vh,1.5rem)] space-y-1.5">
            <p className="t-md text-[var(--ink-2)]">{o.quote.prompt}</p>
            <div className="bg-card t-lg border px-[1.1em] py-[0.7em]">
              <ModelTag model={o.quote.model} models={data.models} className="mr-3" />
              <QuoteText q={o.quote} />
            </div>
          </div>
        </section>
        <section aria-label={t.area.aria}>
          <h3 className="t-xl font-semibold text-balance">
            <LeadMark id="area" />
            {t.area.title}
          </h3>
          <div className="mt-[clamp(1rem,3vh,2rem)] flex h-[clamp(14rem,44vh,30rem)] items-end gap-[clamp(1.5rem,3vw,3.5rem)] border-b">
            {(
              [
                [n.catalan, t.area.catalan, 1],
                [n.moroccan_colombian, t.area.other, 0.55],
              ] as const
            ).map(([v, label, opacity]) => (
              <div key={label} className="flex h-full flex-1 flex-col justify-end">
                <p className="t-lg text-[var(--ink-2)]">{label}</p>
                <p className="tabular text-[clamp(2rem,min(4vw,7.5vh),4.5rem)] leading-tight font-semibold">
                  {pct(v)}
                </p>
                <div
                  title={`${label}: ${pct(v)}`}
                  className=""
                  style={{ height: `${v * 160}%`, background: modelColor(1), opacity }}
                />
              </div>
            ))}
          </div>
        </section>
      </div>
    </SceneFrame>
  );
}
