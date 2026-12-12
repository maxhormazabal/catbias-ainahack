"use client";

import { RotateCcw } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState, type CSSProperties } from "react";

import { cn } from "@/lib/utils";

import {
  CASES,
  TALL,
  WIDE,
  baseHalf,
  caseColor,
  fanDots,
  flow,
  particles,
  topHalf,
  centre,
  SHARE,
  type Layout,
} from "./geometry";
import { HourglassCompact } from "./hourglass-compact";
import css from "./hourglass.module.css";
import { hourglassLabels as text, type CaseId, type Stage } from "./labels";

type Motion = "fade" | "drop" | "sink" | "pop" | "draw" | "slide";
/** Start of each stage in the full build, in seconds. */
const START: Record<Stage, number> = { 1: 0, 2: 1.5, 3: 2.6, 4: 4.5, 5: 6.2 };

const INK = "var(--foreground)";
const INK2 = "var(--ink-2, var(--muted-foreground))";
const PAPER = "var(--card)";
const PAGE = "var(--background)";
/** The one thing to look at: the magnifier. */
const FOCUS = "var(--brand)";

export type HourglassProps = {
  /** How much of the story is drawn: 1 documents and upper funnel, 2 cases, 3 magnifier, 4 lower funnel, 5 outcome. */
  stage?: Stage;
  /** Build the figure in story order, once, when it comes into view. When `stage` grows later, only the new parts move. */
  animate?: boolean;
  /** First stage that moves when animating; earlier ones are already in place. */
  from?: Stage;
  /** Tiny version without labels, for progress indicators. */
  compact?: boolean;
  /** "auto" uses the portrait drawing when the component is narrower than 640 px. */
  layout?: "auto" | "wide" | "tall";
  /** Show the replay button (only with `animate`). */
  replay?: boolean;
  className?: string;
};

export function Hourglass(props: HourglassProps) {
  if (props.compact)
    return <HourglassCompact stage={props.stage ?? 5} className={props.className} />;
  return <HourglassFull {...props} />;
}

function HourglassFull({
  stage = 5,
  animate = false,
  from = 1,
  layout = "auto",
  replay = true,
  className,
}: HourglassProps) {
  const root = useRef<HTMLDivElement>(null);
  const [run, setRun] = useState(0);
  const [paused, setPaused] = useState(false);
  const [seen, setSeen] = useState({ stage, from });
  // A later change of stage animates only what is new; going back animates nothing.
  if (seen.stage !== stage)
    setSeen({
      stage,
      from: stage > seen.stage ? ((seen.stage + 1) as Stage) : ((stage + 1) as Stage),
    });

  useEffect(() => {
    const el = root.current;
    if (!animate || !el) return;
    let first = true;
    const io = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setPaused(false);
          io.disconnect();
        } else if (first) {
          setPaused(true);
          setRun((n) => n + 1);
        }
        first = false;
      },
      { threshold: 0.35 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [animate]);

  const shared = { stage, from: animate ? seen.from : null };
  return (
    <div ref={root} lang="ca" className={cn(css.root, paused && css.paused, className)}>
      {layout !== "tall" && (
        <Drawing
          key={`w${run}`}
          l={WIDE}
          {...shared}
          className={layout === "auto" ? css.autoWide : undefined}
        />
      )}
      {layout !== "wide" && (
        <Drawing
          key={`t${run}`}
          l={TALL}
          {...shared}
          className={layout === "auto" ? css.tall : css.forced}
        />
      )}
      {animate && replay && (
        <button
          type="button"
          className={css.replay}
          aria-label={text.replay}
          title={text.replay}
          onClick={() => {
            setSeen({ stage, from: 1 });
            setRun((n) => n + 1);
          }}
        >
          <RotateCcw size={18} aria-hidden />
        </button>
      )}
    </div>
  );
}

type DrawingProps = { l: Layout; stage: Stage; from: Stage | null; className?: string };

function Drawing({ l, stage, from, className }: DrawingProps) {
  const id = useId().replace(/[^\w-]/g, "");
  const grains = useMemo(() => particles(l), [l]);
  const fans = useMemo(() => CASES.map((_, i) => fanDots(l, i)), [l]);

  /** Motion of one part: which stage it belongs to, how it enters, and when within that stage. */
  const move = (k: Stage, kind: Motion, delay = 0, dur = 0.6) =>
    from === null || k < from
      ? {}
      : {
          className: css[kind],
          style: {
            "--d": `${(START[k] - START[from] + delay).toFixed(2)}s`,
            "--dur": `${dur}s`,
          } as CSSProperties,
        };

  const { cx, lens, base, top, docs, bubble, outcome } = l;
  const wide = l.name === "wide";
  const s = wide ? 1 : 0.6;
  const th = (y: number) => topHalf(l, y);
  const bh = (y: number) => baseHalf(l, y);
  const tops: { id: CaseId; u: number }[] = [{ id: "area", u: 0 }];
  const neckEnd = top.y1 + (wide ? 62 : 9);
  const colX = (i: number) => cx + centre(i) * base.wide;
  const colW = base.wide * SHARE;

  return (
    <svg
      viewBox={`0 0 ${l.w} ${l.h}`}
      className={cn(css.svg, className)}
      role="img"
      aria-label={text.aria[stage]}
      data-hourglass={l.name}
    >
      <defs>
        <clipPath id={`${id}glass`}>
          <circle cx={cx} cy={lens.y} r={lens.r} />
        </clipPath>
      </defs>

      {/* 4. The second funnel, behind the magnifier */}
      {stage >= 4 && (
        <g>
          {CASES.map((c, i) => {
            const paint = caseColor(c);
            const mid = centre(i);
            const [a, b] = [mid - SHARE * 0.4625, mid + SHARE * 0.4625];
            return (
              <g key={c}>
                <path
                  d={`${flow(cx, bh, a, base.y0, base.y1)}${flow(cx, bh, b, base.y1, base.y0).replace("M", "L")}Z`}
                  fill={paint}
                  opacity={0.15}
                  {...move(4, "fade", 1, 0.8)}
                />
                {[a, mid, b].map((u) => (
                  <path
                    key={u}
                    d={flow(cx, bh, u, base.y0, base.y1)}
                    pathLength={1}
                    fill="none"
                    stroke={paint}
                    strokeWidth={(u === mid ? 1.5 : 3) * s}
                    strokeOpacity={u === mid ? 0.45 : 1}
                    {...move(4, "draw", 0.25, 1.2)}
                  />
                ))}
                {fans[i].map((d, j) => (
                  <circle
                    key={j}
                    cx={d.x}
                    cy={d.y}
                    r={d.r}
                    fill={paint}
                    {...move(4, "sink", 0.4 + d.t * 0.9, 0.4)}
                  />
                ))}
                <rect
                  x={colX(i) - colW / 2 + 2}
                  y={base.y1}
                  width={colW - 4}
                  height={base.slab}
                  fill={caseColor(c)}
                  {...move(4, "fade", 1.2, 0.4)}
                />
              </g>
            );
          })}
        </g>
      )}

      {/* 1. The two wide datasets and the first funnel */}
      {docs.x.map((x, i) => (
        <g key={x} {...move(1, "sink", i * 0.15)}>
          <Sheet x={x - docs.w / 2} y={docs.y} w={docs.w} h={docs.h} s={s} />
          <text
            x={x - docs.w / 2 + 20 * s}
            y={docs.y + docs.h / 2 + docs.size * 0.18}
            fontSize={docs.size}
            fontWeight={700}
            fill={INK}
            letterSpacing={-0.5}
          >
            {text.documents[i]}
          </text>
          <text
            x={x - docs.w / 2 + 21 * s}
            y={docs.y + docs.h / 2 + docs.size * 0.18 + (wide ? 25 : 15)}
            fontSize={wide ? 21 : 13}
            fill={INK2}
          >
            {text.unit}
          </text>
        </g>
      ))}
      <path
        d={`${flow(cx, th, -1, top.y0, top.y1)}${flow(cx, th, 1, top.y1, top.y0).replace("M", "L")}Z`}
        fill="var(--hg-funnel)"
        {...move(1, "fade", 0.4, 0.8)}
      />
      {[-1, 1].map((u) => (
        <path
          key={u}
          d={flow(cx, th, u, top.y0, top.y1)}
          pathLength={1}
          fill="none"
          stroke={INK}
          strokeWidth={5 * s}
          strokeLinecap="butt"
          {...move(1, "draw", 0.2, 0.9)}
        />
      ))}
      {grains.map((p, i) => (
        <g key={i} {...move(1, "drop", 0.3 + p.t * 0.7 + (i % 7) * 0.04, 0.5)}>
          <Grain {...p} r={l.dot} />
        </g>
      ))}

      {/* 2. The isolated cases that come out of the neck */}
      {stage >= 2 &&
        tops.map(({ id: c, u }, i) => (
          <g key={c}>
            <path
              d={flow(cx, th, u, top.y0 + 4, neckEnd)}
              pathLength={1}
              fill="none"
              stroke="var(--hg-funnel)"
              strokeWidth={16 * s}
              {...move(2, "draw", i * 0.2, 0.9)}
            />
            <path
              d={flow(cx, th, u, top.y0 + 4, neckEnd)}
              pathLength={1}
              fill="none"
              stroke={caseColor(c)}
              strokeWidth={8 * s}
              strokeLinecap="butt"
              {...move(2, "draw", i * 0.2, 0.9)}
            />
            {/* Covered by the magnifier from stage 3 on, where the same names come back enlarged. */}
            <g className={stage > 2 ? css.brief : undefined}>
              <g {...move(2, "fade", 0.7 + i * 0.1, 0.3)}>
                {(stage === 2 || from !== null) &&
                  text.cases[c].map((line, j) => (
                    <text
                      key={line}
                      x={cx}
                      y={neckEnd + (wide ? 38 : 15) + j * (wide ? 34 : 15)}
                      textAnchor="middle"
                      fontSize={wide ? 30 : 15}
                      fontWeight={600}
                      fill={INK}
                    >
                      {line}
                    </text>
                  ))}
              </g>
            </g>
          </g>
        ))}

      {/* 3. The magnifier */}
      {stage >= 3 && (
        <g {...move(3, "slide", 0, 0.8)}>
          <Handle l={l} s={s} />
          <circle cx={cx} cy={lens.y} r={lens.r + lens.rim / 2} fill={PAPER} />
          <g clipPath={`url(#${id}glass)`}>
            <Magnified l={l} s={s} ribbon={stage >= 4 ? move(4, "draw", 0, 0.4) : null} />
          </g>
          <circle
            cx={cx}
            cy={lens.y}
            r={lens.r + lens.rim / 2}
            fill="none"
            stroke={FOCUS}
            strokeWidth={lens.rim}
          />
        </g>
      )}
      {stage >= 3 &&
        CASES.map((c) => {
          const b = bubble.at[c];
          const early = c === "area";
          const order = early ? 0.55 : { dialect: 0.95, career: 1.2, office: 1.45 }[c as "career"];
          return (
            <g key={c} {...move(3, "pop", order, 0.4)}>
              <Bubble
                x={cx + b.x}
                y={lens.y + b.y}
                w={b.w}
                h={bubble.h}
                right={c === "dialect"}
                color={caseColor(c)}
              />
              <text
                x={cx + b.x}
                y={lens.y + b.y + bubble.size * 0.35}
                textAnchor="middle"
                fontSize={bubble.size}
                fontWeight={600}
                fill="var(--hg-on-case)"
              >
                {text.cases[c].join(" ")}
              </text>
            </g>
          );
        })}

      {/* 5. What held up. */}
      {stage >= 5 &&
        CASES.map((c, i) => {
          const x = colX(i);
          const lines = text.cases[c];
          return (
            <g key={c} {...move(5, "sink", i * 0.14, 0.5)}>
              <Badge x={x} y={outcome.badgeY} r={outcome.badge} color={caseColor(c)} />
              {lines.map((line, j) => (
                <text
                  key={line}
                  x={x}
                  y={outcome.y + j * outcome.line}
                  textAnchor="middle"
                  fontSize={outcome.size}
                  fontWeight={700}
                  fill={INK}
                >
                  {line}
                </text>
              ))}
            </g>
          );
        })}

      {wide ? (
        <WideSteps stage={stage} move={move} l={l} />
      ) : (
        <TallSteps stage={stage} move={move} />
      )}
    </svg>
  );
}

/* ---------------------------------------------------------------- labels */
type Move = (
  k: Stage,
  kind: Motion,
  delay?: number,
  dur?: number,
) => { className?: string; style?: CSSProperties };
type StepsProps = { stage: Stage; move: Move; l: Layout };

const STAGES: Stage[] = [1, 2, 3, 4, 5];

function WideSteps({ stage, move, l }: StepsProps) {
  const x = 1236;
  /** First baseline of each label, title size, and where its leader line starts (x, y). */
  const at: Record<Stage, { y: number; size: number; leader: [number, number] }> = {
    1: { y: 66, size: 35, leader: [900, 54] },
    2: { y: 250, size: 35, leader: [l.cx, 238] },
    3: { y: 396, size: 48, leader: [l.cx + l.lens.r + 8, 380] },
    4: { y: 664, size: 35, leader: [738, 652] },
    5: { y: 812, size: 35, leader: [0, 0] },
  };
  return STAGES.filter((k) => k <= stage).map((k) => {
    const { y, size, leader } = at[k];
    const { title, note } = text.steps[k];
    const r = size * 0.56;
    const cy = y - size * 0.35;
    return (
      <g key={k} {...move(k, "fade", 0.15, 0.6)}>
        {leader[0] > 0 && (
          <>
            <path d={`M${leader[0]} ${cy}H${x - r * 2 - 12}`} stroke={INK} strokeWidth={2} />
            {k !== 3 && (
              <circle cx={leader[0]} cy={cy} r={6} fill={INK} stroke={PAGE} strokeWidth={2} />
            )}
          </>
        )}
        <StepNumber k={k} x={x - r - 12} y={cy} r={r} />
        {title.map((line, i) => (
          <text
            key={line}
            x={x}
            y={y + i * size * 1.06}
            fontSize={size}
            fontWeight={700}
            letterSpacing={-size * 0.02}
            fill={INK}
          >
            {line}
          </text>
        ))}
        {note.map((line, i) => (
          <text
            key={line}
            x={x}
            y={y + (title.length - 1) * size * 1.06 + 36 + i * 29}
            fontSize={25}
            fill={INK2}
          >
            {line}
          </text>
        ))}
      </g>
    );
  });
}

function TallSteps({ stage, move }: Omit<StepsProps, "l">) {
  const at: Record<Stage, { x: number; y: number; size: number; lines: string[] }> = {
    1: { x: 38, y: 28, size: 20, lines: [text.steps[1].title.join(" ")] },
    2: { x: 293, y: 190, size: 17, lines: text.steps[2].title[0].split(" ") },
    3: { x: 30, y: 452, size: 17.5, lines: text.steps[3].title },
    4: { x: 38, y: 605, size: 19, lines: [text.steps[4].title.join(" ")] },
    5: { x: 38, y: 672, size: 19, lines: [text.steps[5].title.join(" ")] },
  };
  return STAGES.filter((k) => k <= stage).map((k) => {
    const { x, y, size, lines } = at[k];
    return (
      <g key={k} {...move(k, "fade", 0.15, 0.6)}>
        <StepNumber k={k} x={x - 16} y={y - size * 0.35} r={11} />
        {lines.map((line, i) => (
          <text
            key={line}
            x={x}
            y={y + i * size * 1.1}
            fontSize={size}
            fontWeight={700}
            letterSpacing={-0.2}
            fill={INK}
          >
            {line}
          </text>
        ))}
        {k === 4 && (
          <text x={x} y={y + 21} fontSize={15} fill={INK2}>
            {text.steps[4].note[0]}
          </text>
        )}
      </g>
    );
  });
}

function StepNumber({ k, x, y, r }: { k: Stage; x: number; y: number; r: number }) {
  return (
    <>
      <rect x={x - r} y={y - r} width={r * 2} height={r * 2} fill={INK} />
      <text
        x={x}
        y={y + r * 0.42}
        textAnchor="middle"
        fontSize={r * 1.2}
        fontWeight={700}
        fill={PAGE}
      >
        {k}
      </text>
    </>
  );
}

/* ---------------------------------------------------------------- parts */
function Sheet({ x, y, w, h, s }: { x: number; y: number; w: number; h: number; s: number }) {
  const f = 24 * s;
  const lines = [0.34, 0.52, 0.7, 0.88];
  return (
    <>
      <path
        d={`M${x} ${y}H${x + w - f}L${x + w} ${y + f}V${y + h}H${x}Z`}
        fill={PAPER}
        stroke={INK}
        strokeWidth={4 * s}
        strokeLinejoin="miter"
      />
      <path
        d={`M${x + w - f} ${y}V${y + f}H${x + w}`}
        fill="none"
        stroke={INK}
        strokeWidth={4 * s}
        strokeLinejoin="miter"
      />
      {lines.map((t, i) => (
        <path
          key={t}
          d={`M${x + w * 0.62} ${y + h * t}H${x + w * (i === 3 ? 0.78 : 0.92) - (i === 0 ? f * 0.6 : 0)}`}
          stroke={INK}
          strokeOpacity={0.35}
          strokeWidth={4 * s}
          strokeLinecap="butt"
        />
      ))}
    </>
  );
}

/** One combination: the shape and the fill stand for its dimensions. */
function Grain({
  x,
  y,
  r,
  shape,
  open,
}: {
  x: number;
  y: number;
  r: number;
  shape: number;
  open: boolean;
}) {
  const paint = open
    ? { fill: "none", stroke: INK2, strokeWidth: r * 0.42 }
    : { fill: INK2, stroke: "none" };
  const k = open ? r * 0.82 : r;
  if (shape === 0) return <circle cx={x} cy={y} r={k} {...paint} />;
  if (shape === 1)
    return <rect x={x - k * 0.9} y={y - k * 0.9} width={k * 1.8} height={k * 1.8} {...paint} />;
  if (shape === 2)
    return <path d={`M${x} ${y - k * 1.15}l${k * 1.15} ${k * 2}h${-k * 2.3}Z`} {...paint} />;
  return (
    <path
      d={`M${x} ${y - k * 1.25}l${k * 1.25} ${k * 1.25}l${-k * 1.25} ${k * 1.25}l${-k * 1.25} ${-k * 1.25}Z`}
      {...paint}
    />
  );
}

/** What the glass shows: the same strokes, several times thicker, running through the conversations. */
function Magnified({ l, s, ribbon }: { l: Layout; s: number; ribbon: ReturnType<Move> | null }) {
  const { cx, lens, bubble } = l;
  const topY = lens.y - lens.r - 4;
  const lowY = lens.y + lens.r + 4;
  return (
    <>
      {(["area"] as const).map((c) => {
        const x = cx;
        return (
          <path
            key={c}
            d={`M${x} ${topY}V${lens.y + bubble.at[c].y}`}
            stroke={caseColor(c)}
            strokeWidth={18 * s}
          />
        );
      })}
      {ribbon &&
        CASES.map((c) => {
          const b = bubble.at[c];
          const [x0, y0, x1] = [cx + b.from, lens.y + b.y, cx + b.exit];
          return (
            <path
              key={c}
              d={`M${x0} ${y0}C${x0} ${lens.y + lens.r * 0.6} ${x1} ${lens.y + lens.r * 0.6} ${x1} ${lowY}`}
              fill="none"
              stroke={caseColor(c)}
              strokeWidth={18 * s}
              pathLength={1}
              {...ribbon}
            />
          );
        })}
    </>
  );
}

function Handle({ l, s }: { l: Layout; s: number }) {
  const { cx, lens } = l;
  const r = lens.r + lens.rim;
  return (
    <g transform={`rotate(${lens.angle} ${cx} ${lens.y})`}>
      <rect x={cx + r - 4} y={lens.y - 9 * s} width={34 * s} height={18 * s} fill={FOCUS} />
      <rect
        x={cx + r + 22 * s}
        y={lens.y - 19 * s}
        width={lens.handle - 22 * s}
        height={38 * s}
        fill={FOCUS}
        stroke={PAGE}
        strokeWidth={5 * s}
      />
    </g>
  );
}

type BubbleProps = { x: number; y: number; w: number; h: number; right: boolean; color: string };

function Bubble({ x, y, w, h, right, color }: BubbleProps) {
  const [a, b, t, d] = [x - w / 2, x + w / 2, y - h / 2, y + h / 2];
  const tail = h * 0.3;
  const path = right
    ? `M${a} ${t}H${b}V${d + tail}L${b - tail * 1.3} ${d}H${a}Z`
    : `M${a} ${t}H${b}V${d}H${a + tail * 1.3}L${a} ${d + tail}Z`;
  return (
    <path
      d={path}
      fill={color}
      stroke={PAPER}
      strokeWidth={h * 0.09}
      strokeLinejoin="miter"
      paintOrder="stroke"
    />
  );
}

type BadgeProps = { x: number; y: number; r: number; color: string };

function Badge({ x, y, r, color }: BadgeProps) {
  const k = r * 0.42;
  return (
    <>
      <rect
        x={x - r}
        y={y - r}
        width={r * 2}
        height={r * 2}
        fill={PAGE}
        stroke={color}
        strokeWidth={r * 0.2}
      />
      <path
        d={`M${x - k * 1.15} ${y + k * 0.1}L${x - k * 0.25} ${y + k}L${x + k * 1.2} ${y - k * 0.85}`}
        fill="none"
        stroke={INK}
        strokeWidth={r * 0.22}
        strokeLinecap="butt"
        strokeLinejoin="miter"
      />
    </>
  );
}
