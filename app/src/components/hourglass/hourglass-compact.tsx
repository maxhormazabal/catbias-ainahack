import { cn } from "@/lib/utils";

import { CASES, caseColor } from "./geometry";
import { hourglassLabels as text, type Stage } from "./labels";

const INK = "var(--foreground)";
const FOCUS = "var(--brand)";

/** Tiny hourglass: the whole shape is always there; parts light up as the story reaches them. */
export function HourglassCompact({ stage, className }: { stage: Stage; className?: string }) {
  const on = (k: Stage) => (stage >= k ? 1 : 0.2);
  const tint = (k: Stage, color: string) => (stage >= k ? color : INK);
  return (
    <svg
      viewBox="0 0 64 80"
      role="img"
      lang="ca"
      aria-label={text.aria[stage]}
      className={cn("h-full w-auto", className)}
    >
      <g opacity={on(1)} fill="none" stroke={INK} strokeWidth={2.6}>
        <path d="M13 2.5h15v9H13zM36 2.5h15v9H36z" />
        <path d="M6 17C14 25 26 25 27 37M58 17C50 25 38 25 37 37" />
      </g>
      {CASES.map((c, i) => {
        const x = 4 + i * 14.2;
        const n = 25.4 + i * 3.4;
        return (
          <g key={c}>
            <path
              d={`M${n} 48C${n} 60 ${x} 60 ${x} 72H${x + 13.4}C${x + 13.4} 60 ${n + 2.5} 60 ${n + 2.5} 48Z`}
              fill={tint(4, caseColor(c))}
              opacity={stage >= 4 ? 1 : 0.14}
            />
            <rect
              x={x}
              y={74}
              width={13.4}
              height={4}

              fill={tint(5, caseColor(c))}
              opacity={on(5)}
            />
          </g>
        );
      })}
      <g opacity={on(3)}>
        <path d="M43 48L54 56" stroke={tint(3, FOCUS)} strokeWidth={5} />
        <circle
          cx={32}
          cy={40}
          r={12}
          fill="var(--background)"
          stroke={tint(3, FOCUS)}
          strokeWidth={3}
        />
      </g>
      {CASES.map((c, i) => {
        const first = c === "area";
        const k: Stage = first ? 2 : 3;
        return (
          <path
            key={c}
            d={`M${26 + i * 4} 35v10`}
            stroke={tint(k, caseColor(c))}
            strokeWidth={2.6}

            opacity={on(k)}
          />
        );
      })}
    </svg>
  );
}
