"use client";

import { Hourglass, type HourglassProps } from "@/components/hourglass";
import { cn } from "@/lib/utils";

/** Share of the portrait drawing that is in use at each stage; the empty rest is cut off. */
const USED = { 1: 0.285, 2: 0.33, 3: 0.6, 4: 0.8 } as const;
const PORTRAIT = { w: 390, h: 800 };

/** The figure beside a scene's content, built up to `stage`. Only the part that is new in this scene moves. */
export function Spine({ stage, className }: { stage: keyof typeof USED; className?: string }) {
  return (
    <div
      className={cn("mx-auto w-full overflow-hidden", className)}
      style={{ aspectRatio: `${PORTRAIT.w} / ${PORTRAIT.h * USED[stage]}` }}
    >
      <div style={{ aspectRatio: `${PORTRAIT.w} / ${PORTRAIT.h}` }}>
        <Hourglass layout="tall" stage={stage} from={stage} animate replay={false} />
      </div>
    </div>
  );
}

/** The whole figure: landscape, or portrait on a phone. */
export function FullFigure({ className, ...props }: HourglassProps) {
  return (
    <div
      className={cn(
        "mx-auto aspect-[390/800] w-full max-w-[26rem] sm:aspect-[16/9] sm:max-w-none",
        className,
      )}
    >
      <Hourglass {...props} />
    </div>
  );
}
