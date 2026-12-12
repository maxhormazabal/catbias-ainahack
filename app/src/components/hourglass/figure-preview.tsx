"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";

import { Hourglass } from "./hourglass";
import { hourglassLabels as text, type Stage } from "./labels";

/** The figure alone on the screen. `?static=1` shows it finished; `?stage=1..5` stops the build at a stage. */
export function FigurePreview() {
  const params = useSearchParams();
  const still = params.get("static") === "1";
  const asked = Number(params.get("stage"));
  const stage = (asked >= 1 && asked <= 5 ? Math.round(asked) : 5) as Stage;
  return (
    <div lang="ca" className="bg-background fixed inset-0 z-50 p-[clamp(0.25rem,1.2vmin,1rem)]">
      <Hourglass key={String(still)} stage={stage} animate={!still} />
      <Link
        href={still ? "/figura/" : "/figura/?static=1"}
        className="text-muted-foreground hover:text-foreground absolute bottom-4 left-4 hidden text-xs opacity-0 transition-opacity hover:opacity-100 focus-visible:opacity-100 sm:block"
      >
        {still ? text.showAnimated : text.showStatic}
      </Link>
    </div>
  );
}
