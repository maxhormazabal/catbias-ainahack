"use client";

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";

import { Hourglass } from "@/components/hourglass";
import { GoNext, SceneSeen } from "@/components/story/parts";
import { scenesList } from "@/components/story/scenes";
import { DocumentLang } from "@/components/layout/document-lang";
import { scenes, ui } from "@/content/story";
import type { StoryData } from "@/lib/story-types";
import { cn } from "@/lib/utils";

const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const NEXT_KEYS = new Set(["ArrowDown", "ArrowRight", "PageDown", " "]);
const PREV_KEYS = new Set(["ArrowUp", "ArrowLeft", "PageUp"]);

function Scene({
  id,
  label,
  seen,
  children,
}: {
  id: string;
  label: string;
  seen: boolean;
  children: ReactNode;
}) {
  return (
    <section
      id={id}
      aria-label={label}
      data-seen={seen ? "" : undefined}
      className="scene border-b last:border-b-0"
    >
      <SceneSeen.Provider value={seen}>{children}</SceneSeen.Provider>
    </section>
  );
}

/** How much of the hourglass each scene has reached: whole in the opening, then built up, then whole again. */
const STAGE: Record<string, 1 | 2 | 3 | 4> = {
  [scenes.correction.id]: 1,
  [scenes.net.id]: 1,
  [scenes.signals.id]: 2,
  [scenes.talk.id]: 3,
  [scenes.targeted.id]: 4,
};

/** Stage indicator: a tiny hourglass that fills up, and one bar per scene. */
function HourglassNav({ current, go }: { current: number; go: (i: number) => void }) {
  const n = scenesList.length;
  return (
    <>
      <nav
        aria-label={ui.stages}
        className="fixed top-1/2 left-3 z-30 hidden w-14 -translate-y-1/2 flex-col items-center sm:flex lg:left-5"
      >
        <Hourglass compact stage={STAGE[scenesList[current].id] ?? 5} className="mb-3 h-16" />
        {scenesList.map((s, i) => (
          <a
            key={s.id}
            href={`#${s.id}`}
            aria-current={i === current ? "step" : undefined}
            aria-label={`${i + 1}. ${s.stage}`}
            onClick={(e) => {
              e.preventDefault();
              go(i);
            }}
            className="group relative flex h-[min(1.75rem,4.4vh)] w-full items-center justify-center"
          >
            <span
              className={cn(
                "h-[5px] w-8 transition-colors",
                i === current
                  ? "bg-brand h-[9px] w-12"
                  : i < current
                    ? "bg-foreground/55"
                    : "bg-foreground/20 group-hover:bg-foreground/40",
              )}
            />
            <span className="bg-popover pointer-events-none absolute left-full ml-2 hidden rounded border px-2 py-1 text-sm whitespace-nowrap shadow group-hover:block group-focus-visible:block">
              {s.stage}
            </span>
          </a>
        ))}
        <span className="tabular text-muted-foreground mt-2 text-xs">
          {current + 1}/{n}
        </span>
      </nav>
      <div
        aria-hidden
        className="fixed top-[var(--header-h)] left-0 z-30 flex w-full gap-0.5 sm:hidden"
      >
        {scenesList.map((s, i) => (
          <span
            key={s.id}
            className={cn("h-1 flex-1", i <= current ? "bg-brand" : "bg-foreground/15")}
          />
        ))}
      </div>
    </>
  );
}

export function Story({ data }: { data: StoryData }) {
  const root = useRef<HTMLDivElement>(null);
  const [current, setCurrent] = useState(0);
  const [seen, setSeen] = useState<ReadonlySet<number>>(() => new Set());
  /** Scene being scrolled to, so that quick key presses add up. */
  const target = useRef<{ i: number; until: number } | null>(null);
  const currentRef = useRef(0);

  const go = useCallback((i: number) => {
    const to = Math.max(0, Math.min(scenesList.length - 1, i));
    target.current = { i: to, until: Date.now() + 900 };
    document
      .getElementById(scenesList[to].id)
      ?.scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "start" });
  }, []);
  const position = () =>
    target.current && Date.now() < target.current.until ? target.current.i : currentRef.current;

  useEffect(() => {
    const el = root.current;
    if (!el) return;
    el.dataset.storyReady = "";
    const sections = scenesList.map((s) => document.getElementById(s.id)!);
    const middle = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (!e.isIntersecting) continue;
          const i = sections.indexOf(e.target as HTMLElement);
          currentRef.current = i;
          setCurrent(i);
          const hash = `#${scenesList[i].id}`;
          // Keep a plain "/" while the visitor has not moved yet.
          if (window.location.hash !== hash && (i > 0 || window.location.hash))
            window.history.replaceState(window.history.state, "", hash);
        }
      },
      { rootMargin: "-50% 0px -50% 0px" },
    );
    const entry = new IntersectionObserver(
      (entries) => {
        for (const e of entries)
          if (e.isIntersecting) {
            const i = sections.indexOf(e.target as HTMLElement);
            setSeen((old) => (old.has(i) ? old : new Set(old).add(i)));
          }
      },
      { rootMargin: "-35% 0px -35% 0px" },
    );
    sections.forEach((s) => {
      middle.observe(s);
      entry.observe(s);
    });
    return () => {
      middle.disconnect();
      entry.disconnect();
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, [role=menu], [contenteditable=true]")) return;
      if (e.key === " " && t.closest("button, a, summary")) return;
      const forward = NEXT_KEYS.has(e.key) && !(e.key === " " && e.shiftKey);
      const back = PREV_KEYS.has(e.key) || (e.key === " " && e.shiftKey);
      if (e.key === "Home" || e.key === "End") {
        e.preventDefault();
        go(e.key === "Home" ? 0 : scenesList.length - 1);
        return;
      }
      if (!forward && !back) return;
      e.preventDefault();
      const i = position();
      // On a small screen a scene can be taller than the window: show the rest of it before moving on.
      const box = document.getElementById(scenesList[i].id)!.getBoundingClientRect();
      const hidden = forward ? box.bottom - window.innerHeight : 56 - box.top;
      const moving = target.current && Date.now() < target.current.until;
      if (hidden > 48 && box.height > window.innerHeight && !moving) {
        const step = Math.min(hidden, window.innerHeight * 0.8) * (forward ? 1 : -1);
        window.scrollBy({ top: step, behavior: reduced() ? "auto" : "smooth" });
        return;
      }
      go(i + (forward ? 1 : -1));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [go]);

  return (
    <div ref={root} lang="ca">
      <DocumentLang lang="ca" />
      <HourglassNav current={current} go={go} />
      <GoNext.Provider value={() => go(currentRef.current + 1)}>
        {scenesList.map(({ id, stage, Component }, i) => (
          <Scene key={id} id={id} label={stage} seen={seen.has(i)}>
            <Component data={data} />
          </Scene>
        ))}
      </GoNext.Provider>
    </div>
  );
}
