"use client";

import Link from "next/link";
import { ArrowRight } from "lucide-react";

import { FullFigure } from "@/components/story/spine";
import { SceneFrame } from "@/components/story/parts";
import { scenes, word } from "@/content/story";
import type { StoryData } from "@/lib/story-types";

type P = { data: StoryData };

/* ------------------------------------------------------------------ 10. closing funnel */
export function ClosingScene({ data }: P) {
  const t = scenes.closing;
  const s = data.scale;
  const f = data.findings;
  return (
    <SceneFrame
      band
      title={t.title(word(f.n_findings.value))}
      bridge={t.bridge}
      sources={[
        { text: s.wide_answers.source },
        { text: data.signals.source },
        { text: s.talk_answers.source },
        { text: s.targeted_answers.source },
        { text: f.tests_source },
      ]}
    >
      <div className="grid items-center gap-[clamp(2rem,5vw,6rem)] lg:grid-cols-[1.75fr_1fr]">
        <FullFigure />
        <ol className="space-y-[clamp(0.6rem,3.2vh,3rem)]">
          {t.takeaways.map((x) => (
            <li key={x.title} className="border-foreground border-t-2 pt-3">
              <p className="t-xl font-semibold">{x.title}</p>
              <p className="t-xl mt-1 text-[var(--ink-2)]">{x.text}</p>
            </li>
          ))}
        </ol>
      </div>
    </SceneFrame>
  );
}

/* ------------------------------------------------------------------ 11. what to keep in mind */
export function LimitsScene({ data }: P) {
  const t = scenes.limits;
  const test = (id: string) => data.findings.tests.find((x) => x.id === id)!;
  const items = t.items({
    models: word(data.scale.models.value),
    wordings: word(test("H5").n_clusters),
    questions: word(test("H1").n_clusters),
  });
  return (
    <SceneFrame
      title={t.title}
      sources={[
        { text: data.findings.tests_source },
        { text: "docs/phase3/native_review.md" },
      ]}
    >
      <ul className="max-w-[88rem]">
        {items.map((x) => (
          <li key={x} className="t-xl border-b py-[clamp(0.6rem,2.2vh,1.5rem)] last:border-b-0">
            {x}
          </li>
        ))}
      </ul>
      <p className="t-lg mt-[clamp(1rem,4vh,3rem)] flex flex-wrap gap-x-10 gap-y-3 font-semibold">
        {(
          [
            ["/findings/", t.findings],
            ["/dataset/", t.explore],
          ] as const
        ).map(([href, label]) => (
          <Link
            key={href}
            href={href}
            className="inline-flex items-center gap-2 underline underline-offset-4"
          >
            {label} <ArrowRight className="size-[1em]" />
          </Link>
        ))}
      </p>
    </SceneFrame>
  );
}
