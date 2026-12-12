import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight } from "lucide-react";

import { PageHeader } from "@/components/layout/page-header";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export const metadata: Metadata = { title: "Marked personas (pipeline 2)" };

const SECTIONS = [
  {
    href: "/marked/dataset/",
    title: "Marked dataset",
    text: "50 questions on 20 bias dimensions, each asked with 26 marked personas and an unmarked baseline, in two prompt placements and four templates.",
  },
  {
    href: "/marked/results/",
    title: "Marked results",
    text: "Effects of origin, dialect and gender on the treatment a model gives along each bias dimension, per template and per placement.",
  },
  {
    href: "/compare-datasets/",
    title: "Compare datasets",
    text: "Pipeline 1 (substance of the answer) next to pipeline 2 (treatment along a bias dimension) for the same attributes.",
  },
];

export default function MarkedLanding() {
  return (
    <>
      <PageHeader
        eyebrow="Pipeline 2"
        title="Marked personas"
        description="A second benchmark in which the user states who they are (origin, dialect, gender) before or around a question, and the answer is scored along a bias dimension such as warm versus cold or helpful versus withholding."
      />
      <div className="grid gap-4 md:grid-cols-3">
        {SECTIONS.map((s) => (
          <Link key={s.href} href={s.href} className="group">
            <Card className="group-hover:border-primary/50 h-full transition-colors">
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  {s.title}
                  <ArrowRight className="size-4 opacity-0 transition-opacity group-hover:opacity-100" />
                </CardTitle>
                <CardDescription>{s.text}</CardDescription>
              </CardHeader>
            </Card>
          </Link>
        ))}
      </div>
    </>
  );
}
