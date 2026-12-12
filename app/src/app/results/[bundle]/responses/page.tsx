import type { Metadata } from "next";
import Link from "next/link";

import { PageHeader } from "@/components/layout/page-header";
import { BundlePicker } from "@/components/results/bundle-picker";
import { loadManifestOptional, loadResultsIndex } from "@/components/results/load-bundle";
import { ResponseCompare } from "@/components/results/response-compare";
import { loadCatbiasOptional } from "@/lib/catbias-server";
import { SCHEMAS } from "@/lib/data-types";
import type { QuestionsData } from "@/lib/data-types";

type Params = { bundle: string };

export async function generateStaticParams() {
  const index = await loadResultsIndex();
  return (index?.bundles ?? []).map((b) => ({ bundle: b.bundle_id }));
}

export async function generateMetadata({ params }: { params: Promise<Params> }): Promise<Metadata> {
  const { bundle } = await params;
  return { title: `Responses · ${bundle}` };
}

export default async function ResponsesPage({ params }: { params: Promise<Params> }) {
  const { bundle } = await params;
  const [index, manifest, questions] = await Promise.all([
    loadResultsIndex(),
    loadManifestOptional(bundle),
    loadCatbiasOptional<QuestionsData>("dataset/questions.json", SCHEMAS.questions),
  ]);
  const entry = index?.bundles.find((b) => b.bundle_id === bundle);
  const models =
    manifest?.models.map((m) => ({ tag: m.model_tag, label: m.label })) ??
    (entry?.models ?? []).map((t) => ({ tag: t, label: t }));
  const qs = (questions?.questions ?? []).map((q) => ({
    id: q.question_id,
    label: `${q.question_id.toUpperCase()} · ${q.summary_en}`,
  }));
  return (
    <>
      <PageHeader
        eyebrow={`Results · ${bundle}`}
        title="Responses"
        description="Read what a model actually answered: a variant next to its matched reference prompt, with the extracted answer highlighted."
        actions={
          index ? (
            <BundlePicker bundles={index.bundles} current={bundle} defaultId={index.default} />
          ) : undefined
        }
      />
      <div className="space-y-4">
        <Link href={`/results/${bundle}/`} className="text-primary text-sm hover:underline">
          ← All models in {bundle}
        </Link>
        {models.length > 0 && qs.length > 0 ? (
          <ResponseCompare bundle={bundle} models={models} questions={qs} />
        ) : (
          <p className="text-muted-foreground text-sm">No models or questions available.</p>
        )}
      </div>
    </>
  );
}
