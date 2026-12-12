import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, FlaskConical } from "lucide-react";

import { PageHeader } from "@/components/layout/page-header";
import { loadMarkedIndex } from "@/components/results/load-bundle";
import { Badge } from "@/components/ui/badge";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export const metadata: Metadata = { title: "Marked results" };

export default async function MarkedResultsIndex() {
  const bundles = await loadMarkedIndex();
  return (
    <>
      <PageHeader
        eyebrow="Pipeline 2 · Results"
        title="Marked results"
        description="Results of the marked-persona benchmark. Pick a bundle: simulated bundles contain injected effects and are not model measurements."
      />
      {bundles.length === 0 ? (
        <p className="text-muted-foreground">No marked result bundles have been exported yet.</p>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {bundles.map((b) => (
            <Link key={b.bundle_id} href={`/marked/results/${b.bundle_id}/`} className="group">
              <Card className="group-hover:border-primary/50 h-full transition-colors">
                <CardHeader>
                  <div className="flex flex-wrap items-center gap-2">
                    {/simulated|^sim-/i.test(`${b.label} ${b.bundle_id}`) && (
                      <Badge
                        variant="outline"
                        className="gap-1 border-amber-500/50 text-amber-700 dark:text-amber-400"
                      >
                        <FlaskConical /> Simulated
                      </Badge>
                    )}
                    <Badge variant="outline">{b.dataset ?? "marked"}</Badge>
                  </div>
                  <CardTitle className="flex items-center gap-2">
                    {b.label}
                    <ArrowRight className="size-4 opacity-0 transition-opacity group-hover:opacity-100" />
                  </CardTitle>
                  <CardDescription>
                    <code>{b.bundle_id}</code> · {b.models.length} model
                    {b.models.length === 1 ? "" : "s"} · created {b.created.slice(0, 10)}
                  </CardDescription>
                </CardHeader>
              </Card>
            </Link>
          ))}
        </div>
      )}
    </>
  );
}
