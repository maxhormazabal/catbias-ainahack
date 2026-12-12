import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, FlaskConical } from "lucide-react";

import { PageHeader } from "@/components/layout/page-header";
import { loadResultsIndex } from "@/components/results/load-bundle";
import { Badge } from "@/components/ui/badge";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export const metadata: Metadata = { title: "Results" };

export default async function ResultsPage() {
  const index = await loadResultsIndex();
  return (
    <>
      <PageHeader
        eyebrow="Results"
        title="Results"
        description="Benchmark results per model and across models. Pick a result bundle: simulated bundles contain injected effects and are not model measurements."
      />
      {!index || index.bundles.length === 0 ? (
        <p className="text-muted-foreground">No result bundles have been exported yet.</p>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {index.bundles.map((b) => (
            <Link key={b.bundle_id} href={`/results/${b.bundle_id}/`} className="group">
              <Card
                className={`group-hover:border-primary/50 h-full transition-colors ${b.bundle_id === index.default ? "border-primary/60" : ""}`}
              >
                <CardHeader>
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge
                      variant="outline"
                      className={
                        b.kind === "sim"
                          ? "gap-1 border-amber-500/50 text-amber-700 dark:text-amber-400"
                          : ""
                      }
                    >
                      {b.kind === "sim" && <FlaskConical />}
                      {b.kind === "sim" ? "Simulated" : "Real"}
                    </Badge>
                    {b.bundle_id === index.default && <Badge>Default</Badge>}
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
