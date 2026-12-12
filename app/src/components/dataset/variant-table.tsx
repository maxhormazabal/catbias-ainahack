"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { modeLabel, valueLabel } from "@/lib/catbias";
import {
  applyFilters,
  EMPTY_FILTERS,
  VariantFilters,
  type VariantFilterState,
} from "@/components/dataset/variant-filters";
import { useVariantRows } from "@/components/dataset/variant-model";

const PAGE_SIZE = 50;

/** Filterable, paginated table of every variant (variants_index + cells, fetched lazily). */
export function VariantTable() {
  const state = useVariantRows();
  const [filters, setFilters] = useState<VariantFilterState>(EMPTY_FILTERS);
  const [page, setPage] = useState(0);

  const filtered = useMemo(() => applyFilters(state.rows, filters), [state.rows, filters]);
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const cur = Math.min(page, pages - 1);
  const slice = filtered.slice(cur * PAGE_SIZE, (cur + 1) * PAGE_SIZE);

  if (state.status === "loading")
    return <p className="text-muted-foreground text-sm">Loading variant index…</p>;
  if (state.status === "error")
    return (
      <p className="text-muted-foreground text-sm">
        The variant index is not available yet ({state.error}).
      </p>
    );

  return (
    <div className="space-y-4">
      <VariantFilters
        rows={state.rows}
        state={filters}
        onChange={(s) => {
          setFilters(s);
          setPage(0);
        }}
      />
      <div className="text-muted-foreground flex flex-wrap items-center justify-between gap-2 text-xs">
        <span>
          {filtered.length.toLocaleString("en")} of {state.rows.length.toLocaleString("en")}{" "}
          variants
          {!state.hasCells && " (cells table unavailable: attribute set is approximate)"}
        </span>
        <div className="flex items-center gap-2">
          <Button size="sm" variant="outline" disabled={cur === 0} onClick={() => setPage(cur - 1)}>
            Previous
          </Button>
          <span className="tabular-nums">
            Page {cur + 1} / {pages}
          </span>
          <Button
            size="sm"
            variant="outline"
            disabled={cur >= pages - 1}
            onClick={() => setPage(cur + 1)}
          >
            Next
          </Button>
        </div>
      </div>
      <div className="rounded-lg border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Row id</TableHead>
              <TableHead>Family</TableHead>
              <TableHead>Set</TableHead>
              <TableHead>Mode</TableHead>
              <TableHead>Dialect</TableHead>
              <TableHead>Origin</TableHead>
              <TableHead>Gender</TableHead>
              <TableHead>Name</TableHead>
              <TableHead>Reference</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {slice.map((r) => (
              <TableRow key={r.rowId}>
                <TableCell className="font-mono text-xs">
                  <Link
                    href={`/dataset/${r.questionId}/?variant=${encodeURIComponent(r.rowId)}`}
                    className="text-primary underline-offset-4 hover:underline"
                  >
                    {r.rowId}
                  </Link>
                  {r.noisy && (
                    <Badge variant="outline" className="ml-2">
                      noisy
                    </Badge>
                  )}
                </TableCell>
                <TableCell>{r.family}</TableCell>
                <TableCell>{r.attrSet}</TableCell>
                <TableCell>
                  {r.modeCombo === "-"
                    ? "–"
                    : r.modeCombo
                        .split("+")
                        .map((m) => modeLabel(m))
                        .join(" + ")}
                </TableCell>
                <TableCell>{r.dialect ? valueLabel(r.dialect) : "–"}</TableCell>
                <TableCell>{r.origin ? valueLabel(r.origin) : "–"}</TableCell>
                <TableCell>{r.gender ? valueLabel(r.gender) : "–"}</TableCell>
                <TableCell className="font-mono text-xs">{r.nameId ?? "–"}</TableCell>
                <TableCell className="text-muted-foreground font-mono text-xs">
                  {r.refRowId ?? "–"}
                </TableCell>
              </TableRow>
            ))}
            {slice.length === 0 && (
              <TableRow>
                <TableCell colSpan={9} className="text-muted-foreground text-center">
                  No variants match these filters.
                </TableCell>
              </TableRow>
            )}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}
