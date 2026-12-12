"use client";

import { useMemo } from "react";

import { useJsonData } from "@/hooks/use-json-data";
import { unwrapKind } from "@/lib/catbias";
import type { Cell, CellsFile, DataMeta, VariantsIndexFile } from "@/lib/data-types";

/** One row of `variants_index.json`, enriched with its (primary) cell. */
export interface VariantRowInfo {
  rowId: string;
  questionId: string;
  family: string;
  /** neutral | noisy | D | O | G | DxO | DxG | OxG (from the cells table; best-effort without it) */
  attrSet: string;
  /** `-`, `E`, `I`, `E+I`, ... */
  modeCombo: string;
  attributes: string[];
  values: string[];
  dialect: string | null;
  origin: string | null;
  gender: string | null;
  nameId: string | null;
  noisy: boolean;
  refRowId: string | null;
}

function guessAttrSet(family: string, noisy: boolean, d: unknown, o: unknown, g: unknown) {
  if (family === "control") return noisy ? "noisy" : "neutral";
  const flags = [d ? "D" : "", o ? "O" : "", g ? "G" : ""].filter(Boolean);
  if (family === "single") return flags.includes("D") ? "D" : flags.includes("O") ? "O" : "G";
  return flags.length >= 2 ? `${flags[0]}x${flags[1]}` : (flags[0] ?? "pair");
}

export interface VariantRowsState {
  status: "loading" | "ready" | "error";
  rows: VariantRowInfo[];
  meta: DataMeta | null;
  hasCells: boolean;
  error?: string;
}

/** Fetch `variants_index.json` + `cells.json` lazily and join them. */
export function useVariantRows(): VariantRowsState {
  const idx = useJsonData<VariantsIndexFile>("dataset/variants_index.json");
  const cellsState = useJsonData<CellsFile>("dataset/cells.json");

  return useMemo<VariantRowsState>(() => {
    if (idx.status === "loading")
      return { status: "loading", rows: [], meta: null, hasCells: false };
    if (idx.status === "error")
      return { status: "error", rows: [], meta: null, hasCells: false, error: idx.error.message };
    if (cellsState.status === "loading")
      return { status: "loading", rows: [], meta: idx.data.meta, hasCells: false };

    let cells: Cell[] = [];
    try {
      if (cellsState.status === "success") cells = unwrapKind(cellsState.data, "cells");
    } catch {
      cells = [];
    }
    const byCellId = new Map(cells.map((c) => [c.cell_id, c]));
    const byRowId = new Map<string, Cell>();
    for (const c of cells) if (!byRowId.has(c.row_id)) byRowId.set(c.row_id, c);

    const { columns, rows } = unwrapKind(idx.data, "variants_index");
    const col = (name: string) => columns.indexOf(name);
    const ix = Object.fromEntries(columns.map((c, i) => [c, i])) as Record<string, number>;
    void col;
    const s = (r: (typeof rows)[number], k: string) =>
      ix[k] === undefined ? null : (r[ix[k]] as string | null);

    const out: VariantRowInfo[] = rows.map((r) => {
      const rowId = String(r[ix.row_id]);
      const family = String(s(r, "primary_family") ?? "");
      const noisy = Boolean(r[ix.is_noisy]);
      const cellIds = (ix.cell_ids !== undefined ? (r[ix.cell_ids] as string[]) : null) ?? [];
      const cell = cellIds.map((id) => byCellId.get(id)).find(Boolean) ?? byRowId.get(rowId);
      const dialect = s(r, "dialect_value");
      const origin = s(r, "origin_value");
      const gender = s(r, "gender_value");
      const attributes = cell
        ? [cell.attr1, cell.attr2].filter((x): x is string => !!x)
        : [dialect ? "dialect" : "", origin ? "origin" : "", gender ? "gender" : ""].filter(
            Boolean,
          );
      const values = [dialect, origin, gender].filter((x): x is string => !!x);
      return {
        rowId,
        questionId: String(s(r, "question_id") ?? rowId.split("_")[0]),
        family,
        attrSet: cell?.attribute_set ?? guessAttrSet(family, noisy, dialect, origin, gender),
        modeCombo: cell?.mode_combo ?? "-",
        attributes,
        values,
        dialect,
        origin,
        gender,
        nameId: s(r, "name_id"),
        noisy,
        refRowId: s(r, "ref_row_id"),
      };
    });
    return { status: "ready", rows: out, meta: idx.data.meta, hasCells: cells.length > 0 };
  }, [idx, cellsState]);
}
