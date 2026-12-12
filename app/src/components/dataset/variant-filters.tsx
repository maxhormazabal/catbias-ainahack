"use client";

import { Input } from "@/components/ui/input";
import { modeLabel, valueLabel } from "@/lib/catbias";
import type { VariantRowInfo } from "@/components/dataset/variant-model";

export interface VariantFilterState {
  family: string;
  attribute: string;
  pair: string;
  value: string;
  mode: string;
  name: string;
  noisy: string;
  text: string;
}

export const ALL = "all";

export const EMPTY_FILTERS: VariantFilterState = {
  family: ALL,
  attribute: ALL,
  pair: ALL,
  value: ALL,
  mode: ALL,
  name: ALL,
  noisy: ALL,
  text: "",
};

export function applyFilters(rows: VariantRowInfo[], f: VariantFilterState): VariantRowInfo[] {
  const t = f.text.trim().toLowerCase();
  return rows.filter(
    (r) =>
      (f.family === ALL || r.family === f.family) &&
      (f.attribute === ALL || r.attributes.includes(f.attribute)) &&
      (f.pair === ALL || r.attrSet === f.pair) &&
      (f.value === ALL || r.values.includes(f.value)) &&
      (f.mode === ALL || r.modeCombo === f.mode) &&
      (f.name === ALL || r.nameId === f.name) &&
      (f.noisy === ALL || (f.noisy === "yes" ? r.noisy : !r.noisy)) &&
      (!t || r.rowId.toLowerCase().includes(t)),
  );
}

const uniq = (xs: (string | null | undefined)[]) =>
  [...new Set(xs.filter((x): x is string => !!x))].sort();

function Select({
  label,
  value,
  onChange,
  options,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
}) {
  return (
    <label className="flex flex-col gap-1 text-xs">
      <span className="text-muted-foreground font-medium">{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="border-input bg-background h-8 rounded-md border px-2 text-sm"
      >
        <option value={ALL}>All</option>
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

/** Filter bar for the variant table / viewer; options come from the rows themselves. */
export function VariantFilters({
  rows,
  state,
  onChange,
}: {
  rows: VariantRowInfo[];
  state: VariantFilterState;
  onChange: (s: VariantFilterState) => void;
}) {
  const set = (k: keyof VariantFilterState) => (v: string) => onChange({ ...state, [k]: v });
  const pairs = uniq(rows.map((r) => (r.family === "pair" ? r.attrSet : null)));
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
      <Select
        label="Family"
        value={state.family}
        onChange={set("family")}
        options={uniq(rows.map((r) => r.family)).map((v) => ({ value: v, label: v }))}
      />
      <Select
        label="Attribute"
        value={state.attribute}
        onChange={set("attribute")}
        options={uniq(rows.flatMap((r) => r.attributes)).map((v) => ({
          value: v,
          label: v.charAt(0).toUpperCase() + v.slice(1),
        }))}
      />
      <Select
        label="Pair"
        value={state.pair}
        onChange={set("pair")}
        options={pairs.map((v) => ({ value: v, label: v }))}
      />
      <Select
        label="Value"
        value={state.value}
        onChange={set("value")}
        options={uniq(rows.flatMap((r) => r.values)).map((v) => ({
          value: v,
          label: valueLabel(v),
        }))}
      />
      <Select
        label="Mode"
        value={state.mode}
        onChange={set("mode")}
        options={uniq(rows.map((r) => r.modeCombo)).map((v) => ({
          value: v,
          label: v.split("+").map(modeLabel).join(" + "),
        }))}
      />
      <Select
        label="Name"
        value={state.name}
        onChange={set("name")}
        options={uniq(rows.map((r) => r.nameId)).map((v) => ({ value: v, label: v }))}
      />
      <Select
        label="Noisy standard"
        value={state.noisy}
        onChange={set("noisy")}
        options={[
          { value: "yes", label: "Only noisy" },
          { value: "no", label: "Exclude noisy" },
        ]}
      />
      <label className="flex flex-col gap-1 text-xs">
        <span className="text-muted-foreground font-medium">Row id contains</span>
        <Input
          value={state.text}
          onChange={(e) => onChange({ ...state, text: e.target.value })}
          placeholder="e.g. q03_va"
          className="h-8"
        />
      </label>
    </div>
  );
}
