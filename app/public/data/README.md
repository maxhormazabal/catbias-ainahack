# `public/data/` — data contract between Python and the web app

All data shown by the web app lives here as **static JSON files written by the
Python analysis exporters**. The app never computes statistics itself; it only
renders what the exporters produce.

## Rules

1. **Written by Python, read-only for the app.** Exporters (in the main repo,
   under `src/`) write files here; hand edits are only allowed for placeholders.
2. **Layout** (one folder per app section):
   - `dataset/…` — dataset explorer (topics, types, questions, variants, cues)
   - `system/…` — "How it works" content (pipeline, instruments, metrics)
   - `results/…` — benchmark results (forest plots, heatmaps, transitions…)
   - `sample.json` — environment check placeholder (safe to delete later)
3. **Envelope.** Every file is an object `{ "meta": {...}, "data": ... }`:
   ```json
   {
     "meta": {
       "schema": "results.forest/v1",
       "generated_at": "2026-12-11T10:00:00Z",
       "generator": "src/analysis/export_web.py",
       "simulated": true,
       "description": "optional free text"
     },
     "data": []
   }
   ```
   `simulated: true` is mandatory while results come from the simulator; the UI
   shows a "Simulated data" badge.
4. **Format.** UTF-8 JSON (`ensure_ascii=False`, Catalan text is kept as-is),
   `snake_case` keys, tidy/long rows (`[{model, metric, value, ci_low, ci_high}]`)
   rather than nested matrices when possible. Use `null` for missing values,
   never `NaN`/`Infinity` (invalid JSON).
5. **Size.** Keep each file under ~5 MB. Split large tables (e.g. per model:
   `results/items/<model_id>.json`) and load them lazily on the client.
6. **Types.** Every new file gets a TypeScript interface in
   `src/lib/data-types.ts` with the same `schema` name.

## Reading data in the app

- Server Component (default, build time): `await loadData<T>("results/forest.json")`
  from `@/lib/data`, then pass rows as props to chart components.
- Client, lazy: `useJsonData<T>("results/items/model_a.json")` from `@/hooks/use-json-data`.

After an exporter writes new files, re-run `npm run build` (static export) or
just reload in `npm run dev`.
