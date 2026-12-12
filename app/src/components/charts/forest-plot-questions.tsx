"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { ink, seriesColor, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

export interface QForestRow {
  label: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
  /** pooled (headline) row: drawn larger */
  emphasis?: boolean;
  /** per-question deltas drawn as small hollow dots on this row */
  dots?: { label: string; value: number }[];
}

interface Props {
  rows: QForestRow[];
  xLabel?: string;
  reference?: number;
  ariaLabel: string;
  height?: number;
}

/**
 * Forest plot with optional per-question dots (same pattern as `forest-plot.tsx`,
 * which stays untouched): CI whisker + estimate per row, hollow jittered dots for
 * individual question deltas.
 */
export function ForestPlotQuestions({
  rows,
  xLabel = "Effect",
  reference = 0,
  ariaLabel,
  height,
}: Props) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const color = seriesColor(0, mode);
      const dotColor = seriesColor(1, mode);
      const dots = rows.flatMap((r, i) =>
        (r.dots ?? []).map((d, k) => ({
          value: [d.value, i + ((k % 3) - 1) * 0.14],
          tip: `${r.label}: ${d.label} · ${d.value.toFixed(3)}`,
        })),
      );
      return {
        grid: { left: 8, right: 24, top: 16, bottom: 40, containLabel: true },
        tooltip: {
          trigger: "item",
          formatter: (p: unknown) => {
            const d = p as { seriesName?: string; dataIndex: number; data?: { tip?: string } };
            if (d.data?.tip) return d.data.tip;
            const r = rows[d.dataIndex];
            return r
              ? `<b>${r.label}</b><br/>${r.estimate.toFixed(3)} [${r.ci_low.toFixed(3)}, ${r.ci_high.toFixed(3)}]`
              : "";
          },
        },
        xAxis: { type: "value", name: xLabel, nameLocation: "middle", nameGap: 28 },
        yAxis: {
          type: "category",
          data: rows.map((r) => r.label),
          inverse: true,
          axisLine: { show: false },
        },
        series: [
          {
            type: "custom",
            silent: true,
            renderItem: (
              _params: unknown,
              api: {
                value: (i: number) => number;
                coord: (v: [number, number]) => [number, number];
              },
            ) => {
              const y = api.value(0);
              const lo = api.coord([api.value(1), y]);
              const hi = api.coord([api.value(2), y]);
              return {
                type: "line",
                shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] },
                style: { stroke: color, lineWidth: api.value(3) ? 3 : 2 },
              };
            },
            encode: { y: 0, x: [1, 2] },
            data: rows.map((r, i) => [i, r.ci_low, r.ci_high, r.emphasis ? 1 : 0]),
            z: 1,
          },
          {
            type: "scatter",
            name: "Estimate",
            symbolSize: (_v: unknown, p: { dataIndex: number }) =>
              rows[p.dataIndex]?.emphasis ? 13 : 9,
            itemStyle: {
              color,
              borderColor: mode === "light" ? "#fff" : "#191919",
              borderWidth: 2,
            },
            data: rows.map((r, i) => [r.estimate, i]),
            markLine: {
              silent: true,
              symbol: "none",
              label: { show: false },
              lineStyle: { color: c.axis, type: "dashed", width: 1 },
              data: [{ xAxis: reference }],
            },
            z: 2,
          },
          {
            type: "scatter",
            name: "Per question",
            symbolSize: 7,
            itemStyle: { color: "transparent", borderColor: dotColor, borderWidth: 1.5 },
            data: dots,
            z: 3,
          },
        ],
      };
    },
    [rows, xLabel, reference],
  );

  return (
    <EChart option={buildOption} ariaLabel={ariaLabel} height={height ?? 56 + rows.length * 34} />
  );
}
