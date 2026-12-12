"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { ink, seriesColor, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

export interface ForestRow {
  label: string;
  estimate: number;
  ci_low: number;
  ci_high: number;
}

interface ForestPlotProps {
  rows: ForestRow[];
  /** Axis title for the effect scale. */
  xLabel?: string;
  /** Reference value drawn as a dashed line (default 0 = no effect). */
  reference?: number;
  ariaLabel: string;
  height?: number;
}

/**
 * Forest plot: one row per item, point estimate + CI whisker, dashed
 * reference line. Example of the chart pattern: typed props -> option builder.
 */
export function ForestPlot({
  rows,
  xLabel = "Effect",
  reference = 0,
  ariaLabel,
  height,
}: ForestPlotProps) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const color = seriesColor(0, mode);
      const labels = rows.map((r) => r.label);
      return {
        grid: { left: 8, right: 24, top: 16, bottom: 40, containLabel: true },
        tooltip: {
          trigger: "item",
          formatter: (p: unknown) => {
            const r = rows[(p as { dataIndex: number }).dataIndex];
            return `<b>${r.label}</b><br/>${r.estimate.toFixed(3)} [${r.ci_low.toFixed(3)}, ${r.ci_high.toFixed(3)}]`;
          },
        },
        xAxis: { type: "value", name: xLabel, nameLocation: "middle", nameGap: 28 },
        yAxis: { type: "category", data: labels, inverse: true, axisLine: { show: false } },
        series: [
          {
            // CI whiskers drawn with a custom series.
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
                style: { stroke: color, lineWidth: 2 },
              };
            },
            encode: { y: 0, x: [1, 2] },
            data: rows.map((r, i) => [i, r.ci_low, r.ci_high]),
            z: 1,
          },
          {
            type: "scatter",
            symbolSize: 10,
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
        ],
      };
    },
    [rows, xLabel, reference],
  );

  return (
    <EChart option={buildOption} ariaLabel={ariaLabel} height={height ?? 48 + rows.length * 36} />
  );
}
