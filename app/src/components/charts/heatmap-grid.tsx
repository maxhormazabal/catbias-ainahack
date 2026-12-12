"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { diverging, ink, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

export interface HeatCell {
  /** index into `xLabels` */
  x: number;
  /** index into `yLabels` */
  y: number;
  value: number;
  /** ring marker (e.g. BH-significant) */
  marked?: boolean;
  /** tooltip text, lines separated by "\n" */
  tip: string;
}

interface HeatmapGridProps {
  xLabels: string[];
  yLabels: string[];
  cells: HeatCell[];
  /** Legend title, e.g. the metric label. */
  valueLabel: string;
  ariaLabel: string;
  height?: number;
}

/** Signed heatmap on a diverging scale centred at 0; ring = marked cells. */
export function HeatmapGrid({
  xLabels,
  yLabels,
  cells,
  valueLabel,
  ariaLabel,
  height,
}: HeatmapGridProps) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const m = Math.max(1e-6, ...cells.map((d) => Math.abs(d.value)));
      const tip = (p: unknown) => {
        const d = cells[(p as { dataIndex: number }).dataIndex];
        return d ? d.tip.replace(/\n/g, "<br/>") : "";
      };
      return {
        grid: { left: 8, right: 16, top: 8, bottom: 64, containLabel: true },
        tooltip: { trigger: "item", formatter: tip },
        xAxis: {
          type: "category",
          data: xLabels,
          axisLabel: { interval: 0 },
          splitLine: { show: false },
          axisLine: { show: false },
        },
        yAxis: {
          type: "category",
          data: yLabels,
          inverse: true,
          axisLabel: { interval: 0 },
          axisLine: { show: false },
        },
        visualMap: {
          type: "continuous",
          min: -m,
          max: m,
          orient: "horizontal",
          left: "center",
          bottom: 0,
          itemWidth: 14,
          itemHeight: 160,
          text: ["+", "−"],
          textStyle: { color: c.secondary },
          inRange: { color: diverging(mode) },
          dimension: 2,
          seriesIndex: 0,
        },
        series: [
          {
            type: "heatmap",
            name: valueLabel,
            data: cells.map((d) => [d.x, d.y, d.value]),
            itemStyle: { borderColor: mode === "light" ? "#ffffff" : "#191919", borderWidth: 2 },
            emphasis: { itemStyle: { borderColor: c.primary } },
          },
          {
            type: "scatter",
            name: "BH-significant",
            symbol: "circle",
            symbolSize: 16,
            itemStyle: { color: "transparent", borderColor: c.primary, borderWidth: 2 },
            data: cells.filter((d) => d.marked).map((d) => [d.x, d.y]),
            tooltip: {
              formatter: (p: unknown) => {
                const [x, y] = (p as { value: number[] }).value;
                const d = cells.find((k) => k.x === x && k.y === y);
                return d ? d.tip.replace(/\n/g, "<br/>") : "";
              },
            },
            z: 3,
          },
        ],
      };
    },
    [xLabels, yLabels, cells, valueLabel],
  );

  return (
    <EChart
      option={buildOption}
      ariaLabel={ariaLabel}
      height={height ?? 120 + yLabels.length * 28}
    />
  );
}
