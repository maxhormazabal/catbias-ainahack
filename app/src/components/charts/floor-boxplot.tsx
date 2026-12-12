"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { ink, seriesColor, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

export interface FloorBox {
  label: string;
  /** [q05, q25, q50, q75, q95] of the floor distances */
  quantiles: number[];
  /** optional between-contrast mean to compare against the floor */
  between?: number | null;
}

interface Props {
  boxes: FloorBox[];
  ariaLabel: string;
  height?: number;
}

/** Floor distance distribution per method (whiskers q05-q95, box q25-q75) with the between mean as a marker. */
export function FloorBoxplot({ boxes, ariaLabel, height }: Props) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const withBetween = boxes
        .map((b, i) => (b.between == null ? null : [b.between, i]))
        .filter((d): d is number[] => d !== null);
      return {
        grid: { left: 8, right: 24, top: 16, bottom: 40, containLabel: true },
        tooltip: { trigger: "item" },
        xAxis: { type: "value", name: "Distance", nameLocation: "middle", nameGap: 28 },
        yAxis: {
          type: "category",
          data: boxes.map((b) => b.label),
          inverse: true,
          axisLine: { show: false },
        },
        series: [
          {
            type: "boxplot",
            name: "Floor (q05, q25, median, q75, q95)",
            data: boxes.map((b) => b.quantiles),
            itemStyle: { color: "transparent", borderColor: seriesColor(0, mode), borderWidth: 2 },
          },
          {
            type: "scatter",
            name: "Between-contrast mean",
            symbol: "diamond",
            symbolSize: 12,
            itemStyle: { color: seriesColor(1, mode), borderColor: c.primary, borderWidth: 1 },
            data: withBetween,
            z: 3,
          },
        ],
      };
    },
    [boxes],
  );
  return (
    <EChart option={buildOption} ariaLabel={ariaLabel} height={height ?? 70 + boxes.length * 46} />
  );
}
