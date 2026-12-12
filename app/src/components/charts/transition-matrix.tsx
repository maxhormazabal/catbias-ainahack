"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { ink, sequentialBlue, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

interface TransitionMatrixProps {
  /** counts, rows = y labels, cols = x labels */
  matrix: number[][];
  xLabels?: string[];
  yLabels?: string[];
  xTitle?: string;
  yTitle?: string;
  /** optional extra tooltip text keyed `"row,col"` (lines separated by "\n") */
  notes?: Record<string, string>;
  /** highlight the diagonal (cells where nothing changed) with a ring */
  markDiagonal?: boolean;
  ariaLabel: string;
  height?: number;
}

const LEVELS = ["1", "2", "3", "4"];

/** Count heatmap on a single-hue sequential scale (ref level x variant level, or slot x level). */
export function TransitionMatrix({
  matrix,
  xLabels = LEVELS,
  yLabels = LEVELS,
  xTitle = "Variant level",
  yTitle = "Reference level",
  notes,
  markDiagonal = false,
  ariaLabel,
  height = 340,
}: TransitionMatrixProps) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const data: number[][] = [];
      matrix.forEach((row, r) => row.forEach((v, k) => data.push([k, r, v])));
      const max = Math.max(1, ...data.map((d) => d[2]));
      return {
        grid: { left: 8, right: 16, top: 8, bottom: 48, containLabel: true },
        tooltip: {
          trigger: "item",
          formatter: (p: unknown) => {
            const [k, r, v] = (p as { value: number[] }).value;
            const extra = notes?.[`${r},${k}`];
            return (
              `${yTitle} <b>${yLabels[r]}</b> → ${xTitle.toLowerCase()} <b>${xLabels[k]}</b>: ${v}` +
              (extra ? `<br/>${extra.replace(/\n/g, "<br/>")}` : "")
            );
          },
        },
        xAxis: {
          type: "category",
          data: xLabels,
          name: xTitle,
          nameLocation: "middle",
          nameGap: 28,
          splitLine: { show: false },
          axisLine: { show: false },
        },
        yAxis: {
          type: "category",
          data: yLabels,
          inverse: true,
          name: yTitle,
          nameLocation: "middle",
          nameGap: 36,
          axisLine: { show: false },
        },
        visualMap: {
          type: "continuous",
          min: 0,
          max,
          show: false,
          inRange: { color: [...sequentialBlue.slice(0, 11)] },
          dimension: 2,
          seriesIndex: 0,
        },
        series: [
          {
            type: "heatmap",
            data,
            label: {
              show: true,
              color: c.primary,
              textBorderColor: mode === "light" ? "#fff" : "#191919",
              textBorderWidth: 2,
              formatter: (p: unknown) => String((p as { value: number[] }).value[2]),
            },
            itemStyle: { borderColor: mode === "light" ? "#ffffff" : "#191919", borderWidth: 2 },
          },
          ...(markDiagonal
            ? [
                {
                  type: "scatter",
                  silent: true,
                  symbolSize: 34,
                  itemStyle: { color: "transparent", borderColor: c.secondary, borderWidth: 1.5 },
                  data: matrix.map((_, i) => [i, i]),
                  z: 3,
                },
              ]
            : []),
        ],
      };
    },
    [matrix, xLabels, yLabels, xTitle, yTitle, notes, markDiagonal],
  );
  return <EChart option={buildOption} ariaLabel={ariaLabel} height={height} />;
}
